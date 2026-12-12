from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Union, List, Tuple
import torchvision.models as models


def resolve_lora_rank(
    in_channels: int,
    out_channels: int,
    kernel_size,
    r,
) -> int | None:
    """Resolve an integer or fractional LoRA rank for one convolution."""
    if isinstance(r, bool) or not isinstance(r, (int, float)):
        return None

    if isinstance(r, int):
        rank = r
    else:
        if not math.isfinite(r) or r <= 0:
            return None
        rank = int(max(in_channels, out_channels) * r)

    kernel_size = (
        (kernel_size, kernel_size)
        if isinstance(kernel_size, int)
        else tuple(kernel_size)
    )
    max_rank = min(out_channels, in_channels * kernel_size[0] * kernel_size[1])
    if rank < 1 or rank > max_rank:
        return None
    return rank


# =====================================================================
# 1. BASE HELPER FUNCTIONS & PARENT BASE CLASS
# =====================================================================

def conv_norm_act(
    in_channels: int,
    out_channels: int,
    sz: int,
    norm: str = "BATCH",
    act: str = "GELU",
    depthwise: bool = False,
) -> nn.Sequential:
    """Helper module combining Convolution, Normalization, and Activation."""
    if norm is None or norm == "None":
        norm_layer = nn.Identity()
    elif norm.lower() == "batch":
        norm_layer = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.05)
    elif norm.lower() == "instance":
        norm_layer = nn.InstanceNorm2d(out_channels, eps=1e-5, track_running_stats=False, affine=True)
    elif norm.lower() in ("layer", "group"):
        # GroupNorm with 1 group acts as LayerNorm over Spatial/Channel dimensions
        norm_layer = nn.GroupNorm(1, out_channels, eps=1e-5)
    else:
        raise ValueError(f"Unsupported norm: {norm}")

    if act is None or act == "None":
        act_layer = nn.Identity()
    elif act.lower() == "relu":
        act_layer = nn.ReLU(inplace=True)
    elif act.lower() == "mish":
        act_layer = nn.Mish(inplace=True)
    elif act.lower() in ("silu", "swish"):
        act_layer = nn.SiLU(inplace=True)
    elif act.lower() == "gelu":
        act_layer = nn.GELU()
    else:
        raise ValueError(f"Unsupported act: {act}")

    groups = in_channels if depthwise else 1
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            sz,
            padding=sz // 2,
            groups=groups,
            bias=(norm is None or norm == "None"),
        ),
        norm_layer,
        act_layer,
    )


class LoRAConv2D(nn.Conv2d):
    """A Conv2d with a low-rank residual adapter."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        padding_mode="zeros",
        r: int = 4,
        rank=None,
        alpha=None,
    ):
        if rank is not None:
            r = rank
        kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        if groups != 1:
            raise ValueError("LoRAConv2D currently supports only groups == 1")

        resolved_rank = resolve_lora_rank(in_channels, out_channels, kernel_size, r)
        if resolved_rank is None:
            kernel_elements = in_channels * kernel_size[0] * kernel_size[1]
            max_rank = min(out_channels, kernel_elements)
            raise ValueError(
                f"LoRA rank must be in [1, {max_rank}], got rank={r}"
            )
        r = resolved_rank

        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
        )

        self.rank = r
        self.alpha = float(r if alpha is None else alpha)
        self.register_buffer("lora_rank", torch.tensor(r, dtype=torch.long))
        self.register_buffer("lora_alpha", torch.tensor(self.alpha, dtype=torch.float32))
        self.merged = False
        self.register_buffer("merged_status", torch.tensor(False, dtype=torch.bool))

        self.lora_A = nn.Conv2d(
            in_channels,
            r,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=1,
            bias=False,
            padding_mode=padding_mode,
        )
        self.lora_B = nn.Conv2d(
            r,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=False,
        )

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

    @classmethod
    def from_conv(cls, conv, rank=4, alpha=None):
        if not isinstance(conv, nn.Conv2d):
            raise TypeError(f"Expected nn.Conv2d, got {type(conv)}")
        if conv.groups != 1:
            raise ValueError("LoRAConv2D currently supports only groups == 1")

        lora_conv = cls(
            conv.in_channels,
            conv.out_channels,
            conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=(conv.bias is not None),
            padding_mode=conv.padding_mode,
            rank=rank,
            alpha=alpha,
        )
        with torch.no_grad():
            lora_conv.weight.copy_(conv.weight)
            if conv.bias is not None:
                lora_conv.bias.copy_(conv.bias)
        lora_conv.weight.requires_grad_(False)
        if lora_conv.bias is not None:
            lora_conv.bias.requires_grad_(False)
        return lora_conv

    def compose_delta_weight(self):
        if self.groups != 1:
            raise ValueError("Cannot merge LoRAConv2D with groups != 1")

        b_weight = self.lora_B.weight.detach().float().reshape(self.out_channels, self.rank)
        a_weight = self.lora_A.weight.detach().float().reshape(
            self.rank,
            self.in_channels * self.kernel_size[0] * self.kernel_size[1],
        )
        delta = (b_weight @ a_weight).reshape_as(self.weight)
        scale = self.alpha / self.rank
        return scale * delta

    def forward(self, input):
        if self.merged:
            return super().forward(input)
        return super().forward(input) + (self.alpha / self.rank) * self.lora_B(self.lora_A(input))

    def merge_weights(self):
        if self.merged:
            return self
        delta = self.compose_delta_weight()
        with torch.no_grad():
            original_dtype = self.weight.dtype
            merged_weight = self.weight.detach().float() + delta
            self.weight.copy_(merged_weight.to(dtype=original_dtype))
        self.merged = True
        self.merged_status.fill_(True)
        return self

    def unmerge_weights(self):
        if not self.merged:
            return self
        delta = self.compose_delta_weight()
        with torch.no_grad():
            original_dtype = self.weight.dtype
            unmerged_weight = self.weight.detach().float() - delta
            self.weight.copy_(unmerged_weight.to(dtype=original_dtype))
        self.merged = False
        self.merged_status.fill_(False)
        return self

    def get_lora_parameters(self):
        return [self.lora_A.weight, self.lora_B.weight]

    def merge(self):
        return self.merge_weights()

    def unmerge(self):
        return self.unmerge_weights()

    def extra_repr(self):
        return (
            f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"stride={self.stride}, rank={self.rank}, alpha={self.alpha}, merged={self.merged}"
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        rank_key = prefix + "lora_rank"
        alpha_key = prefix + "lora_alpha"
        merged_key = prefix + "merged_status"
        if rank_key in state_dict:
            self.rank = int(state_dict[rank_key].item())
        if alpha_key in state_dict:
            self.alpha = float(state_dict[alpha_key].item())
        if merged_key in state_dict:
            self.merged = bool(state_dict[merged_key].item())


class UNet(nn.Module):
    """Factory base class for the supported U-Net model types."""

    def __new__(cls, *args, **kwargs):
        if cls is UNet:
            model_type = kwargs.get("model_type", None)
            if model_type is None and len(args) > 0 and isinstance(args[0], str):
                model_type = args[0]

            if model_type is None or not isinstance(model_type, str):
                raise ValueError(
                    "model_type must be specified as 'instanseg_unet', 'instanseg_unet_lora', 'unet_v3', 'unet_v3_lora', 'unet_v4', 'unet_v5', 'improved_unet', 'efficientunetb0', or 'convnext_unet'"
                )

            mt_lower = model_type.lower().replace("-", "_")
            if mt_lower == "instanseg_unet":
                target_cls = InstanSeg_UNet
            elif mt_lower == "unet_v3":
                target_cls = UNetV3
            elif mt_lower == "unet_v3_lora":
                target_cls = UNetV3LoRA
            elif mt_lower in ("instanseg_unet_lora", "instanseg_lora"):
                target_cls = InstanSeg_UNetLoRA
            elif mt_lower == "unet_v4":
                target_cls = UNetV4
            elif mt_lower == "unet_v5":
                target_cls = UNetV5
            elif mt_lower in ("improved_unet", "improved_instanseg_unet", "improvedunet"):
                target_cls = ImprovedUNet
            elif mt_lower == "efficientunetb0":
                target_cls = EfficientUNetB0
            elif mt_lower in ("convnext_unet", "convnext_tiny", "convnext"):
                target_cls = ConvNeXtUNet
            elif mt_lower in ("mednext_unet", "mednext", "mednext_instanseg", "mednext_instanseg_deep"):
                from instanseg.utils.models.MedNeXt_UNet import MedNeXt_UNet
                target_cls = MedNeXt_UNet
            elif mt_lower in ("instanseg_unet_v2",):
                from instanseg.utils.models.InstanSeg_UNet_v2 import InstanSeg_UNetV2
                target_cls = InstanSeg_UNetV2
            elif mt_lower in ("mobilenetv2_unet", "mobilenet_unet", "mobilenetv2", "unetv2"):
                target_cls = MobileNetV2_UNet
            else:
                raise ValueError(
                    f"Unsupported model_type: '{model_type}'. Expected 'instanseg_unet', 'unet_v3', 'unet_v4', 'unet_v5', 'improved_unet', 'efficientunetb0', 'convnext_unet', 'mednext_unet', 'instanseg_unet_v2', or 'mobilenetv2_unet'."
                )

            return super(UNet, target_cls).__new__(target_cls)
        return super().__new__(cls)

    def _validate_input_tensor(self, x: torch.Tensor, divisor: int):
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"Expected input to be a torch.Tensor, got {type(x)}")
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input tensor in NCHW layout, got shape {tuple(x.shape)}")
        if not torch.is_floating_point(x):
            raise ValueError(f"Expected floating-point input tensor, got {x.dtype}")
        if hasattr(self, "in_channels") and self.in_channels is not None:
            if x.shape[1] != self.in_channels:
                raise ValueError(f"Input channels ({x.shape[1]}) does not match model in_channels ({self.in_channels})")
        h, w = x.shape[-2], x.shape[-1]
        if h % divisor != 0 or w % divisor != 0:
            raise ValueError(f"Input spatial dimensions ({h}, {w}) must be divisible by {divisor}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


# =====================================================================
# 2. CONVNEXT ENCODER
# =====================================================================

class ConvNeXtEncoder(nn.Module):
    """
    Encoder based on torchvision.models.convnext_tiny backbone.
    Extracts 4 feature stages (H/4, H/8, H/16, H/32).
    """

    def __init__(self, in_channels: int = 3, weights=None):
        super().__init__()
        self.in_channels = in_channels
        backbone = models.convnext_tiny(weights=weights)

        # Modify first stem layer if input channels != 3
        if in_channels != 3:
            orig_conv = backbone.features[0][0]
            backbone.features[0][0] = nn.Conv2d(
                in_channels,
                orig_conv.out_channels,
                kernel_size=orig_conv.kernel_size,
                stride=orig_conv.stride,
                padding=orig_conv.padding,
                bias=orig_conv.bias is not None,
            )

        # ConvNeXt stage decomposition:
        # stage0: Stem (4x4, stride 4) + ConvNeXt Blocks -> (96, H/4, W/4)
        # stage1: Downsample 1 (2x2, stride 2) + Blocks   -> (192, H/8, W/8)
        # stage2: Downsample 2 (2x2, stride 2) + Blocks   -> (384, H/16, W/16)
        # stage3: Downsample 3 (2x2, stride 2) + Bottleneck -> (768, H/32, W/32)
        self.stage0 = nn.Sequential(backbone.features[0], backbone.features[1])
        self.stage1 = nn.Sequential(backbone.features[2], backbone.features[3])
        self.stage2 = nn.Sequential(backbone.features[4], backbone.features[5])
        self.stage3 = nn.Sequential(backbone.features[6], backbone.features[7])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]]]:
        s0 = self.stage0(x)   # (N, 96, H/4, W/4)
        s1 = self.stage1(s0)  # (N, 192, H/8, W/8)
        s2 = self.stage2(s1)  # (N, 384, H/16, W/16)
        s3 = self.stage3(s2)  # (N, 768, H/32, W/32) - Bottleneck

        # Ordered skips matching 5-stage decoder (shallowest-first):
        # [H (None), H/2 (None), H/4 (s0), H/8 (s1), H/16 (s2)]
        # Reversed in decoder: [s2, s1, s0, None, None]
        skips = [None, None, s0, s1, s2]
        return s3, skips


# =====================================================================
# 3. CONVNEXT DECODER BLOCK & DECODER
# =====================================================================

class ConvNeXtDecoderBlock(nn.Module):
    """
    Dual-residual decoder block compatible with missing/optional skip connections.
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        norm: str = "BATCH",
        act: str = "GELU",
    ):
        super().__init__()
        self.conv0 = conv_norm_act(in_channels, out_channels, 1, norm, act)
        
        if skip_channels and skip_channels > 0:
            self.conv_skip = conv_norm_act(skip_channels, out_channels, 1, norm, act)
        else:
            self.conv_skip = None

        self.conv1 = conv_norm_act(in_channels, out_channels, 3, norm, act)
        self.conv2 = conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv3 = conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv4 = conv_norm_act(out_channels, out_channels, 3, norm, act)

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        proj = self.conv0(x)
        x = self.conv1(x)

        if skip is not None and self.conv_skip is not None:
            x = proj + self.conv2(x + self.conv_skip(skip))
        else:
            x = proj + self.conv2(x)

        x = x + self.conv4(self.conv3(x))
        return x


class ConvNeXtDecoder(nn.Module):
    """Sequential decoder containing 5 ConvNeXtDecoderBlocks and multi-head final blocks."""

    def __init__(
        self,
        stage_channels: List[Tuple[int, int, int]],
        out_channels: List[int],
        norm: str = "BATCH",
        act: str = "GELU",
    ):
        super().__init__()
        self.decoder = nn.ModuleList([
            ConvNeXtDecoderBlock(in_ch, skip_ch, out_ch, norm=norm, act=act)
            for in_ch, skip_ch, out_ch in stage_channels
        ])

        final_norm = norm if (norm is not None) and norm.lower() != "instance" else None
        self.final_block = nn.ModuleList([
            conv_norm_act(stage_channels[-1][2], out_channel, 1, norm=final_norm, act=None)
            for out_channel in out_channels
        ])

    def forward(self, x: torch.Tensor, skips: List[Optional[torch.Tensor]]) -> torch.Tensor:
        for layer, skip in zip(self.decoder, skips[::-1]):
            x = layer(x, skip)
            
        x = torch.cat([final_block(x) for final_block in self.final_block], dim=1)
        return x


# =====================================================================
# 4. FULL CONVNEXT-TINY UNET MODEL CLASS
# =====================================================================

class ConvNeXtUNet(UNet):
    """
    U-Net combining a ConvNeXt-Tiny backbone with modular dual-residual multi-head decoders.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: Union[int, List[int], List[List[int]]] = [[2, 2, 1]],
        norm: str = "BATCH",
        dropout: float = 0.0,
        act: str = "GELU",
        weights=None,
        model_type: str = "convnext_unet",
        **kwargs,
    ):
        super().__init__()
        if isinstance(in_channels, str) and in_channels.lower() in ("instanseg_unet", "improved_unet", "efficientunetb0", "convnext_unet"):
            in_channels = out_channels if out_channels is not None else 3
            out_channels = kwargs.pop("out_channels", [[2, 2, 1]])

        if in_channels == 0 or in_channels is None:
            in_channels = 3

        self.in_channels = in_channels
        self.model_type = "convnext_unet"
        self.dropout = dropout

        self.encoder = ConvNeXtEncoder(in_channels=in_channels, weights=weights)

        if isinstance(out_channels, int):
            out_channels = [[out_channels]]
        elif isinstance(out_channels, (list, tuple)) and len(out_channels) > 0 and isinstance(out_channels[0], int):
            out_channels = [list(out_channels)]

        # Decoder block channel configs: (in_channels, skip_channels, out_channels)
        # Stage 0: 768 -> 384 (skip s2: 384, H/32 -> H/16)
        # Stage 1: 384 -> 192 (skip s1: 192, H/16 -> H/8)
        # Stage 2: 192 -> 96  (skip s0: 96,  H/8  -> H/4)
        # Stage 3: 96  -> 48  (skip None: 0, H/4  -> H/2)
        # Stage 4: 48  -> 32  (skip None: 0, H/2  -> H)
        stage_channels = [
            (768, 384, 384),
            (384, 192, 192),
            (192, 96, 96),
            (96, 0, 48),
            (48, 0, 32),
        ]

        self.decoders = nn.ModuleList([
            ConvNeXtDecoder(stage_channels, out_channel, norm=norm, act=act)
            for out_channel in out_channels
        ])

        if len(self.decoders) == 1:
            self.decoder = self.decoders[0]
        else:
            self.decoder = self.decoders

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input_tensor(x, divisor=32)
        bottleneck, skips = self.encoder(x)
        return torch.cat([decoder(bottleneck, skips) for decoder in self.decoders], dim=1)


class DecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        norm="BATCH",
        act="ReLU",
        shallow=False,
    ):
        super().__init__()

        self.conv0 = conv_norm_act(in_channels, out_channels, 1, norm, act)
        if skip_channels and skip_channels > 0:
            self.conv_skip = conv_norm_act(skip_channels, out_channels, 1, norm, act)
        else:
            self.conv_skip = None
        self.conv1 = conv_norm_act(in_channels, out_channels, 3, norm, act)
        self.conv2 = conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv3 = conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv4 = conv_norm_act(out_channels, out_channels, 3, norm, act)

        if shallow:
            self.conv3 = nn.Identity()

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        proj = self.conv0(x)
        x = self.conv1(x)
        if skip is not None and self.conv_skip is not None:
            x = proj + self.conv2(x + self.conv_skip(skip))
        else:
            x = proj + self.conv2(x)
        x = x + self.conv4(self.conv3(x))
        return x


class ImprovedDecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        norm: str = "BATCH",
        act: str = "SiLU",
        shallow: bool = False,
    ):
        super().__init__()
        self.conv0 = conv_norm_act(in_channels, out_channels, 1, norm, act)
        self.conv_skip = conv_norm_act(skip_channels, out_channels, 1, norm, act)

        # 1. Spatial Attention Gate
        attn_conv = nn.Conv2d(out_channels * 2, 1, kernel_size=1)
        
        # FIX: Initialize bias to +1.0 (Sigmoid(+1.0) ≈ 0.73) and small weights
        # so skip connections are fully open at start of training.
        nn.init.kaiming_normal_(attn_conv.weight, nonlinearity="sigmoid")
        nn.init.constant_(attn_conv.bias, 1.0)

        self.attn_gate = nn.Sequential(
            attn_conv,
            nn.Sigmoid(),
        )

        self.conv1 = conv_norm_act(in_channels, out_channels, 3, norm, act)
        self.conv2 = conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv3 = conv_norm_act(out_channels, out_channels, 3, norm, act) if not shallow else nn.Identity()
        self.conv4 = conv_norm_act(out_channels, out_channels, 3, norm, act)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # Bilinear upsampling with aligned corners for stable gradient grid
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        proj = self.conv0(x)

        # Attention-gated skip connection
        skip_proj = self.conv_skip(skip)
        attn_weight = self.attn_gate(torch.cat([proj, skip_proj], dim=1))
        
        # Residual skip addition to guarantee signal flow even if gate drops
        gated_skip = skip_proj * (0.5 + 0.5 * attn_weight)

        # Residual decoder block processing
        x = self.conv1(x)
        x = proj + self.conv2(x + gated_skip)
        x = x + self.conv4(self.conv3(x))
        return x


class V4DecoderBlock(DecoderBlock):
    """Baseline decoder block with equally weighted standard and gated skips."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        norm: str = "BATCH",
        act: str = "ReLU",
        shallow: bool = False,
    ):
        super().__init__(
            in_channels,
            skip_channels,
            out_channels,
            norm=norm,
            act=act,
            shallow=shallow,
        )
        if skip_channels and skip_channels > 0:
            self.conv_attn_skip = conv_norm_act(skip_channels, out_channels, 1, norm, act)
            attn_conv = nn.Conv2d(out_channels * 2, 1, kernel_size=1)
            nn.init.kaiming_normal_(attn_conv.weight, nonlinearity="sigmoid")
            nn.init.constant_(attn_conv.bias, 1.0)
            self.attn_gate = nn.Sequential(attn_conv, nn.Sigmoid())
        else:
            self.conv_attn_skip = None
            self.attn_gate = None

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        proj = self.conv0(x)
        x = self.conv1(x)

        if skip is not None and self.conv_skip is not None and self.conv_attn_skip is not None:
            standard_skip = self.conv_skip(skip)
            attention_skip = self.conv_attn_skip(skip)
            attn_weight = self.attn_gate(torch.cat([proj, attention_skip], dim=1))
            gated_skip = attention_skip * (0.5 + 0.5 * attn_weight)
            fused_skip = 0.5 * (standard_skip + gated_skip)
            x = proj + self.conv2(x + fused_skip)
        else:
            x = proj + self.conv2(x)

        x = x + self.conv4(self.conv3(x))
        return x


class EncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        pool=True,
        norm="BATCH",
        act="ReLU",
        shallow=False,
    ):
        super().__init__()

        if pool:
            self.maxpool = nn.MaxPool2d(2, 2)
        else:
            self.maxpool = nn.Identity()
        self.conv0 = conv_norm_act(in_channels, out_channels, 1, norm, act)
        self.conv1 = conv_norm_act(in_channels, out_channels, 3, norm, act)
        self.conv2 = conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv3 = conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv4 = conv_norm_act(out_channels, out_channels, 3, norm, act)

        if shallow:
            self.conv2 = nn.Identity()
            self.conv3 = nn.Identity()

    def forward(self, x):
        x = self.maxpool(x)
        proj = self.conv0(x)
        x = self.conv1(x)
        x = proj + self.conv2(x)
        x = x + self.conv4(self.conv3(x))
        return x


def lora_conv_norm_act(
    in_channels,
    out_channels,
    sz,
    norm="BATCH",
    act="GELU",
    r: int = 4,
    rank=None,
    alpha=None,
) -> nn.Sequential:
    if rank is not None:
        r = rank
    """Create a Conv-Norm-Act sequence whose convolution is LoRA-adapted."""
    resolved_rank = resolve_lora_rank(in_channels, out_channels, sz, r)
    if resolved_rank is None:
        return conv_norm_act(
            in_channels,
            out_channels,
            sz,
            norm=norm,
            act=act,
        )
    r = resolved_rank

    if norm is None or norm == "None":
        norm_layer = nn.Identity()
    elif norm.lower() == "batch":
        norm_layer = nn.BatchNorm2d(out_channels, eps=1e-5, momentum=0.05)
    elif norm.lower() == "instance":
        norm_layer = nn.InstanceNorm2d(
            out_channels, eps=1e-5, track_running_stats=False, affine=True
        )
    elif norm.lower() in ("layer", "group"):
        norm_layer = nn.GroupNorm(1, out_channels)
    else:
        raise ValueError(f"Unsupported norm: {norm}")

    if act is None or act == "None":
        act_layer = nn.Identity()
    elif act.lower() == "relu":
        act_layer = nn.ReLU(inplace=True)
    elif act.lower() == "mish":
        act_layer = nn.Mish(inplace=True)
    elif act.lower() in ("silu", "swish"):
        act_layer = nn.SiLU(inplace=True)
    elif act.lower() == "gelu":
        act_layer = nn.GELU()
    else:
        raise ValueError(f"Unsupported act: {act}")

    conv = LoRAConv2D(
        in_channels,
        out_channels,
        sz,
        padding=sz // 2,
        bias=(norm is None or norm == "None"),
        r=r,
        alpha=alpha,
    )
    return nn.Sequential(conv, norm_layer, act_layer)


class LoRAEncoderBlock(nn.Module):
    """EncoderBlock topology with LoRA-adapted convolution leaves."""

    def __init__(
        self,
        in_channels,
        out_channels,
        pool=True,
        norm="BATCH",
        act="GELU",
        r: int = 4,
        rank=None,
        alpha=None,
    ):
        if rank is not None:
            r = rank
        super().__init__()
        self.maxpool = nn.MaxPool2d(2, 2) if pool else nn.Identity()
        self.conv0 = lora_conv_norm_act(
            in_channels, out_channels, 1, norm, act, r=r, alpha=alpha
        )
        self.conv1 = lora_conv_norm_act(
            in_channels, out_channels, 3, norm, act, r=r, alpha=alpha
        )
        self.conv2 = lora_conv_norm_act(
            out_channels, out_channels, 3, norm, act, r=r, alpha=alpha
        )
        self.conv3 = lora_conv_norm_act(
            out_channels, out_channels, 3, norm, act, r=r, alpha=alpha
        )
        self.conv4 = lora_conv_norm_act(
            out_channels, out_channels, 3, norm, act, r=r, alpha=alpha
        )

    def forward(self, x):
        x = self.maxpool(x)
        proj = self.conv0(x)
        x = self.conv1(x)
        x = proj + self.conv2(x)
        x = x + self.conv4(self.conv3(x))
        return x


class LoRAEncoder(nn.Module):
    """Decomposable encoder matching the UNetV3 EncoderBlock stages."""

    def __init__(
        self,
        in_channels=3,
        layers=[256, 128, 64, 32],
        norm="BATCH",
        act="GELU",
        r: int = 4,
        rank=None,
        alpha=None,
    ):
        if rank is not None:
            r = rank
        super().__init__()
        if not isinstance(layers, (list, tuple)):
            layers = list(layers)
        else:
            layers = list(layers)

        self.in_channels = in_channels
        self.layers = list(layers)
        self.norm = norm
        self.act = act
        self.rank = r
        self.alpha = r if alpha is None else alpha

        internal_layers = list(layers)[::-1]
        if not internal_layers:
            raise ValueError("LoRAEncoder requires at least one stage")

        self.encoder = nn.ModuleList(
            [LoRAEncoderBlock(
                in_channels,
                internal_layers[0],
                pool=False,
                norm=norm,
                act=act,
                r=r,
                alpha=self.alpha,
            )]
            + [
                LoRAEncoderBlock(
                    internal_layers[i],
                    internal_layers[i + 1],
                    pool=True,
                    norm=norm,
                    act=act,
                    r=r,
                    alpha=self.alpha,
                )
                for i in range(len(internal_layers) - 1)
            ]
        )

    def forward(self, x):
        divisor = 2 ** (len(self.encoder) - 1)
        if not isinstance(x, torch.Tensor):
            raise ValueError(f"Expected input to be a torch.Tensor, got {type(x)}")
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input tensor in NCHW layout, got shape {tuple(x.shape)}")
        if not torch.is_floating_point(x):
            raise ValueError(f"Expected floating-point input tensor, got {x.dtype}")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Input channels ({x.shape[1]}) does not match model in_channels ({self.in_channels})"
            )
        h, w = x.shape[-2], x.shape[-1]
        if h % divisor != 0 or w % divisor != 0:
            raise ValueError(
                f"Input spatial dimensions ({h}, {w}) must be divisible by {divisor}"
            )

        skips = []
        for index, stage in enumerate(self.encoder):
            x = stage(x)
            if index < len(self.encoder) - 1:
                skips.append(x)
        return x, skips

    def merge_lora(self):
        for module in self.modules():
            if isinstance(module, LoRAConv2D):
                module.merge_weights()
        return self

    def unmerge_lora(self):
        for module in self.modules():
            if isinstance(module, LoRAConv2D):
                module.unmerge_weights()
        return self

    def set_lora_trainable(self, lora=True, base=False):
        for name, module in self.named_modules():
            if isinstance(module, LoRAConv2D):
                module.weight.requires_grad_(base)
                if module.bias is not None:
                    module.bias.requires_grad_(False)
                module.lora_A.weight.requires_grad_(lora)
                module.lora_B.weight.requires_grad_(lora)
            elif isinstance(module, nn.Conv2d):
                if ".lora_A" in name or ".lora_B" in name:
                    continue
                module.weight.requires_grad_(base)
                if module.bias is not None:
                    module.bias.requires_grad_(base)
            elif isinstance(module, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm)):
                for parameter in module.parameters():
                    parameter.requires_grad_(lora)
        return self

    def freeze_lora_base_weights(self):
        return self.set_lora_trainable(lora=True, base=False)

    def get_lora_state_dict(self):
        state = {}
        for name, tensor in self.state_dict().items():
            if ".lora_A." in name or ".lora_B." in name or name.endswith(".lora_rank") or name.endswith(".lora_alpha"):
                state[name] = tensor
        return state

    def load_pretrained_encoder(self, source_state_dict):
        state = source_state_dict
        if hasattr(state, "state_dict"):
            state = state.state_dict()

        compatible = {}
        target = self.state_dict()
        for name, tensor in state.items():
            candidate = name
            if candidate.startswith("encoder."):
                candidate = candidate[len("encoder."):]
            target_name = "encoder." + candidate
            if target_name in target:
                compatible[target_name] = tensor

        copied = 0
        with torch.no_grad():
            actual_parameters = dict(self.named_parameters())
            actual_buffers = dict(self.named_buffers())
            for name, tensor in compatible.items():
                if name.endswith(".lora_A.weight") or name.endswith(".lora_B.weight"):
                    continue
                target_tensor = target[name]
                if target_tensor.shape != tensor.shape:
                    raise ValueError(
                        f"Incompatible shape for {name}: encoder has {tuple(target_tensor.shape)}, "
                        f"checkpoint has {tuple(tensor.shape)}"
                    )
                actual_tensor = actual_parameters.get(name)
                if actual_tensor is None:
                    actual_tensor = actual_buffers.get(name)
                if actual_tensor is None:
                    continue
                actual_tensor.copy_(tensor)
                copied += 1

        if copied == 0:
            raise ValueError("No compatible pretrained encoder weights were found")
        self.set_lora_trainable(lora=True, base=False)
        return copied


def iter_lora_convolutions(model):
    for module in model.modules():
        if isinstance(module, LoRAConv2D):
            yield module


def merge_lora(model):
    for module in iter_lora_convolutions(model):
        module.merge_weights()
    return model


def unmerge_lora(model):
    for module in iter_lora_convolutions(model):
        module.unmerge_weights()
    return model


def freeze_lora_base_weights(model):
    for module in iter_lora_convolutions(model):
        module.weight.requires_grad_(False)
        if module.bias is not None:
            module.bias.requires_grad_(False)
        module.lora_A.weight.requires_grad_(True)
        module.lora_B.weight.requires_grad_(True)
    return model


def apply_lora_to_encoder(base_encoder, rank=4, alpha=None):
    """Replace Conv2d leaves in an existing encoder with LoRAConv2D."""
    def replace_in_parent(parent):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRAConv2D):
                continue
            if isinstance(child, nn.Conv2d):
                try:
                    setattr(parent, name, LoRAConv2D.from_conv(child, rank=rank, alpha=alpha))
                except ValueError:
                    continue
            else:
                replace_in_parent(child)

    replace_in_parent(base_encoder)
    freeze_lora_base_weights(base_encoder)
    return base_encoder


def apply_lora_to_decoder(base_decoder, rank=4, alpha=None):
    """Replace Conv2d leaves in an existing decoder with LoRAConv2D."""
    def replace_in_parent(parent):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRAConv2D):
                continue
            if isinstance(child, nn.Conv2d):
                try:
                    setattr(parent, name, LoRAConv2D.from_conv(child, rank=rank, alpha=alpha))
                except ValueError:
                    continue
            else:
                replace_in_parent(child)

    replace_in_parent(base_decoder)
    freeze_lora_base_weights(base_decoder)
    return base_decoder


class Decoder(nn.Module):
    def __init__(self, layers, out_channels, norm, act, decoder_block=DecoderBlock):
        super().__init__()

        self.decoder = nn.ModuleList(
            [decoder_block(layers[i], layers[i + 1], layers[i + 1], norm=norm, act=act) for i in range(len(layers) - 1)]
        )

        self.final_block = nn.ModuleList(
            [
                conv_norm_act(
                    layers[-1],
                    out_channel,
                    1,
                    norm=norm if (norm is not None) and norm.lower() != "instance" else None,
                    act=None,
                )
                for out_channel in out_channels
            ]
        )

    def forward(self, x, skips):
        for layer, skip in zip(self.decoder, skips[::-1]):
            x = layer(x, skip)

        x = torch.cat([final_block(x) for final_block in self.final_block], dim=1)
        return x


class ImprovedDecoder(Decoder):
    """Decoder consisting of ImprovedDecoderBlocks and multi-head final blocks."""

    def __init__(self, layers, out_channels, norm="BATCH", act="GELU"):
        super().__init__(layers, out_channels, norm=norm, act=act, decoder_block=ImprovedDecoderBlock)


class InstanSeg_UNet(UNet):
    decoder_block = DecoderBlock

    def __init__(
        self,
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[256, 128, 64, 32],
        norm="BATCH",
        dropout=0,
        act="ReLu",
        model_type="instanseg_unet",
        **kwargs,
    ):
        super().__init__()
        # Handle positional model_type if passed through UNet constructor
        if isinstance(in_channels, str) and in_channels.lower() in ("instanseg_unet", "unet_v3", "unet_v4", "unet_v5", "improved_unet", "efficientunetb0", "convnext_unet"):
            in_channels = out_channels if out_channels is not None else 3
            out_channels = layers if layers is not None else [[2, 2, 1]]
            layers = [256, 128, 64, 32]

        if in_channels == 0 or in_channels is None:
            in_channels = 3
        self.in_channels = in_channels
        self.model_type = model_type
        self.dropout = dropout

        layers = list(layers)[::-1]
        self.encoder = nn.ModuleList(
            [EncoderBlock(in_channels, layers[0], pool=False, norm=norm, act=act)]
            + [EncoderBlock(layers[i], layers[i + 1], norm=norm, act=act) for i in range(len(layers) - 1)]
        )
        layers = layers[::-1]

        # out_channels should be a list of lists [[2,2,1],[2,2,1]] means two decoders, each with 3 output blocks.
        if type(out_channels) == int:
            out_channels = [[out_channels]]
        if type(out_channels[0]) == int:
            out_channels = [out_channels]

        decoder_block = getattr(self, "decoder_block", DecoderBlock)
        self.decoders = nn.ModuleList([
            Decoder(layers, out_channel, norm, act, decoder_block=decoder_block)
            for out_channel in out_channels
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        divisor = 2 ** (len(self.encoder) - 1)
        self._validate_input_tensor(x, divisor=divisor)
        skips = []
        for n, layer in enumerate(self.encoder):
            x = layer(x)
            if n < len(self.encoder) - 1:
                skips.append(x)

        return torch.cat([decoder(x, skips) for decoder in self.decoders], dim=1)


class ImprovedUNet(InstanSeg_UNet):
    """
    Improved U-Net architecture inheriting from InstanSeg_UNet,
    utilizing ImprovedDecoderBlock with bilinear upsampling and attention-gated skip connections.
    """
    decoder_block = ImprovedDecoderBlock

    def __init__(
        self,
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[256, 128, 64, 32],
        norm="BATCH",
        dropout=0,
        act="GELU",
        model_type="improved_unet",
        **kwargs,
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            layers=layers,
            norm=norm,
            dropout=dropout,
            act=act,
            model_type=model_type,
            **kwargs,
        )


class UNetV3(InstanSeg_UNet):
    """Baseline InstanSeg U-Net with GELU activations."""

    def __init__(
        self,
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[256, 128, 64, 32],
        norm="BATCH",
        dropout=0,
        act="GELU",
        model_type="unet_v3",
        **kwargs,
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            layers=layers,
            norm=norm,
            dropout=dropout,
            act=act,
            model_type=model_type,
            **kwargs,
        )


class UNetV3LoRA(InstanSeg_UNet):
    """UNetV3 with an exact LoRA-decomposable encoder."""

    def __init__(
        self,
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[256, 128, 64, 32],
        norm="BATCH",
        dropout=0,
        act="GELU",
        r: int = 4,
        rank=None,
        alpha=None,
        model_type="unet_v3_lora",
        **kwargs,
    ):
        if rank is not None:
            r = rank
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            layers=layers,
            norm=norm,
            dropout=dropout,
            act=act,
            model_type=model_type,
            **kwargs,
        )
        if isinstance(out_channels, int):
            out_channels = [[out_channels]]
        if out_channels and isinstance(out_channels[0], int):
            out_channels = [out_channels]

        self.in_channels = in_channels
        self.dropout = dropout
        self.model_type = model_type
        self.rank = r
        self.alpha = r if alpha is None else alpha
        internal_layers = list(layers)[::-1]
        self.encoder = LoRAEncoder(
            in_channels=in_channels,
            layers=layers,
            norm=norm,
            act=act,
            r=r,
            alpha=self.alpha,
        )
        decoder_layers = list(internal_layers)[::-1]
        decoder_block = getattr(self, "decoder_block", DecoderBlock)
        self.decoders = nn.ModuleList(
            [
                Decoder(
                    decoder_layers,
                    channels,
                    norm,
                    act,
                    decoder_block=decoder_block,
                )
                for channels in out_channels
            ]
        )
        self.freeze_lora_base_weights()

    def forward(self, x):
        bottleneck, skips = self.encoder(x)
        return torch.cat(
            [decoder(bottleneck, skips) for decoder in self.decoders],
            dim=1,
        )

    def merge_lora(self):
        self.encoder.merge_lora()
        return self

    def unmerge_lora(self):
        self.encoder.unmerge_lora()
        return self

    def set_lora_trainable(self, lora=True, base=False):
        self.encoder.set_lora_trainable(lora=lora, base=base)
        for decoder in self.decoders:
            for parameter in decoder.parameters():
                parameter.requires_grad_(base)
        return self

    def freeze_lora_base_weights(self):
        return self.set_lora_trainable(lora=True, base=False)

    def get_lora_state_dict(self):
        return self.encoder.get_lora_state_dict()

    def load_pretrained_encoder(self, source_state_dict):
        return self.encoder.load_pretrained_encoder(source_state_dict)

    def load_unet_v3_state_dict(self, source_state_dict):
        """Load matching ordinary UNetV3 weights into this LoRA architecture."""
        if hasattr(source_state_dict, "state_dict"):
            source_state_dict = source_state_dict.state_dict()

        target_parameters = dict(self.named_parameters())
        target_buffers = dict(self.named_buffers())
        copied = 0
        with torch.no_grad():
            for name, tensor in source_state_dict.items():
                candidates = [name]
                pending = [name]
                while pending:
                    current = pending.pop()
                    for wrapper in ("model.", "unet.", "instanseg.", "module.", "fcn."):
                        if current.startswith(wrapper):
                            stripped = current[len(wrapper):]
                            if stripped not in candidates:
                                candidates.append(stripped)
                                pending.append(stripped)
                for candidate in tuple(candidates):
                    if candidate.startswith("encoder."):
                        candidates.append("encoder.encoder." + candidate[len("encoder."):])

                target_name = next(
                    (
                        candidate
                        for candidate in candidates
                        if candidate in target_parameters or candidate in target_buffers
                    ),
                    None,
                )
                if target_name is None:
                    continue

                target_tensor = target_parameters.get(target_name)
                if target_tensor is None:
                    target_tensor = target_buffers.get(target_name)
                if target_tensor is None:
                    continue
                if target_tensor.shape != tensor.shape:
                    raise ValueError(
                        f"Incompatible shape for {target_name}: LoRA model has "
                        f"{tuple(target_tensor.shape)}, checkpoint has {tuple(tensor.shape)}"
                    )
                target_tensor.copy_(tensor)
                copied += 1

        if copied == 0:
            raise ValueError("No compatible UNetV3 weights were found in the checkpoint")
        self.freeze_lora_base_weights()
        return copied


    def load_pretrained_unet_state_dict(self, source_state_dict):
        return self.load_unet_v3_state_dict(source_state_dict)


class InstanSeg_UNetLoRA(InstanSeg_UNet):
    """Original InstanSeg U-Net with LoRA-decomposable encoder and optional decoder."""

    def __init__(
        self,
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[256, 128, 64, 32],
        norm="BATCH",
        dropout=0,
        act="ReLu",
        r: int = 4,
        rank=None,
        alpha=None,
        decoder_lora: bool = False,
        model_type="instanseg_unet_lora",
        **kwargs,
    ):
        if rank is not None:
            r = rank
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            layers=layers,
            norm=norm,
            dropout=dropout,
            act=act,
            model_type=model_type,
            **kwargs,
        )
        if isinstance(out_channels, int):
            out_channels = [[out_channels]]
        if out_channels and isinstance(out_channels[0], int):
            out_channels = [out_channels]

        self.in_channels = in_channels
        self.dropout = dropout
        self.model_type = model_type
        self.rank = r
        self.alpha = r if alpha is None else alpha
        self.decoder_lora = bool(decoder_lora)
        internal_layers = list(layers)[::-1]
        self.encoder = LoRAEncoder(
            in_channels=in_channels,
            layers=layers,
            norm=norm,
            act=act,
            r=r,
            alpha=self.alpha,
        )
        decoder_layers = list(internal_layers)[::-1]
        decoder_block = getattr(self, "decoder_block", DecoderBlock)
        self.decoders = nn.ModuleList(
            [
                Decoder(
                    decoder_layers,
                    channels,
                    norm,
                    act,
                    decoder_block=decoder_block,
                )
                for channels in out_channels
            ]
        )
        if self.decoder_lora:
            for decoder in self.decoders:
                apply_lora_to_decoder(decoder, rank=r, alpha=self.alpha)
        self.freeze_lora_base_weights()

    def forward(self, x):
        bottleneck, skips = self.encoder(x)
        return torch.cat(
            [decoder(bottleneck, skips) for decoder in self.decoders],
            dim=1,
        )

    def merge_lora(self):
        self.encoder.merge_lora()
        merge_lora(self.decoders)
        return self

    def unmerge_lora(self):
        self.encoder.unmerge_lora()
        unmerge_lora(self.decoders)
        return self

    def set_lora_trainable(self, lora=True, base=False):
        self.encoder.set_lora_trainable(lora=lora, base=base)
        for decoder in self.decoders:
            for name, module in decoder.named_modules():
                if isinstance(module, LoRAConv2D):
                    module.weight.requires_grad_(base)
                    if module.bias is not None:
                        module.bias.requires_grad_(False)
                    module.lora_A.weight.requires_grad_(lora)
                    module.lora_B.weight.requires_grad_(lora)
                elif isinstance(module, nn.Conv2d):
                    if ".lora_A" in name or ".lora_B" in name:
                        continue
                    module.weight.requires_grad_(base)
                    if module.bias is not None:
                        module.bias.requires_grad_(base)
                elif isinstance(module, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm)):
                    for parameter in module.parameters():
                        parameter.requires_grad_(lora)
        return self

    def freeze_lora_base_weights(self):
        return self.set_lora_trainable(lora=True, base=False)

    def get_lora_state_dict(self):
        state = dict(self.encoder.get_lora_state_dict())
        for name, tensor in self.state_dict().items():
            if name.startswith("decoders.") and (
                ".lora_A." in name
                or ".lora_B." in name
                or name.endswith(".lora_rank")
                or name.endswith(".lora_alpha")
            ):
                state[name] = tensor
        return state

    def load_pretrained_encoder(self, source_state_dict):
        return self.encoder.load_pretrained_encoder(source_state_dict)

    def load_unet_v3_state_dict(self, source_state_dict):
        """Load matching ordinary InstanSeg U-Net weights into this LoRA model."""
        if hasattr(source_state_dict, "state_dict"):
            source_state_dict = source_state_dict.state_dict()

        target_parameters = dict(self.named_parameters())
        target_buffers = dict(self.named_buffers())
        copied = 0
        with torch.no_grad():
            for name, tensor in source_state_dict.items():
                candidates = [name]
                pending = [name]
                while pending:
                    current = pending.pop()
                    for wrapper in ("model.", "unet.", "instanseg.", "module.", "fcn."):
                        if current.startswith(wrapper):
                            stripped = current[len(wrapper):]
                            if stripped not in candidates:
                                candidates.append(stripped)
                                pending.append(stripped)
                for candidate in tuple(candidates):
                    if candidate.startswith("encoder."):
                        candidates.append("encoder.encoder." + candidate[len("encoder."):])

                target_name = next(
                    (
                        candidate
                        for candidate in candidates
                        if candidate in target_parameters or candidate in target_buffers
                    ),
                    None,
                )
                if target_name is None:
                    continue

                target_tensor = target_parameters.get(target_name)
                if target_tensor is None:
                    target_tensor = target_buffers.get(target_name)
                if target_tensor is None:
                    continue
                if target_tensor.shape != tensor.shape:
                    raise ValueError(
                        f"Incompatible shape for {target_name}: LoRA model has "
                        f"{tuple(target_tensor.shape)}, checkpoint has {tuple(tensor.shape)}"
                    )
                target_tensor.copy_(tensor)
                copied += 1

        if copied == 0:
            raise ValueError("No compatible ordinary InstanSeg U-Net weights were found")
        self._pretrained_weights_loaded = copied
        self.freeze_lora_base_weights()
        return copied


    def load_pretrained_unet_state_dict(self, source_state_dict):
        return self.load_unet_v3_state_dict(source_state_dict)


class UNetV4(InstanSeg_UNet):
    """Baseline InstanSeg U-Net with parallel standard and attention-gated skips."""

    decoder_block = V4DecoderBlock

    def __init__(
        self,
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[256, 128, 64, 32],
        norm="BATCH",
        dropout=0,
        act="ReLu",
        model_type="unet_v4",
        **kwargs,
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            layers=layers,
            norm=norm,
            dropout=dropout,
            act=act,
            model_type=model_type,
            **kwargs,
        )


class UNetV5(InstanSeg_UNet):
    """Baseline InstanSeg U-Net using the improved decoder blocks."""

    decoder_block = ImprovedDecoderBlock

    def __init__(
        self,
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[256, 128, 64, 32],
        norm="BATCH",
        dropout=0,
        act="ReLu",
        model_type="unet_v5",
        **kwargs,
    ):
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            layers=layers,
            norm=norm,
            dropout=dropout,
            act=act,
            model_type=model_type,
            **kwargs,
        )


class EfficientEncoder(nn.Module):
    """
    Encoder based on torchvision.models.efficientnet_b0 backbone,
    with classification head and final pooling/linear layers removed
    to preserve spatial latent representation for segmentation.
    """

    def __init__(self, in_channels: int = 3, weights=None):
        super().__init__()
        self.in_channels = in_channels
        backbone = models.efficientnet_b0(weights=weights)

        if in_channels != 3:
            orig = backbone.features[0][0]
            backbone.features[0][0] = nn.Conv2d(
                in_channels,
                orig.out_channels,
                kernel_size=orig.kernel_size,
                stride=orig.stride,
                padding=orig.padding,
                bias=orig.bias is not None,
            )

        # Retain stages up to bottleneck (features 0 through 7)
        self.stage0 = backbone.features[0]  # stem: ConvNormAct 3->32, stride 2 (H/2)
        self.stage1 = backbone.features[1]  # MBConv: 32->16, stride 1 (H/2)
        self.stage2 = backbone.features[2]  # MBConv: 16->24, stride 2 (H/4)
        self.stage3 = backbone.features[3]  # MBConv: 24->40, stride 2 (H/8)
        self.stage4 = backbone.features[4]  # MBConv: 40->80, stride 2 (H/16)
        self.stage5 = backbone.features[5]  # MBConv: 80->112, stride 1 (H/16)
        self.stage6 = backbone.features[6]  # MBConv: 112->192, stride 2 (H/32)
        self.stage7 = backbone.features[7]  # MBConv: 192->320, stride 1 (H/32)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # Skips ordered from shallowest to deepest
        s0 = self.stage0(x)   # H/2, 32
        s1 = self.stage1(s0)  # H/2, 16
        s2 = self.stage2(s1)  # H/4, 24
        s3 = self.stage3(s2)  # H/8, 40
        s4 = self.stage4(s3)  # H/16, 80
        s5 = self.stage5(s4)  # H/16, 112
        s6 = self.stage6(s5)  # H/32, 192
        s7 = self.stage7(s6)  # H/32, 320 (bottleneck)

        # NOTE: x (raw input) is intentionally NOT used as a skip connection.
        # Injecting raw pixel values as a skip at full resolution would let
        # conv_skip learn to amplify unprocessed signals, overwhelming the
        # deep semantic features from the bottleneck and causing training
        # divergence. The last decoder stage upsamples without a skip instead.
        skips = [None, s1, s2, s3, s5]
        return s7, skips


class EfficientDecoderBlock(nn.Module):
    """
    Decoder block mirroring corresponding encoder stages.
    Upsamples input by 2x and fuses with skip connection.
    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        norm: str = "BATCH",
        act: str = "ReLU",
    ):
        super().__init__()
        self.conv0 = conv_norm_act(in_channels, out_channels, 1, norm, act)
        if skip_channels and skip_channels > 0:
            self.conv_skip = conv_norm_act(skip_channels, out_channels, 1, norm, act)
        else:
            self.conv_skip = None
        self.conv1 = conv_norm_act(in_channels, out_channels, 3, norm, act)
        self.conv2 = conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv3 = conv_norm_act(out_channels, out_channels, 3, norm, act)
        self.conv4 = conv_norm_act(out_channels, out_channels, 3, norm, act)

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        proj = self.conv0(x)
        x = self.conv1(x)
        if skip is not None and self.conv_skip is not None:
            x = proj + self.conv2(x + self.conv_skip(skip))
        else:
            x = proj + self.conv2(x)
        x = x + self.conv4(self.conv3(x))
        return x


class EfficientDecoder(nn.Module):
    """
    Decoder consisting of sequential decoder blocks mirroring the backbone network stages.
    """

    def __init__(
        self,
        stage_channels: List[Tuple[int, int, int]],
        out_channels: List[int],
        norm: str = "BATCH",
        act: str = "ReLU",
    ):
        super().__init__()
        self.decoder = nn.ModuleList([
            EfficientDecoderBlock(in_ch, skip_ch, out_ch, norm=norm, act=act)
            for in_ch, skip_ch, out_ch in stage_channels
        ])
        final_norm = norm if (norm is not None) and norm.lower() != "instance" else None
        self.final_block = nn.ModuleList([
            conv_norm_act(stage_channels[-1][2], out_channel, 1, norm=final_norm, act=None)
            for out_channel in out_channels
        ])

    def forward(self, x: torch.Tensor, skips: List[torch.Tensor]) -> torch.Tensor:
        for layer, skip in zip(self.decoder, skips[::-1]):
            x = layer(x, skip)
        x = torch.cat([final_block(x) for final_block in self.final_block], dim=1)
        return x


class EfficientUNetB0(UNet):
    """
    U-Net model combining torchvision EfficientNet-B0 encoder backbone
    with a custom modular decoder.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: Union[int, List[int], List[List[int]]] = [[2, 2, 1]],
        norm: str = "BATCH",
        dropout: float = 0.0,
        act: str = "ReLU",
        model_type: str = "efficientunetb0",
        **kwargs,
    ):
        super().__init__()
        # Handle positional model_type if passed through UNet constructor
        if isinstance(in_channels, str) and in_channels.lower() in ("instanseg_unet", "improved_unet", "efficientunetb0", "convnext_unet"):
            in_channels = out_channels if out_channels is not None else 3
            out_channels = kwargs.pop("out_channels", [[2, 2, 1]])

        if in_channels == 0 or in_channels is None:
            in_channels = 3
        self.in_channels = in_channels
        self.model_type = "efficientunetb0"
        self.dropout = dropout

        self.encoder = EfficientEncoder(in_channels=in_channels)

        if isinstance(out_channels, int):
            out_channels = [[out_channels]]
        elif isinstance(out_channels, (list, tuple)) and len(out_channels) > 0 and isinstance(out_channels[0], int):
            out_channels = [list(out_channels)]

        # Decoder block configurations: (in_channels, skip_channels, out_channels)
        # Stage 0: 320 -> 112 (skip s5: 112ch, H/32 -> H/16)
        # Stage 1: 112 -> 40  (skip s3:  40ch, H/16 -> H/8)
        # Stage 2: 40  -> 24  (skip s2:  24ch, H/8  -> H/4)
        # Stage 3: 24  -> 16  (skip s1:  16ch, H/4  -> H/2)
        # Stage 4: 16  -> 16  (no skip: raw x excluded, H/2 -> H)
        stage_channels = [
            (320, 112, 112),
            (112, 40, 40),
            (40, 24, 24),
            (24, 16, 16),
            (16, 0, 16),
        ]

        self.decoders = nn.ModuleList([
            EfficientDecoder(stage_channels, out_channel, norm=norm, act=act)
            for out_channel in out_channels
        ])

        if len(self.decoders) == 1:
            self.decoder = self.decoders[0]
        else:
            self.decoder = self.decoders

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input_tensor(x, divisor=32)
        bottleneck, skips = self.encoder(x)
        return torch.cat([decoder(bottleneck, skips) for decoder in self.decoders], dim=1)


# Aliases for modular components
EfficientNetEncoder = EfficientEncoder
EfficientNetDecoderBlock = EfficientDecoderBlock
EfficientNetDecoder = EfficientDecoder
ConvNeXtTinyUNet = ConvNeXtUNet
ConvNeXtTinyEncoder = ConvNeXtEncoder
ConvNeXtTinyDecoderBlock = ConvNeXtDecoderBlock
ConvNeXtTinyDecoder = ConvNeXtDecoder
Instanseg_Unet = InstanSeg_UNet
Improved_UNet = ImprovedUNet
improved_unet = ImprovedUNet


# =====================================================================
# 5. MOBILENETV2 ENCODER AND FULL MODEL (Using Standard InstanSeg Decoder)
# =====================================================================

class MobileNetV2Encoder(nn.Module):
    """
    MobileNetV2 encoder extracting multi-scale skip features at strides 2, 4, 8, 16, and 32.
    Adapted for InstanSeg with flexible input channels.
    """

    def __init__(
        self,
        in_channels: int = 3,
        weights=None,
        normalize_input: Optional[bool] = None,
        freeze: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        
        # Load MobileNetV2 backbone
        if weights == "default" or weights is True:
            from torchvision.models import MobileNet_V2_Weights
            weights = MobileNet_V2_Weights.DEFAULT
        elif weights is False:
            weights = None

        self.use_imagenet_normalization = (
            weights is not None if normalize_input is None else normalize_input
        )
        if self.use_imagenet_normalization and in_channels not in (1, 3):
            raise ValueError("Pretrained MobileNetV2 supports only 1- or 3-channel inputs.")
        
        backbone = models.mobilenet_v2(weights=weights)
        features = backbone.features

        if self.use_imagenet_normalization:
            self.register_buffer(
                "imagenet_mean",
                torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "imagenet_std",
                torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
                persistent=False,
            )

        # Modify first layer if input channels != 3 and pretrained RGB weights are not usable.
        if in_channels != 3 and not (in_channels == 1 and self.use_imagenet_normalization):
            orig_conv = features[0][0]
            features[0][0] = nn.Conv2d(
                in_channels,
                orig_conv.out_channels,
                kernel_size=orig_conv.kernel_size,
                stride=orig_conv.stride,
                padding=orig_conv.padding,
                bias=orig_conv.bias is not None,
            )

        # Group MobileNetV2 feature layers by spatial downsampling stages
        # Stage outputs: H/2 (16ch), H/4 (24ch), H/8 (32ch), H/16 (96ch), H/32 (1280ch)
        self.stage1 = nn.Sequential(*features[0:2])    # Out: (B, 16,   H/2,  W/2)
        self.stage2 = nn.Sequential(*features[2:4])    # Out: (B, 24,   H/4,  W/4)
        self.stage3 = nn.Sequential(*features[4:7])    # Out: (B, 32,   H/8,  W/8)
        self.stage4 = nn.Sequential(*features[7:14])   # Out: (B, 96,   H/16, W/16)
        self.stage5 = nn.Sequential(*features[14:19])  # Out: (B, 1280, H/32, W/32)

        # Expose channel counts for clean decoder wiring
        self.out_channels = (16, 24, 32, 96, 1280)

        if freeze:
            for param in self.parameters():
                param.requires_grad = False

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if self.use_imagenet_normalization:
            if x.shape[1] == 1:
                x = x.expand(-1, 3, -1, -1)
            x = (x - self.imagenet_mean) / self.imagenet_std

        skip1 = self.stage1(x)   # H/2, 16 channels
        skip2 = self.stage2(skip1)  # H/4, 24 channels
        skip3 = self.stage3(skip2)  # H/8, 32 channels
        skip4 = self.stage4(skip3)  # H/16, 96 channels
        bottleneck = self.stage5(skip4)  # H/32, 1280 channels
        
        # Return bottleneck and skips in order expected by decoder
        # Skips ordered from shallowest to deepest: [H/2, H/4, H/8, H/16]
        skips = [skip1, skip2, skip3, skip4]
        return bottleneck, skips


class MobileNetV2Decoder(nn.Module):
    """InstanSeg decoder blocks configured for MobileNetV2 feature channels."""

    def __init__(
        self,
        stage_channels: List[Tuple[int, int, int]],
        out_channels: List[int],
        norm: str = "BATCH",
        act: str = "ReLU",
    ):
        super().__init__()
        self.decoder = nn.ModuleList([
            DecoderBlock(in_ch, skip_ch, out_ch, norm=norm, act=act)
            for in_ch, skip_ch, out_ch in stage_channels
        ])
        final_norm = norm if (norm is not None) and norm.lower() != "instance" else None
        self.final_block = nn.ModuleList([
            conv_norm_act(stage_channels[-1][2], out_channel, 1, norm=final_norm, act=None)
            for out_channel in out_channels
        ])

    def forward(self, x: torch.Tensor, skips: List[Optional[torch.Tensor]]) -> torch.Tensor:
        for layer, skip in zip(self.decoder, skips[::-1]):
            x = layer(x, skip)
        return torch.cat([final_block(x) for final_block in self.final_block], dim=1)


class MobileNetV2_UNet(UNet):
    """
    U-Net with MobileNetV2 encoder backbone adapted for InstanSeg instance segmentation.
    
    Uses the original InstanSeg decoder blocks with MobileNetV2-compatible channels.
    
    Key features:
    - MobileNetV2 encoder with inverted residual blocks
    - Standard InstanSeg decoder (proven and tested)
    - Multi-head output support for multi-task learning
    - Optional pretrained ImageNet weights
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: Union[int, List[int], List[List[int]]] = [[2, 2, 1]],
        norm: str = "BATCH",
        dropout: float = 0.0,
        act: str = "ReLU",
        weights=None,
        normalize_input: Optional[bool] = None,
        freeze_encoder: bool = False,
        model_type: str = "mobilenetv2_unet",
        **kwargs,
    ):
        super().__init__()
        
        # Handle positional model_type if passed through UNet constructor
        if isinstance(in_channels, str) and in_channels.lower() in (
            "instanseg_unet", "improved_unet", "efficientunetb0", 
            "convnext_unet", "mobilenetv2_unet"
        ):
            in_channels = out_channels if out_channels is not None else 3
            out_channels = kwargs.pop("out_channels", [[2, 2, 1]])

        if in_channels == 0 or in_channels is None:
            in_channels = 3
            
        self.in_channels = in_channels
        self.model_type = "mobilenetv2_unet"
        self.dropout = dropout

        # Initialize MobileNetV2 encoder
        self.encoder = MobileNetV2Encoder(
            in_channels=in_channels,
            weights=weights,
            normalize_input=normalize_input,
            freeze=freeze_encoder
        )

        # Normalize out_channels to list of lists format
        if isinstance(out_channels, int):
            out_channels = [[out_channels]]
        elif isinstance(out_channels, (list, tuple)) and len(out_channels) > 0 and isinstance(out_channels[0], int):
            out_channels = [list(out_channels)]

        # Decoder block channel configurations: (in_channels, skip_channels, out_channels)
        # MobileNetV2 encoder outputs: (16, 24, 32, 96, 1280) at [H/2, H/4, H/8, H/16, H/32]
        # Encoder provides 4 skip connections: [skip1@H/2, skip2@H/4, skip3@H/8, skip4@H/16]
        # 
        # Stage 0: 1280 -> 96  (skip4: 96ch,  H/32 -> H/16)
        # Stage 1: 96   -> 32  (skip3: 32ch,  H/16 -> H/8)
        # Stage 2: 32   -> 24  (skip2: 24ch,  H/8  -> H/4)
        # Stage 3: 24   -> 16  (skip1: 16ch,  H/4  -> H/2)
        # Stage 4: 16   -> 16  (None: 0ch,    H/2  -> H)
        stage_channels = [
            (1280, 96, 96),   # Bottleneck to H/16
            (96, 32, 32),     # H/16 to H/8
            (32, 24, 24),     # H/8 to H/4
            (24, 16, 16),     # H/4 to H/2
            (16, 0, 16),      # H/2 to H (no skip)
        ]

        # The last decoder stage upsamples to input resolution without a skip.
        self.decoders = nn.ModuleList([
            MobileNetV2Decoder(stage_channels, out_channel, norm=norm, act=act)
            for out_channel in out_channels
        ])

        if len(self.decoders) == 1:
            self.decoder = self.decoders[0]
        else:
            self.decoder = self.decoders

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Validate input (MobileNetV2 has 5 pooling stages -> divisor=32)
        self._validate_input_tensor(x, divisor=32)

        # Encode
        bottleneck, skips = self.encoder(x)

        # Reverse in the decoder yields [H/16, H/8, H/4, H/2, None].
        padded_skips = [None] + skips

        # Decode with all decoders and concatenate outputs
        return torch.cat([decoder(bottleneck, padded_skips) for decoder in self.decoders], dim=1)


# Aliases for convenience
MobileNetUNet = MobileNetV2_UNet
UNetV2 = MobileNetV2_UNet


from instanseg.utils.models.MedNeXt_UNet import (
    LayerNorm2d,
    MedNeXtBlock2D,
    MedNeXtDownBlock2D,
    MedNeXtUpBlock2D,
    MedNeXtDecoder2D,
    MedNeXt_UNet,
    MedNeXtUNet,
    mednext_unet,
    MedNeXt_InstanSeg,
    MedNeXt_InstanSeg_Deep,
)


if __name__ == "__main__":
    net = UNet(
        model_type="instanseg_unet",
        in_channels=3,
        out_channels=[5, 3],
    )
    print("InstanSeg_UNet output shape:", net(torch.randn(1, 3, 256, 256)).shape)

    improved_net = UNet(
        model_type="improved_unet",
        in_channels=3,
        out_channels=[[2, 2, 1]],
    )
    print("ImprovedUNet output shape:", improved_net(torch.randn(1, 3, 256, 256)).shape)

    eff_net = UNet(
        model_type="efficientunetb0",
        in_channels=3,
        out_channels=[[2, 2, 1]],
    )
    print("EfficientUNetB0 output shape:", eff_net(torch.randn(1, 3, 256, 256)).shape)

    conv_net = UNet(
        model_type="convnext_unet",
        in_channels=3,
        out_channels=[[2, 2, 1]],
    )
    print("ConvNeXtUNet output shape:", conv_net(torch.randn(1, 3, 256, 256)).shape)

    mobilenet_net = UNet(
        model_type="mobilenetv2_unet",
        in_channels=3,
        out_channels=[[2, 2, 1]],
    )
    print("MobileNetV2_UNet output shape:", mobilenet_net(torch.randn(1, 3, 256, 256)).shape)
    print("MobileNetV2_UNet parameters:", sum(p.numel() for p in mobilenet_net.parameters()) / 1e6, "M")
