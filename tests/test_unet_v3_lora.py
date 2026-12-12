import torch
import pytest
from pathlib import Path
import tempfile

from instanseg.utils.models.InstanSeg_UNet import (
    LoRAConv2D,
    LoRAEncoder,
    lora_conv_norm_act,
    resolve_lora_rank,
    UNet,
    UNetV3LoRA,
    InstanSeg_UNetLoRA,
)
from instanseg.utils.model_loader import build_model_from_dict
from instanseg.instanseg_model import InstanSegModel
from instanseg.utils.checkpointing import load_checkpoint


def test_lora_conv_initialization_and_merge_1x1():
    conv = LoRAConv2D(8, 6, kernel_size=1, rank=4, alpha=4)
    conv.weight.data.normal_()
    conv.bias.data.normal_()

    base = torch.nn.Conv2d(8, 6, kernel_size=1, bias=True)
    base.weight.data.copy_(conv.weight)
    base.bias.data.copy_(conv.bias)
    x = torch.randn(2, 8, 7, 9)

    before = conv(x)
    expected = base(x)
    torch.testing.assert_close(before, expected, rtol=1e-6, atol=1e-6)

    with torch.no_grad():
        conv.lora_A.weight.normal_(0, 0.1)
        conv.lora_B.weight.normal_(0, 0.1)

    unmerged = conv(x)
    conv.merge_weights()
    merged = conv(x)
    torch.testing.assert_close(unmerged, merged, rtol=1e-5, atol=1e-5)

    conv.unmerge_weights()
    torch.testing.assert_close(unmerged, conv(x), rtol=1e-5, atol=1e-5)


def test_lora_conv_norm_act_skips_invalid_rank():
    block = lora_conv_norm_act(
        3,
        32,
        1,
        norm="BATCH",
        act="GELU",
        r=4,
        alpha=4,
    )

    assert isinstance(block[0], torch.nn.Conv2d)
    assert not isinstance(block[0], LoRAConv2D)
    assert block[0].in_channels == 3
    assert block[0].out_channels == 32


def test_fractional_rank_is_resolved_per_layer():
    assert resolve_lora_rank(3, 32, 3, 1 / 16) == 2
    assert resolve_lora_rank(32, 16, 3, 1 / 16) == 2
    assert resolve_lora_rank(3, 32, 1, 1 / 16) == 2
    assert resolve_lora_rank(3, 32, 3, 1 / 2) == 16
    assert resolve_lora_rank(3, 32, 3, 0) is None
    assert resolve_lora_rank(3, 32, 3, 1.0) is None


def test_fractional_rank_creates_dynamic_lora_layer():
    block = lora_conv_norm_act(
        3,
        32,
        3,
        norm="BATCH",
        act="GELU",
        r=1 / 16,
        alpha=None,
    )

    conv = block[0]
    assert isinstance(conv, LoRAConv2D)
    assert conv.rank == 2
    assert conv.alpha == 2.0


def test_skipped_lora_layers_freeze_base_weights():
    model = UNet(
        model_type="instanseg_unet_lora",
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[32, 16, 8, 4],
        norm="BATCH",
        act="GELU",
        r=4,
    )

    for name, module in model.encoder.named_modules():
        if isinstance(module, LoRAConv2D):
            assert not module.weight.requires_grad
            assert module.lora_A.weight.requires_grad
            assert module.lora_B.weight.requires_grad
        elif isinstance(module, torch.nn.Conv2d):
            if ".lora_A" in name or ".lora_B" in name:
                continue
            assert not module.weight.requires_grad


def test_lora_conv_merge_3x3_stride_padding_dilation():
    conv = LoRAConv2D(
        8,
        12,
        kernel_size=3,
        stride=2,
        padding=2,
        dilation=2,
        bias=False,
        rank=4,
        alpha=8,
    )
    conv.weight.data.normal_()
    with torch.no_grad():
        conv.lora_A.weight.normal_(0, 0.1)
        conv.lora_B.weight.normal_(0, 0.1)
    x = torch.randn(2, 8, 16, 16)

    unmerged = conv(x)
    conv.merge_weights()
    torch.testing.assert_close(unmerged, conv(x), rtol=1e-5, atol=1e-5)
    conv.unmerge_weights()
    torch.testing.assert_close(unmerged, conv(x), rtol=1e-5, atol=1e-5)


def test_lora_encoder_and_full_factory_shapes():
    encoder = LoRAEncoder(
        in_channels=3,
        layers=[16, 8, 4, 2],
        norm="BATCH",
        act="GELU",
        rank=2,
    )
    x = torch.randn(2, 3, 32, 32)
    bottleneck, skips = encoder(x)

    assert bottleneck.shape == (2, 16, 4, 4)
    assert [skip.shape for skip in skips] == [
        (2, 2, 32, 32),
        (2, 4, 16, 16),
        (2, 8, 8, 8),
    ]

    model = UNet(
        model_type="unet_v3_lora",
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[16, 8, 4, 2],
        norm="BATCH",
        act="GELU",
        r=2,
    )
    assert isinstance(model, UNetV3LoRA)
    model.eval()
    unmerged_output = model(x)
    assert unmerged_output.shape == (2, 5, 32, 32)

    model.merge_lora()
    merged_output = model(x)
    torch.testing.assert_close(unmerged_output, merged_output, rtol=1e-5, atol=1e-5)


def test_config_rank_is_passed_to_lora_model():
    model = build_model_from_dict(
        {
            "model_str": "unet_v3_lora",
            "dim_in": 3,
            "dim_coords": 2,
            "n_sigma": 2,
            "dim_seeds": 1,
            "multihead": False,
            "norm": "BATCH",
            "dropprob": 0.0,
            "layers": [16, 8, 4, 2],
            "r": 2,
            "lora_alpha": None,
        }
    )

    assert isinstance(model, UNetV3LoRA)
    assert model.rank == 2


def test_instanseg_config_accepts_fractional_lora_rank():
    wrapper = object.__new__(InstanSegModel)
    wrapper.config = {
        "model": {"r": 1 / 16},
        "preprocessing": {"train_data_ratio": 0.8},
        "training": {"val_ratio": 0.1, "test_ratio": 0.1},
    }

    wrapper._validate_config()


def test_explicit_decoder_and_mlp_freezing_policy():
    model = UNet(
        model_type="unet_v3_lora",
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[16, 8, 4, 2],
        r=2,
    )
    model.pixel_classifier = torch.nn.Linear(8, 1)

    wrapper = object.__new__(InstanSegModel)
    wrapper.model = model
    wrapper.config = {
        "model": {
            "freeze_encoder": True,
            "freeze_decoder": True,
            "freeze_mlp": True,
        }
    }
    wrapper._apply_lora_finetune_policy()

    for name, parameter in model.encoder.named_parameters():
        if ".lora_A." in name or ".lora_B." in name:
            assert parameter.requires_grad
        else:
            assert not parameter.requires_grad

    for decoder in model.decoders:
        assert all(not parameter.requires_grad for parameter in decoder.parameters())
    assert all(not parameter.requires_grad for parameter in model.pixel_classifier.parameters())


def test_freeze_encoder_true_freezes_mixed_conv_layers():
    model = UNet(
        model_type="instanseg_unet_lora",
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[32, 16, 8, 4],
        norm="BATCH",
        act="GELU",
        r=4,
    )

    wrapper = object.__new__(InstanSegModel)
    wrapper.model = model
    wrapper.config = {
        "model": {
            "freeze_encoder": True,
            "freeze_decoder": False,
            "freeze_mlp": False,
        }
    }
    wrapper._apply_lora_finetune_policy()

    for name, parameter in model.encoder.named_parameters():
        if ".lora_A." in name or ".lora_B." in name:
            assert parameter.requires_grad, name
        else:
            assert not parameter.requires_grad, name

    ordinary_conv_found = False
    for name, module in model.encoder.named_modules():
        if isinstance(module, torch.nn.Conv2d) and not isinstance(module, LoRAConv2D):
            if ".lora_A" in name or ".lora_B" in name:
                continue
            ordinary_conv_found = True
            assert all(not parameter.requires_grad for parameter in module.parameters())
    assert ordinary_conv_found


@pytest.mark.parametrize(
    "model_type",
    [
        "instanseg_unet",
        "instanseg_unet_lora",
        "unet_v3",
        "unet_v3_lora",
    ],
)
def test_freeze_policy_applies_to_standard_and_lora_unets(model_type):
    kwargs = {
        "model_type": model_type,
        "in_channels": 3,
        "out_channels": [[2, 2, 1]],
        "layers": [16, 8, 4, 2],
    }
    if "lora" in model_type:
        kwargs["r"] = 2

    model = UNet(**kwargs)
    model.pixel_classifier = torch.nn.Linear(8, 1)

    wrapper = object.__new__(InstanSegModel)
    wrapper.model = model
    wrapper.config = {
        "model": {
            "freeze_encoder": True,
            "freeze_decoder": True,
            "freeze_mlp": True,
        }
    }
    wrapper._apply_lora_finetune_policy()

    if "lora" in model_type:
        for name, parameter in model.encoder.named_parameters():
            if ".lora_A." in name or ".lora_B." in name:
                assert parameter.requires_grad
            else:
                assert not parameter.requires_grad
    else:
        assert all(
            not parameter.requires_grad
            for parameter in model.encoder.parameters()
        )

    assert all(
        not parameter.requires_grad
        for decoder in model.decoders
        for parameter in decoder.parameters()
    )
    assert all(
        not parameter.requires_grad
        for parameter in model.pixel_classifier.parameters()
    )


def test_unet_v3_checkpoint_loads_into_unet_v3_lora():
    base = UNet(
        model_type="unet_v3",
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[16, 8, 4, 2],
    )
    lora = UNet(
        model_type="unet_v3_lora",
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[16, 8, 4, 2],
        r=2,
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        checkpoint_path = Path(temp_dir) / "best.pt"
        torch.save(
            {"model_state_dict": base.state_dict(), "epoch": 120},
            checkpoint_path,
        )
        checkpoint = load_checkpoint(
            checkpoint_path,
            lora,
            device=torch.device("cpu"),
            strict=False,
        )
        lora.load_unet_v3_state_dict(checkpoint["model_state_dict"])

    base_weight = base.encoder[0].conv1[0].weight
    lora_weight = lora.encoder.encoder[0].conv1[0].weight
    torch.testing.assert_close(lora_weight, base_weight, rtol=0, atol=0)


def test_instanseg_lora_accepts_prefixed_torchscript_state_dict():
    base = UNet(
        model_type="instanseg_unet",
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[16, 8, 4, 2],
    )
    lora = UNet(
        model_type="instanseg_lora",
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[16, 8, 4, 2],
        r=2,
    )

    prefixed_state_dict = {
        "fcn.model." + name: tensor
        for name, tensor in base.state_dict().items()
    }
    copied = lora.load_pretrained_unet_state_dict(prefixed_state_dict)
    assert copied > 0

    base_weight = base.encoder[0].conv1[0].weight
    lora_weight = lora.encoder.encoder[0].conv1[0].weight
    torch.testing.assert_close(lora_weight, base_weight, rtol=0, atol=0)

    for module in lora.modules():
        if isinstance(module, LoRAConv2D):
            torch.testing.assert_close(
                module.lora_B.weight,
                torch.zeros_like(module.lora_B.weight),
                rtol=0,
                atol=0,
            )


def test_instanseg_lora_factory_and_standard_checkpoint_loading():
    base = UNet(
        model_type="instanseg_unet",
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[16, 8, 4, 2],
        norm="BATCH",
        act="ReLu",
    )
    lora = UNet(
        model_type="instanseg_unet_lora",
        in_channels=3,
        out_channels=[[2, 2, 1]],
        layers=[16, 8, 4, 2],
        norm="BATCH",
        act="ReLu",
        r=2,
    )

    assert isinstance(lora, InstanSeg_UNetLoRA)
    lora.load_unet_v3_state_dict(base.state_dict())

    base_weight = base.encoder[0].conv1[0].weight
    lora_weight = lora.encoder.encoder[0].conv1[0].weight
    torch.testing.assert_close(lora_weight, base_weight, rtol=0, atol=0)


def test_instanseg_factories_share_shallow_to_deep_layer_order():
    shared_config = {
        "dim_in": 3,
        "dim_coords": 2,
        "n_sigma": 2,
        "dim_seeds": 1,
        "multihead": False,
        "layers": [16, 32, 64, 128],
        "norm": "BATCH",
        "dropprob": 0.0,
    }
    ordinary = build_model_from_dict(
        {**shared_config, "model_str": "instanseg_unet"}
    )
    lora = build_model_from_dict(
        {**shared_config, "model_str": "instanseg_lora", "r": 2}
    )

    ordinary_first_conv = ordinary.encoder[0].conv0[0].weight
    lora_first_conv = lora.encoder.encoder[0].conv0[0].weight
    assert ordinary_first_conv.shape == lora_first_conv.shape == (16, 3, 1, 1)

    copied = lora.load_pretrained_unet_state_dict(ordinary.state_dict())
    assert copied > 0
    torch.testing.assert_close(
        lora.encoder.encoder[0].conv0[0].weight,
        ordinary_first_conv,
        rtol=0,
        atol=0,
    )


def test_instanseg_lora_decoder_lora_is_disabled_by_default():
    model = UNet(
        model_type="instanseg_unet_lora",
        in_channels=3,
        layers=[256, 128, 64, 32],
        out_channels=[[2, 2, 1]],
        r=4,
    )

    assert not model.decoder_lora
    assert not any(isinstance(module, LoRAConv2D) for module in model.decoders.modules())


def test_instanseg_lora_decoder_lora_is_trainable_with_encoder():
    model = UNet(
        model_type="instanseg_unet_lora",
        in_channels=3,
        layers=[256, 128, 64, 32],
        out_channels=[[2, 2, 1]],
        r=4,
        decoder_lora=True,
    )

    decoder_lora_layers = [
        module for module in model.decoders.modules()
        if isinstance(module, LoRAConv2D)
    ]
    assert decoder_lora_layers
    for module in decoder_lora_layers:
        assert not module.weight.requires_grad
        assert module.lora_A.weight.requires_grad
        assert module.lora_B.weight.requires_grad

    encoder_lora_layers = [
        module for module in model.encoder.modules()
        if isinstance(module, LoRAConv2D)
    ]
    assert encoder_lora_layers
    assert all(module.lora_A.weight.requires_grad for module in encoder_lora_layers)
    assert all(module.lora_B.weight.requires_grad for module in encoder_lora_layers)

    model.merge_lora()
    model.unmerge_lora()


def test_decoder_lora_is_passed_from_factory_config():
    model = build_model_from_dict({
        "model_str": "instanseg_lora",
        "dim_in": 3,
        "dim_coords": 2,
        "n_sigma": 2,
        "dim_seeds": 1,
        "multihead": False,
        "layers": [32, 64, 128, 256],
        "out_channels": [[2, 2, 1]],
        "norm": "BATCH",
        "dropprob": 0,
        "r": 2,
        "decoder_lora": True,
    })

    assert isinstance(model, InstanSeg_UNetLoRA)
    assert model.decoder_lora
