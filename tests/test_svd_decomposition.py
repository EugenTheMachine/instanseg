import pytest
import torch
import torch.nn as nn

from instanseg.instanseg_model import count_model_parameters
from instanseg.utils.models.InstanSeg_UNet import (
    SVDDecomposedConv2d,
    UNet,
    apply_svd_compression,
    decompose_conv2d,
    resolve_svd_rank,
)


class TestSVDConvDecomposition:
    @pytest.mark.parametrize("bias", [True, False])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_full_rank_equivalence(self, bias, dtype):
        torch.manual_seed(0)
        conv = nn.Conv2d(8, 6, kernel_size=3, padding=1, bias=bias).to(dtype=dtype)
        r_max = min(6, 8 * 3 * 3)
        decomposed = decompose_conv2d(conv, r_max)

        x = torch.randn(2, 8, 12, 12, dtype=dtype)
        y_orig = conv(x)
        y_svd = decomposed(x)

        assert y_orig.shape == y_svd.shape
        atol = 1e-5 if dtype == torch.float32 else 1e-12
        assert torch.allclose(y_orig, y_svd, atol=atol, rtol=atol)

    @pytest.mark.parametrize(
        "stride,padding,dilation,padding_mode",
        [
            (2, 1, 1, "zeros"),
            (1, 2, 2, "zeros"),
            (1, 1, 1, "reflect"),
            (2, 2, 2, "replicate"),
        ],
    )
    def test_convolution_options_preserved(self, stride, padding, dilation, padding_mode):
        torch.manual_seed(1)
        conv = nn.Conv2d(
            6,
            4,
            kernel_size=3,
            stride=stride,
            padding=padding,
            dilation=dilation,
            padding_mode=padding_mode,
            bias=True,
        )
        r_max = min(4, 6 * 3 * 3)
        decomposed = decompose_conv2d(conv, r_max)

        x = torch.randn(2, 6, 15, 17)
        y_orig = conv(x)
        y_svd = decomposed(x)

        assert y_orig.shape == y_svd.shape
        assert torch.allclose(y_orig, y_svd, atol=1e-5, rtol=1e-5)

    def test_no_bias_behavior(self):
        conv = nn.Conv2d(8, 8, kernel_size=3, padding=1, bias=False)
        decomposed = decompose_conv2d(conv, rank=4)
        assert decomposed.spatial.bias is None
        assert decomposed.pointwise.bias is None

    def test_rank_bounds_rejected(self):
        conv = nn.Conv2d(4, 6, kernel_size=3, padding=1)
        r_max = min(6, 4 * 3 * 3)
        with pytest.raises(ValueError):
            decompose_conv2d(conv, 0)
        with pytest.raises(ValueError):
            decompose_conv2d(conv, -2)
        with pytest.raises(ValueError):
            decompose_conv2d(conv, r_max + 1)

    def test_relative_rank_rounds_up_to_one(self):
        conv = nn.Conv2d(4, 4, kernel_size=3, padding=1)
        r = resolve_svd_rank(
            conv,
            mode="relative_rank",
            rank=None,
            relative_rank=0.01,
            target_reduction=None,
            min_parameter_reduction=0.0,
        )
        assert r == 1

    def test_grouped_convolution_rejected_and_skipped(self):
        dw_conv = nn.Conv2d(8, 8, kernel_size=3, padding=1, groups=8)
        with pytest.raises(ValueError):
            decompose_conv2d(dw_conv, 2)

        block = nn.Sequential(dw_conv, nn.ReLU())
        report = apply_svd_compression(block, enabled=True, mode="relative_rank", relative_rank=0.5)
        assert len(report["compressed"]) == 0
        assert len(report["skipped"]) == 1
        assert report["skipped"][0]["reason"] == "grouped or depthwise convolution"
        assert isinstance(block[0], nn.Conv2d)

    def test_parameter_accounting_example(self):
        conv = nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=True)
        decomposed = decompose_conv2d(conv, rank=64)

        p_orig = sum(p.numel() for p in conv.parameters())
        p_svd = sum(p.numel() for p in decomposed.parameters())
        assert p_orig == 294912 + 256
        assert p_svd == 90112 + 256

    def test_infeasible_target_reduction_skipped(self):
        # 1x1 conv 4 -> 4: P_orig = 16, P_svd(r=1) = 1 * (4 + 4) = 8 (50% max reduction)
        conv = nn.Conv2d(4, 4, kernel_size=1, bias=False)
        r = resolve_svd_rank(
            conv,
            mode="target_reduction",
            rank=None,
            relative_rank=0.5,
            target_reduction=0.9,
            min_parameter_reduction=0.05,
        )
        assert r is None

    def test_unet_v3_svd_compression(self):
        torch.manual_seed(2)
        base = UNet(
            model_type="unet_v3",
            in_channels=3,
            out_channels=[[2, 2, 1]],
            layers=[32, 16, 8, 4],
            svd_compression=False,
        )
        compressed = UNet(
            model_type="unet_v3",
            in_channels=3,
            out_channels=[[2, 2, 1]],
            layers=[32, 16, 8, 4],
            svd_compression=True,
            svd_mode="relative_rank",
            svd_relative_rank=0.25,
            svd_min_parameter_reduction=0.05,
        )

        x = torch.randn(1, 3, 64, 64)
        y_base = base(x)
        y_comp = compressed(x)
        assert y_base.shape == y_comp.shape

        base_params = sum(p.numel() for p in base.parameters())
        comp_params = sum(p.numel() for p in compressed.parameters())
        assert comp_params < base_params
        assert len(compressed.svd_compression_report["compressed"]) > 0
        assert any(isinstance(m, SVDDecomposedConv2d) for m in compressed.modules())

        loss = y_comp.sum()
        loss.backward()
        assert any(p.grad is not None for p in compressed.parameters())

    def test_parameter_count_split(self):
        model = nn.Module()
        model.encoder = nn.Linear(4, 4)
        model.pixel_classifier = nn.Linear(4, 2)

        unet_params, mlp_params, combined_params = count_model_parameters(model)

        assert unet_params == 20
        assert mlp_params == 10
        assert combined_params == 30

    def test_ranking_strategy_config_validation(self):
        from instanseg.instanseg_model import InstanSegModel

        for strategy in ("post-training", "fine-tuned", "pre-training"):
            m = InstanSegModel(
                model_name="unet_v3",
                svd_compression=True,
                ranking_strategy=strategy,
                ft_epochs=3,
                ft_lr=1e-4,
            )
            m._validate_config()

        bad = InstanSegModel(model_name="unet_v3", ranking_strategy="invalid")
        with pytest.raises(ValueError, match="ranking_strategy"):
            bad._validate_config()

        zero_epochs = InstanSegModel(
            model_name="unet_v3",
            ranking_strategy="fine-tuned",
            ft_epochs=0,
        )
        with pytest.raises(ValueError, match="ft_epochs"):
            zero_epochs._validate_config()
