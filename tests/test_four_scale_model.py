"""Exercise the full fusion and decoder paths without CUDA-only SSM kernels."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from dsm_geometry import GEOMETRY_WINDOWS
from vegetation_supervision import VEGETATION_WEIGHT, vegetation_cross_entropy


def make_model():
    # Keep real timm encoders, pooling, Mamba heads' reshaping and residual FFN.
    # Restore only these imports: unloading torch/torchvision re-registers kernels.
    names = ("mamba_ssm", "PyramidMamba", "DoubleSwinMambnClean")
    previous = {name: sys.modules.get(name) for name in names}
    try:
        sys.modules["mamba_ssm"] = SimpleNamespace(Mamba=nn.Identity)
        import PyramidMamba
        from DoubleSwinMambnClean import UNetFormer_TwoModal
        with patch.object(PyramidMamba, "Mamba", nn.Identity):
            return UNetFormer_TwoModal(
                backbone_name="convnext_atto", pretrained=False,
                out_ch=32, decode_channels=16, geometry_windows=GEOMETRY_WINDOWS["Vaihingen"],
            )
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class FourScaleModelTests(unittest.TestCase):
    def test_training_paths_and_gradients(self):
        torch.manual_seed(13)
        model = make_model().train()
        seen = {}
        model.encoder.vgem.register_forward_hook(
            lambda m, inputs, outputs: seen.update(corrected=outputs))
        model.encoder.vegetation_head.register_forward_pre_hook(
            lambda m, inputs: seen.update(head_input=inputs[0]))
        model.path_aggregation.register_forward_hook(
            lambda m, inputs, outputs: seen.update(pan=outputs))

        rgb, dsm = torch.rand(2, 3, 64, 96), torch.rand(2, 64, 96)
        logits, vegetation = model(rgb, dsm, mode="Train", return_aux=True)
        self.assertEqual(logits.shape, (2, 6, 64, 96))
        self.assertEqual(vegetation.shape, (2, 2, 8, 12))
        self.assertIs(seen["head_input"], seen["corrected"][1])
        self.assertEqual([x.shape[-2:] for x in seen["pan"]],
                         [(16, 24), (8, 12), (4, 6), (2, 3)])
        self.assertEqual(model.encoder.vgem.descriptors.windows, (9, 25))
        target = torch.randint(0, 6, (2, 64, 96))
        loss = (nn.functional.cross_entropy(logits, target)
                + VEGETATION_WEIGHT * vegetation_cross_entropy(vegetation, target))
        loss.backward()
        for module in (model.encoder.to256_rgb_deep, model.encoder.to256_dsm_deep,
                       model.encoder.vegetation_head.head[-1], model.path_aggregation.lateral_deep,
                       model.decoder.fuse_deep.out[0], *[i.projection for i in model.encoder.vgem.injections]):
            self.assertTrue(torch.isfinite(module.weight.grad).all())
            self.assertGreater(module.weight.grad.abs().sum().item(), 0)

    def test_eval_odd_sizes_and_no_auxiliary_head(self):
        model = make_model().eval()
        model.encoder.vegetation_head.register_forward_pre_hook(
            lambda *args: self.fail("Vegetation head ran at inference"))
        rgb, dsm = torch.rand(1, 3, 71, 99), torch.rand(1, 1, 71, 99)
        with torch.no_grad():
            output = model(rgb, dsm, mode="Test", return_aux=True)
        self.assertEqual(output.shape, (1, 6, 71, 99))
        self.assertTrue(torch.isfinite(output).all())
