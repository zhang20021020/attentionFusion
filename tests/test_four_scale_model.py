"""Exercise the full fusion and decoder paths without CUDA-only SSM kernels."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from dsm_geometry import GEOMETRY_WINDOWS
from segmentation_loss import segmentation_loss
from vegetation_supervision import VEGETATION_WEIGHT, vegetation_cross_entropy


def make_model(**options):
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
                **options,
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
        model.encoder.cghf.dsm_heads[1].register_forward_pre_hook(
            lambda m, inputs: seen.update(dsm_input=inputs[0]))
        logits, aux = model(rgb, dsm, mode="Train", return_aux=True)
        self.assertIs(seen["dsm_input"], seen["corrected"][1])
        vegetation = aux["vegetation"]
        for family in ("rgb", "dsm", "pan"):
            self.assertEqual([x.shape for x in aux[family]], [
                (2, 6, 16, 24), (2, 6, 8, 12), (2, 6, 4, 6), (2, 6, 2, 3)])
        self.assertEqual(logits.shape, (2, 6, 64, 96))
        self.assertEqual(vegetation.shape, (2, 2, 8, 12))
        self.assertIs(seen["head_input"], seen["corrected"][1])
        self.assertEqual([x.shape[-2:] for x in seen["pan"]],
                         [(16, 24), (8, 12), (4, 6), (2, 3)])
        self.assertEqual(model.encoder.vgem.descriptors.windows, (9, 25))
        target = torch.randint(0, 6, (2, 64, 96))
        loss, components = segmentation_loss(logits, aux, target, weight=torch.ones(6))
        expected = (nn.functional.cross_entropy(logits, target)
                    + .1 * (components["rgb"] + components["dsm"])
                    + .05 * components["pan"]
                    + VEGETATION_WEIGHT * vegetation_cross_entropy(vegetation, target))
        torch.testing.assert_close(loss, expected)
        loss.backward()
        for module in (model.encoder.cghf, model.path_aggregation.category_pan,
                       model.path_aggregation.pan_heads):
            for name, param in module.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
                self.assertGreater(param.grad.abs().sum().item(), 0, name)
        for module in (model.encoder.to256_rgb_deep, model.encoder.to256_dsm_deep,
                       model.encoder.vegetation_head.head[-1], model.path_aggregation.lateral_deep,
                       model.decoder.fuse_deep.out[0], *[i.projection for i in model.encoder.vgem.injections]):
            self.assertTrue(torch.isfinite(module.weight.grad).all())
            self.assertGreater(module.weight.grad.abs().sum().item(), 0)

    def test_eval_odd_sizes_and_no_auxiliary_head(self):
        model = make_model().eval()
        model.encoder.vegetation_head.register_forward_pre_hook(
            lambda *args: self.fail("Vegetation head ran at inference"))
        for head in model.path_aggregation.pan_heads:
            head.register_forward_pre_hook(lambda *args: self.fail("PAN head ran at inference"))
        rgb, dsm = torch.rand(1, 3, 71, 99), torch.rand(1, 1, 71, 99)
        with torch.no_grad():
            output = model(rgb, dsm, mode="Test", return_aux=True)
        self.assertEqual(output.shape, (1, 6, 71, 99))
        self.assertTrue(torch.isfinite(output).all())

    def test_vgem_only_keeps_legacy_training_output(self):
        model = make_model(use_cghf=False).train()
        self.assertIsNone(model.encoder.cghf)
        self.assertIsNone(model.path_aggregation.category_pan)
        target = torch.randint(0, 6, (2, 64, 64))
        logits, vegetation = model(torch.rand(2, 3, 64, 64), torch.rand(2, 64, 64),
                                   return_aux=True)
        loss, _ = segmentation_loss(logits, vegetation, target)
        expected = (nn.functional.cross_entropy(logits, target)
                    + VEGETATION_WEIGHT * vegetation_cross_entropy(vegetation, target))
        torch.testing.assert_close(loss, expected)

    def test_uncertain_guidance_preserves_vgem_only_prediction(self):
        torch.manual_seed(37)
        guided = make_model().eval()
        baseline = make_model(use_cghf=False).eval()
        state = guided.state_dict()
        baseline.load_state_dict({k: state[k] for k in baseline.state_dict()})
        rgb, dsm = torch.rand(1, 3, 64, 96), torch.rand(1, 64, 96)
        with torch.no_grad():
            original = baseline(rgb, dsm)
            self.assertFalse(torch.equal(guided(rgb, dsm), original))
            for heads in (guided.encoder.cghf.rgb_heads, guided.encoder.cghf.dsm_heads):
                for head in heads:
                    head.head[-1].weight.zero_()
                    head.head[-1].bias.zero_()
            torch.testing.assert_close(guided(rgb, dsm), original, atol=1e-6, rtol=1e-5)
