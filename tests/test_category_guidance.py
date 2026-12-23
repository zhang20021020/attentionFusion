import unittest

import torch

from category_guidance import (ConfidenceFeatureFusion, CategoryGuidedPAN,
                               calibrate_categories, category_confidence)
from segmentation_loss import segmentation_loss


class GuidanceTests(unittest.TestCase):
    def test_confidence_limits(self):
        uniform = torch.full((1, 6, 3, 5), 1 / 6)
        self.assertEqual(category_confidence(uniform).abs().max().item(), 0)
        certain = torch.zeros_like(uniform)
        certain[:, 2] = 1
        torch.testing.assert_close(category_confidence(certain), torch.ones(1, 1, 3, 5))

    def test_calibration_fallback_and_reliable_modality(self):
        logits = torch.zeros(1, 6, 3, 5, requires_grad=True)
        categories, share = calibrate_categories(logits, logits)
        torch.testing.assert_close(share, torch.full_like(share, 0.5))
        self.assertFalse(categories.requires_grad)
        self.assertFalse(share.requires_grad)
        reliable = torch.zeros_like(logits)
        reliable[:, 2] = 12
        categories, share = calibrate_categories(reliable, logits)
        self.assertTrue((share[:, 2] > 0.99).all())
        self.assertTrue((categories[:, 2] > 0.99).all())
        torch.testing.assert_close(categories.sum(1), torch.ones(1, 3, 5))
        inverse, inverse_share = calibrate_categories(logits, reliable)
        torch.testing.assert_close(categories, inverse)
        torch.testing.assert_close(share, 1 - inverse_share)

    def test_fusion_preserves_baseline_when_uncertain(self):
        fusion = ConfidenceFeatureFusion(8, 6)
        rgb, dsm = torch.randn(2, 8, 5, 7), torch.randn(2, 8, 5, 7)
        share = torch.full((2, 6, 5, 7), 0.5)
        torch.testing.assert_close(fusion(rgb, dsm, share), rgb + dsm)
        selected = fusion(torch.ones_like(rgb), torch.zeros_like(dsm), torch.ones_like(share))
        self.assertTrue((selected > 1).all())
        self.assertTrue((selected < 2).all())

    def test_pan_preserves_probability_and_accepts_uneven_scales(self):
        pan = CategoryGuidedPAN(8, 6)
        maps = [torch.randn(2, 6, h, w).softmax(1)
                for h, w in [(17, 19), (9, 10), (5, 5), (3, 3)]]
        guidance = pan(maps)
        for source, result in zip(maps, guidance):
            self.assertEqual(source.shape, result.shape)
            torch.testing.assert_close(result.sum(1), torch.ones_like(result[:, 0]))
        feature = torch.randn(2, 8, 17, 19)
        uniform = torch.full((2, 6, 17, 19), 1 / 6)
        torch.testing.assert_close(pan.gate(feature, uniform, 0), feature)
        pan.gate(feature, guidance[0], 0).square().mean().backward()
        self.assertGreater(pan.mix_logits.grad.abs().sum().item(), 0)


class JointLossTests(unittest.TestCase):
    def test_ignored_and_weighted_pixels(self):
        torch.manual_seed(23)
        logits = torch.randn(2, 6, 16, 16, requires_grad=True)
        aux = {k: [torch.randn(2, 6, n, n, requires_grad=True) for n in (8, 4, 2, 1)]
               for k in ("rgb", "dsm", "pan")}
        aux["vegetation"] = torch.randn(2, 2, 4, 4, requires_grad=True)
        weight = torch.arange(1., 7.)
        target = torch.randint(0, 7, (2, 16, 16))
        _, losses = segmentation_loss(logits, aux, target, weight)
        for name in ("rgb", "dsm", "pan"):
            expected = torch.stack([torch.nn.functional.cross_entropy(
                torch.nn.functional.interpolate(x, (16, 16), mode="bilinear", align_corners=False),
                target, weight=weight, ignore_index=6) for x in aux[name]]).mean()
            torch.testing.assert_close(losses[name], expected)
        loss, _ = segmentation_loss(logits, aux, target.fill_(6), weight)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        for x in [logits, aux["vegetation"], *aux["rgb"], *aux["dsm"], *aux["pan"]]:
            torch.testing.assert_close(x.grad, torch.zeros_like(x))
