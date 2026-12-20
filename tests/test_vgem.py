import math
import unittest

import torch
from torch import nn

from dsm_geometry import DSMGeometryDescriptors, DSMGeometryBranch
from vegetation_supervision import vegetation_cross_entropy


class DescriptorTests(unittest.TestCase):
    def test_five_channels_match_a_known_local_neighborhood(self):
        dsm = torch.zeros(1, 11, 11)
        dsm[0, 5, 5] = 1
        features = DSMGeometryDescriptors((3, 5))(dsm)
        self.assertEqual(features.shape, (1, 5, 11, 11))
        torch.testing.assert_close(features[:, 0], dsm)
        for i, k in enumerate((3, 5)):
            mean = 1 / (k * k)
            self.assertAlmostEqual(features[0, i + 1, 5, 5].item(), 1 - mean, places=6)
            self.assertAlmostEqual(features[0, i + 3, 5, 5].item(),
                                   (mean - mean * mean + 1e-6) ** .5, places=6)
        self.assertLess(features[0, 1, 5, 4].item(), 0)

    def test_flat_borders_and_rotation_do_not_create_geometry_edges(self):
        descriptors = DSMGeometryDescriptors()
        flat = descriptors(torch.ones(1, 1, 17, 21))
        torch.testing.assert_close(flat[:, 1:3], torch.zeros_like(flat[:, 1:3]))
        torch.testing.assert_close(flat[:, 3:], torch.full_like(flat[:, 3:], .001))
        torch.manual_seed(7)
        dsm = torch.rand(1, 31, 37)
        rotated = descriptors(dsm.rot90(1, (-2, -1)))
        torch.testing.assert_close(rotated, descriptors(dsm).rot90(1, (-2, -1)),
                                   atol=3e-6, rtol=1e-4)

    def test_statistics_stay_float32_in_autocast_and_backward_is_finite(self):
        dsm = torch.ones(1, 17, 21, requires_grad=True)
        with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
            features = DSMGeometryDescriptors()(dsm)
        self.assertEqual(features.dtype, torch.float32)
        features.mean().backward()
        self.assertTrue(torch.isfinite(dsm.grad).all())

    def test_configuration_validation(self):
        for windows in [(9,), (9, 24), (25, 9), (9, 9), (1, 9), (9., 25)]:
            with self.subTest(windows=windows), self.assertRaises(ValueError):
                DSMGeometryDescriptors(windows)
        with self.assertRaises(ValueError):
            DSMGeometryDescriptors()(torch.rand(1, 3, 8, 8))


class GeometryBranchTests(unittest.TestCase):
    def test_default_crop_two_scale_injection_and_learning_after_zero_init(self):
        torch.manual_seed(42)
        branch = DSMGeometryBranch()
        dsm = torch.rand(1, 256, 256)
        optical = [torch.randn(1, 256, s, s) for s in (64, 32, 16, 8)]
        original = [torch.randn_like(x) for x in optical]
        optimizer = torch.optim.SGD(branch.parameters(), lr=.1)
        for step in range(2):
            optimizer.zero_grad()
            output = branch(dsm, optical, original)
            self.assertIs(output[0], original[0])
            self.assertIs(output[3], original[3])
            for i in (1, 2):
                self.assertEqual(output[i].shape, original[i].shape)
                if step == 0:
                    torch.testing.assert_close(output[i], original[i], atol=0, rtol=0)
                else:
                    self.assertGreater((output[i] - original[i]).abs().max().item(), 0)
            loss = sum((output[i] - torch.ones_like(output[i])).square().mean() for i in (1, 2))
            loss.backward()
            for injection in branch.injections:
                self.assertGreater(injection.projection.weight.grad.abs().sum().item(), 0)
            if step == 1:
                self.assertGreater(branch.encoder.stem[0].weight.grad.abs().sum().item(), 0)
                for injection in branch.injections:
                    self.assertGreater(injection.gate[0].weight.grad.abs().sum().item(), 0)
                    self.assertGreater(injection.strength.grad.abs().item(), 0)
            for p in branch.parameters():
                if p.grad is not None:
                    self.assertTrue(torch.isfinite(p.grad).all())
            optimizer.step()

    def test_optical_guidance_changes_nonzero_residual(self):
        branch = DSMGeometryBranch().eval()
        for injection in branch.injections:
            nn.init.normal_(injection.projection.weight, std=.02)
        dsm = torch.rand(1, 64, 64)
        optical = [torch.randn(1, 256, s, s) for s in (16, 8, 4, 2)]
        original = [torch.randn_like(x) for x in optical]
        with torch.no_grad():
            first = branch(dsm, optical, original)
            second = branch(dsm, [-x for x in optical], original)
        for i in (1, 2):
            self.assertGreater((first[i] - second[i]).abs().max().item(), 0)


class VegetationLossTests(unittest.TestCase):
    def test_label_mapping_mask_and_mean_over_only_vegetation(self):
        target = torch.tensor([[[0, 2, 3, 4], [5, 6, 1, 2]]])
        logits = torch.tensor([[[[99., math.log(3), 0., 99.],
                                 [99., 99., 99., 0.]],
                                [[-99., 0., math.log(3), -99.],
                                 [-99., -99., -99., math.log(3)]]]], requires_grad=True)
        # Two correct predictions with p=3/4, one incorrect prediction with p=1/4.
        loss = vegetation_cross_entropy(logits, target)
        self.assertAlmostEqual(loss.item(), (2 * math.log(4 / 3) + math.log(4)) / 3, places=6)
        loss.backward()
        valid = ((target == 2) | (target == 3))[:, None].expand_as(logits)
        self.assertEqual(logits.grad[~valid].abs().sum().item(), 0)
        self.assertTrue((logits.grad[valid].abs() > 0).all())

    def test_empty_vegetation_and_all_ignored_batches_have_zero_finite_gradients(self):
        for label in (0, 5, 6):
            with self.subTest(label=label):
                logits = torch.randn(2, 2, 4, 5, requires_grad=True)
                loss = vegetation_cross_entropy(logits, torch.full((2, 16, 20), label))
                self.assertEqual(loss.item(), 0)
                loss.backward()
                torch.testing.assert_close(logits.grad, torch.zeros_like(logits))

    def test_upsampling_single_class_and_custom_ignore(self):
        logits = torch.tensor([[[[math.log(3)]], [[0.]]]], requires_grad=True)
        target = torch.full((1, 7, 9), 2)
        self.assertAlmostEqual(vegetation_cross_entropy(logits, target).item(),
                               math.log(4 / 3), places=6)
        self.assertEqual(vegetation_cross_entropy(logits, target, ignore_index=2).item(), 0)
        target.fill_(3)
        self.assertAlmostEqual(vegetation_cross_entropy(logits, target).item(),
                               math.log(4), places=6)
