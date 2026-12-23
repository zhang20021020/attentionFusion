"""Joint ISPRS supervision for mamba_opt002 with VGEM and optional CGHF."""

import torch
from torch.nn import functional as F

from vegetation_supervision import VEGETATION_WEIGHT, vegetation_cross_entropy


def segmentation_loss(logits, auxiliary, target, weight=None, *, category_weight=0.1,
                      pan_weight=0.05, ignore_index=6):
    """Average each CGHF loss over four scales. VGEM-only returns a tensor."""
    if category_weight < 0 or pan_weight < 0:
        raise ValueError("Auxiliary loss weights must be nonnegative.")
    # All 13 six-class heads share the same weighted CE denominator.
    valid = target != ignore_index
    if weight is None:
        normalizer = valid.sum().clamp_min(1)
    else:
        labels = target.masked_fill(~valid, 0)
        normalizer = (weight[labels] * valid).sum().clamp_min(1e-8)

    def cross_entropy(prediction):
        if prediction.shape[-2:] != target.shape[-2:]:
            prediction = F.interpolate(prediction, size=target.shape[-2:],
                                       mode="bilinear", align_corners=False)
        # Sum then normalize once per valid pixel, including all-ignored crops.
        total = F.cross_entropy(prediction.float(), target, weight=weight,
                                ignore_index=ignore_index, reduction="sum")
        return total / normalizer

    losses = {"main": cross_entropy(logits)}
    total = losses["main"]
    if torch.is_tensor(auxiliary):
        vegetation = auxiliary
    else:
        vegetation = auxiliary["vegetation"]
        for name, factor in (("rgb", category_weight), ("dsm", category_weight),
                             ("pan", pan_weight)):
            if len(auxiliary[name]) != 4:
                raise ValueError(f"Expected four {name} predictions.")
            losses[name] = torch.stack([cross_entropy(p) for p in auxiliary[name]]).mean()
            total = total + factor * losses[name]
    losses["vegetation"] = vegetation_cross_entropy(vegetation, target, ignore_index)
    return total + VEGETATION_WEIGHT * losses["vegetation"], losses
