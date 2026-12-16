"""PCFT loss combination for the six-epoch matched ablation in the manuscript.

This module exposes the objective only. It does not perform training or load a
checkpoint. Epochs are one-indexed, as in the original trainer.
"""
from model import losses
from physical_losses import rp_loss, sign_loss

BRANCHES = ("SC", "SC + RP", "SC + Sign", "Full PCFT")


def weights_for_epoch(epoch, branch="Full PCFT"):
    """Return (rock-physics, sign) weights for a matched continuation branch."""
    if isinstance(epoch, bool) or not isinstance(epoch, int) or not 1 <= epoch <= 6:
        raise ValueError("epoch must be an integer from 1 to 6")
    if branch not in BRANCHES:
        raise ValueError(f"branch must be one of {BRANCHES}")
    rp = min(0.05, 0.05 * epoch / 5.0) if branch in ("SC + RP", "Full PCFT") else 0.0
    sign = 0.05 if branch in ("SC + Sign", "Full PCFT") else 0.0
    return rp, sign


def pcft_objective(elastic_raw, sat_raw, batch, pos_weight, epoch, branch="Full PCFT"):
    """Combine supervised, rock-physics and sign objectives without detaching them."""
    rp_weight, sign_weight = weights_for_epoch(epoch, branch)
    supervised, _ = losses(elastic_raw, sat_raw, batch, pos_weight)
    # Preserve the computation graph when a term is enabled and avoid requiring
    # physics inputs for the purely supervised branch.
    rp = rp_loss(elastic_raw, sat_raw, batch)[0] if rp_weight else supervised.new_zeros(())
    sign = sign_loss(elastic_raw, sat_raw, batch) if sign_weight else supervised.new_zeros(())
    total = supervised + rp_weight * rp + sign_weight * sign
    return total, {"supervised": supervised, "rock_physics": rp, "sign": sign,
                   "rp_weight": rp_weight, "sign_weight": sign_weight}
