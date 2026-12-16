"""Physics-constrained loss terms, adapted only to remove data-loader dependencies."""
import torch
import torch.nn.functional as F
import model as m1
from physics import wood_response
VP_RP_SCALE, AI_RP_SCALE = 45.0, 9.0e4

def rp_loss(elastic_raw: torch.Tensor, sat_raw: torch.Tensor, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    _, _, sh, sg = m1.saturation_decode(sat_raw)
    vp_pred = elastic_raw[:, 0].float() * m1.VP_SCALE + m1.VP_CENTER
    ai_pred = elastic_raw[:, 1].float() * m1.AI_SCALE + m1.AI_CENTER
    vp_rp, ai_rp = wood_response(batch["vp0"], batch["rho0"], batch["vs0"], batch["phi"], batch["kdry"], sh.float(), sg.float())
    vp_rp, ai_rp = vp_rp.float(), ai_rp.float()
    mask = batch["mask"].bool()
    value = (F.smooth_l1_loss((vp_pred[mask] - batch["vp0"][mask]) / VP_RP_SCALE,
                              (vp_rp[mask] - batch["vp0"][mask]) / VP_RP_SCALE)
             + F.smooth_l1_loss((ai_pred[mask] - batch["ai0"][mask]) / AI_RP_SCALE,
                                (ai_rp[mask] - batch["ai0"][mask]) / AI_RP_SCALE))
    return value, {"rp": value.detach(), "vp_rp": vp_rp.detach(), "ai_rp": ai_rp.detach()}

def sign_loss(elastic_raw: torch.Tensor, sat_raw: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Soft phase-weighted sign rule; it permits zero anomaly at diffuse edges."""
    _, _, sh, sg = m1.saturation_decode(sat_raw)
    vp = elastic_raw[:, 0].float() * m1.VP_SCALE + m1.VP_CENTER
    ai = elastic_raw[:, 1].float() * m1.AI_SCALE + m1.AI_CENTER
    dvp, dai = vp - batch["vp0"], ai - batch["ai0"]
    sh_weight, sg_weight = sh / m1.SH_CAP, sg / m1.SG_CAP
    hydrate_bad = (F.relu(-dvp) / VP_RP_SCALE + F.relu(-dai) / AI_RP_SCALE) * sh_weight
    gas_bad = (F.relu(dvp) / VP_RP_SCALE + F.relu(dai) / AI_RP_SCALE) * sg_weight
    mask = batch["mask"].float()
    # Conditional normalization is essential for sparse fluids: otherwise a
    # whole-image mean lets the background dilute this constraint to zero.
    return ((hydrate_bad + gas_bad) * mask).sum() / (((sh_weight + sg_weight) * mask).sum().clamp_min(.05))
