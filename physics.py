"""Differentiable Wood-fluid response for the conditional full-depth pilot.

Synthetic training only: vp0, rho0, vs0, porosity and kdry are known from the
synthetic generator. They are not assumed available for field inference.
"""
from __future__ import annotations
import torch


def wood_response(vp0: torch.Tensor, rho0: torch.Tensor, vs0: torch.Tensor,
                  phi: torch.Tensor, kdry_pa: torch.Tensor,
                  sh: torch.Tensor, sg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Vp (m/s) and AI (SI) from pore-phase fractions, in float64."""
    vp0, rho0, vs0, phi, kdry_pa, sh, sg = (
        x.to(torch.float64) for x in (vp0, rho0, vs0, phi, kdry_pa, sh, sg))
    if torch.any(sh < 0) or torch.any(sg < 0) or torch.any(sh + sg > 1):
        raise ValueError('Saturations must be nonnegative and sum to at most one')
    km, kw, kg, kh = 36.0, 2.35, 0.10989435074628254, 7.7  # GPa
    rhom, rhow, rhog, rhoh = 2650.0, 1035.0, 227.9995, 910.0
    dry = kdry_pa / 1e9
    sw = 1.0 - sh - sg
    fluid = 1.0 / (sw / kw + sh / kh + sg / kg)
    rho = (1.0 - phi) * rhom + phi * (sw * rhow + sh * rhoh + sg * rhog)
    saturated = dry + (1.0 - dry / km).square() / (
        phi / fluid + (1.0 - phi) / km - dry / km**2)
    mu = rho0 * vs0.square() / 1e9
    vp = torch.sqrt((saturated + 4.0 * mu / 3.0) * 1e9 / rho)
    return vp, vp * rho
