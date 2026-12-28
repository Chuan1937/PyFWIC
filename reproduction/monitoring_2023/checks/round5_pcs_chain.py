#!/usr/bin/env python3
"""Consistent PCS->DV conversion and adjoint chain for arbitrary Vp coefficient.

Mardan et al. (2023) eq. (15) is Vp = sqrt((K + (4/3) mu)/rho).  The archived
PyFWI rock_physics.py used 0.75 instead.  This module implements the same
Table-1/Gassmann conversion parameterized by `vp_mu_coeff` and provides the
exact transpose of its pointwise Jacobian, verified by finite differences in
the Round 5 branch checks.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MON = HERE.parent
REPO = MON.parents[1]
sys.path.insert(0, str(MON))

from case import (CS, DV_KEYS, G_CLAY, G_QUARTZ, K_CLAY, K_GAS, K_QUARTZ,  # noqa: E402
                  K_WATER, PCS_KEYS, RHO_CLAY, RHO_GAS, RHO_QUARTZ, RHO_WATER)


def pcs_to_dv_coeff(model, vp_mu_coeff, gradient=None, rho_gas=RHO_GAS, cs=CS):
    """PCS -> DV and exact transpose Jacobian for vp²=(K + c*mu)/rho."""
    phi = np.asarray(model["phi"], dtype=np.float64)
    clay = np.asarray(model["cc"], dtype=np.float64)
    sw = np.asarray(model["sw"], dtype=np.float64)
    solid_bulk = 0.5 * (
        (clay * K_CLAY + (1.0 - clay) * K_QUARTZ)
        + 1.0 / (clay / K_CLAY + (1.0 - clay) / K_QUARTZ))
    solid_shear = 0.5 * (
        (clay * G_CLAY + (1.0 - clay) * G_QUARTZ)
        + 1.0 / (clay / G_CLAY + (1.0 - clay) / G_QUARTZ))
    fluid_bulk = sw * K_WATER + (1.0 - sw) * K_GAS
    solid_density = clay * RHO_CLAY + (1.0 - clay) * RHO_QUARTZ
    fluid_density = sw * RHO_WATER + (1.0 - sw) * rho_gas
    dry_ratio = (1.0 - phi) / (1.0 + cs * phi)
    a = 1.0 - dry_ratio
    denom = phi / fluid_bulk + (a - phi) / solid_bulk
    bulk = solid_bulk * dry_ratio + a * a / denom
    shear = solid_shear * (1.0 - phi) / (1.0 + 1.5 * cs * phi)
    rho = (1.0 - phi) * solid_density + phi * fluid_density
    vp = np.sqrt((bulk + float(vp_mu_coeff) * shear) / rho)
    vs = np.sqrt(shear / rho)
    if gradient is None:
        return {"vp": vp, "vs": vs, "rho": rho}

    a_phi = (1.0 + cs) / (1.0 + cs * phi) ** 2
    shear_phi = -solid_shear * (1.0 + 1.5 * cs) / (1.0 + 1.5 * cs * phi) ** 2
    denom_phi = 1.0 / fluid_bulk + (a_phi - 1.0) / solid_bulk
    bulk_phi = (-solid_bulk * a_phi + 2.0 * a * a_phi / denom
                - a * a * denom_phi / denom ** 2)

    def hill_derivative(clay_modulus, quartz_modulus):
        reciprocal_difference = 1.0 / clay_modulus - 1.0 / quartz_modulus
        inverse_reuss = 1.0 / quartz_modulus + clay * reciprocal_difference
        return 0.5 * (clay_modulus - quartz_modulus
                      - reciprocal_difference / inverse_reuss ** 2)

    solid_bulk_clay = hill_derivative(K_CLAY, K_QUARTZ)
    bulk_clay = solid_bulk_clay * (
        dry_ratio + a * a * (a - phi) / (denom * solid_bulk) ** 2)
    shear_clay = shear / solid_shear * hill_derivative(G_CLAY, G_QUARTZ)
    bulk_sw = a * a * phi * (K_WATER - K_GAS) / (denom * fluid_bulk) ** 2

    grad_vp, grad_vs, grad_rho = (
        np.asarray(gradient[k], dtype=np.float64) for k in DV_KEYS)
    grad_bulk = grad_vp / (2.0 * rho * vp)
    grad_shear = (float(vp_mu_coeff) * grad_bulk
                  + grad_vs / (2.0 * rho * vs))
    grad_density = grad_rho - (grad_vp * vp + grad_vs * vs) / (2.0 * rho)
    return {
        "phi": grad_bulk * bulk_phi + grad_shear * shear_phi
        + grad_density * (fluid_density - solid_density),
        "cc": grad_bulk * bulk_clay + grad_shear * shear_clay
        + grad_density * (1.0 - phi) * (RHO_CLAY - RHO_QUARTZ),
        "sw": grad_bulk * bulk_sw
        + grad_density * phi * (RHO_WATER - rho_gas),
    }


def chain_check(model, vp_mu_coeff, seed=1729):
    rng = np.random.default_rng(seed)
    weights = {key: rng.standard_normal(model["phi"].shape) for key in DV_KEYS}
    analytic = pcs_to_dv_coeff(model, vp_mu_coeff, gradient=weights)
    errors = {}
    for key in PCS_KEYS:
        step = 1e-6
        direction = rng.standard_normal(model[key].shape)
        plus = {**model, key: model[key] + step * direction}
        minus = {**model, key: model[key] - step * direction}
        up = pcs_to_dv_coeff(plus, vp_mu_coeff)
        lo = pcs_to_dv_coeff(minus, vp_mu_coeff)
        fd = sum(np.sum(weights[k] * (up[k] - lo[k])) for k in DV_KEYS) / (2 * step)
        pred = float(np.sum(analytic[key] * direction))
        errors[key] = float(abs(fd - pred) / max(abs(fd), abs(pred), 1e-12))
    return errors


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    model = {
        "phi": 0.3 + 0.01 * rng.standard_normal((12, 12)),
        "cc": 0.05 + 0.005 * rng.standard_normal((12, 12)),
        "sw": 0.5 + 0.05 * rng.standard_normal((12, 12)),
    }
    for coefficient in (0.75, 4.0 / 3.0):
        print(coefficient, chain_check(model, coefficient))
