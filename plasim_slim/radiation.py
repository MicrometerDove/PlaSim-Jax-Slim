"""Radiative transfer primitives: two-stream semi-grey solver, flux heating & Held-Suarez.

Flux sign convention: net radiative fluxes ``sw_flux`` and ``lw_flux`` have shape
``(nlev + 1, nlat, nlon)`` at layer interfaces (index 0 = TOA, index -1 = surface)
and are **positive downward** (matching surface heating ``F_net = sw[-1] + lw[-1] + sh``).
"""
from __future__ import annotations

from typing import Optional, Tuple
import jax
import jax.numpy as jnp
from jax import lax

from .types import GridFields, SlimConsts

jax.config.update("jax_enable_x64", True)

STEFAN_BOLTZMANN = 5.670374419e-8  # [W m^-2 K^-4]


def rad_heating(
    sw_flux: jax.Array,
    lw_flux: jax.Array,
    ps: jax.Array,
    consts: SlimConsts,
    cp_factor: Optional[jax.Array] = None,
) -> jax.Array:
    """Compute atmospheric radiative heating rate ``dT/dt (nlev, nlat, nlon)`` [K s^-1]."""
    net_flux = sw_flux + lw_flux
    df_absorbed = net_flux[:-1] - net_flux[1:]  # positive when layer absorbs energy
    cp_eff = consts.planet.cp_dry * (1.0 if cp_factor is None else cp_factor)
    layer_mass_cp = (consts.dycore.dsigma[:, None, None] * ps[None, :, :] / consts.planet.gravity) * cp_eff
    return df_absorbed / layer_mass_cp


def two_stream_grey(
    T: jax.Array,
    ts: jax.Array,
    ps: jax.Array,
    mu0: jax.Array,
    dist2: jax.Array,
    tau_sw_i: jax.Array,
    tau_lw_i: jax.Array,
    albedo: jax.Array,
    emissivity: jax.Array,
    solar_const: jax.Array,
    gravity: jax.Array,
    cp_dry: jax.Array,
    dsigma: jax.Array,
    *,
    mu_slant: Optional[jax.Array] = None,
    cp_factor: Optional[jax.Array] = None,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Generic two-stream semi-grey SW + LW radiative transfer solver.

    Accepts either 1D ``(nlev + 1,)`` or 3D ``(nlev + 1, nlat, nlon)`` cumulative
    optical depth profiles ``tau_sw_i``, ``tau_lw_i`` (from TOA = 0 down to surface),
    making it straightforward to couple optical depth to dust or trace-gas tracers.

    Returns:
      ``(sw_flux, lw_flux, dT_rad)`` with shapes ``(nlev+1, nlat, nlon)``,
      ``(nlev+1, nlat, nlon)``, and ``(nlev, nlat, nlon)``.
    """
    tau_sw = tau_sw_i[:, None, None] if tau_sw_i.ndim == 1 else tau_sw_i
    tau_lw = tau_lw_i[:, None, None] if tau_lw_i.ndim == 1 else tau_lw_i

    # --- 1. Shortwave (direct downward beam + diffuse surface-reflected upward beam) ---
    lit = mu0 > 0.0
    mu_path = mu0 if mu_slant is None else mu_slant
    mu_safe = jnp.where(lit, jnp.maximum(mu_path, 1.0e-3), 1.0)
    f_toa = jnp.where(lit, solar_const * dist2 * mu0, 0.0)

    f_sw_dn = f_toa[None, :, :] * jnp.exp(-jnp.clip(tau_sw / mu_safe[None, :, :], 0.0, 500.0))
    f_sw_up_sfc = albedo * f_sw_dn[-1]
    f_sw_up = f_sw_up_sfc[None, :, :] * jnp.exp(-jnp.clip(1.66 * (tau_sw[-1:] - tau_sw), 0.0, 500.0))
    sw_flux = f_sw_dn - f_sw_up

    # --- 2. Longwave (exact isothermal-layer two-stream transmission via lax.scan) ---
    dtau = jnp.maximum(tau_lw[1:] - tau_lw[:-1], 0.0)
    trans = jnp.exp(-jnp.clip(dtau, 0.0, 500.0))
    b_atm = STEFAN_BOLTZMANN * (T ** 4)
    b_sfc = STEFAN_BOLTZMANN * (ts ** 4)

    def _down_step(f_dn, xs):
        tr_k, b_k = xs
        f_next = f_dn * tr_k + b_k * (1.0 - tr_k)
        return f_next, f_next

    f_dn_0 = jnp.zeros_like(ts)
    _, f_dn_rest = lax.scan(_down_step, f_dn_0, (trans, b_atm))
    f_lw_dn = jnp.concatenate([f_dn_0[None, :, :], f_dn_rest], axis=0)

    f_up_sfc = emissivity * b_sfc + (1.0 - emissivity) * f_lw_dn[-1]

    def _up_step(f_up, xs):
        tr_k, b_k = xs
        f_next = f_up * tr_k + b_k * (1.0 - tr_k)
        return f_next, f_next

    _, f_up_rev = lax.scan(_up_step, f_up_sfc, (trans[::-1], b_atm[::-1]))
    f_lw_up = jnp.concatenate([f_up_rev[::-1], f_up_sfc[None, :, :]], axis=0)
    lw_flux = f_lw_dn - f_lw_up

    # --- 3. Flux-divergence heating rate ---
    net_flux = sw_flux + lw_flux
    cp_eff = cp_dry * (1.0 if cp_factor is None else cp_factor)
    layer_mass_cp = (dsigma[:, None, None] * ps[None, :, :] / gravity) * cp_eff
    dT_rad = (net_flux[:-1] - net_flux[1:]) / layer_mass_cp
    return sw_flux, lw_flux, dT_rad


def grey_radiation(
    grid: GridFields,
    ts: jax.Array,
    mu0: jax.Array,
    dist2: jax.Array,
    consts: SlimConsts,
    *,
    mu_slant: Optional[jax.Array] = None,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Baseline two-stream semi-grey radiation using ``consts.physics`` optical depth profiles."""
    ph = consts.physics
    sig_i = consts.dycore.sigma_i
    tau_sw_i = ph.tau_sw_0 * (sig_i ** ph.sw_exp)
    tau_lw_i = ph.tau_lw_0 * (ph.lw_linear_frac * sig_i + (1.0 - ph.lw_linear_frac) * (sig_i ** 4))
    return two_stream_grey(
        grid.T, ts, grid.ps, mu0, dist2,
        tau_sw_i, tau_lw_i,
        consts.static.albedo, consts.static.emissivity,
        consts.orbit.solar_const, consts.planet.gravity, consts.planet.cp_dry,
        consts.dycore.dsigma,
        mu_slant=mu_slant,
    )


def held_suarez_forcing(
    grid: GridFields,
    consts: SlimConsts,
    *,
    t_eq_pole: float = 200.0,
    t_eq_surf: float = 315.0,
    delta_t_y: float = 60.0,
    delta_theta_z: float = 10.0,
    sigma_b: float = 0.7,
    k_f: float = 1.0 / 86400.0,
    k_a: float = 1.0 / (40.0 * 86400.0),
    k_s: float = 1.0 / (4.0 * 86400.0),
    p0: float = 100000.0,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Held & Suarez (1994) idealized dry dynamical-core benchmark forcing ``(du, dv, dT)``."""
    sigma = consts.dycore.sigma[:, None, None]
    sin_lat = consts.dycore.sid[None, :, None]
    cos_lat = consts.dycore.cola[None, :, None]
    akap = consts.planet.r_dry / consts.planet.cp_dry

    p_ratio = (sigma * grid.ps[None, :, :]) / p0
    t_eq = (t_eq_surf - delta_t_y * (sin_lat ** 2) - delta_theta_z * jnp.log(p_ratio) * (cos_lat ** 2)) * (p_ratio ** akap)
    t_eq = jnp.maximum(t_eq_pole, t_eq)

    bl_fac = jnp.maximum(0.0, (sigma - sigma_b) / (1.0 - sigma_b))
    k_v = k_f * bl_fac
    k_t = k_a + (k_s - k_a) * bl_fac * (cos_lat ** 4)

    du = -k_v * grid.u
    dv = -k_v * grid.v
    dT = -k_t * (grid.T - t_eq)
    return du, dv, dT
