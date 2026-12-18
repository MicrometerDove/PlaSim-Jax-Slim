"""Implicit N-layer subsurface/regolith heat conduction (also handles N=1 slab).

Solves 1D vertical heat diffusion across ``nlsoil`` subsurface layers with:
  - Top boundary: net downward surface heat flux ``f_top`` [W m^-2] with optional
    implicit linearization ``df_dts <= 0`` [W m^-2 K^-1] (unconditionally stable
    for arbitrarily low thermal inertia regolith and hot rocky exoplanets).
  - Bottom boundary: upward geothermal / internal heat flux [W m^-2].
  - When ``nlsoil == 1``, reduces cleanly to a single-layer slab thermal reservoir.
"""
from __future__ import annotations

from typing import Optional
import jax
import jax.numpy as jnp
from jax import lax

from .radiation import STEFAN_BOLTZMANN
from .types import SlimConsts, SurfaceState

jax.config.update("jax_enable_x64", True)


def radiative_df_dts(ts: jax.Array, emissivity: jax.Array) -> jax.Array:
    """Linearized top-flux derivative ``d(-eps * sigma * T^4) / dT <= 0`` [W m^-2 K^-1]."""
    return -4.0 * emissivity * STEFAN_BOLTZMANN * (ts ** 3)


def regolith_step(
    sfc: SurfaceState,
    f_top: jax.Array,
    consts: SlimConsts,
    *,
    df_dts: Optional[jax.Array] = None,
) -> SurfaceState:
    """Advance ``SurfaceState`` by physical timestep ``consts.dt`` via implicit conduction.

    Args:
      sfc: Current ``SurfaceState(ts, t_sub)``.
      f_top: Net downward surface heat flux ``(nlat, nlon)`` [W m^-2]
        (e.g., ``sw_flux[-1] + lw_flux[-1] + sfc_flx.sh``).
      consts: Model constants ``SlimConsts``.
      df_dts: Optional top-flux temperature derivative ``<= 0`` [W m^-2 K^-1].
        Defaults to ``radiative_df_dts(sfc.ts, consts.static.emissivity)`` for
        unconditional stability; pass ``0.0`` for pure explicit-flux forcing.
    """
    st = consts.static
    dt = consts.dycore.dt
    f_geo = consts.physics.geothermal_flux
    t_old = sfc.t_sub  # (nlsoil, nlat, nlon)
    nz = t_old.shape[0]

    # Volumetric heat capacity * layer thickness / dt  [W m^-2 K^-1]
    zcap = st.soil_cap * st.soil_dz[:, None, None] / dt
    rad_damp = -radiative_df_dts(sfc.ts, st.emissivity) if df_dts is None else -df_dts

    if nz == 1:
        t0 = t_old[0] + (f_top + f_geo) / (zcap[0] + rad_damp)
        return SurfaceState(ts=t0, t_sub=t0[None, :, :])

    # Interface thermal conductances between layer j and j+1: 2 k_j k_{j+1} / (k_{j+1} dz_j + k_j dz_{j+1})
    dz = st.soil_dz[:, None, None]
    k = st.soil_cond
    zdiff = 2.0 * k[1:] * k[:-1] / (k[1:] * dz[:-1] + k[:-1] * dz[1:])  # (nz-1, nlat, nlon)

    # Bottom-up Thomas elimination (bottom layer receives geothermal flux f_geo)
    d_bot = zcap[-1] + zdiff[-1]
    zebs_bot = 1.0 / d_bot
    ztn_bot = (zcap[-1] * t_old[-1] + f_geo) * zebs_bot

    if nz > 2:
        def _elim(carry, xs):
            zebs_n, ztn_n = carry
            cap_j, t_j, zd_j, zd_m = xs
            zebs_j = 1.0 / (cap_j + zd_m + zd_j * (1.0 - zd_j * zebs_n))
            ztn_j = zebs_j * (cap_j * t_j + zd_j * ztn_n)
            return (zebs_j, ztn_j), (zebs_j, ztn_j)

        (zebs_1, ztn_1), (zebs_mid_rev, ztn_mid_rev) = lax.scan(
            _elim,
            (zebs_bot, ztn_bot),
            (zcap[1:-1][::-1], t_old[1:-1][::-1], zdiff[1:][::-1], zdiff[:-1][::-1]),
        )
        zebs_below = jnp.concatenate([zebs_mid_rev[::-1], zebs_bot[None]], axis=0)
        ztn_below = jnp.concatenate([ztn_mid_rev[::-1], ztn_bot[None]], axis=0)
    else:
        zebs_1, ztn_1 = zebs_bot, ztn_bot
        zebs_below = zebs_bot[None]
        ztn_below = ztn_bot[None]

    # Top layer with implicit linearized top boundary flux
    d_top = zcap[0] + rad_damp + zdiff[0] * (1.0 - zdiff[0] * zebs_1)
    t0_new = (zcap[0] * t_old[0] + rad_damp * t_old[0] + f_top + zdiff[0] * ztn_1) / d_top

    # Top-down back-substitution
    def _back(t_prev, xs):
        zebs_j, zd_m, ztn_rhs_j = xs
        t_j = ztn_rhs_j + zebs_j * zd_m * t_prev
        return t_j, t_j

    _, t_rest = lax.scan(_back, t0_new, (zebs_below, zdiff, ztn_below))
    t_sub_next = jnp.concatenate([t0_new[None], t_rest], axis=0)
    return SurfaceState(ts=t_sub_next[0], t_sub=t_sub_next)
