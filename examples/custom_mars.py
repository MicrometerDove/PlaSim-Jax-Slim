"""Example: building a custom Mars-like GCM on top of PlaSim-Jax-Slim without modifying Slim.

Adds:
  1. Mars planetary & orbital constants + synthetic highland/basin topography.
  2. A radiatively active dust tracer lifted by surface friction velocity ``ustar``,
     settled gravitationally, advected by TPCORE, and coupled into two-stream optical depth.
  3. A simple polar CO2 condensation/sublimation scheme coupled back into atmospheric
     mass via ``dycore_finalize(..., dps=dps_co2)`` and a custom ``MarsState.co2_ice`` field.
"""
from __future__ import annotations

import math
from typing import NamedTuple
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import plasim_slim as ps


class MarsState(NamedTuple):
    step: jax.Array
    time: jax.Array
    dyn: ps.DynState
    sfc: ps.SurfaceState
    tracers: jax.Array   # (1, nlev, nlat, nlon): dust mass mixing ratio [kg/kg]
    co2_ice: jax.Array   # (nlat, nlon): surface CO2 ice mass [kg m^-2]


def mars_step(state: MarsState, consts: ps.SlimConsts, *, ra_filter: bool = True):
    # 1. Adiabatic spectral dycore advance -> SI GridFields
    dyn_mid, grid0, grid = ps.dycore_advance(state.dyn, consts, ra_filter=ra_filter)

    # 2. Mass-conserving FFSL dust transport
    tracers = ps.advect_tracers(state.tracers, grid0, grid, consts)
    dust = tracers[0]  # (nlev, nlat, nlon)

    # 3. Dust-coupled two-stream semi-grey radiation
    mu0, dist2 = ps.kepler_insolation(state.time, consts)
    sig_i = consts.dycore.sigma_i[:, None, None]
    # Cumulative dust column from TOA to each interface [kg m^-2]
    layer_dust = dust * (consts.dycore.dsigma[:, None, None] * grid.ps[None, :, :] / consts.planet.gravity)
    cum_dust = jnp.concatenate([jnp.zeros_like(layer_dust[:1]), jnp.cumsum(layer_dust, axis=0)], axis=0)
    tau_sw_i = consts.physics.tau_sw_0 * sig_i + 400.0 * cum_dust
    tau_lw_i = consts.physics.tau_lw_0 * sig_i + 200.0 * cum_dust

    # High-albedo CO2 frost where co2_ice > 0
    frost_frac = jnp.clip(state.co2_ice / 5.0, 0.0, 1.0)
    albedo_eff = consts.static.albedo * (1.0 - frost_frac) + 0.65 * frost_frac
    sw_flx, lw_flx, dT_rad = ps.two_stream_grey(
        grid.T, state.sfc.ts, grid.ps, mu0, dist2,
        tau_sw_i, tau_lw_i, albedo_eff, consts.static.emissivity,
        consts.orbit.solar_const, consts.planet.gravity, consts.planet.cp_dry, consts.dycore.dsigma,
    )

    # 4. Boundary layer + vertical diffusion (automatically diffuses dust!)
    du_bl, dv_bl, dT_bl, sfc_flx = ps.surface_fluxes(grid, state.sfc.ts, consts)
    du_vd, dv_vd, dT_vd, tracers = ps.vertical_diffusion(grid, tracers, du_bl, dv_bl, dT_bl, consts)

    # 5. Simple dust lifting (when ustar > threshold) & relaxation settling
    lift = jnp.maximum(0.0, sfc_flx.ustar - 0.5) * 1.0e-8 * consts.dt
    dust_new = tracers[0].at[-1].add(lift) * jnp.exp(-consts.dt / (15.0 * 88775.0))
    tracers = dust_new[None, :, :, :]

    # 6. Simple surface CO2 frost condensation/sublimation -> mass source dps [Pa s^-1]
    t_co2_frost = 148.0  # [K] approximate CO2 frost point near 6 hPa
    l_co2 = 5.9e5        # [J kg^-1] CO2 latent heat of sublimation
    f_net_sfc = sw_flx[-1] + lw_flx[-1] + sfc_flx.sh
    sfc_trial = ps.regolith_step(state.sfc, f_net_sfc, consts)

    # Condense if trial Ts drops below frost point; sublimate if above frost point & ice present
    cap0 = consts.static.soil_cap[0] * consts.static.soil_dz[0]
    dm_raw = cap0 * (t_co2_frost - sfc_trial.ts) / l_co2  # >0 condensation, <0 sublimation
    dm_ice = jnp.where(dm_raw >= 0.0, dm_raw, -jnp.minimum(state.co2_ice, -dm_raw))
    co2_ice_next = jnp.maximum(0.0, state.co2_ice + dm_ice)
    lat_flx = (dm_ice / consts.dt) * l_co2  # latent heating released into surface on condensation
    sfc_next = ps.regolith_step(state.sfc, f_net_sfc + lat_flx, consts)
    dps_co2 = -(dm_ice / consts.dt) * consts.planet.gravity  # mass leaving atmosphere -> negative dps

    # 7. Dry convective adjustment (also mixes dust!)
    dT_dca, tracers = ps.dry_convection(grid, tracers, dT_rad + dT_vd, consts)

    # 8. Finalize spectral dycore step WITH surface pressure mass source dps_co2
    dyn_next = ps.dycore_finalize(
        dyn_mid, grid,
        du=du_vd, dv=dv_vd, dT=dT_rad + dT_vd + dT_dca,
        dps=dps_co2,
        consts=consts,
        ra_filter=ra_filter,
    )
    next_state = MarsState(
        step=state.step + jnp.int32(1) if ra_filter else state.step,
        time=state.time + consts.dt if ra_filter else state.time,
        dyn=dyn_next, sfc=sfc_next, tracers=tracers, co2_ice=co2_ice_next,
    )
    return next_state, {"ts": sfc_next.ts, "ps": grid.ps, "co2_ice": co2_ice_next, "dust_bot": tracers[0, -1]}


def build_mars_example(resolution: str = "T21", nlev: int = 10):
    mars_planet = ps.make_planet(
        radius=3396200.0,
        gravity=3.728,
        omega=2.0 * math.pi / 88642.663,
        r_dry=188.9,
        cp_dry=831.0,
        p_ref=610.0,
        t_ref=210.0,
    )
    mars_orbit = ps.make_orbit(
        solar_const=589.0,
        solar_day=88775.244,
        orbital_period=668.6 * 88775.244,
        eccen=0.0934,
        obliq_deg=25.19,
        lon_peri_deg=250.9,
    )
    mars_physics = ps.make_physics(
        tau_sw_0=0.05, sw_exp=1.0,
        tau_lw_0=0.25, lw_linear_frac=1.0,
        t_scale=210.0,
    )
    cfg = ps.GridConfig.from_resolution(resolution, nlev=nlev, dt=1800.0, nlsoil=5)
    sid, _ = ps.gaussian_grid(cfg.nlat)
    lat = np.arcsin(sid)[:, None]
    lon = (np.arange(cfg.nlon) * (2.0 * np.pi / cfg.nlon))[None, :]
    # Simple synthetic hemispheric dichotomy + Tharsis-like bulge [m^2 s^-2]
    oro = 3.728 * (2500.0 * np.sin(-lat) + 3000.0 * np.exp(-((lat) ** 2 + (lon - 4.2) ** 2) / 0.4))

    init_dust = np.full((1, nlev, cfg.nlat, cfg.nlon), 1.0e-6, dtype=np.float64)
    consts, base = ps.init_slim(
        grid=cfg, planet=mars_planet, orbit=mars_orbit, physics=mars_physics,
        orography=oro, albedo=0.24, emissivity=0.95, z0=0.01,
        soil_cap=1.2e6, soil_cond=0.08,
        t_init=210.0, ts_init=210.0, tracers=init_dust,
        hydrostatic_ps=True, warmup=False,
    )
    state = MarsState(
        step=base.step, time=base.time, dyn=base.dyn, sfc=base.sfc,
        tracers=base.tracers, co2_ice=jnp.zeros((cfg.nlat, cfg.nlon), dtype=jnp.float64),
    )
    state = ps.cold_start_warmup(state, consts, nkits=3, step_fn=mars_step)
    return consts, state


if __name__ == "__main__":
    consts, state0 = build_mars_example()
    state_end, means = ps.run_mean(state0, consts, n_steps=48, step_fn=mars_step)
    print(
        f"Mars 1-sol mean: Ts={float(ps.global_mean(means['ts'], consts.dycore.gwd)):.2f} K, "
        f"Ps={float(ps.global_mean(means['ps'], consts.dycore.gwd)):.2f} Pa, "
        f"max CO2 ice={float(jnp.max(state_end.co2_ice)):.3f} kg/m^2"
    )
