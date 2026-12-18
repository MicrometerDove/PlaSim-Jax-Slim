"""Comprehensive verification suite for PlaSim-Jax-Slim."""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import plasim_slim as ps


def test_keplerian_and_tidally_locked_insolation():
    # High-eccentricity orbit (e=0.5) + 90 deg obliquity
    orb = ps.make_orbit(
        solar_const=1000.0,
        solar_day=50000.0,
        orbital_period=100.0 * 50000.0,
        eccen=0.5,
        obliq_deg=90.0,
        lon_peri_deg=0.0,
        ve_time=0.0,
    )
    # At vernal equinox (t=0, L_s=0), perihelion is at L_s=0 so r = a*(1-e) = 0.5*a => dist2 = 4.0
    decl0, dist2_0, ls0 = ps.orbital_state(jnp.asarray(0.0), orb)
    assert abs(float(decl0)) < 1e-13
    assert abs(float(dist2_0) - 4.0) < 1e-12
    assert min(abs(float(ls0)), abs(float(ls0) - 2 * math.pi)) < 1e-12

    # At half orbital period (aphelion), r = a*(1+e) = 1.5*a => dist2 = 1/2.25
    decl_ap, dist2_ap, _ = ps.orbital_state(jnp.asarray(50.0 * 50000.0), orb)
    assert abs(float(dist2_ap) - 1.0 / 2.25) < 1e-12
    assert abs(float(decl_ap)) < 1e-12

    # Exact solar_day wrap (non-86400s planet!)
    consts, _ = ps.init_slim("T21", nlev=6, orbit=orb, warmup=False)
    mu_t0, _ = ps.kepler_insolation(jnp.asarray(0.0), consts)
    mu_t1, _ = ps.kepler_insolation(jnp.asarray(50000.0), consts)
    # After 1 solar_day, subsolar longitude wraps back to lon=pi (declination shifted slightly by orbit)
    assert int(jnp.argmax(mu_t0[16])) == 32 and int(jnp.argmax(mu_t1[16])) == 32

    # Global mean of daily_mean_insolation at equinox == 1/4
    mu_dm, _ = ps.daily_mean_insolation(jnp.asarray(0.0), consts)
    assert abs(float(ps.global_mean(mu_dm, consts.dycore.gwd)) - 0.25) < 1e-3

    # Tidally locked insolation peak centered at substellar_lon=pi, global mean == 1/4
    mu_tl, d2_tl = ps.tidally_locked_insolation(consts, substellar_lon=math.pi)
    assert float(d2_tl) == 1.0
    assert int(jnp.argmax(mu_tl[16])) == 32
    assert abs(float(ps.global_mean(mu_tl, consts.dycore.gwd)) - 0.25) < 1e-3


def test_conservation_of_radiation_pbl_convection():
    consts, state = ps.init_slim("T21", nlev=10, warmup=False)
    grid = ps.spectral_to_grid(state.dyn, consts)

    # 1. Radiation exact column energy conservation: sum(layer heating * m * cp) + F_sfc == F_toa
    mu0, dist2 = ps.kepler_insolation(state.time, consts)
    sw, lw, dT_rad = ps.grey_radiation(grid, state.sfc.ts, mu0, dist2, consts)
    m_cp = (consts.dycore.dsigma[:, None, None] * grid.ps[None, :, :] / consts.planet.gravity) * consts.planet.cp_dry
    atm_int = jnp.sum(dT_rad * m_cp, axis=0)
    toa_net = sw[0] + lw[0]
    sfc_net = sw[-1] + lw[-1]
    assert float(jnp.max(jnp.abs((atm_int + sfc_net) - toa_net))) < 1e-12

    # 2. Surface sensible heat conservation (zero wind => pure SH exchange, no KE heating)
    ts_hot = state.sfc.ts + 25.0
    _, _, dT_bl, sfc_flx = ps.surface_fluxes(grid, ts_hot, consts)
    atm_sh = jnp.sum(dT_bl * m_cp, axis=0)
    # sfc_flx.sh is positive downward into surface; atm_sh + sh == 0 to FP64 machine precision
    assert float(jnp.max(jnp.abs(atm_sh + sfc_flx.sh))) / float(jnp.max(jnp.abs(sfc_flx.sh))) < 1e-13
    assert float(jnp.mean(sfc_flx.sh)) < 0.0  # hot surface loses heat to atmosphere

    # 3. Dry convective adjustment: removes all super-adiabatic lapses, conserves enthalpy & tracers
    T_unst = grid.T.at[-1].add(40.0)  # make bottom layer strongly super-adiabatic
    grid_unst = grid._replace(T=T_unst)
    tr0 = jnp.broadcast_to(jnp.linspace(0.0, 1.0, 10)[None, :, None, None], (2, 10, 32, 64))
    dT_dca, tr1 = ps.dry_convection(grid_unst, tr0, jnp.zeros_like(T_unst), consts)
    T_adj = T_unst + dT_dca * consts.dt2
    theta_adj = T_adj / (consts.dycore.sigma[:, None, None] ** (consts.planet.r_dry / consts.planet.cp_dry))
    # Potential temperature must be monotonically non-increasing downward (theta[k] >= theta[k+1])
    assert float(jnp.min(theta_adj[:-1] - theta_adj[1:])) > -1e-10
    # Exact column enthalpy & tracer mass conservation
    h_before = jnp.sum(T_unst * consts.dycore.dsigma[:, None, None], axis=0)
    h_after = jnp.sum(T_adj * consts.dycore.dsigma[:, None, None], axis=0)
    assert float(jnp.max(jnp.abs(h_after - h_before))) < 1e-12
    q_before = jnp.sum(tr0 * consts.dycore.dsigma[None, :, None, None], axis=1)
    q_after = jnp.sum(tr1 * consts.dycore.dsigma[None, :, None, None], axis=1)
    assert float(jnp.max(jnp.abs(q_after - q_before))) < 1e-14


def test_baseline_multires_slab_vmap_restart_and_netcdf():
    # T21/L10 baseline with 5-layer regolith & 2 tracers
    lat = np.linspace(-1.0, 1.0, 32)[None, :, None]
    lon = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)[None, None, :]
    tr_init = np.zeros((2, 10, 32, 64), dtype=np.float64)
    tr_init[0] = 1.0  # constant tracer should stay identically 1.0
    tr_init[1] = np.maximum(0.0, np.cos(lon) * (1.0 - lat * lat))

    consts, state0 = ps.init_slim("T21", nlev=10, tracers=tr_init, warmup=True)
    s8 = ps.integrate(state0, consts, 8)
    assert int(s8.step) == 8
    assert abs(float(s8.time) - 8 * 2700.0) < 1e-9
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(s8))
    # Constant tracer preserved & positive tracer stays non-negative
    assert float(jnp.max(jnp.abs(s8.tracers[0] - 1.0))) < 1e-11
    assert float(jnp.min(s8.tracers[1])) >= -1e-15

    # Bit-for-bit lossless PyTree restart: 8 unbroken == 4 + save/load + 4
    s4 = ps.integrate(state0, consts, 4)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = ps.save_restart(Path(tmp) / "slim_ckpt.npz", s4, metadata={"case": "t21"})
        s4_loaded, meta = ps.load_restart(ckpt, state0, return_metadata=True)
        assert meta["case"] == "t21"
        s8_resumed = ps.integrate(s4_loaded, consts, 4)
        for a, b in zip(jax.tree_util.tree_leaves(s8), jax.tree_util.tree_leaves(s8_resumed)):
            assert float(jnp.max(jnp.abs(a - b))) == 0.0

        # Online run_mean + CF-1.8 NetCDF round-trip
        s_m, means = ps.run_mean(state0, consts, 6)
        assert int(s_m.step) == 6
        assert means["T"].shape == (10, 32, 64) and means["ts"].shape == (32, 64)
        nc_path = ps.save_fields_netcdf(Path(tmp) / "out.nc", means, consts)
        dims, gattrs, vars_nc = ps.read_netcdf(nc_path)
        assert dims["lat"] == 32 and dims["lon"] == 64 and dims["lev"] == 10
        assert gattrs["Conventions"] == "CF-1.8" and gattrs["source"] == "PlaSim-Jax-Slim"
        assert np.allclose(vars_nc["ts"][1], np.asarray(means["ts"], dtype=np.float32), atol=1e-6)

    # Multi-planet jax.vmap ensemble
    ens0 = jax.tree.map(lambda x: jnp.broadcast_to(x, (4,) + x.shape).copy(), state0)
    ens1 = jax.jit(jax.vmap(lambda s: ps.integrate(s, consts, 2)))(ens0)
    assert ens1.sfc.ts.shape == (4, 32, 64)
    assert bool(jnp.all(jnp.isfinite(ens1.sfc.ts)))

    # 1-layer slab surface (nlsoil=1) + T31/L6 custom sigma
    c_slab, s_slab = ps.init_slim(
        "T31", sigmah=(0.1, 0.25, 0.45, 0.65, 0.85, 1.0),
        nlsoil=1, soil_cap=2.0e8, warmup=True,
    )
    s_slab_end = ps.integrate(s_slab, c_slab, 4)
    assert s_slab_end.sfc.t_sub.shape == (1, 48, 96)
    assert bool(jnp.all(jnp.isfinite(s_slab_end.sfc.ts)))


def test_slow_zero_and_retrograde_rotators_and_tidally_locked():
    # Test omega=0 (non-rotating), slow rotator (100-day), and retrograde (Venus-like omega < 0)
    for omega in (0.0, 2.0 * math.pi / (100.0 * 86400.0), -2.0 * math.pi / (243.0 * 86400.0)):
        pl = ps.make_planet(omega=omega)
        consts, state = ps.init_slim("T21", nlev=8, planet=pl, warmup=True)

        def tl_step(st, c, *, ra_filter=True):
            dyn_mid, _, grid = ps.dycore_advance(st.dyn, c, ra_filter=ra_filter)
            mu0, d2 = ps.tidally_locked_insolation(c, substellar_lon=math.pi)
            sw, lw, dT_rad = ps.grey_radiation(grid, st.sfc.ts, mu0, d2, c)
            du_bl, dv_bl, dT_bl, sfc_flx = ps.surface_fluxes(grid, st.sfc.ts, c)
            du_vd, dv_vd, dT_vd, _ = ps.vertical_diffusion(grid, None, du_bl, dv_bl, dT_bl, c)
            dT_dca, _ = ps.dry_convection(grid, None, dT_rad + dT_vd, c)
            sfc_next = ps.regolith_step(st.sfc, sw[-1] + lw[-1] + sfc_flx.sh, c)
            dyn_next = ps.dycore_finalize(dyn_mid, grid, du_vd, dv_vd, dT_rad + dT_vd + dT_dca, c, ra_filter=ra_filter)
            return ps.SlimState(
                step=st.step + jnp.int32(1) if ra_filter else st.step,
                time=st.time + c.dt if ra_filter else st.time,
                dyn=dyn_next, sfc=sfc_next, tracers=None,
            ), {"ts": sfc_next.ts}

        s_end, mean_d = ps.run_mean(state, consts, 12, step_fn=tl_step)
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(s_end))
        # Dayside at lon=pi (idx 32) must be warmer than nightside at lon=0 (idx 0)
        assert float(mean_d["ts"][16, 32]) > float(mean_d["ts"][16, 0]) + 1.0


def test_held_suarez_external_composition():
    # Build Held-Suarez dry benchmark externally in 8 lines without any config switch
    consts, state0 = ps.init_slim("T21", nlev=10, warmup=False)

    def hs_step(st, c, *, ra_filter=True):
        dyn_mid, _, grid = ps.dycore_advance(st.dyn, c, ra_filter=ra_filter)
        du, dv, dT = ps.held_suarez_forcing(grid, c)
        dyn_next = ps.dycore_finalize(dyn_mid, grid, du, dv, dT, c, ra_filter=ra_filter)
        return st._replace(step=st.step + jnp.int32(1), time=st.time + c.dt, dyn=dyn_next), {"T": grid.T, "u": grid.u}

    s_warm = ps.cold_start_warmup(state0, consts, nkits=3, step_fn=hs_step)
    s_end, means = ps.run_mean(s_warm, consts, 32, step_fn=hs_step)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(s_end))
    # Equator warms relative to poles
    t_zm = ps.zonal_mean(means["T"])[-1]
    assert float(t_zm[16]) > float(t_zm[0]) + 5.0


def test_custom_mars_extension_with_condensible_dps_and_restart():
    examples_dir = Path(__file__).resolve().parent.parent / "examples"
    sys.path.insert(0, str(examples_dir))
    from custom_mars import build_mars_example, mars_step

    consts, state0 = build_mars_example("T21", nlev=10)
    # Start cold at poles to trigger CO2 condensation and test non-zero dps mass sink!
    cold_ts = jnp.full((32, 64), 140.0, dtype=jnp.float64)
    state_cold = state0._replace(sfc=ps.SurfaceState(ts=cold_ts, t_sub=jnp.broadcast_to(cold_ts[None], (5, 32, 64))))
    ps0 = float(ps.global_mean(ps.spectral_to_grid(state_cold.dyn, consts).ps, consts.dycore.gwd))

    s8 = ps.integrate(state_cold, consts, 8, step_fn=mars_step)
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(s8))
    ps8 = float(ps.global_mean(ps.spectral_to_grid(s8.dyn, consts).ps, consts.dycore.gwd))
    # CO2 condensed onto surface -> surface ice grew AND atmospheric pressure dropped!
    assert float(jnp.max(s8.co2_ice)) > 0.0
    assert ps8 < ps0

    # Generic PyTree restart works bit-for-bit on custom MarsState too
    s4 = ps.integrate(state_cold, consts, 4, step_fn=mars_step)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = ps.save_restart(Path(tmp) / "mars.npz", s4)
        s4_r = ps.load_restart(ckpt, state_cold)
        s8_r = ps.integrate(s4_r, consts, 4, step_fn=mars_step)
        assert float(jnp.max(jnp.abs(s8_r.co2_ice - s8.co2_ice))) == 0.0
        assert float(jnp.max(jnp.abs(s8_r.dyn.sp - s8.dyn.sp))) == 0.0


def test_end_to_end_reverse_mode_autodiff():
    consts, state0 = ps.init_slim("T21", nlev=6, warmup=True)

    def mean_ts(solar_const, tau_lw_0, alb_val):
        orb = consts.orbit._replace(solar_const=solar_const)
        ph = consts.physics._replace(tau_lw_0=tau_lw_0)
        st = consts.static._replace(albedo=jnp.full_like(consts.static.albedo, alb_val))
        c = ps.SlimConsts(consts.cfg, consts.planet, orb, ph, st, consts.dycore, consts.tpcore)
        s_end = ps.integrate(state0, c, 4)
        return jnp.mean(s_end.sfc.ts)

    g_sol, g_tau, g_alb = jax.grad(mean_ts, argnums=(0, 1, 2))(
        consts.orbit.solar_const, consts.physics.tau_lw_0, jnp.asarray(0.25)
    )
    assert np.isfinite(float(g_sol)) and float(g_sol) > 0.0   # brighter star warms surface
    assert np.isfinite(float(g_tau)) and float(g_tau) > 0.0   # stronger greenhouse warms surface
    assert np.isfinite(float(g_alb)) and float(g_alb) < 0.0   # higher albedo cools surface


if __name__ == "__main__":
    for fn in (
        test_keplerian_and_tidally_locked_insolation,
        test_conservation_of_radiation_pbl_convection,
        test_baseline_multires_slab_vmap_restart_and_netcdf,
        test_slow_zero_and_retrograde_rotators_and_tidally_locked,
        test_held_suarez_external_composition,
        test_custom_mars_extension_with_condensible_dps_and_restart,
        test_end_to_end_reverse_mode_autodiff,
    ):
        fn()
        print(f"  [PASS] {fn.__name__}", flush=True)
    print("ALL PLASIM-JAX-SLIM TESTS PASSED!")
