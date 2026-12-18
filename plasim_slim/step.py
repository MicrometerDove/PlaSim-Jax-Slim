"""Baseline dry terrestrial planet timestep, initialization, and generic JAX runners.

``slim_step`` is intentionally ~25 lines of flat, readable, switch-free pure JAX
composing the atomic building blocks in ``dycore``, ``tpcore``, ``orbit``,
``radiation``, ``pbl``, ``convection``, and ``surface``.

Downstream planet GCMs can write their own ~20-line ``my_planet_step`` calling
those same building blocks and pass it directly into :func:`integrate`,
:func:`run_mean`, and :func:`cold_start_warmup` without modifying ``plasim_slim``.
"""
from __future__ import annotations

from dataclasses import replace
from functools import partial
import inspect
from typing import Any, Callable, Dict, Optional, Tuple
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

from .convection import dry_convection
from .dycore import (
    build_dycore_consts,
    build_helmholtz_inverse,
    dycore_advance,
    dycore_finalize,
    init_dyn_state,
)
from .orbit import kepler_insolation
from .pbl import surface_fluxes, vertical_diffusion
from .radiation import grey_radiation
from .surface import regolith_step
from .tpcore import advect_tracers, init_tpcore_geometry
from .types import (
    GridConfig,
    OrbitParams,
    PhysicsParams,
    PlanetParams,
    SlimConsts,
    SlimState,
    StaticFields,
    SurfaceState,
    make_orbit,
    make_physics,
    make_planet,
)

jax.config.update("jax_enable_x64", True)


# =============================================================================
# 1. Baseline Dry Terrestrial Planet Timestep (~25 lines, zero switches)
# =============================================================================

def slim_step(
    state: SlimState,
    consts: SlimConsts,
    *,
    ra_filter: bool = True,
) -> Tuple[SlimState, Dict[str, jax.Array]]:
    """Single coupled timestep of the baseline thin-atmosphere terrestrial planet GCM."""
    # 1. Spectral dynamical core: adiabatic semi-implicit advance -> SI GridFields
    dyn_mid, grid0, grid = dycore_advance(state.dyn, consts, ra_filter=ra_filter)

    # 2. Mass-conserving FFSL 3D tracer transport (zero-cost no-op when tracers is None)
    tracers = advect_tracers(state.tracers, grid0, grid, consts)

    # 3. Baseline dry terrestrial physics (each is a standalone pure function)
    mu0, dist2 = kepler_insolation(state.time, consts)
    sw_flx, lw_flx, dT_rad = grey_radiation(grid, state.sfc.ts, mu0, dist2, consts)
    du_bl, dv_bl, dT_bl, sfc_flx = surface_fluxes(grid, state.sfc.ts, consts)
    du_vd, dv_vd, dT_vd, tracers = vertical_diffusion(grid, tracers, du_bl, dv_bl, dT_bl, consts)
    dT_dca, tracers = dry_convection(grid, tracers, dT_rad + dT_vd, consts)
    sfc_next = regolith_step(state.sfc, sw_flx[-1] + lw_flx[-1] + sfc_flx.sh, consts)

    # 4. Project physical tendencies -> spectral space + dissipation + KE heating + RA filter
    dyn_next = dycore_finalize(
        dyn_mid, grid,
        du=du_vd, dv=dv_vd, dT=dT_rad + dT_vd + dT_dca,
        consts=consts,
        ra_filter=ra_filter,
    )

    next_step = state.step + jnp.int32(1) if ra_filter else state.step
    next_time = state.time + consts.dt if ra_filter else state.time
    next_state = SlimState(
        step=next_step, time=next_time, dyn=dyn_next, sfc=sfc_next, tracers=tracers
    )
    diag: Dict[str, jax.Array] = {
        "u": grid.u,
        "v": grid.v,
        "T": grid.T,
        "omega_p": grid.omega_p,
        "ps": grid.ps,
        "ts": sfc_next.ts,
        "sw_toa": sw_flx[0],
        "sw_sfc": sw_flx[-1],
        "lw_toa": lw_flx[0],
        "lw_sfc": lw_flx[-1],
        "sh": sfc_flx.sh,
        "taux": sfc_flx.taux,
        "tauy": sfc_flx.tauy,
        "ustar": sfc_flx.ustar,
    }
    if tracers is not None:
        diag["tracers"] = tracers
    return next_state, diag


# =============================================================================
# 2. Generic Initialization & Cold-Start Warmup
# =============================================================================

def _broadcast_2d(val, nlat: int, nlon: int, name: str) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        return np.full((nlat, nlon), float(arr), dtype=np.float64)
    if arr.shape != (nlat, nlon):
        raise ValueError(f"{name} must be scalar or shape {(nlat, nlon)} (got {arr.shape})")
    return arr.copy()


def _broadcast_soil(val, nlsoil: int, nlat: int, nlon: int, name: str) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        return np.full((nlsoil, nlat, nlon), float(arr), dtype=np.float64)
    if arr.ndim == 1 and arr.shape == (nlsoil,):
        return np.broadcast_to(arr[:, None, None], (nlsoil, nlat, nlon)).copy()
    if arr.shape == (nlat, nlon):
        return np.broadcast_to(arr[None, :, :], (nlsoil, nlat, nlon)).copy()
    if arr.shape == (nlsoil, nlat, nlon):
        return arr.copy()
    raise ValueError(
        f"{name} must be scalar, ({nlsoil},), ({nlat}, {nlon}), or ({nlsoil}, {nlat}, {nlon}) (got {arr.shape})"
    )


def default_soil_dz(nlsoil: int) -> np.ndarray:
    """Geometric subsurface layer thicknesses [m] resolving diurnal to seasonal skin depths."""
    if nlsoil == 1:
        return np.array([1.0], dtype=np.float64)
    return 0.05 * (3.0 ** np.arange(nlsoil, dtype=np.float64))


def init_slim(
    resolution: str = "T21",
    nlev: int = 10,
    *,
    grid: Optional[GridConfig] = None,
    dt: Optional[float] = None,
    sigmah: Optional[Tuple[float, ...]] = None,
    nlsoil: int = 5,
    planet: Optional[PlanetParams] = None,
    orbit: Optional[OrbitParams] = None,
    physics: Optional[PhysicsParams] = None,
    orography: Any = 0.0,
    albedo: Any = 0.25,
    emissivity: Any = 1.0,
    z0: Any = 0.01,
    soil_cap: Any = 2.0e6,
    soil_cond: Any = 1.0,
    soil_dz: Optional[Any] = None,
    t_init: Optional[Any] = None,
    ts_init: Optional[Any] = None,
    tracers: Optional[Any] = None,
    kick: float = 1.0e-4,
    seed: int = 42,
    hydrostatic_ps: bool = False,
    warmup: bool = True,
    nkits: int = 3,
    **dycore_kwargs,
) -> Tuple[SlimConsts, SlimState]:
    """Initialize standalone ``(SlimConsts, SlimState)`` directly from Python/NumPy inputs."""
    cfg = (
        grid
        if grid is not None
        else GridConfig.from_resolution(resolution, nlev=nlev, dt=dt, sigmah=sigmah, nlsoil=nlsoil)
    )
    pl = make_planet() if planet is None else planet
    orb = make_orbit() if orbit is None else orbit
    ph = make_physics(t_scale=float(pl.t_ref)) if physics is None else physics

    nlat, nlon, nls = cfg.nlat, cfg.nlon, cfg.nlsoil
    oro_arr = _broadcast_2d(orography, nlat, nlon, "orography")
    alb_arr = _broadcast_2d(albedo, nlat, nlon, "albedo")
    emi_arr = _broadcast_2d(emissivity, nlat, nlon, "emissivity")
    z0_arr = _broadcast_2d(z0, nlat, nlon, "z0")
    cap_arr = _broadcast_soil(soil_cap, nls, nlat, nlon, "soil_cap")
    cond_arr = _broadcast_soil(soil_cond, nls, nlat, nlon, "soil_cond")
    dz_arr = default_soil_dz(nls) if soil_dz is None else np.asarray(soil_dz, dtype=np.float64)
    if dz_arr.shape != (nls,):
        raise ValueError(f"soil_dz must have shape ({nls},) (got {dz_arr.shape})")

    _j = lambda x: jnp.asarray(x, dtype=jnp.float64)
    static = StaticFields(
        orography=_j(oro_arr), albedo=_j(alb_arr), emissivity=_j(emi_arr),
        z0=_j(z0_arr), soil_cap=_j(cap_arr), soil_cond=_j(cond_arr), soil_dz=_j(dz_arr),
    )

    dy = build_dycore_consts(cfg, pl, oro_arr, **dycore_kwargs)
    tp_geom = (
        init_tpcore_geometry(
            nlat, nlon, cfg.nlev,
            np.asarray(dy.sid), np.asarray(dy.dsigma), cfg.dt, float(pl.radius), umax=50.0,
        )
        if cfg.nlev >= 6
        else None
    )
    consts = SlimConsts(cfg=cfg, planet=pl, orbit=orb, physics=ph, static=static, dycore=dy, tpcore=tp_geom)

    dyn = init_dyn_state(cfg, pl, dy, t_init=t_init, kick=kick, seed=seed, hydrostatic_ps=hydrostatic_ps)
    ts0 = _broadcast_2d(float(pl.t_ref) if ts_init is None else ts_init, nlat, nlon, "ts_init")
    t_sub0 = np.broadcast_to(ts0[None, :, :], (nls, nlat, nlon)).copy()
    sfc = SurfaceState(ts=_j(ts0), t_sub=_j(t_sub0))

    tr_j = None
    if tracers is not None:
        tr_arr = np.asarray(tracers, dtype=np.float64)
        if tr_arr.ndim != 4 or tr_arr.shape[1:] != (cfg.nlev, nlat, nlon):
            raise ValueError(
                f"tracers must have shape (n_tracers, {cfg.nlev}, {nlat}, {nlon}) (got {tr_arr.shape})"
            )
        tr_j = _j(tr_arr)

    state = SlimState(
        step=jnp.int32(0), time=jnp.asarray(0.0, dtype=jnp.float64),
        dyn=dyn, sfc=sfc, tracers=tr_j,
    )
    if warmup and nkits > 0:
        state = cold_start_warmup(state, consts, nkits=nkits)
    return consts, state


def cold_start_warmup(
    state: Any,
    consts: SlimConsts,
    *,
    nkits: int = 3,
    step_fn: Callable = slim_step,
) -> Any:
    """Run ``nkits`` halved-timestep startup substeps to separate leapfrog time levels cleanly."""
    if nkits <= 0:
        return state
    cfg = consts.cfg
    dy = consts.dycore
    base_dt = float(dy.dt)
    base_delt = float(dy.delt)
    accepts_ra = "ra_filter" in inspect.signature(step_fn).parameters

    cur = state
    for k in range(nkits, 0, -1):
        scale = 1.0 / float(1 << k)
        dt_k = base_dt * scale
        delt_k = base_delt * scale
        bm1_k = jnp.asarray(
            build_helmholtz_inverse(
                cfg.nlev, cfg.ntru, delt_k,
                np.asarray(dy.t0), np.asarray(dy.dsigma),
                np.asarray(dy.g_mat), np.asarray(dy.tau_mat),
            ),
            dtype=jnp.float64,
        )
        dy_k = dy._replace(
            bm1=bm1_k,
            dt=jnp.asarray(dt_k, dtype=jnp.float64),
            dt2=jnp.asarray(2.0 * dt_k, dtype=jnp.float64),
            delt=jnp.asarray(delt_k, dtype=jnp.float64),
            delt2=jnp.asarray(2.0 * delt_k, dtype=jnp.float64),
        )
        c_k = replace(consts, dycore=dy_k)
        out = step_fn(cur, c_k, ra_filter=False) if accepts_ra else step_fn(cur, c_k)
        cur = out[0] if isinstance(out, tuple) else out
    return cur


# =============================================================================
# 3. Generic Device-Resident Runners & Spatial Averages
# =============================================================================

@partial(jax.jit, static_argnames=("n_steps", "step_fn"))
def integrate(
    state: Any,
    consts: Any,
    n_steps: int,
    *,
    step_fn: Callable = slim_step,
) -> Any:
    """Device-resident multi-step ``lax.scan`` integrator for ``slim_step`` or any custom ``step_fn``."""
    def _body(s, _):
        out = step_fn(s, consts)
        s_next = out[0] if isinstance(out, tuple) else out
        return s_next, None

    final_state, _ = lax.scan(_body, state, None, length=n_steps)
    return final_state


@partial(jax.jit, static_argnames=("n_steps", "step_fn", "diag_fn"))
def run_mean(
    state: Any,
    consts: Any,
    n_steps: int,
    *,
    step_fn: Callable = slim_step,
    diag_fn: Optional[Callable] = None,
) -> Tuple[Any, Any]:
    """Run ``n_steps`` on device and accumulate time-mean diagnostics in O(1) memory.

    Works automatically for any ``step_fn(state, consts) -> (next_state, diag_pytree)``
    and optional ``diag_fn(next_state, diag) -> custom_diag_pytree``.
    """
    state_spec, diag_spec = jax.eval_shape(step_fn, state, consts)
    if diag_fn is not None:
        diag_spec = jax.eval_shape(diag_fn, state_spec, diag_spec)
    init_acc = jax.tree.map(lambda x: jnp.zeros(x.shape, dtype=jnp.float64), diag_spec)

    def _body(carry, _):
        s, acc = carry
        s_next, diag = step_fn(s, consts)
        vals = diag if diag_fn is None else diag_fn(s_next, diag)
        new_acc = jax.tree.map(lambda a, v: a + v, acc, vals)
        return (s_next, new_acc), None

    (final_state, total_acc), _ = lax.scan(_body, (state, init_acc), None, length=n_steps)
    inv_n = 1.0 / float(n_steps)
    means = jax.tree.map(lambda a: a * inv_n, total_acc)
    return final_state, means


def zonal_mean(field: Any) -> np.ndarray:
    """Zonal mean over the trailing longitude axis ``(..., lat, lon) -> (..., lat)``."""
    return np.mean(np.asarray(field, dtype=np.float64), axis=-1)


def global_mean(field: Any, gwd: Any) -> np.ndarray:
    """Gaussian area-weighted global mean over trailing ``(..., lat, lon) -> (...)``."""
    arr = np.asarray(field, dtype=np.float64)
    w = np.asarray(gwd, dtype=np.float64)
    w = w / np.sum(w)
    return np.tensordot(np.mean(arr, axis=-1), w, axes=([-1], [0]))
