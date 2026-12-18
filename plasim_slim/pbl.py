"""Planetary boundary layer: Louis bulk surface fluxes & semi-implicit vertical diffusion.

Operates strictly in SI units on ``(nlev, nlat, nlon)`` arrays with exact
atmosphere-surface energy conservation, parameterized mixing-length scale
temperature, and automatic ``jax.vmap`` vertical diffusion of arbitrary 3D tracers.
"""
from __future__ import annotations

from typing import Optional, Tuple
import jax
import jax.numpy as jnp
from jax import lax

from .types import GridFields, SlimConsts, SurfaceFluxes

jax.config.update("jax_enable_x64", True)

VONKARMAN = 0.4


def _safe_sqrt(x: jax.Array) -> jax.Array:
    """Gradient-safe ``sqrt(max(x, 0))`` whose derivative at ``x <= 0`` is exact ``0``."""
    pos = x > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)


def surface_fluxes(
    grid: GridFields,
    ts: jax.Array,
    consts: SlimConsts,
) -> Tuple[jax.Array, jax.Array, jax.Array, SurfaceFluxes]:
    """Bulk aerodynamic surface momentum drag and sensible heat exchange.

    Solves the bottom atmospheric layer implicitly over the leapfrog tendency
    interval ``dt2 = 2 * dt``. Sensible heat ``sh`` is positive downward into
    the surface and conserves column energy exactly with the bottom-layer ``dT``.

    Returns:
      ``(du, dv, dT, SurfaceFluxes)`` where ``du, dv, dT`` have shape ``(nlev, nlat, nlon)``.
    """
    pl = consts.planet
    ph = consts.physics
    dy = consts.dycore
    dt2 = dy.dt2
    akap = pl.r_dry / pl.cp_dry

    sig_b = dy.sigma[-1]
    dsig_b = dy.dsigma[-1]
    zfac = sig_b ** (-akap)

    u_b = grid.u[-1]
    v_b = grid.v[-1]
    T_b = grid.T[-1]
    ps = grid.ps

    t_sa = T_b * zfac
    u2 = jnp.maximum(ph.u_min * ph.u_min, u_b * u_b + v_b * v_b)
    u_mag = jnp.sqrt(u2)
    z_b = -pl.r_dry * 0.5 * (T_b + t_sa) * jnp.log(sig_b) / pl.gravity
    z_over_z0 = z_b / consts.static.z0

    ri = pl.gravity * z_b * (t_sa - ts) / (u2 * t_sa)
    cn = (VONKARMAN / jnp.log(z_over_z0 + 1.0)) ** 2

    # Louis (1979) stability functions (smoothly masked for AD safety)
    is_unst = ri <= 0.0
    denom_u = 1.0 + 3.0 * ph.vdiff_c * ph.vdiff_b * _safe_sqrt(-ri * (z_over_z0 + 1.0)) * cn
    fm_u = 1.0 - 2.0 * ph.vdiff_b * ri / denom_u
    fh_u = 1.0 - 3.0 * ph.vdiff_b * ri / denom_u

    denom_s = _safe_sqrt(jnp.maximum(1.0 + ph.vdiff_d * ri, 1.0))
    fm_s = 1.0 / (1.0 + 2.0 * ph.vdiff_b * ri / denom_s)
    fh_s = 1.0 / (1.0 + 3.0 * ph.vdiff_b * ri * denom_s)

    cm = u_mag * cn * jnp.where(is_unst, fm_u, fm_s)
    ch = u_mag * cn * jnp.where(is_unst, fh_u, fh_s)

    k1 = pl.gravity * dt2 / (pl.r_dry * dsig_b)
    k2 = dsig_b / (pl.gravity * dt2)

    # Implicit momentum drag + frictional kinetic-energy heating
    km = k1 * cm / ts
    u_new = u_b / (1.0 + km)
    v_new = v_b / (1.0 + km)
    du_bot = (u_new - u_b) / dt2
    dv_bot = (v_new - v_b) / dt2
    dT_ke = -(u_new * u_new - u_b * u_b + v_new * v_new - v_b * v_b) * 0.5 / (dt2 * pl.cp_dry)

    taux = ps * k2 * km * u_new
    tauy = ps * k2 * km * v_new
    tau_mag = _safe_sqrt(taux * taux + tauy * tauy)
    ustar = _safe_sqrt(tau_mag * pl.r_dry * ts / ps)

    # Implicit sensible heat exchange (exact energy conservation with surface sh)
    kh = k1 * ch / ts
    T_new = (T_b + kh * ts) / (1.0 + kh * zfac)
    dT_sh = (T_new - T_b) / dt2
    sh = ps * k2 * kh * pl.cp_dry * (T_new * zfac - ts)

    # Place bottom-level tendencies without scatter
    nlev = grid.T.shape[0]
    is_bot = (jnp.arange(nlev) == (nlev - 1))[:, None, None]
    du = jnp.where(is_bot, du_bot[None, :, :], 0.0)
    dv = jnp.where(is_bot, dv_bot[None, :, :], 0.0)
    dT = jnp.where(is_bot, (dT_sh + dT_ke)[None, :, :], 0.0)

    return du, dv, dT, SurfaceFluxes(sh=sh, taux=taux, tauy=tauy, ustar=ustar, ch=ch, cm=cm)


def _solve_tridiag_std(field: jax.Array, kdiff: jax.Array, dsigma: jax.Array) -> jax.Array:
    """Vectorized Thomas tridiagonal solver on ``(nlev, ...)`` arrays."""
    ds_shape = (dsigma.shape[0],) + (1,) * (field.ndim - 1)
    ds = dsigma.reshape(ds_shape)

    if field.shape[0] == 2:
        denom0 = ds[0] + kdiff[0]
        zebs0 = kdiff[0] / denom0
        f0 = ds[0] * field[0] / denom0
        f1 = (field[1] * ds[1] + kdiff[0] * f0) / (ds[1] + kdiff[0] * (1.0 - zebs0))
        return jnp.stack([f0 + zebs0 * f1, f1], axis=0)

    denom0 = ds[0] + kdiff[0]
    zebs0 = kdiff[0] / denom0
    f0 = ds[0] * field[0] / denom0

    def _fwd(carry, xs):
        zebs_p, f_p, k_p = carry
        f_c, ds_c, k_c = xs
        denom = ds_c + k_c + k_p * (1.0 - zebs_p)
        zebs_c = k_c / denom
        f_n = (f_c * ds_c + k_p * f_p) / denom
        return (zebs_c, f_n, k_c), (zebs_c, f_n)

    (zebs_l, f_l, k_l), (zebs_mid, f_mid) = lax.scan(_fwd, (zebs0, f0, kdiff[0]), (field[1:-1], ds[1:-1], kdiff[1:]))
    f_bot = (field[-1] * ds[-1] + k_l * f_l) / (ds[-1] + k_l * (1.0 - zebs_l))

    zebs_all = jnp.concatenate([zebs0[None], zebs_mid], axis=0)
    f_fwd = jnp.concatenate([f0[None], f_mid], axis=0)

    def _bwd(f_next, xs):
        zebs_k, f_k = xs
        f_sol = f_k + zebs_k * f_next
        return f_sol, f_sol

    _, f_up_rev = lax.scan(_bwd, f_bot, (zebs_all[::-1], f_fwd[::-1]))
    return jnp.concatenate([f_up_rev[::-1], f_bot[None]], axis=0)


def _solve_tridiag_temp(zt: jax.Array, kdiffh: jax.Array, dsigma: jax.Array, zskap: jax.Array) -> jax.Array:
    """Vectorized Thomas solver for potential-temperature diffusion ``(T / sigma^kappa)``."""
    ds_shape = (dsigma.shape[0],) + (1,) * (zt.ndim - 1)
    ds = dsigma.reshape(ds_shape)
    sk = zskap.reshape(ds_shape)

    if zt.shape[0] == 2:
        denom0 = ds[0] + kdiffh[0] / sk[0]
        zebs0 = kdiffh[0] / denom0
        t0 = ds[0] * zt[0] / denom0
        t1 = (zt[1] * ds[1] + (kdiffh[0] / sk[0]) * t0) / (ds[1] + (kdiffh[0] / sk[1]) * (1.0 - zebs0 / sk[0]))
        return jnp.stack([t0 + zebs0 * t1 / sk[1], t1], axis=0)

    denom0 = ds[0] + kdiffh[0] / sk[0]
    zebs0 = kdiffh[0] / denom0
    t0 = ds[0] * zt[0] / denom0

    def _fwd(carry, xs):
        zebs_p, t_p, k_p, sk_p = carry
        t_c, ds_c, k_c, sk_c = xs
        denom = ds_c + (k_c + k_p * (1.0 - zebs_p / sk_p)) / sk_c
        zebs_c = k_c / denom
        t_n = (t_c * ds_c + (k_p / sk_p) * t_p) / denom
        return (zebs_c, t_n, k_c, sk_c), (zebs_c, t_n)

    (zebs_l, t_l, k_l, sk_l), (zebs_mid, t_mid) = lax.scan(
        _fwd, (zebs0, t0, kdiffh[0], sk[0]), (zt[1:-1], ds[1:-1], kdiffh[1:], sk[1:-1])
    )
    t_bot = (zt[-1] * ds[-1] + (k_l / sk_l) * t_l) / (ds[-1] + (k_l / sk[-1]) * (1.0 - zebs_l / sk_l))

    zebs_all = jnp.concatenate([zebs0[None], zebs_mid], axis=0)
    t_fwd = jnp.concatenate([t0[None], t_mid], axis=0)

    def _bwd(t_next, xs):
        zebs_k, t_k, sk_p = xs
        t_sol = t_k + zebs_k * t_next / sk_p
        return t_sol, t_sol

    _, t_up_rev = lax.scan(_bwd, t_bot, (zebs_all[::-1], t_fwd[::-1], sk[1:][::-1]))
    return jnp.concatenate([t_up_rev[::-1], t_bot[None]], axis=0)


def vertical_diffusion(
    grid: GridFields,
    tracers: Optional[jax.Array],
    du: jax.Array,
    dv: jax.Array,
    dT: jax.Array,
    consts: SlimConsts,
) -> Tuple[jax.Array, jax.Array, jax.Array, Optional[jax.Array]]:
    """ECHAM/PlaSim semi-implicit vertical turbulent diffusion for ``u, v, T`` and ``tracers``.

    Accumulates onto incoming ``(du, dv, dT)`` over ``dt2`` (leapfrog atmospheric
    interval) and diffuses ``tracers`` directly over physical ``dt`` via ``jax.vmap``.
    """
    pl = consts.planet
    ph = consts.physics
    dy = consts.dycore
    dt2 = dy.dt2
    akap = pl.r_dry / pl.cp_dry

    sigma, sigmah, dsigma = dy.sigma, dy.sigmah, dy.dsigma
    zskap = sigma ** akap
    zskaph = sigmah[:-1] ** akap

    # Updated atmospheric state including incoming surface/other tendencies
    zt = grid.T + dT * dt2
    zu = grid.u + du * dt2
    zv = grid.v + dv * dt2
    zabsu = _safe_sqrt(zu * zu + zv * zv)

    # Interface heights & Blackadar mixing lengths using parameterized t_scale
    zlamh = ph.vdiff_lamm * jnp.sqrt(1.5 * ph.vdiff_d)
    sig_u, sig_l = sigma[:-1], sigma[1:]
    sigh_m = sigmah[:-1]
    zzlev = -pl.r_dry * ph.t_scale * jnp.log(sigh_m) / pl.gravity
    zdz = pl.r_dry * ph.t_scale * jnp.log(sig_l / sig_u) / pl.gravity
    zmixh = zlamh * VONKARMAN * zzlev / (zlamh + VONKARMAN * zzlev)
    zmixm = ph.vdiff_lamm * VONKARMAN * zzlev / (ph.vdiff_lamm + VONKARMAN * zzlev)
    zmixh2 = (zmixh * zmixh)[:, None, None]
    zmixm2 = (zmixm * zmixm)[:, None, None]

    zrdsig = (1.0 / (sig_l - sig_u))[:, None, None]
    zkonst3 = ((pl.gravity / pl.r_dry) ** 3) * dt2
    zfac = (zkonst3 * (sigh_m ** 3))[:, None, None] * zrdsig
    ratio = jnp.maximum((zzlev + zdz) / zzlev, 1.0e-12)
    zzkfac = _safe_sqrt((((ratio ** (1.0 / 3.0) - 1.0) / zdz) ** 3) / zzlev)[:, None, None]

    dsig_u = dsigma[:-1, None, None]
    dsig_l = dsigma[1:, None, None]
    zrthl = (dsig_l + dsig_u) / (zt[:-1] * dsig_l + zt[1:] * dsig_u)
    zdvds = jnp.maximum(ph.u_min, jnp.abs(zabsu[:-1] - zabsu[1:])) * zrdsig
    zdthds = (zt[:-1] / zskap[:-1, None, None] - zt[1:] / zskap[1:, None, None]) * zrdsig
    zri = (zskaph[:, None, None] * pl.r_dry * zdthds) / (sigh_m[:, None, None] * zdvds * zdvds)

    is_unst = zri <= 0.0
    sqrt_neg_ri = _safe_sqrt(-zri)
    fh_u = 1.0 - 3.0 * ph.vdiff_b * zri / (1.0 + 3.0 * ph.vdiff_c * ph.vdiff_b * sqrt_neg_ri * zzkfac * zmixh2)
    fm_u = 1.0 - 2.0 * ph.vdiff_b * zri / (1.0 + 3.0 * ph.vdiff_c * ph.vdiff_b * sqrt_neg_ri * zzkfac * zmixm2)

    denom_s = _safe_sqrt(jnp.maximum(1.0 + ph.vdiff_d * zri, 1.0))
    fh_s = 1.0 / (1.0 + 3.0 * ph.vdiff_b * zri * denom_s)
    fm_s = 1.0 / (1.0 + 2.0 * ph.vdiff_b * zri / denom_s)

    zrifh = jnp.where(is_unst, fh_u, fh_s)
    zrifm = jnp.where(is_unst, fm_u, fm_s)

    zrthl3 = zrthl * zrthl * zrthl
    zkdiffh = zfac * zmixh2 * zrifh * zdvds * zrthl3
    zkdiffm = zfac * zmixm2 * zrifm * zdvds * zrthl3

    # Momentum diffusion + KE dissipation heating
    zun = _solve_tridiag_std(zu, zkdiffm, dsigma)
    zvn = _solve_tridiag_std(zv, zkdiffm, dsigma)
    zke = 0.5 * (zu * zu + zv * zv)
    zken = _solve_tridiag_std(zke, zkdiffm, dsigma)
    dT_ke = -(((zun * zun - zu * zu + zvn * zvn - zv * zv) - (zken - zke)) * 0.5) / (dt2 * pl.cp_dry)

    # Potential-temperature diffusion
    ztn = _solve_tridiag_temp(zt, zkdiffh * zskaph[:, None, None], dsigma, zskap)

    # Single-level tracer diffusion uses physical dt = 0.5 * dt2
    if tracers is not None:
        tracers_next = jax.vmap(lambda q: _solve_tridiag_std(q, 0.5 * zkdiffh, dsigma))(tracers)
    else:
        tracers_next = None

    return (
        du + (zun - zu) / dt2,
        dv + (zvn - zv) / dt2,
        dT + dT_ke + (ztn - zt) / dt2,
        tracers_next,
    )
