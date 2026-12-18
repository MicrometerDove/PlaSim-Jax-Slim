"""Spectral primitive-equation dynamical core for thin hydrostatic atmospheres.

Implements the Hoskins-Simmons (1975) semi-implicit spectral dynamical core on
a Gaussian grid with sigma vertical coordinates, pre-packed zero-scatter
Legendre transforms, batched FFTs, implicit hyperdiffusion, upper sponge drag,
and kinetic energy dissipation heating.

Public two-stage timestep API (physical SI units, ``(nlev, nlat, nlon)``):
  1. ``dycore_advance(dyn, consts) -> (dyn_mid, grid0, grid1)``
  2. ``dycore_finalize(dyn_mid, grid1, du, dv, dT, consts, dps=None) -> dyn_next``
"""
from __future__ import annotations

import math
from typing import Optional, Tuple
import numpy as np
import jax
import jax.numpy as jnp

from .types import (
    DycoreConsts,
    DynState,
    GridConfig,
    GridFields,
    LegendrePack,
    PlanetParams,
    SlimConsts,
)

jax.config.update("jax_enable_x64", True)

SQRT_8_OVER_3 = math.sqrt(8.0 / 3.0)  # Planetary vorticity P_1^0 normalization (2 / sqrt(3/2))


# =============================================================================
# 1. Gaussian Quadrature & Associated Legendre Polynomials
# =============================================================================

def _ql(k: int, p: float) -> float:
    z0 = math.acos(p)
    z1 = 1.0
    z2 = 0.0
    z3 = 0.0
    for j in range(k, -1, -2):
        z3 = z1 * math.cos(z0 * j)
        z2 += z3
        z4 = (k - j + 1) * (k + j) * 0.5
        if z4 + (j - 1) != 0.0:
            z1 = z1 * z4 / (z4 + (j - 1))
    if k % 2 == 0:
        z2 -= 0.5 * z3
    z0_n = math.sqrt(2.0)
    for j in range(1, k + 1):
        z0_n *= math.sqrt(1.0 - 0.25 / (j * j))
    return z0_n * z2


def _qld(k: int, p: float) -> float:
    z = p * _ql(k, p) - math.sqrt((2.0 * k + 1.0) / (2.0 * k - 1.0)) * _ql(k - 1, p)
    return (p * p - 1.0) / (k * z)


def gaussian_grid(nlat: int) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Gaussian abscissas ``sid = sin(lat)`` (North -> South) and weights ``gwd`` (sum = 2)."""
    pz0 = np.zeros(nlat, dtype=np.float64)
    pzw = np.zeros(nlat, dtype=np.float64)
    z0 = math.pi / (2 * nlat + 1)
    z1 = 1.0 / (nlat * nlat * 8)
    z4 = 2.0 / (nlat * nlat)

    for jlat in range(1, nlat // 2 + 1):
        z2 = z0 * (2 * jlat - 0.5)
        z2 = math.cos(z2 + z1 / math.tan(z2))
        for _ in range(50):
            z3 = _ql(nlat, z2) * _qld(nlat, z2)
            z2 -= z3
            if abs(z3) < 1.0e-16:
                break
        z5 = _ql(nlat - 1, z2) / math.sqrt(nlat - 0.5)
        pz0[jlat - 1] = z2
        pzw[jlat - 1] = z4 * (1.0 - z2 * z2) / (z5 * z5)
        pz0[nlat - jlat] = -z2
        pzw[nlat - jlat] = pzw[jlat - 1]
    return pz0, pzw


def legendre_matrices(
    nlat: int, ntru: int, sid: np.ndarray, gwd: np.ndarray
) -> Tuple[np.ndarray, ...]:
    """Compute the 8 spectral-transform associated Legendre matrices ``(nlat, ncsp)``."""
    ncsp = (ntru + 1) * (ntru + 2) // 2
    qi = np.zeros((nlat, ncsp), dtype=np.float64)
    qj = np.zeros((nlat, ncsp), dtype=np.float64)
    qc = np.zeros((nlat, ncsp), dtype=np.float64)
    qe = np.zeros((nlat, ncsp), dtype=np.float64)
    qm = np.zeros((nlat, ncsp), dtype=np.float64)
    qq = np.zeros((nlat, ncsp), dtype=np.float64)
    qu = np.zeros((nlat, ncsp), dtype=np.float64)
    qv = np.zeros((nlat, ncsp), dtype=np.float64)

    for jlat in range(nlat):
        zgwd = float(gwd[jlat])
        zsin = float(sid[jlat])
        zcsq = 1.0 - zsin * zsin
        zgwdcsq = zgwd / zcsq

        zpli = np.zeros(ncsp, dtype=np.float64)
        zpld = np.zeros(ncsp, dtype=np.float64)

        f1m = math.sqrt(1.5)
        zpli[0] = math.sqrt(0.5)
        zpli[1] = f1m * zsin
        zpld[0] = 0.0
        lm = 1

        for m in range(0, ntru + 1):
            if m > 0:
                lm += 1
                f2m = -f1m * math.sqrt(zcsq / (m + m))
                f1m = f2m * math.sqrt(m + m + 3.0)
                zpli[lm] = f2m
                if lm < ncsp - 1:
                    lm += 1
                    zpli[lm] = f1m * zsin
                    zpld[lm - 1] = -m * f2m * zsin

            amsq = float(m * m)
            for n in range(m + 2, ntru + 1):
                lm += 1
                nm1 = float(n - 1)
                z1 = math.sqrt((nm1 * nm1 - amsq) / (4.0 * nm1 * nm1 - 1.0))
                z2 = zsin * zpli[lm - 1] - z1 * zpli[lm - 2]
                zpli[lm] = z2 * math.sqrt((4.0 * n * n - 1.0) / (n * n - amsq))
                zpld[lm - 1] = (1 - n) * z2 + n * z1 * zpli[lm - 2]

            if lm < ncsp - 1:
                z3 = math.sqrt((ntru * ntru - amsq) / (4.0 * ntru * ntru - 1.0))
                zpld[lm] = -ntru * zsin * zpli[lm] + (2 * ntru + 1) * zpli[lm - 1] * z3
            else:
                zpld[lm] = -ntru * zsin * zpli[lm]

        idx = 0
        for m in range(0, ntru + 1):
            for n in range(m, ntru + 1):
                znn1 = (1.0 / (n * (n + 1))) if n > 0 else 0.0
                p = zpli[idx]
                q = zpld[idx]
                qi[jlat, idx] = p
                qj[jlat, idx] = q
                qc[jlat, idx] = p * zgwd
                qu[jlat, idx] = p * znn1 * m
                qv[jlat, idx] = q * znn1
                qe[jlat, idx] = q * zgwdcsq
                qq[jlat, idx] = p * zgwdcsq * n * (n + 1) * 0.5
                qm[jlat, idx] = p * zgwdcsq * m
                idx += 1

    return qi, qj, qc, qe, qm, qq, qu, qv


def build_legendre_pack(
    qi, qj, qu, qv, qc, qe, qm, qq, nlat: int, nlon: int, ntru: int
) -> LegendrePack:
    """Pre-pack triangular Legendre tensors for zero-scatter batched einsums."""
    ntp1 = ntru + 1
    ncsp = ntp1 * (ntru + 2) // 2
    nh = nlat // 2
    m_np, n_np = np.triu_indices(ntp1)
    tri_idx_np = np.zeros((ntp1, ntp1), dtype=np.int32)
    tri_mask_np = np.zeros((ntp1, ntp1), dtype=bool)
    tri_idx_np[m_np, n_np] = np.arange(ncsp, dtype=np.int32)
    tri_mask_np[m_np, n_np] = True
    sym_np = ((np.arange(ntp1)[:, None] + np.arange(ntp1)[None, :]) % 2) == 0

    def _pack_full(q):
        arr = np.zeros((nlat, ntp1, ntp1), dtype=np.float64)
        arr[:, m_np, n_np] = np.asarray(q, dtype=np.float64)
        return jnp.asarray(arr, dtype=jnp.float64)

    def _pack_half(q):
        arr = np.zeros((nh, ntp1, ntp1), dtype=np.float64)
        arr[:, m_np, n_np] = np.asarray(q, dtype=np.float64)[:nh, :]
        return jnp.asarray(arr, dtype=jnp.float64)

    return LegendrePack(
        qi_mn=_pack_full(qi),
        qj_mn=_pack_full(qj),
        qu_mn=_pack_full(qu),
        qv_mn=_pack_full(qv),
        qc_mn=_pack_half(qc),
        qe_mn=_pack_half(qe),
        qm_mn=_pack_half(qm),
        qq_mn=_pack_half(qq),
        tri_idx=jnp.asarray(tri_idx_np),
        tri_mask=jnp.asarray(tri_mask_np),
        m_idx=jnp.asarray(m_np, dtype=jnp.int32),
        n_idx=jnp.asarray(n_np, dtype=jnp.int32),
        sym_mn=jnp.asarray(sym_np),
        m_vals=jnp.arange(nlon // 2, dtype=jnp.float64)[None, :],
    )


# =============================================================================
# 2. Semi-Implicit Vertical Matrices & Dycore Initialization
# =============================================================================

def semi_implicit_matrices(
    sigmah: np.ndarray,
    dsigma: np.ndarray,
    rdsig: np.ndarray,
    t0: np.ndarray,
    akap: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute Hoskins-Simmons vertical coupling matrices ``(tkp, t01s2, c_mat, g_mat, tau_mat)``."""
    nlev = len(sigmah)
    tkp = akap * t0
    t01s2 = np.zeros(nlev, dtype=np.float64)
    t01s2[:-1] = t0[1:] - t0[:-1]

    zalp = np.zeros(nlev, dtype=np.float64)
    zalp[1:] = np.log(sigmah[1:]) - np.log(sigmah[:-1])

    g_f = np.zeros((nlev, nlev), dtype=np.float64)
    g_f[0, 0] = 1.0
    for k in range(1, nlev):
        g_f[k, k] = 1.0 - zalp[k] * sigmah[k - 1] / dsigma[k]
        g_f[k, :k] = zalp[k]

    c_f = np.zeros((nlev, nlev), dtype=np.float64)
    for k in range(nlev):
        c_f[k, :] = g_f[:, k] * (dsigma[k] / dsigma[:])

    tau_f = np.zeros((nlev, nlev), dtype=np.float64)
    zt01s2 = t01s2[0]
    zsig = sigmah[0]
    tau_f[0, 0] = 0.5 * zt01s2 * (zsig - 1.0) + tkp[0]
    tau_f[1:, 0] = 0.5 * zt01s2 * dsigma[1:]

    for k in range(1, nlev):
        zttm = zt01s2
        zsigm = zsig
        zt01s2 = t01s2[k]
        zsig = sigmah[k]
        for k2 in range(nlev):
            ztm = 1.0 if k2 <= k else 0.0
            ztmm = 1.0 if k2 < k else 0.0
            ztau = zttm * (zsigm - ztmm)
            if k < nlev - 1:
                ztau += zt01s2 * (zsig - ztm)
            ztau *= rdsig[k] * dsigma[k2]
            if k2 <= k:
                ztau += tkp[k] * c_f[k2, k]
            tau_f[k2, k] = ztau

    return (
        tkp,
        t01s2,
        np.ascontiguousarray(c_f.T),
        np.ascontiguousarray(g_f.T),
        np.ascontiguousarray(tau_f.T),
    )


def build_helmholtz_inverse(
    nlev: int,
    ntru: int,
    delt: float,
    t0: np.ndarray,
    dsigma: np.ndarray,
    g_mat: np.ndarray,
    tau_mat: np.ndarray,
) -> np.ndarray:
    """Compute semi-implicit Helmholtz inverse ``bm1`` of shape ``(ntru, nlev, nlev)``."""
    g_f = np.asarray(g_mat, dtype=np.float64).T
    tau_f = np.asarray(tau_mat, dtype=np.float64).T
    t0_np = np.asarray(t0, dtype=np.float64)
    ds_np = np.asarray(dsigma, dtype=np.float64)

    base_f = (float(delt) ** 2) * (ds_np[:, None] * t0_np[None, :] + tau_f @ g_f)
    bm1 = np.empty((ntru, nlev, nlev), dtype=np.float64)
    eye = np.eye(nlev, dtype=np.float64)
    for jn in range(1, ntru + 1):
        mat_f = base_f + (1.0 / (jn * (jn + 1))) * eye
        bm1[jn - 1] = np.linalg.inv(mat_f).T
    return bm1


def _gp2sp_np(gp: np.ndarray, qc: np.ndarray, nlat: int, nlon: int, nesp: int) -> np.ndarray:
    """Forward FFT + Legendre projection for a single ``(nlat, nlon)`` array during init."""
    g2 = gp.reshape((nlat, nlon))
    c = np.fft.rfft(g2, axis=-1)[:, : nlon // 2] / float(nlon)
    ncsp = nesp // 2
    ntp1 = int(round((-1.0 + math.sqrt(1.0 + 8.0 * ncsp)) / 2.0))
    sp = np.zeros(nesp, dtype=np.float64)
    w = 0
    for m in range(ntp1):
        cm_r = c[:, m].real
        cm_i = c[:, m].imag
        for _ in range(m, ntp1):
            sp[2 * w] = float(np.dot(qc[:, w], cm_r))
            sp[2 * w + 1] = float(np.dot(qc[:, w], cm_i))
            w += 1
    return sp


def build_dycore_consts(
    cfg: GridConfig,
    planet: PlanetParams,
    orography: np.ndarray,
    *,
    pnu: float = 0.1,
    nhdiff: Optional[int] = None,
    ndel: Optional[int] = None,
    tdissd_sec: Optional[float] = None,
    tdissz_sec: Optional[float] = None,
    tdisst_sec: Optional[float] = None,
    sponge_sigma: float = 0.15,
    sponge_tau_sec: float = 20.0 * 86400.0,
    dampsp: float = 0.0,
) -> DycoreConsts:
    """Build all static dynamical-core operators for any planet, resolution, and sigma grid.

    Uses ``omega_ref = max(|omega|, sqrt(R_d * T_ref) / a)`` so the spectral
    nondimensionalization stays well-conditioned for fast rotators (matching
    PlaSim), slow rotators, non-rotating (``omega = 0``), and retrograde planets.
    """
    nlat, nlon, nlev, ntru, nesp = cfg.nlat, cfg.nlon, cfg.nlev, cfg.ntru, cfg.nesp
    radius = float(planet.radius)
    omega = float(planet.omega)
    r_dry = float(planet.r_dry)
    cp_dry = float(planet.cp_dry)
    t_ref = float(planet.t_ref)
    akap = r_dry / cp_dry

    # Well-conditioned nondimensional frequency scale (exact |omega| for fast rotators)
    omega_min = math.sqrt(r_dry * t_ref) / radius
    omega_ref = max(abs(omega), omega_min)
    cv = radius * omega_ref
    ct = cv * cv / r_dry
    plavor = (omega / omega_ref) * SQRT_8_OVER_3

    # Gaussian grid & Legendre tensors
    sid, gwd = gaussian_grid(nlat)
    lat = np.arcsin(sid)
    lon = np.arange(nlon, dtype=np.float64) * (2.0 * math.pi / float(nlon))
    csq = 1.0 - sid * sid
    cola = np.sqrt(csq)
    rcsq = np.repeat(1.0 / csq, nlon)
    qi, qj, qc, qe, qm, qq, qu, qv = legendre_matrices(nlat, ntru, sid, gwd)
    lp = build_legendre_pack(qi, qj, qu, qv, qc, qe, qm, qq, nlat, nlon, ntru)

    # Vertical sigma levels
    sigmah = np.asarray(cfg.sigmah, dtype=np.float64)
    sigma_i = np.concatenate([[0.0], sigmah])
    dsigma = np.diff(sigma_i)
    rdsig = 0.5 / dsigma
    sigma = 0.5 * (sigma_i[:-1] + sigma_i[1:])

    # Semi-implicit matrices
    t0 = np.full(nlev, t_ref / ct, dtype=np.float64)
    tkp, t01s2, c_mat, g_mat, tau_mat = semi_implicit_matrices(sigmah, dsigma, rdsig, t0, akap)
    delt = omega_ref * cfg.dt
    bm1 = build_helmholtz_inverse(nlev, ntru, delt, t0, dsigma, g_mat, tau_mat)

    # Spectral hyperdiffusion operator (resolution-scaled defaults, fully overridable)
    if ntru <= 31:
        def_nhdiff, def_ndel = min(15, max(0, ntru - 4)), 2
        def_td, def_tz, def_tt = 0.20 * 86400.0, 1.10 * 86400.0, 5.60 * 86400.0
    else:
        def_nhdiff, def_ndel = max(0, int(round(0.38 * ntru))), 4
        scale = (42.0 / float(ntru)) ** 2
        def_td, def_tz, def_tt = 0.06 * 86400.0 * scale, 0.30 * 86400.0 * scale, 0.76 * 86400.0 * scale

    nhd = def_nhdiff if nhdiff is None else int(nhdiff)
    ndl = def_ndel if ndel is None else int(ndel)
    td_s = def_td if tdissd_sec is None else float(tdissd_sec)
    tz_s = def_tz if tdissz_sec is None else float(tdissz_sec)
    tt_s = def_tt if tdisst_sec is None else float(tdisst_sec)

    zakk = 1.0 / (float(max(ntru - nhd, 1)) ** ndl)
    sak_row = np.zeros(nesp, dtype=np.float64)
    rnindex = np.zeros(nesp, dtype=np.float64)
    jr = 0
    for jm in range(ntru + 1):
        for jn in range(jm, ntru + 1):
            rnindex[jr] = float(jn)
            rnindex[jr + 1] = float(jn)
            if jn >= nhd:
                val = zakk * (float(jn - nhd) ** ndl)
                sak_row[jr] = val
                sak_row[jr + 1] = val
            jr += 2
    sakpp = np.tile(sak_row[None, :], (nlev, 1))

    def _rate(tau_s: float) -> np.ndarray:
        val = (1.0 / (tau_s * omega_ref)) if tau_s > 0.0 else 0.0
        return np.full(nlev, val, dtype=np.float64)

    # Smooth upper-atmosphere Rayleigh sponge (works cleanly for any nlev)
    tfrc = np.zeros(nlev, dtype=np.float64)
    if sponge_tau_sec > 0.0 and sponge_sigma > 0.0:
        mask = sigma < sponge_sigma
        ramp = np.where(mask, ((sponge_sigma - sigma) / sponge_sigma) ** 2, 0.0)
        tfrc = ramp / (sponge_tau_sec * omega_ref)

    # Spectral orography sop = Phi_s / cv^2
    oro_arr = np.asarray(orography, dtype=np.float64)
    if oro_arr.shape != (nlat, nlon):
        raise ValueError(f"orography must have shape {(nlat, nlon)} (got {oro_arr.shape})")
    sop = _gp2sp_np(oro_arr, qc, nlat, nlon, nesp) / (cv * cv)

    _j = lambda x: jnp.asarray(x, dtype=jnp.float64)
    return DycoreConsts(
        lat=_j(lat), lon=_j(lon), sid=_j(sid), cola=_j(cola), gwd=_j(gwd), rcsq=_j(rcsq),
        sigma=_j(sigma), sigmah=_j(sigmah), sigma_i=_j(sigma_i), dsigma=_j(dsigma), rdsig=_j(rdsig),
        t0=_j(t0), t01s2=_j(t01s2), tkp=_j(tkp),
        c_mat=_j(c_mat), g_mat=_j(g_mat), tau_mat=_j(tau_mat), bm1=_j(bm1),
        sop=_j(sop), rnindex=_j(rnindex), sakpp=_j(sakpp),
        tfrc=_j(tfrc), tdissd=_j(_rate(td_s)), tdissz=_j(_rate(tz_s)), tdisst=_j(_rate(tt_s)),
        omega_ref=_j(omega_ref), cv=_j(cv), ct=_j(ct), plavor=_j(plavor),
        dt=_j(cfg.dt), dt2=_j(2.0 * cfg.dt),
        delt=_j(delt), delt2=_j(2.0 * delt),
        pnu=_j(pnu), pnu21=_j(1.0 - 2.0 * pnu), dampsp=_j(dampsp),
        lp=lp,
    )


def init_dyn_state(
    cfg: GridConfig,
    planet: PlanetParams,
    dy: DycoreConsts,
    *,
    t_init: Optional[np.ndarray] = None,
    kick: float = 1.0e-4,
    seed: int = 42,
    hydrostatic_ps: bool = False,
) -> DynState:
    """Create a resting initial ``DynState`` with optional small baroclinic noise ``kick``."""
    nlev, nesp = cfg.nlev, cfg.nesp
    sd = np.zeros((nlev, nesp), dtype=np.float64)
    st = np.zeros((nlev, nesp), dtype=np.float64)
    sz = np.zeros((nlev, nesp), dtype=np.float64)
    sp = np.zeros((nesp,), dtype=np.float64)

    t_prof = (
        np.full(nlev, float(planet.t_ref), dtype=np.float64)
        if t_init is None
        else np.broadcast_to(np.asarray(t_init, dtype=np.float64), (nlev,)).copy()
    )
    st[:, 0] = math.sqrt(2.0) * (t_prof / float(dy.ct) - np.asarray(dy.t0))
    if nesp > 2:
        sz[:, 2] = float(dy.plavor)
    if hydrostatic_ps:
        sp = -np.asarray(dy.sop) * (float(dy.cv) ** 2) / (float(planet.r_dry) * float(t_prof[-1]))
        sp[:2] = 0.0
    if kick > 0.0 and nesp > 2 * cfg.ntp1:
        rng = np.random.default_rng(seed)
        zscale = float(kick) / math.sqrt(2.0)
        sp[2 * cfg.ntp1 :] += zscale * (rng.random(nesp - 2 * cfg.ntp1) - 0.5)

    sd_j, st_j, sz_j, sp_j = (jnp.asarray(x, dtype=jnp.float64) for x in (sd, st, sz, sp))
    return DynState(sd=sd_j, st=st_j, sz=sz_j, sp=sp_j, sdm=sd_j, stm=st_j, szm=sz_j, spm=sp_j)


# =============================================================================
# 3. Zero-Scatter Spectral <-> Grid Transforms
# =============================================================================

def _fc2gp(fc: jax.Array, cfg: GridConfig) -> jax.Array:
    is_1d = fc.ndim == 1
    arr = fc[None, :] if is_1d else fc
    nv = arr.shape[0]
    f4 = arr.reshape((nv, cfg.nlat, cfg.nlon // 2, 2))
    c = (f4[..., 0] + 1j * f4[..., 1]) * cfg.nlon
    nyq = jnp.zeros((nv, cfg.nlat, 1), dtype=c.dtype)
    gp = jnp.fft.irfft(jnp.concatenate([c, nyq], axis=-1), n=cfg.nlon, axis=-1)
    out = gp.reshape((nv, cfg.nhor))
    return out[0] if is_1d else out


def _gp2fc(gp: jax.Array, cfg: GridConfig) -> jax.Array:
    is_1d = gp.ndim == 1
    arr = gp[None, :] if is_1d else gp
    nv = arr.shape[0]
    g3 = arr.reshape((nv, cfg.nlat, cfg.nlon))
    c = jnp.fft.rfft(g3, axis=-1)[..., : cfg.nlon // 2] / cfg.nlon
    f4 = jnp.stack([c.real, c.imag], axis=-1)
    out = f4.reshape((nv, cfg.nhor))
    return out[0] if is_1d else out


def _unpack_sp(sp: jax.Array, lp: LegendrePack, cfg: GridConfig) -> jax.Array:
    nv = sp.shape[0]
    sp_c = sp.reshape((nv, cfg.ncsp, 2))
    gathered = sp_c[:, lp.tri_idx, :]
    return jnp.where(lp.tri_mask[None, :, :, None], gathered, 0.0)


def _sp2fc(q_mn: jax.Array, sp: jax.Array, lp: LegendrePack, cfg: GridConfig) -> jax.Array:
    nv = sp.shape[0]
    sp_mn = _unpack_sp(sp, lp, cfg)
    fc_tp = jnp.einsum("lmn,vmnc->vlmc", q_mn, sp_mn)
    pad = jnp.zeros((nv, cfg.nlat, cfg.nlon // 2 - cfg.ntp1, 2), dtype=sp.dtype)
    return jnp.concatenate([fc_tp, pad], axis=2).reshape((nv, cfg.nhor))


def _dv2uv(pd: jax.Array, pz: jax.Array, lp: LegendrePack, plavor: jax.Array, cfg: GridConfig):
    nv = pd.shape[0]
    d_mn = _unpack_sp(pd, lp, cfg)
    z_mn = _unpack_sp(pz, lp, cfg)
    plav_mask = (jnp.arange(cfg.ntp1)[:, None] == 0) & (jnp.arange(cfg.ntp1)[None, :] == 1)
    z_mn_r = jnp.where(plav_mask[None, :, :], z_mn[..., 0] - plavor, z_mn[..., 0])
    z_mn_i = z_mn[..., 1]

    pu0 = jnp.einsum("lmn,vmn->vlm", lp.qv_mn, z_mn_r) + jnp.einsum("lmn,vmn->vlm", lp.qu_mn, d_mn[..., 1])
    pu1 = jnp.einsum("lmn,vmn->vlm", lp.qv_mn, z_mn_i) - jnp.einsum("lmn,vmn->vlm", lp.qu_mn, d_mn[..., 0])
    pv0 = jnp.einsum("lmn,vmn->vlm", lp.qu_mn, z_mn_i) - jnp.einsum("lmn,vmn->vlm", lp.qv_mn, d_mn[..., 0])
    pv1 = -jnp.einsum("lmn,vmn->vlm", lp.qu_mn, z_mn_r) - jnp.einsum("lmn,vmn->vlm", lp.qv_mn, d_mn[..., 1])

    pad = jnp.zeros((nv, cfg.nlat, cfg.nlon // 2 - cfg.ntp1, 2), dtype=pd.dtype)
    pu_full = jnp.concatenate([jnp.stack([pu0, pu1], axis=-1), pad], axis=2).reshape((nv, cfg.nhor))
    pv_full = jnp.concatenate([jnp.stack([pv0, pv1], axis=-1), pad], axis=2).reshape((nv, cfg.nhor))
    return pu_full, pv_full


def _ns_pair(fc: jax.Array, cfg: GridConfig):
    nv = fc.shape[0]
    nh = cfg.nlat // 2
    f4 = fc.reshape((nv, cfg.nlat, cfg.nlon // 2, 2))[:, :, : cfg.ntp1, :]
    fn = f4[:, :nh, :, :]
    fs = f4[:, cfg.nlat - 1 : cfg.nlat - 1 - nh : -1, :, :]
    return fn + fs, fn - fs


def _fc2sp(fc: jax.Array, lp: LegendrePack, cfg: GridConfig) -> jax.Array:
    nv = fc.shape[0]
    fp, fm = _ns_pair(fc, cfg)
    sp_p = jnp.einsum("lmn,vlmc->vmnc", lp.qc_mn, fp)
    sp_m = jnp.einsum("lmn,vlmc->vmnc", lp.qc_mn, fm)
    sp_mn = jnp.where(lp.sym_mn[None, :, :, None], sp_p, sp_m)
    return sp_mn[:, lp.m_idx, lp.n_idx, :].reshape((nv, cfg.nesp))


def _uv2dv(pu: jax.Array, pv: jax.Array, lp: LegendrePack, cfg: GridConfig):
    nv = pu.shape[0]
    u_p, u_m = _ns_pair(pu, cfg)
    v_p, v_m = _ns_pair(pv, cfg)
    pz_s0 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, u_m[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, v_p[..., 1])
    pz_s1 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, u_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, v_p[..., 0])
    pd_s0 = -jnp.einsum("lmn,vlm->vmn", lp.qe_mn, v_m[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, u_p[..., 1])
    pd_s1 = -jnp.einsum("lmn,vlm->vmn", lp.qe_mn, v_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, u_p[..., 0])
    pz_a0 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, u_p[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, v_m[..., 1])
    pz_a1 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, u_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, v_m[..., 0])
    pd_a0 = -jnp.einsum("lmn,vlm->vmn", lp.qe_mn, v_p[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, u_m[..., 1])
    pd_a1 = -jnp.einsum("lmn,vlm->vmn", lp.qe_mn, v_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, u_m[..., 0])
    pz_mn = jnp.where(lp.sym_mn[None, :, :, None], jnp.stack([pz_s0, pz_s1], axis=-1), jnp.stack([pz_a0, pz_a1], axis=-1))
    pd_mn = jnp.where(lp.sym_mn[None, :, :, None], jnp.stack([pd_s0, pd_s1], axis=-1), jnp.stack([pd_a0, pd_a1], axis=-1))
    return (
        pd_mn[:, lp.m_idx, lp.n_idx, :].reshape((nv, cfg.nesp)),
        pz_mn[:, lp.m_idx, lp.n_idx, :].reshape((nv, cfg.nesp)),
    )


def _mktend(tn, fu, fv, ke, ut, vt, lp: LegendrePack, cfg: GridConfig):
    nv = tn.shape[0]
    tn_p, tn_m = _ns_pair(tn, cfg)
    fu_p, fu_m = _ns_pair(fu, cfg)
    fv_p, fv_m = _ns_pair(fv, cfg)
    ke_p, ke_m = _ns_pair(ke, cfg)
    ut_p, ut_m = _ns_pair(ut, cfg)
    vt_p, vt_m = _ns_pair(vt, cfg)
    ds0 = jnp.einsum("lmn,vlm->vmn", lp.qq_mn, ke_p[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fv_m[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fu_p[..., 1])
    ds1 = jnp.einsum("lmn,vlm->vmn", lp.qq_mn, ke_p[..., 1]) - jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fv_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fu_p[..., 0])
    ts0 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, vt_m[..., 0]) + jnp.einsum("lmn,vlm->vmn", lp.qc_mn, tn_p[..., 0]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, ut_p[..., 1])
    ts1 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, vt_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qc_mn, tn_p[..., 1]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, ut_p[..., 0])
    zs0 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fu_m[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fv_p[..., 1])
    zs1 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fu_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fv_p[..., 0])
    da0 = jnp.einsum("lmn,vlm->vmn", lp.qq_mn, ke_m[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fv_p[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fu_m[..., 1])
    da1 = jnp.einsum("lmn,vlm->vmn", lp.qq_mn, ke_m[..., 1]) - jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fv_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fu_m[..., 0])
    ta0 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, vt_p[..., 0]) + jnp.einsum("lmn,vlm->vmn", lp.qc_mn, tn_m[..., 0]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, ut_m[..., 1])
    ta1 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, vt_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qc_mn, tn_m[..., 1]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, ut_m[..., 0])
    za0 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fu_p[..., 0]) - jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fv_m[..., 1])
    za1 = jnp.einsum("lmn,vlm->vmn", lp.qe_mn, fu_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", lp.qm_mn, fv_m[..., 0])
    d_mn = jnp.where(lp.sym_mn[None, :, :, None], jnp.stack([ds0, ds1], axis=-1), jnp.stack([da0, da1], axis=-1))
    t_mn = jnp.where(lp.sym_mn[None, :, :, None], jnp.stack([ts0, ts1], axis=-1), jnp.stack([ta0, ta1], axis=-1))
    z_mn = jnp.where(lp.sym_mn[None, :, :, None], jnp.stack([zs0, zs1], axis=-1), jnp.stack([za0, za1], axis=-1))
    return (
        d_mn[:, lp.m_idx, lp.n_idx, :].reshape((nv, cfg.nesp)),
        t_mn[:, lp.m_idx, lp.n_idx, :].reshape((nv, cfg.nesp)),
        z_mn[:, lp.m_idx, lp.n_idx, :].reshape((nv, cfg.nesp)),
    )


def grid_to_spectral(field: jax.Array, consts: SlimConsts) -> jax.Array:
    """Transform a 2D ``(nlat, nlon)`` or 3D ``(nv, nlat, nlon)`` grid field to spectral space."""
    cfg = consts.cfg
    is_2d = field.ndim == 2
    flat = field.reshape((1, cfg.nhor)) if is_2d else field.reshape((field.shape[0], cfg.nhor))
    sp = _fc2sp(_gp2fc(flat, cfg), consts.dycore.lp, cfg)
    return sp[0] if is_2d else sp


def spectral_to_grid_scalar(sp: jax.Array, consts: SlimConsts) -> jax.Array:
    """Transform a 1D ``(nesp,)`` or 2D ``(nv, nesp)`` spectral field to ``(nlat, nlon)`` / ``(nv, nlat, nlon)``."""
    cfg = consts.cfg
    is_1d = sp.ndim == 1
    sp_in = sp[None, :] if is_1d else sp
    gp = _fc2gp(_sp2fc(consts.dycore.lp.qi_mn, sp_in, consts.dycore.lp, cfg), cfg)
    return gp[0].reshape((cfg.nlat, cfg.nlon)) if is_1d else gp.reshape((sp.shape[0], cfg.nlat, cfg.nlon))


def spectral_to_grid(dyn: DynState, consts: SlimConsts) -> GridFields:
    """Decode ``DynState`` to physical SI ``GridFields`` (with zero ``omega_p``)."""
    cfg = consts.cfg
    dy = consts.dycore
    L = cfg.nlev
    plavor = (consts.planet.omega / dy.omega_ref) * SQRT_8_OVER_3
    gu_f, gv_f = _dv2uv(dyn.sd, dyn.sz, dy.lp, plavor, cfg)
    tp_f = _sp2fc(dy.lp.qi_mn, jnp.concatenate([dyn.st, dyn.sp[None, :]], axis=0), dy.lp, cfg)
    gp_all = _fc2gp(jnp.concatenate([gu_f, gv_f, tp_f], axis=0), cfg)
    sr_rcsq = jnp.sqrt(dy.rcsq)
    u = (dy.cv * gp_all[0:L] * sr_rcsq[None, :]).reshape((L, cfg.nlat, cfg.nlon))
    v = (dy.cv * gp_all[L : 2 * L] * sr_rcsq[None, :]).reshape((L, cfg.nlat, cfg.nlon))
    T = (dy.ct * (gp_all[2 * L : 3 * L] + dy.t0[:, None])).reshape((L, cfg.nlat, cfg.nlon))
    ps = (consts.planet.p_ref * jnp.exp(gp_all[3 * L])).reshape((cfg.nlat, cfg.nlon))
    return GridFields(u=u, v=v, T=T, ps=ps, omega_p=jnp.zeros_like(T))


# =============================================================================
# 4. Two-Stage Semi-Implicit Dynamical Core Step
# =============================================================================

def _calcgp_nonlinear(
    gu, gv, gt, gd, gz, gp, gpj, gpmt,
    dy: DycoreConsts,
    akap: jax.Array,
    p_ref: jax.Array,
    r_factor_flat: Optional[jax.Array],
    cp_factor_flat: Optional[jax.Array],
):
    """Nonlinear adiabatic gridpoint tendencies in native ``(nlev, nhor)`` layout."""
    nz = gt.shape[0]
    dsig, rd, sh = dy.dsigma, dy.rdsig, dy.sigmah
    t0_a, t01, tkp_a = dy.t0, dy.t01s2, dy.tkp

    zvgpg = dy.rcsq[None, :] * (gu * gpmt[None, :] + gv * gpj[None, :])

    if r_factor_flat is None and cp_factor_flat is None:
        ztv1 = gt
        ztv2 = gt
    else:
        rf = 1.0 if r_factor_flat is None else r_factor_flat
        cf = 1.0 if cp_factor_flat is None else cp_factor_flat
        tfac = (gt + t0_a[:, None]) * rf
        ztv1 = tfac - t0_a[:, None]
        ztv2 = tfac / cf - t0_a[:, None]

    # Vertical integrals for sigma-dot and surface pressure tendency
    sumd_cum = jnp.cumsum(dsig[:, None] * gd, axis=0)
    gvp_cum = jnp.cumsum(dsig[:, None] * zvgpg, axis=0)
    zsumd_tot = sumd_cum[nz - 1, :]
    gvpp = gvp_cum[nz - 1, :]

    zsdotp = sh[:-1, None] * (zsumd_tot + gvpp)[None, :] - (sumd_cum[:-1, :] + gvp_cum[:-1, :])
    gtd = zsdotp * (gt[1:, :] - gt[:-1, :])
    gud = zsdotp * (gu[1:, :] - gu[:-1, :])
    gvd = zsdotp * (gv[1:, :] - gv[:-1, :])

    c_tril = jnp.tril(dy.c_mat)
    ztpta = c_tril @ zvgpg
    ztptb = c_tril @ (zvgpg + gd)

    # Top level (0)
    gtn_0 = (
        gt[0, :] * gd[0, :]
        - akap * ztv2[0, :] * gd[0, :]
        - rd[0] * (gtd[0, :] + t01[0] * (sh[0] * gvpp - gvp_cum[0, :]))
    )
    guz_0 = -gu[0, :] * gz[0, :] - gpj * ztv1[0, :] - rd[0] * gvd[0, :]
    gvz_0 = gv[0, :] * gz[0, :] - gpmt * ztv1[0, :] - rd[0] * gud[0, :]

    # Bottom level (nz - 1)
    b = nz - 1
    gtn_bot = (
        gt[b, :] * gd[b, :]
        + akap * ztv2[b, :] * (zvgpg[b, :] - ztptb[b, :])
        + tkp_a[b] * (zvgpg[b, :] - ztpta[b, :])
        - rd[b] * (gtd[b - 1, :] + t01[b - 1] * (sh[b - 1] * gvpp - gvp_cum[b - 1, :]))
    )
    guz_bot = -gu[b, :] * gz[b, :] - gpj * ztv1[b, :] - rd[b] * gvd[b - 1, :]
    gvz_bot = gv[b, :] * gz[b, :] - gpmt * ztv1[b, :] - rd[b] * gud[b - 1, :]

    if nz > 2:
        sl = slice(1, nz - 1)
        gtn_mid = (
            gt[sl, :] * gd[sl, :]
            + akap * ztv2[sl, :] * (zvgpg[sl, :] - ztptb[sl, :])
            + tkp_a[sl, None] * (zvgpg[sl, :] - ztpta[sl, :])
            - rd[sl, None] * (
                gtd[1:, :] + gtd[:-1, :]
                + gvpp[None, :] * (t01[sl] * sh[sl] + t01[:-2] * sh[:-2])[:, None]
                - gvp_cum[sl, :] * (t01[:-2] + t01[sl])[:, None]
                + zvgpg[sl, :] * (dsig[sl] * t01[:-2])[:, None]
            )
        )
        guz_mid = -gu[sl, :] * gz[sl, :] - gpj[None, :] * ztv1[sl, :] - rd[sl, None] * (gvd[1:, :] + gvd[:-1, :])
        gvz_mid = gv[sl, :] * gz[sl, :] - gpmt[None, :] * ztv1[sl, :] - rd[sl, None] * (gud[1:, :] + gud[:-1, :])
        gtn = jnp.concatenate([gtn_0[None, :], gtn_mid, gtn_bot[None, :]], axis=0)
        guz = jnp.concatenate([guz_0[None, :], guz_mid, guz_bot[None, :]], axis=0)
        gvz = jnp.concatenate([gvz_0[None, :], gvz_mid, gvz_bot[None, :]], axis=0)
    else:
        gtn = jnp.concatenate([gtn_0[None, :], gtn_bot[None, :]], axis=0)
        guz = jnp.concatenate([guz_0[None, :], guz_bot[None, :]], axis=0)
        gvz = jnp.concatenate([gvz_0[None, :], gvz_bot[None, :]], axis=0)

    # Physical pressure vertical velocity omega = dp/dt [Pa s^-1]
    omega_p_flat = (zvgpg - ztptb) * (dy.sigma[:, None] * (gp * p_ref * dy.omega_ref)[None, :])

    # Nonlinear virtual-temperature geopotential correction (0 for dry ideal gas)
    gphi = (dy.g_mat @ (ztv1 - gt)) * (2.0 / dy.rcsq[None, :])
    gut = gu * gt
    gvt = gv * gt
    gke = gu * gu + gv * gv + gphi
    return gtn, guz, gvz, gvpp, gut, gvt, gke, omega_p_flat


def dycore_advance(
    dyn: DynState,
    consts: SlimConsts,
    *,
    r_factor: Optional[jax.Array] = None,
    cp_factor: Optional[jax.Array] = None,
    ra_filter: bool = True,
) -> Tuple[DynState, GridFields, GridFields]:
    """Stage 1 of a spectral timestep: adiabatic semi-implicit leapfrog advance.

    Args:
      dyn: Current spectral leapfrog state ``DynState``.
      consts: Model constants ``SlimConsts``.
      r_factor: Optional ``(nlev, nlat, nlon)`` ratio ``R_eff / R_dry`` for
        multi-component / moist virtual temperature effects.
      cp_factor: Optional ``(nlev, nlat, nlon)`` ratio ``cp_eff / cp_dry``.
      ra_filter: Apply Robert-Asselin time filter part 1 (``False`` during cold-start warmup).

    Returns:
      ``(dyn_mid, grid0, grid1)`` where ``grid0`` is physical SI fields at ``t``
      and ``grid1`` is adiabatically updated physical SI fields ready for physics.
    """
    cfg = consts.cfg
    dy = consts.dycore
    lp = dy.lp
    L, NLAT, NLON, NHOR = cfg.nlev, cfg.nlat, cfg.nlon, cfg.nhor
    sr_rcsq = jnp.sqrt(dy.rcsq)
    akap = consts.planet.r_dry / consts.planet.cp_dry
    p_ref = consts.planet.p_ref
    plavor = (consts.planet.omega / dy.omega_ref) * SQRT_8_OVER_3

    # 1. Transform current state (t) to gridpoint space (batched sp2fc + irfft)
    gu_f, gv_f = _dv2uv(dyn.sd, dyn.sz, lp, plavor, cfg)
    sp_batch = jnp.concatenate([dyn.sd, dyn.st, dyn.sz, dyn.sp[None, :]], axis=0)
    fc_batch = _sp2fc(lp.qi_mn, sp_batch, lp, cfg)
    gpj_f = _sp2fc(lp.qj_mn, dyn.sp[None, :], lp, cfg)
    gp_fc = fc_batch[3 * L].reshape((NLAT, NLON // 2, 2))
    gpmt_f = jnp.stack([-gp_fc[..., 1] * lp.m_vals, gp_fc[..., 0] * lp.m_vals], axis=-1).reshape((1, NHOR))

    gp_all = _fc2gp(jnp.concatenate([gu_f, gv_f, fc_batch, gpj_f, gpmt_f], axis=0), cfg)
    gu, gv = gp_all[0:L], gp_all[L : 2 * L]
    gd, gt, gz = gp_all[2 * L : 3 * L], gp_all[3 * L : 4 * L], gp_all[4 * L : 5 * L]
    gp, gpj, gpmt = jnp.exp(gp_all[5 * L]), gp_all[5 * L + 1], gp_all[5 * L + 2]

    rf_flat = None if r_factor is None else r_factor.reshape((L, NHOR))
    cf_flat = None if cp_factor is None else cp_factor.reshape((L, NHOR))

    # 2. Nonlinear adiabatic tendencies & forward transform to spectral space
    gtn, guz, gvz, gvpp, gut, gvt, gke, omega_p_flat = _calcgp_nonlinear(
        gu, gv, gt, gd, gz, gp, gpj, gpmt, dy, akap, p_ref, rf_flat, cf_flat
    )

    grid0 = GridFields(
        u=(dy.cv * gu * sr_rcsq[None, :]).reshape((L, NLAT, NLON)),
        v=(dy.cv * gv * sr_rcsq[None, :]).reshape((L, NLAT, NLON)),
        T=(dy.ct * (gt + dy.t0[:, None])).reshape((L, NLAT, NLON)),
        ps=(p_ref * gp).reshape((NLAT, NLON)),
        omega_p=omega_p_flat.reshape((L, NLAT, NLON)),
    )

    fc_out = _gp2fc(jnp.concatenate([gtn, gut, gvt, guz, gvz, gke, gvpp[None, :]], axis=0), cfg)
    spt = _fc2sp(fc_out[6 * L : 6 * L + 1], lp, cfg)[0]
    sdt, stt, szt = _mktend(
        fc_out[0:L], fc_out[4 * L : 5 * L], fc_out[3 * L : 4 * L],
        fc_out[5 * L : 6 * L], fc_out[1 * L : 2 * L], fc_out[2 * L : 3 * L],
        lp, cfg,
    )

    # 3. Hoskins-Simmons semi-implicit Helmholtz solve
    zgt = dy.g_mat @ stt
    zgm = dy.g_mat @ dyn.stm
    jn = jnp.rint(dy.rnindex).astype(jnp.int32)
    valid_jn = (jn > 0) & (jn <= cfg.ntru)
    jn_idx = jnp.clip(jn - 1, 0, max(cfg.ntru - 1, 0))
    zq = jnp.where(valid_jn, 1.0 / jnp.maximum(jn * (jn + 1), 1), 0.0)

    t0_v = dy.t0[:, None]
    zt = zgt - t0_v * spt[None, :]
    zm = zgm + t0_v * dyn.spm[None, :]
    za = sdt * zq[None, :] + dy.sop[None, :]
    zb = dyn.sdm * zq[None, :]
    zz = zb + dy.delt * (zm + za + dy.delt * zt)

    sdt_sol = jnp.einsum("slk,ks->ls", dy.bm1[jn_idx], zz)
    sdt_cur = jnp.where(valid_jn[None, :], sdt_sol, 0.0).at[:, :2].set(0.0)
    spt_cur = (spt + jnp.einsum("k,ks->s", dy.dsigma, sdt_cur)).at[:2].set(0.0)
    stt_cur = stt - dy.tau_mat @ sdt_cur

    # 4. Robert-Asselin time filter part 1 & leapfrog advance
    if ra_filter:
        sdm_new = dy.pnu21 * dyn.sd + dy.pnu * dyn.sdm
        stm_new = dy.pnu21 * dyn.st + dy.pnu * dyn.stm
        szm_new = dy.pnu21 * dyn.sz + dy.pnu * dyn.szm
        spm_new = dy.pnu21 * dyn.sp + dy.pnu * dyn.spm
    else:
        sdm_new, stm_new, szm_new, spm_new = dyn.sdm, dyn.stm, dyn.szm, dyn.spm

    sdp = 2.0 * sdt_cur - dyn.sdm
    stp = dy.delt2 * stt_cur + dyn.stm
    szp = dy.delt2 * szt + dyn.szm
    spp = (dyn.spm - dy.delt2 * spt_cur).at[1].set(0.0)

    dyn_mid = DynState(
        sd=sdp, st=stp, sz=szp, sp=spp,
        sdm=sdm_new, stm=stm_new, szm=szm_new, spm=spm_new,
    )

    # 5. Transform adiabatically updated state to physical SI gridpoint fields
    gu_df, gv_df = _dv2uv(sdp, szp, lp, plavor, cfg)
    tp_df = _sp2fc(lp.qi_mn, jnp.concatenate([stp, spp[None, :]], axis=0), lp, cfg)
    gp_d = _fc2gp(jnp.concatenate([gu_df, gv_df, tp_df], axis=0), cfg)

    grid1 = GridFields(
        u=(dy.cv * gp_d[0:L] * sr_rcsq[None, :]).reshape((L, NLAT, NLON)),
        v=(dy.cv * gp_d[L : 2 * L] * sr_rcsq[None, :]).reshape((L, NLAT, NLON)),
        T=(dy.ct * (gp_d[2 * L : 3 * L] + dy.t0[:, None])).reshape((L, NLAT, NLON)),
        ps=(p_ref * jnp.exp(gp_d[3 * L])).reshape((NLAT, NLON)),
        omega_p=omega_p_flat.reshape((L, NLAT, NLON)),
    )
    return dyn_mid, grid0, grid1


def dycore_finalize(
    dyn_mid: DynState,
    grid: GridFields,
    du: jax.Array,
    dv: jax.Array,
    dT: jax.Array,
    consts: SlimConsts,
    *,
    dps: Optional[jax.Array] = None,
    cp_factor: Optional[jax.Array] = None,
    div_damp: float | jax.Array = 1.0,
    ra_filter: bool = True,
) -> DynState:
    """Stage 2 of a spectral timestep: project physical tendencies, apply dissipation & RA filter.

    Args:
      dyn_mid: Intermediate ``DynState`` from :func:`dycore_advance`.
      grid: Physical ``GridFields`` at the physics evaluation point.
      du, dv, dT: Physical tendencies ``(nlev, nlat, nlon)`` in ``[m s^-2, m s^-2, K s^-1]``.
      consts: Model constants ``SlimConsts``.
      dps: Optional surface pressure mass source/sink ``(nlat, nlon)`` in ``[Pa s^-1]``
        (e.g., for condensing CO2/N2 atmospheres). ``None`` preserves global mass.
      cp_factor: Optional ``(nlev, nlat, nlon)`` ratio ``cp_eff / cp_dry`` for KE dissipation heating.
      div_damp: Optional scalar divergence multiplier ``<= 1`` for steep-topography spinup.
      ra_filter: Apply Robert-Asselin time filter part 2 (``False`` during cold-start warmup).
    """
    cfg = consts.cfg
    dy = consts.dycore
    lp = dy.lp
    L, NHOR = cfg.nlev, cfg.nhor
    sr_rcsq = jnp.sqrt(dy.rcsq)
    plavor = (consts.planet.omega / dy.omega_ref) * SQRT_8_OVER_3

    # 1. Convert SI diabatic tendencies -> dimensionless spectral forcing
    gudt = du.reshape((L, NHOR)) / (sr_rcsq[None, :] * dy.cv * dy.omega_ref)
    gvdt = dv.reshape((L, NHOR)) / (sr_rcsq[None, :] * dy.cv * dy.omega_ref)
    gtdt = dT.reshape((L, NHOR)) / (dy.ct * dy.omega_ref)

    diab_f = _gp2fc(jnp.concatenate([gtdt, gudt, gvdt], axis=0), cfg)
    stt_d = _fc2sp(diab_f[0:L], lp, cfg)
    sdt_d, szt_d = _uv2dv(diab_f[L : 2 * L], diab_f[2 * L : 3 * L], lp, cfg)

    # 2. Add diabatic tendencies and compute implicit Rayleigh sponge + spectral hyperdiffusion
    sdp = dyn_mid.sd + dy.delt2 * sdt_d
    stp = dyn_mid.st + dy.delt2 * stt_d
    szp = dyn_mid.sz + dy.delt2 * szt_d

    if dps is not None:
        dlnps = dps.reshape((1, NHOR)) / (grid.ps.reshape((1, NHOR)) * dy.omega_ref)
        spt_d = _fc2sp(_gp2fc(dlnps, cfg), lp, cfg)[0]
        spp = (dyn_mid.sp + dy.delt2 * spt_d).at[1].set(0.0)
    else:
        spp = dyn_mid.sp.at[1].set(0.0)

    f_v = dy.tfrc[:, None]
    td_v = dy.tdissd[:, None]
    tz_v = dy.tdissz[:, None]
    tt_v = dy.tdisst[:, None]
    sak = dy.sakpp

    stt_diss = (-tt_v * sak * stp) / (1.0 + dy.delt2 * tt_v * sak)
    zsdt1 = (-f_v * sdp) / (1.0 + dy.delt2 * f_v)
    zsdt2 = (-td_v * sak * sdp) / (1.0 + dy.delt2 * td_v * sak)
    sdt_diss = zsdt1 + zsdt2

    zszt1 = (-f_v * szp) / (1.0 + dy.delt2 * f_v)
    zszt2 = (-tz_v * sak * szp) / (1.0 + dy.delt2 * tz_v * sak)
    szt_diss = zszt1 + zszt2

    # Restore planetary vorticity mode (m=0, n=1, real -> index 2) so drag damps relative vorticity
    p_t1 = (plavor * dy.tfrc) / (1.0 + dy.delt2 * dy.tfrc)
    p_t2 = (plavor * dy.tdissz * sak[:, 2]) / (1.0 + dy.delt2 * dy.tdissz * sak[:, 2])
    zszt1 = zszt1.at[:, 2].add(p_t1)
    zszt2 = zszt2.at[:, 2].add(p_t2)
    szt_diss = szt_diss.at[:, 2].add(p_t1 + p_t2)

    # Optional top-level diffusive temperature sponge
    stt_diss = stt_diss.at[0, :].add(dy.dampsp * (stp[1, :] - stp[0, :]))

    # 3. Kinetic energy dissipation heating (local Rayleigh + global-mean hyperdiffusion recovery)
    d3 = jnp.concatenate([sdp, sdp + zsdt1 * dy.delt2, sdp + zsdt2 * dy.delt2], axis=0)
    z3 = jnp.concatenate([szp, szp + zszt1 * dy.delt2, szp + zszt2 * dy.delt2], axis=0)
    u3_f, v3_f = _dv2uv(d3, z3, lp, plavor, cfg)
    uv6 = _fc2gp(jnp.concatenate([u3_f, v3_f], axis=0), cfg)
    s_vel = dy.cv * sr_rcsq[None, :]
    u0, u1, u2 = s_vel * uv6[0:L], s_vel * uv6[L : 2 * L], s_vel * uv6[2 * L : 3 * L]
    v0, v1, v2 = s_vel * uv6[3 * L : 4 * L], s_vel * uv6[4 * L : 5 * L], s_vel * uv6[5 * L : 6 * L]

    dp_flat = grid.ps.reshape((NHOR,))
    cp_eff = consts.planet.cp_dry * (1.0 if cp_factor is None else cp_factor.reshape((L, NHOR)))
    zdtdt1 = -(u1 * u1 - u0 * u0 + v1 * v1 - v0 * v0) * 0.5 / (dy.dt2 * cp_eff * dy.ct * dy.omega_ref)
    zdekin = (
        (u2 * u2 - u0 * u0 + v2 * v2 - v0 * v0)
        * (dp_flat[None, :] * dy.dsigma[:, None]) / (dy.dt2 * consts.planet.gravity)
    )
    dh_sp = _fc2sp(_gp2fc(jnp.concatenate([zdtdt1, zdekin], axis=0), cfg), lp, cfg)
    zstt1, zsdef = dh_sp[0:L], dh_sp[L : 2 * L]
    zsdef_m0 = jnp.where((jnp.arange(cfg.nesp) == 0)[None, :], zsdef, 0.0)
    zdekin_g = _fc2gp(_sp2fc(lp.qi_mn, zsdef_m0, lp, cfg), cfg)
    zdtdt2 = (
        -zdekin_g * 0.5 * consts.planet.gravity
        / (cp_eff * dp_flat[None, :] * dy.dsigma[:, None] * dy.ct * dy.omega_ref)
    )
    zstt2 = _fc2sp(_gp2fc(zdtdt2, cfg), lp, cfg)
    stt_diss = stt_diss + zstt1 + zstt2

    # 4. Final dissipation update + Robert-Asselin time filter part 2
    sdp_out = (sdp + dy.delt2 * sdt_diss) * div_damp
    stp_out = stp + dy.delt2 * stt_diss
    szp_out = szp + dy.delt2 * szt_diss

    if ra_filter:
        sdm_out = dyn_mid.sdm + dy.pnu * sdp_out
        stm_out = dyn_mid.stm + dy.pnu * stp_out
        szm_out = dyn_mid.szm + dy.pnu * szp_out
        spm_out = dyn_mid.spm + dy.pnu * spp
    else:
        sdm_out, stm_out, szm_out, spm_out = dyn_mid.sdm, dyn_mid.stm, dyn_mid.szm, dyn_mid.spm

    return DynState(
        sd=sdp_out, st=stp_out, sz=szp_out, sp=spp,
        sdm=sdm_out, stm=stm_out, szm=szm_out, spm=spm_out,
    )
