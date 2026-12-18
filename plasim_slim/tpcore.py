"""Flux-Form Semi-Lagrangian (FFSL) 3D tracer transport (TPCORE).

Species-agnostic, mass-conserving, monotonic, positive-definite 3D advection for
arbitrary numbers of passive or radiatively active tracers ``(n_tracers, nlev, nlat, nlon)``
vectorized via ``jax.vmap``.

The public entry point :func:`advect_tracers` accepts and returns arrays in
standard North-to-South latitude order (handling TPCORE's internal South-to-North
convention automatically).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)

_R23 = 2.0 / 3.0
_R3 = 1.0 / 3.0

_TPCORE_ARR_FIELDS = ("dap", "dbk", "cose", "acosp", "dlat", "dtdx", "dtoa", "rcap")
_TPCORE_AUX_FIELDS = ("js0", "jn0", "j1", "j2")


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class TpcoreGeom:
    """Static geometry and precomputed FFSL constants from ``tracer_ini0`` & ``tracer_ini``."""
    dap: jax.Array       # (nlev,) hybrid A increments (0.0 for pure sigma)
    dbk: jax.Array       # (nlev,) hybrid B increments (= dsigma)
    cose: jax.Array      # (nlat+1,) edge cosines colae (S->N)
    acosp: jax.Array     # (nlat,) 1 / colad (S->N)
    dlat: jax.Array      # (nlat,) meridional cell widths [rad] (S->N)
    dtdx: jax.Array      # (nlat,) deltsec * nlon / (2*pi*plarad*colad)
    dtoa: jax.Array      # scalar deltsec / plarad
    rcap: jax.Array      # scalar 1 / (colad[0] * dlat[0])
    js0: int             # 0-based max S FFSL cutoff search index
    jn0: int             # 0-based min N FFSL cutoff search index
    j1: int              # 0-based first non-polar-cap index (= 1)
    j2: int              # 0-based last non-polar-cap index (= nlat - 2)

    def tree_flatten(self):
        return (
            tuple(getattr(self, f) for f in _TPCORE_ARR_FIELDS),
            tuple(getattr(self, f) for f in _TPCORE_AUX_FIELDS),
        )

    @classmethod
    def tree_unflatten(cls, aux, children):
        kw = dict(zip(_TPCORE_ARR_FIELDS, children))
        kw.update(zip(_TPCORE_AUX_FIELDS, aux))
        return cls(**kw)


def init_tpcore_geometry(
    nlat: int,
    nlon: int,
    nlev: int,
    sid_ns: np.ndarray,
    dsigma: np.ndarray,
    deltsec: float,
    plarad: float,
    umax: float = 50.0,
) -> TpcoreGeom:
    """Pure-Python equivalent of ``tracermod.f90::tracer_ini0`` + ``tracer_ini``."""
    if nlev < 6:
        raise ValueError(f"TPCORE/FFSL requires nlev >= 6 (got {nlev})")
    pi = math.pi
    twopi = 2.0 * pi

    dap = np.zeros((nlev,), dtype=np.float64)
    dbk = np.asarray(dsigma, dtype=np.float64).copy()

    # sid is N->S and antisymmetric, so -sid is S->N (tracermod.f90:96)
    gaulat = np.arcsin(-np.asarray(sid_ns, dtype=np.float64))

    zlate = np.empty((nlat + 1,), dtype=np.float64)
    colae = np.empty((nlat + 1,), dtype=np.float64)
    zsilae = np.empty((nlat + 1,), dtype=np.float64)
    zlate[0] = -0.5 * pi
    colae[0] = 0.0
    zsilae[0] = -1.0
    zlate[nlat] = 0.5 * pi
    colae[nlat] = 0.0
    zsilae[nlat] = 1.0
    zlate[1:nlat] = 0.5 * (gaulat[:-1] + gaulat[1:])
    colae[1:nlat] = np.cos(zlate[1:nlat])
    zsilae[1:nlat] = np.sin(zlate[1:nlat])

    dlat = zlate[1:] - zlate[:-1]
    colad = (zsilae[1:] - zsilae[:-1]) / dlat
    # Polar caps (ffsl_j1 = 2 -> 0-based j1 = 1)
    colad[0] = float(nlon) * colad[0]
    colad[nlat - 1] = colad[0]
    rcap = 1.0 / colad[0] / dlat[0]
    acosp = 1.0 / colad

    # tracer_ini (tracermod.f90:191-214)
    zumax = max(float(umax), 50.0)
    zcr1 = abs(zumax) * float(deltsec) * float(nlon) / (twopi * float(plarad))
    ffsl_j1_1b = 2
    if zcr1 >= 0.95:
        js0_1b = nlat // 2
        jn0_1b = nlat // 2 + 1
    else:
        ztc = math.acos(zcr1)
        js0_1b = 1
        while js0_1b < nlat and gaulat[js0_1b - 1] <= -ztc:
            js0_1b += 1
        js0_1b = max(js0_1b, ffsl_j1_1b + 1)
        jn0_1b = nlat - js0_1b + 1

    dtdx = float(deltsec) * float(nlon) / (twopi * float(plarad) * colad)
    dtoa = float(deltsec) / float(plarad)

    return TpcoreGeom(
        dap=jnp.asarray(dap, dtype=jnp.float64),
        dbk=jnp.asarray(dbk, dtype=jnp.float64),
        cose=jnp.asarray(colae, dtype=jnp.float64),
        acosp=jnp.asarray(acosp, dtype=jnp.float64),
        dlat=jnp.asarray(dlat, dtype=jnp.float64),
        dtdx=jnp.asarray(dtdx, dtype=jnp.float64),
        dtoa=jnp.asarray(dtoa, dtype=jnp.float64),
        rcap=jnp.asarray(rcap, dtype=jnp.float64),
        js0=js0_1b - 1,
        jn0=jn0_1b - 1,
        j1=1,
        j2=nlat - 2,
    )


def _fsign1(x):
    """Fortran ``SIGN(1.0, x)``: returns +1.0 for x >= 0, -1.0 for x < 0."""
    return jnp.where(x >= 0.0, 1.0, -1.0)


def _fsign(a, b):
    """Fortran ``SIGN(a, b)``: magnitude of ``a`` with sign of ``b`` (+ for b == 0)."""
    return jnp.where(b >= 0.0, jnp.abs(a), -jnp.abs(a))


def _lmtppm(dc, a6, ar, al, p, lmt: int):
    """Exact upstream ``trc_routines.f90::lmtppm`` (lines 605-679)."""
    if lmt == 0:
        da1 = ar - al
        da2 = da1 * da1
        a6da = a6 * da1
        zero_dc = dc == 0.0
        cond_lo = a6da < -da2
        cond_hi = a6da > da2

        a6_lo = 3.0 * (al - p)
        ar_lo = al - a6_lo
        a6_hi = 3.0 * (ar - p)
        al_hi = ar - a6_hi

        al_c = jnp.where(cond_lo, al, jnp.where(cond_hi, al_hi, al))
        ar_c = jnp.where(cond_lo, ar_lo, jnp.where(cond_hi, ar, ar))
        a6_c = jnp.where(cond_lo, a6_lo, jnp.where(cond_hi, a6_hi, a6))

        al_out = jnp.where(zero_dc, p, al_c)
        ar_out = jnp.where(zero_dc, p, ar_c)
        a6_out = jnp.where(zero_dc, 0.0, a6_c)
        return al_out, ar_out, a6_out

    if lmt == 1:
        da1 = ar - al
        cond = jnp.abs(da1) < -a6
        pmin = jnp.minimum(al, ar)
        flat = p < pmin
        gt = ar > al
        a6_gt = 3.0 * (al - p)
        ar_gt = al - a6_gt
        a6_le = 3.0 * (ar - p)
        al_le = ar - a6_le

        al_n = jnp.where(flat, p, jnp.where(gt, al, al_le))
        ar_n = jnp.where(flat, p, jnp.where(gt, ar_gt, ar))
        a6_n = jnp.where(flat, 0.0, jnp.where(gt, a6_gt, a6_le))
        return (
            jnp.where(cond, al_n, al),
            jnp.where(cond, ar_n, ar),
            jnp.where(cond, a6_n, a6),
        )

    if lmt == 2:
        da1 = ar - al
        a6_safe = jnp.where(jnp.abs(a6) > 1.0e-30, a6, 1.0)
        fmin = p + 0.25 * (da1 * da1) / a6_safe + a6 / 12.0
        cond = (jnp.abs(da1) < -a6) & (fmin < 0.0)
        flat = (p < ar) & (p < al)
        gt = ar > al
        a6_gt = 3.0 * (al - p)
        ar_gt = al - a6_gt
        a6_le = 3.0 * (ar - p)
        al_le = ar - a6_le

        al_n = jnp.where(flat, p, jnp.where(gt, al, al_le))
        ar_n = jnp.where(flat, p, jnp.where(gt, ar_gt, ar))
        a6_n = jnp.where(flat, 0.0, jnp.where(gt, a6_gt, a6_le))
        return (
            jnp.where(cond, al_n, al),
            jnp.where(cond, ar_n, ar),
            jnp.where(cond, a6_n, a6),
        )

    return al, ar, a6


def _xmist(q):
    """Periodic monotonic zonal slope ``xmist`` along last axis ``(im,)``."""
    qm = jnp.roll(q, 1, axis=-1)
    qp = jnp.roll(q, -1, axis=-1)
    tmp = 0.25 * (qp - qm)
    qmax = jnp.maximum(jnp.maximum(qm, q), qp) - q
    qmin = q - jnp.minimum(jnp.minimum(qm, q), qp)
    return _fsign(jnp.minimum(jnp.minimum(jnp.abs(tmp), qmax), qmin), tmp)


def _xadv(q, u, is_ffsl):
    """Exact upstream ``trc_routines.f90::xadv`` (lines 524-587).

    Args:
      q: ``(nl, jm, im)``
      u: ``(nl, jm, im)`` cell-center upwind Courant number
      is_ffsl: ``(nl, jm)`` boolean mask (`j <= js(k)` or `j >= jn(k)`)
    """
    nl, jm, im = q.shape
    i0 = jnp.arange(im, dtype=jnp.int32)[None, None, :]
    i1 = (i0 + 1).astype(jnp.float64)

    # Semi-Lagrangian branch
    iu_sl = jnp.trunc(u).astype(jnp.int32)
    ru = u - iu_sl.astype(jnp.float64)
    iiu = (i0 - iu_sl) % im
    iiu_m1 = (iiu - 1) % im
    iiu_p1 = (iiu + 1) % im

    k_idx = jnp.arange(nl, dtype=jnp.int32)[:, None, None]
    j_idx = jnp.arange(jm, dtype=jnp.int32)[None, :, None]
    q_iiu = q[k_idx, j_idx, iiu]
    q_m1 = q[k_idx, j_idx, iiu_m1]
    q_p1 = q[k_idx, j_idx, iiu_p1]
    adx_sl = jnp.where(
        u >= 0.0,
        q_iiu + ru * (q_m1 - q_iiu) - q,
        q_iiu + ru * (q_iiu - q_p1) - q,
    )

    # Eulerian branch: ip_1b = int(i_1b - u)
    ip_1b = jnp.trunc(i1 - u).astype(jnp.int32)
    ip0 = (ip_1b - 1) % im
    ipp0 = ip_1b % im
    adx_eu = u * (q[k_idx, j_idx, ip0] - q[k_idx, j_idx, ipp0])

    adx = jnp.where(is_ffsl[:, :, None], adx_sl, adx_eu)
    # Zero at poles j=0 and j=jm-1
    pole_mask = (j_idx == 0) | (j_idx == jm - 1)
    return jnp.where(pole_mask, 0.0, adx)


def _xtp(q, c, pu, xmass, is_ffsl, iord: int):
    """Exact upstream ``trc_routines.f90::xtp`` + ``fxppm`` (lines 293-468).

    Returns ``(fx1, fx2)`` each of shape ``(nl, jm, im)`` (periodic face ``i - 1/2``).
    """
    nl, jm, im = q.shape
    j1, j2 = 1, jm - 2
    jvan = max(1, jm // 20)
    j1vl = j1 + jvan
    j2vl = j2 - jvan

    k_idx = jnp.arange(nl, dtype=jnp.int32)[:, None, None]
    j_idx = jnp.arange(jm, dtype=jnp.int32)[None, :, None]
    i0 = jnp.arange(im, dtype=jnp.int32)[None, None, :]
    i1 = (i0 + 1).astype(jnp.float64)

    dc = _xmist(q)

    # --- Eulerian branch ---
    iu_1b = jnp.trunc(i1 - c).astype(jnp.int32)
    iu0 = (iu_1b - 1) % im
    q_iu = q[k_idx, j_idx, iu0]
    dc_iu = dc[k_idx, j_idx, iu0]

    is_upwind_lat = (j_idx == j1) | (j_idx == j2)
    if iord == 1:
        fx1_eu = q_iu
        fx2_eu = jnp.zeros_like(q)
    else:
        fx1_vl = q_iu
        fx2_vl = dc_iu * (_fsign1(c) - c)
        if iord == 2:
            fx1_eu = fx1_vl
            fx2_eu = jnp.where(is_upwind_lat, 0.0, fx2_vl)
        else:
            # fxppm (trc_routines.f90:427-468)
            al = 0.5 * (jnp.roll(q, 1, axis=-1) + q) + (jnp.roll(dc, 1, axis=-1) - dc) * _R3
            ar = jnp.roll(al, -1, axis=-1)
            a6 = 3.0 * (q + q - (al + ar))
            lmt = iord - 3
            if lmt <= 2:
                al, ar, a6 = _lmtppm(dc, a6, ar, al, q, lmt)
            q_m1 = jnp.roll(q, 1, axis=-1)
            al_m1 = jnp.roll(al, 1, axis=-1)
            ar_m1 = jnp.roll(ar, 1, axis=-1)
            a6_m1 = jnp.roll(a6, 1, axis=-1)
            pos = c > 0.0
            fx1_ppm = jnp.where(pos, q_m1, q)
            fx2_pos = ar_m1 + 0.5 * c * (al_m1 - ar_m1 + a6_m1 * (1.0 - _R23 * c)) - fx1_ppm
            fx2_neg = al - 0.5 * c * (ar - al + a6 * (1.0 + _R23 * c)) - fx1_ppm
            fx2_ppm = jnp.where(pos, fx2_pos, fx2_neg)

            use_vl = (j_idx <= j1vl) | (j_idx >= j2vl)
            fx1_eu = jnp.where(is_upwind_lat, q_iu, jnp.where(use_vl, fx1_vl, fx1_ppm))
            fx2_eu = jnp.where(is_upwind_lat, 0.0, jnp.where(use_vl, fx2_vl, fx2_ppm))

    fx1_eu = fx1_eu * xmass
    fx2_eu = fx2_eu * xmass

    # --- FFSL Semi-Lagrangian branch ---
    itmp = jnp.trunc(c).astype(jnp.int32)
    rut = c - itmp.astype(jnp.float64)
    # Upstream trc_routines.f90:369,388: iu = i - c (Fortran truncation toward 0)
    iu_sl_1b = jnp.trunc(i1 - c).astype(jnp.int32)
    iu_sl0 = (iu_sl_1b - 1) % im
    q_sl_iu = q[k_idx, j_idx, iu_sl0]
    dc_sl_iu = dc[k_idx, j_idx, iu_sl0]

    fx1_sl = rut * q_sl_iu
    if iord == 1:
        fx2_sl = jnp.zeros_like(q)
    else:
        fx2_sl = jnp.where(is_upwind_lat, 0.0, rut * dc_sl_iu * (_fsign1(rut) - rut))

    # Exact O(1) prefix-sum integer shift accumulation (trc_routines.f90:393-405)
    # Tile q 3x periodically so pos - itmp stays in-bounds for |itmp| < im
    itmp_safe = jnp.clip(itmp, -(im - 1), im - 1)
    q_tile = jnp.concatenate([q, q, q], axis=-1)
    cs = jnp.concatenate(
        [jnp.zeros((nl, jm, 1), dtype=q.dtype), jnp.cumsum(q_tile, axis=-1)],
        axis=-1,
    )
    pos = im + i0
    int_sum = cs[k_idx, j_idx, pos] - cs[k_idx, j_idx, pos - itmp_safe]
    fx1_sl = fx1_sl + jnp.where((c > 1.0) | (c < -1.0), int_sum, 0.0)
    fx1_sl = fx1_sl * pu
    fx2_sl = fx2_sl * pu

    fx1 = jnp.where(is_ffsl[:, :, None], fx1_sl, fx1_eu)
    fx2 = jnp.where(is_ffsl[:, :, None], fx2_sl, fx2_eu)

    # Zero at poles j=0 and j=jm-1
    pole_mask = (j_idx == 0) | (j_idx == jm - 1)
    return jnp.where(pole_mask, 0.0, fx1), jnp.where(pole_mask, 0.0, fx2)


def _ymist(p):
    """Exact upstream ``tpcore.f90::ymist`` (lines 1110-1167) with cross-pole antipodal slopes."""
    nl, jm, im = p.shape
    imh = im // 2

    # Interior j = 1..jm-2
    pm = p[:, :-2, :]
    pc = p[:, 1:-1, :]
    pp = p[:, 2:, :]
    tmp_int = 0.25 * (pp - pm)
    qmax_int = jnp.maximum(jnp.maximum(pm, pc), pp) - pc
    qmin_int = pc - jnp.minimum(jnp.minimum(pm, pc), pp)
    dc_int = _fsign(jnp.minimum(jnp.minimum(jnp.abs(tmp_int), qmax_int), qmin_int), tmp_int)

    # South pole (j=0) for i=0..imh-1 with antipode i+imh
    p_s1 = p[:, 1, :imh]
    p_s0 = p[:, 0, :imh]
    p_s1_opp = p[:, 1, imh:]
    tmp_s = 0.25 * (p_s1 - p_s1_opp)
    qmax_s = jnp.maximum(jnp.maximum(p_s1, p_s0), p_s1_opp) - p_s0
    qmin_s = p_s0 - jnp.minimum(jnp.minimum(p_s1, p_s0), p_s1_opp)
    dc_s_half = _fsign(jnp.minimum(jnp.minimum(jnp.abs(tmp_s), qmax_s), qmin_s), tmp_s)
    dc_s = jnp.concatenate([dc_s_half, -dc_s_half], axis=-1)[:, None, :]

    # North pole (j=jm-1) for i=0..imh-1 with antipode i+imh
    p_n1 = p[:, jm - 2, :imh]
    p_n0 = p[:, jm - 1, :imh]
    p_n1_opp = p[:, jm - 2, imh:]
    tmp_n = 0.25 * (p_n1_opp - p_n1)
    qmax_n = jnp.maximum(jnp.maximum(p_n1_opp, p_n0), p_n1) - p_n0
    qmin_n = p_n0 - jnp.minimum(jnp.minimum(p_n1_opp, p_n0), p_n1)
    dc_n_half = _fsign(jnp.minimum(jnp.minimum(jnp.abs(tmp_n), qmax_n), qmin_n), tmp_n)
    dc_n = jnp.concatenate([dc_n_half, -dc_n_half], axis=-1)[:, None, :]

    return jnp.concatenate([dc_s, dc_int, dc_n], axis=1)


def _ytp(p, cry, ymass, dlat, jord: int):
    """Exact upstream ``tpcore.f90::ytp`` (lines 1018-1107).

    Returns ``(fy1, fy2)`` of shape ``(nl, jm, im)`` where index ``j=1..jm-1``
    holds the south-face flux of cell ``j`` (between ``j-1`` and ``j``); ``j=0`` is 0.
    """
    cry_f = cry[:, 1:, :]    # faces j=1..jm-1
    ym_f = ymass[:, 1:, :]
    p_m = p[:, :-1, :]       # cell j-1
    p_p = p[:, 1:, :]        # cell j
    dlat_m = dlat[:-1][None, :, None]
    dlat_p = dlat[1:][None, :, None]

    neg_or_zero = cry_f <= 0.0
    p_up = jnp.where(neg_or_zero, p_p, p_m)
    if jord == 1:
        fy1_f = p_up * ym_f
        fy2_f = jnp.zeros_like(fy1_f)
    else:
        dc2 = _ymist(p)
        dc_up = jnp.where(neg_or_zero, dc2[:, 1:, :], dc2[:, :-1, :])
        dlat_up = jnp.where(neg_or_zero, dlat_p, dlat_m)
        fy1_f = p_up * ym_f
        fy2_f = (_fsign1(cry_f) - cry_f / dlat_up) * dc_up * ym_f

    z0 = jnp.zeros((p.shape[0], 1, p.shape[2]), dtype=p.dtype)
    return jnp.concatenate([z0, fy1_f], axis=1), jnp.concatenate([z0, fy2_f], axis=1)


def _fzppm(p, dq, wz, delp, kord: int):
    """Exact upstream ``trc_routines.f90::FZPPM`` (lines 127-290).

    Args:
      p: ``(nl, jm, im)`` mixing ratio input (`qz`)
      dq: ``(nl, jm, im)`` tracer mass accumulator
      wz: ``(nl, jm, im)`` downward mass flux at bottom of layer `k` (`wz[nl-1] = 0`)
      delp: ``(nl, jm, im)`` intermediate layer thickness `delp1 + dpi`
    Returns:
      ``(dq_updated, fz)`` where ``fz`` has shape ``(nl+1, jm, im)`` (antidiffusive).
    """
    nl, jm, im = p.shape
    lmt = max(kord - 3, 0)

    tmax = jnp.max(p[0])
    tmin = jnp.min(p[0])
    bmax = jnp.max(p[nl - 1])
    bmin = jnp.min(p[nl - 1])

    # s[k] = delp[k-1] + delp[k] for k=1..nl-1 (matches Fortran A6(i, k_1b) for k_1b=2..nl)
    s_sum = delp[:-1] + delp[1:]       # (nl-1, jm, im); s_sum[k-1] == Fortran A6(k_1b)
    delq = p[1:] - p[:-1]              # (nl-1, jm, im); delq[k-1] == Fortran delq(k_1b-1)

    # Interior slopes dc_int for k=1..nl-2 (Fortran k_1b=2..nl-1)
    c1_s = (delp[:-2] + 0.5 * delp[1:-1]) / s_sum[1:]
    c2_s = (delp[2:] + 0.5 * delp[1:-1]) / s_sum[:-1]
    tmp_s = delp[1:-1] * (c1_s * delq[1:] + c2_s * delq[:-1]) / (s_sum[:-1] + delp[2:])
    qmax_s = jnp.maximum(jnp.maximum(p[:-2], p[1:-1]), p[2:]) - p[1:-1]
    qmin_s = p[1:-1] - jnp.minimum(jnp.minimum(p[:-2], p[1:-1]), p[2:])
    dc_int = _fsign(jnp.minimum(jnp.minimum(jnp.abs(tmp_s), qmax_s), qmin_s), tmp_s)

    # Interior upper edges al_int for k=2..nl-2 (Fortran k_1b=3..nl-1, length nl-3)
    # Fortran k_1b -> 0-based k = k_1b - 1:
    #   delq(k_1b-1) -> delq[1:-1], delp(k_1b-1) -> delp[1:-2], delp(k_1b) -> delp[2:-1]
    #   A6(k_1b) -> s_sum[1:-1], A6(k_1b-1) -> s_sum[:-2], A6(k_1b+1) -> s_sum[2:]
    #   DC(k_1b-1) -> dc_int[:-1], DC(k_1b) -> dc_int[1:]
    c1_e = delq[1:-1] * delp[1:-2] / s_sum[1:-1]
    a1_e = s_sum[:-2] / (s_sum[1:-1] + delp[1:-2])
    a2_e = s_sum[2:] / (s_sum[1:-1] + delp[2:-1])
    al_int = p[1:-2] + c1_e + (2.0 / (s_sum[:-2] + s_sum[2:])) * (
        delp[2:-1] * (c1_e * (a1_e - a2_e) + a2_e * dc_int[:-1])
        - delp[1:-2] * a1_e * dc_int[1:]
    )  # shape (nl-3, jm, im), corresponding to k=2..nl-2

    # Top cubic boundary (k=0,1; uses al_int[0] == AL(3))
    d1_t = delp[0]
    d2_t = delp[1]
    qm_t = (d2_t * p[0] + d1_t * p[1]) / (d1_t + d2_t)
    dp_t = 2.0 * (p[1] - p[0]) / (d1_t + d2_t)
    c1_t = 4.0 * (al_int[0] - qm_t - d2_t * dp_t) / (d2_t * (2.0 * d2_t * d2_t + d1_t * (d2_t + 3.0 * d1_t)))
    c3_t = dp_t - 0.5 * c1_t * (d2_t * (5.0 * d1_t + d2_t) - 3.0 * d1_t * d1_t)
    al1_raw = qm_t - 0.25 * c1_t * d1_t * d2_t * (d2_t + 3.0 * d1_t)
    al0_raw = d1_t * (2.0 * c1_t * d1_t * d1_t - c3_t) + al1_raw
    dc_top = p[0] - al0_raw
    al0 = jnp.clip(al0_raw, tmin, tmax)
    al1 = jnp.clip(al1_raw, jnp.minimum(p[0], p[1]), jnp.maximum(p[0], p[1]))

    # Bottom cubic boundary (k=nl-1; uses al_int[-1] == AL(nl-1))
    d1_b = delp[nl - 1]
    d2_b = delp[nl - 2]
    qm_b = (d2_b * p[nl - 1] + d1_b * p[nl - 2]) / (d1_b + d2_b)
    dp_b = 2.0 * (p[nl - 2] - p[nl - 1]) / (d1_b + d2_b)
    c1_b = 4.0 * (al_int[-1] - qm_b - d2_b * dp_b) / (d2_b * (2.0 * d2_b * d2_b + d1_b * (d2_b + 3.0 * d1_b)))
    c3_b = dp_b - 0.5 * c1_b * (d2_b * (5.0 * d1_b + d2_b) - 3.0 * d1_b * d1_b)
    al_bot_raw = qm_b - 0.25 * c1_b * d1_b * d2_b * (d2_b + 3.0 * d1_b)
    ar_bot_raw = d1_b * (2.0 * c1_b * d1_b * d1_b - c3_b) + al_bot_raw
    dc_bot = ar_bot_raw - p[nl - 1]
    al_bot = jnp.clip(al_bot_raw, jnp.minimum(p[nl - 1], p[nl - 2]), jnp.maximum(p[nl - 1], p[nl - 2]))
    ar_bot = jnp.clip(ar_bot_raw, bmin, bmax)

    al = jnp.concatenate([al0[None], al1[None], al_int, al_bot[None]], axis=0)
    ar = jnp.concatenate([al[1:], ar_bot[None]], axis=0)
    a6 = 3.0 * (p + p - (al + ar))

    # Apply lmtppm: top & bottom always LMT=0; interior uses LMT if LMT <= 2
    al_top, ar_top, a6_top = _lmtppm(dc_top, a6[0], ar[0], al[0], p[0], 0)
    al_bot_l, ar_bot_l, a6_bot_l = _lmtppm(dc_bot, a6[nl - 1], ar[nl - 1], al[nl - 1], p[nl - 1], 0)
    if lmt <= 2:
        al_mid, ar_mid, a6_mid = _lmtppm(dc_int, a6[1:-1], ar[1:-1], al[1:-1], p[1:-1], lmt)
    else:
        al_mid, ar_mid, a6_mid = al[1:-1], ar[1:-1], a6[1:-1]

    al = jnp.concatenate([al_top[None], al_mid, al_bot_l[None]], axis=0)
    ar = jnp.concatenate([ar_top[None], ar_mid, ar_bot_l[None]], axis=0)
    a6 = jnp.concatenate([a6_top[None], a6_mid, a6_bot_l[None]], axis=0)

    # Interface fluxes at k_face = 1..nl-1 (between layer k-1 and layer k, using wz[k-1])
    w_if = wz[:-1]  # (nl-1, jm, im)
    pos = w_if > 0.0
    cm = w_if / delp[:-1]
    cp = w_if / delp[1:]
    q_up = jnp.where(pos, p[:-1], p[1:])
    q_hi_pos = ar[:-1] + 0.5 * cm * (al[:-1] - ar[:-1] + a6[:-1] * (1.0 - _R23 * cm))
    q_hi_neg = al[1:] + 0.5 * cp * (al[1:] - ar[1:] - a6[1:] * (1.0 + _R23 * cp))
    q_hi = jnp.where(pos, q_hi_pos, q_hi_neg)

    fz_if = w_if * (q_hi - q_up)
    flo_if = w_if * q_up

    z_face = jnp.zeros((1, jm, im), dtype=p.dtype)
    fz = jnp.concatenate([z_face, fz_if, z_face], axis=0)
    flo_top = jnp.concatenate([z_face, flo_if], axis=0)
    flo_bot = jnp.concatenate([flo_if, z_face], axis=0)
    dq_out = dq + flo_top - flo_bot
    return dq_out, fz


def _hilo3d(p):
    """3x3x3 neighborhood max/min (exact ``trc_routines.f90::hilo3D``)."""
    nl, jm, im = p.shape
    # E-W 3-point max/min
    pm_x = jnp.roll(p, 1, axis=-1)
    pp_x = jnp.roll(p, -1, axis=-1)
    pmax_x = jnp.maximum(jnp.maximum(pm_x, p), pp_x)
    pmin_x = jnp.minimum(jnp.minimum(pm_x, p), pp_x)

    # N-S 3-point max/min (poles use ring j=1 / j=jm-2)
    pmax_sp = jnp.broadcast_to(jnp.maximum(jnp.max(pmax_x[:, 1, :], axis=-1, keepdims=True), p[:, 0, :1])[:, None, :], (nl, 1, im))
    pmin_sp = jnp.broadcast_to(jnp.minimum(jnp.min(pmin_x[:, 1, :], axis=-1, keepdims=True), p[:, 0, :1])[:, None, :], (nl, 1, im))
    pmax_np = jnp.broadcast_to(jnp.maximum(jnp.max(pmax_x[:, jm - 2, :], axis=-1, keepdims=True), p[:, jm - 1, :1])[:, None, :], (nl, 1, im))
    pmin_np = jnp.broadcast_to(jnp.minimum(jnp.min(pmin_x[:, jm - 2, :], axis=-1, keepdims=True), p[:, jm - 1, :1])[:, None, :], (nl, 1, im))
    pmax_y = jnp.concatenate([
        pmax_sp,
        jnp.maximum(jnp.maximum(pmax_x[:, :-2, :], pmax_x[:, 1:-1, :]), pmax_x[:, 2:, :]),
        pmax_np,
    ], axis=1)
    pmin_y = jnp.concatenate([
        pmin_sp,
        jnp.minimum(jnp.minimum(pmin_x[:, :-2, :], pmin_x[:, 1:-1, :]), pmin_x[:, 2:, :]),
        pmin_np,
    ], axis=1)

    # Vertical 3-point max/min
    pmax_z = jnp.concatenate([
        jnp.maximum(pmax_y[0:1], pmax_y[1:2]),
        jnp.maximum(jnp.maximum(pmax_y[:-2], pmax_y[1:-1]), pmax_y[2:]),
        jnp.maximum(pmax_y[-2:-1], pmax_y[-1:]),
    ], axis=0)
    pmin_z = jnp.concatenate([
        jnp.minimum(pmin_y[0:1], pmin_y[1:2]),
        jnp.minimum(jnp.minimum(pmin_y[:-2], pmin_y[1:-1]), pmin_y[2:]),
        jnp.minimum(pmin_y[-2:-1], pmin_y[-1:]),
    ], axis=0)
    return pmax_z, pmin_z


def _fct3d(q, qlow, delp2, fx, fy, fz, u, v, acosp, dlat, rcap):
    """3D Zalesak MFCT antidiffusive flux limiter (``tpcore.f90::FCT3D``)."""
    nl, jm, im = q.shape
    esl = 1.0e-30
    qmax_lo, qmin_lo = _hilo3d(qlow)
    qmax_old, qmin_old = _hilo3d(q)

    # Upwind neighborhood lookup (NINT(i - u), NINT(j - v))
    k_idx = jnp.arange(nl, dtype=jnp.int32)[:, None, None]
    j_idx = jnp.arange(jm, dtype=jnp.int32)[None, :, None]
    i_idx = jnp.arange(im, dtype=jnp.int32)[None, None, :]
    iu = (i_idx - jnp.round(u).astype(jnp.int32)) % im
    jv = jnp.clip(j_idx - jnp.round(v).astype(jnp.int32), 0, jm - 1)
    qmax = jnp.maximum(qmax_lo, qmax_old[k_idx, jv, iu])
    qmin = jnp.minimum(qmin_lo, qmin_old[k_idx, jv, iu])

    # Positive/negative antidiffusive inflows and outflows
    fx_p = jnp.roll(fx, -1, axis=-1)
    fy_p = jnp.concatenate([fy[:, 1:, :], jnp.zeros((nl, 1, im), dtype=q.dtype)], axis=1)
    fac_y = (acosp / dlat)[None, :, None]

    # Interior (j = 1..jm-2)
    pin_int = (
        jnp.maximum(0.0, fx) + jnp.maximum(0.0, -fx_p)
        + (jnp.maximum(0.0, fy) + jnp.maximum(0.0, -fy_p)) * fac_y
        + jnp.maximum(0.0, fz[:-1]) + jnp.maximum(0.0, -fz[1:])
    )
    pout_int = (
        jnp.maximum(0.0, -fx) + jnp.maximum(0.0, fx_p)
        + (jnp.maximum(0.0, -fy) + jnp.maximum(0.0, fy_p)) * fac_y
        + jnp.maximum(0.0, -fz[:-1]) + jnp.maximum(0.0, fz[1:])
    )
    # Polar caps
    pin_sp = (
        rcap * jnp.sum(jnp.maximum(0.0, -fy[:, 1, :]), axis=-1, keepdims=True)
        + jnp.maximum(0.0, fz[:-1, 0, :1]) + jnp.maximum(0.0, -fz[1:, 0, :1])
    )[:, None, :]
    pout_sp = (
        rcap * jnp.sum(jnp.maximum(0.0, fy[:, 1, :]), axis=-1, keepdims=True)
        + jnp.maximum(0.0, -fz[:-1, 0, :1]) + jnp.maximum(0.0, fz[1:, 0, :1])
    )[:, None, :]
    pin_np = (
        rcap * jnp.sum(jnp.maximum(0.0, fy[:, jm - 1, :]), axis=-1, keepdims=True)
        + jnp.maximum(0.0, fz[:-1, jm - 1, :1]) + jnp.maximum(0.0, -fz[1:, jm - 1, :1])
    )[:, None, :]
    pout_np = (
        rcap * jnp.sum(jnp.maximum(0.0, -fy[:, jm - 1, :]), axis=-1, keepdims=True)
        + jnp.maximum(0.0, -fz[:-1, jm - 1, :1]) + jnp.maximum(0.0, fz[1:, jm - 1, :1])
    )[:, None, :]

    pin = jnp.concatenate([
        jnp.broadcast_to(pin_sp, (nl, 1, im)),
        pin_int[:, 1:-1, :],
        jnp.broadcast_to(pin_np, (nl, 1, im)),
    ], axis=1)
    pout = jnp.concatenate([
        jnp.broadcast_to(pout_sp, (nl, 1, im)),
        pout_int[:, 1:-1, :],
        jnp.broadcast_to(pout_np, (nl, 1, im)),
    ], axis=1)

    rp = jnp.minimum(1.0, (qmax - qlow) * delp2 / (pin + esl))
    rm = jnp.minimum(1.0, (qlow - qmin) * delp2 / (pout + esl))

    fx_lim = fx * jnp.where(fx >= 0.0, jnp.minimum(jnp.roll(rm, 1, axis=-1), rp), jnp.minimum(rm, jnp.roll(rp, 1, axis=-1)))
    fy_f = fy[:, 1:, :]
    fy_lim_f = fy_f * jnp.where(fy_f >= 0.0, jnp.minimum(rm[:, :-1, :], rp[:, 1:, :]), jnp.minimum(rm[:, 1:, :], rp[:, :-1, :]))
    fy_lim = jnp.concatenate([jnp.zeros((nl, 1, im), dtype=q.dtype), fy_lim_f], axis=1)
    fz_if = fz[1:-1]
    fz_lim_if = fz_if * jnp.where(fz_if >= 0.0, jnp.minimum(rm[:-1], rp[1:]), jnp.minimum(rm[1:], rp[:-1]))
    z_f = jnp.zeros((1, jm, im), dtype=q.dtype)
    fz_lim = jnp.concatenate([z_f, fz_lim_if, z_f], axis=0)
    return fx_lim, fy_lim, fz_lim


def _qckxyz(dq):
    """Positive-definite negative mass filler (vectorized vertical borrowing + floor)."""
    nl = dq.shape[0]

    def _down(carry, k):
        # Borrow downward from layer k+1 to fill negative mass in layer k
        q_cur = carry[k]
        q_nxt = carry[k + 1]
        neg = q_cur < 0.0
        q_cur_new = jnp.where(neg, 0.0, q_cur)
        q_nxt_new = jnp.where(neg, q_nxt + q_cur, q_nxt)
        carry = carry.at[k].set(q_cur_new).at[k + 1].set(q_nxt_new)
        return carry, None

    dq_filled, _ = lax.scan(_down, dq, jnp.arange(nl - 1, dtype=jnp.int32))
    return dq_filled.at[nl - 1].set(jnp.maximum(dq_filled[nl - 1], 0.0))


@partial(
    jax.jit,
    static_argnames=(
        "iord", "jord", "kord", "cnst", "zcross", "mfct", "fill",
        "js0", "jn0", "j1", "j2",
    ),
)
def _tpcore_impl(
    q_all, ps1_in, ps2_in, u_in, v_in,
    dap, dbk, cose, acosp, dlat, dtdx, dtoa, rcap,
    js0: int, jn0: int, j1: int, j2: int,
    iord: int, jord: int, kord: int, cnst: int,
    zcross: bool, mfct: bool, fill: bool,
):
    """Core JIT-compiled 3D FFSL transport over ``q_all`` of shape ``(ntrace, nl, jm, im)``."""
    ntrace, nl, jm, im = q_all.shape

    # Step 1: delp2dyn (before polar averaging) and mid-step ps2
    delp2dyn = dap[:, None, None] + dbk[:, None, None] * ps2_in[None, :, :]
    ps2 = 0.5 * (ps1_in + ps2_in)

    # Step 2: C-grid Courant numbers
    dtdx5 = 0.5 * dtdx
    dtoa5 = 0.5 * dtoa
    crx_mid = dtdx5[None, 1:-1, None] * (u_in[:, 1:-1, :] + jnp.roll(u_in[:, 1:-1, :], 1, axis=-1))
    z_row = jnp.zeros((nl, 1, im), dtype=q_all.dtype)
    crx = jnp.concatenate([z_row, crx_mid, z_row], axis=1)
    cry_f = dtoa5 * (v_in[:, 1:, :] + v_in[:, :-1, :])
    cry = jnp.concatenate([z_row, cry_f], axis=1)

    # Step 3: Dynamic semi-Lagrangian cutoffs js(k), jn(k) per layer
    max_crx = jnp.max(jnp.abs(crx), axis=-1)  # (nl, jm)
    j_vec = jnp.arange(jm, dtype=jnp.int32)[None, :]  # (1, jm)
    gt1 = max_crx > 1.0
    s_band = gt1 & (j_vec >= j1 + 1) & (j_vec <= js0)
    js_k = jnp.maximum(j1, jnp.max(jnp.where(s_band, j_vec, j1), axis=-1))  # (nl,)
    n_band = gt1 & (j_vec >= jn0) & (j_vec <= j2 - 1)
    jn_k = jnp.minimum(j2, jnp.min(jnp.where(n_band, j_vec, j2), axis=-1))  # (nl,)
    is_ffsl = (j_vec <= js_k[:, None]) | (j_vec >= jn_k[:, None])  # (nl, jm)

    # Step 4: Polar cap averaging on ps1, ps2 and horizontal mass fluxes
    ps1_avg = ps1_in.at[0].set(jnp.mean(ps1_in[0])).at[jm - 1].set(jnp.mean(ps1_in[jm - 1]))
    ps2_avg = ps2.at[0].set(jnp.mean(ps2[0])).at[jm - 1].set(jnp.mean(ps2[jm - 1]))

    delp2_mid = dap[:, None, None] + dbk[:, None, None] * ps2_avg[None, :, :]
    ymass_f = cry[:, 1:, :] * (0.5 * cose[1:jm])[None, :, None] * (delp2_mid[:, 1:, :] + delp2_mid[:, :-1, :])
    ymass = jnp.concatenate([z_row, ymass_f], axis=1)

    fac_y = (acosp[1:-1] / dlat[1:-1])[None, :, None]
    dpi_int = (ymass[:, 1:jm - 1, :] - ymass[:, 2:jm, :]) * fac_y
    dpi_sp = jnp.broadcast_to((-rcap * jnp.sum(ymass[:, j1, :], axis=-1, keepdims=True))[:, None, :], (nl, 1, im))
    dpi_np = jnp.broadcast_to((rcap * jnp.sum(ymass[:, j2 + 1, :], axis=-1, keepdims=True))[:, None, :], (nl, 1, im))

    pu_int = 0.5 * (delp2_mid[:, 1:-1, :] + jnp.roll(delp2_mid[:, 1:-1, :], 1, axis=-1))
    pu = jnp.concatenate([z_row, pu_int, z_row], axis=1)
    xmass = pu * crx
    dpi_int = dpi_int + xmass[:, 1:-1, :] - jnp.roll(xmass[:, 1:-1, :], -1, axis=-1)
    dpi = jnp.concatenate([dpi_sp, dpi_int, dpi_np], axis=1)

    # Step 5: Upwind cell-center Courant numbers u, v
    crx_p = jnp.roll(crx, -1, axis=-1)
    u_cc = jnp.where(crx * crx_p > 0.0, jnp.where(crx > 0.0, crx, crx_p), 0.0)
    cry_s = cry[:, 1:jm - 1, :]
    cry_n = cry[:, 2:jm, :]
    v_cc_int = jnp.where(
        cry_s * cry_n > 0.0,
        jnp.where(cry_s > 0.0, cry_s, cry_n) / dlat[1:-1][None, :, None],
        0.0,
    )
    v_cc = jnp.concatenate([z_row, v_cc_int, z_row], axis=1)

    # Step 6: Hydrostatic vertical mass flux w and predicted ps2
    dg1 = jnp.sum(dpi, axis=0)
    ps2_pred = ps1_avg + dg1
    w_inc = dpi - dbk[:, None, None] * dg1[None, :, :]
    w_cum = jnp.cumsum(w_inc, axis=0)
    w = w_cum.at[nl - 1].set(0.0)

    delp1 = dap[:, None, None] + dbk[:, None, None] * ps1_avg[None, :, :]
    delp2 = dap[:, None, None] + dbk[:, None, None] * ps2_pred[None, :, :]
    delp = delp1 + dpi

    # Step 7: Transport each tracer (vectorized via vmap)
    j_int = jnp.arange(1, jm - 1, dtype=jnp.int32)[None, :, None]
    k_idx = jnp.arange(nl, dtype=jnp.int32)[:, None, None]
    i_idx = jnp.arange(im, dtype=jnp.int32)[None, None, :]

    def _advect_one(q):
        # Polar cap averaging
        q = q.at[:, 0, :].set(jnp.mean(q[:, 0, :], axis=-1, keepdims=True))
        q = q.at[:, jm - 1, :].set(jnp.mean(q[:, jm - 1, :], axis=-1, keepdims=True))

        dq = q * delp1

        # Cross-terms
        adx = _xadv(q, u_cc, is_ffsl)
        wk1 = q + 0.5 * adx

        # N-S advective cross-term for j = 1..jm-2: jt_1b = int(j_1b - v) -> 0-based jt0 = trunc((j+1) - v) - 1
        v_int = v_cc[:, 1:-1, :]
        jt_1b = jnp.trunc((j_int + 1).astype(jnp.float64) - v_int).astype(jnp.int32)
        jt0 = jnp.clip(jt_1b - 1, 0, jm - 2)
        wk2_int = q[:, 1:-1, :] + 0.5 * v_int * (q[k_idx, jt0, i_idx] - q[k_idx, jt0 + 1, i_idx])
        wk2 = jnp.concatenate([q[:, :1, :], wk2_int, q[:, -1:, :]], axis=1)

        # E-W flux-form xtp on wk2
        fx1, fx2 = _xtp(wk2, crx, pu, xmass, is_ffsl, iord)
        dq = dq + fx1 - jnp.roll(fx1, -1, axis=-1)

        # N-S flux-form ytp on wk1
        fy1, fy2 = _ytp(wk1, cry, ymass, dlat, jord)
        dq_int = dq[:, 1:-1, :] + (fy1[:, 1:jm - 1, :] - fy1[:, 2:jm, :]) * fac_y
        dq_sp = jnp.broadcast_to(
            (dq[:, 0, :1] - rcap * jnp.sum(fy1[:, j1, :], axis=-1, keepdims=True))[:, None, :],
            (nl, 1, im),
        )
        dq_np = jnp.broadcast_to(
            (dq[:, jm - 1, :1] + rcap * jnp.sum(fy1[:, j2 + 1, :], axis=-1, keepdims=True))[:, None, :],
            (nl, 1, im),
        )
        dq = jnp.concatenate([dq_sp, dq_int, dq_np], axis=1)

        # Vertical FZPPM
        qz = (dq / delp) if zcross else q
        dq, fz = _fzppm(qz, dq, w, delp, kord)

        # Optional 3D MFCT limiter
        if mfct:
            qlow = dq / delp2
            fx2, fy2, fz = _fct3d(q, qlow, delp2, fx2, fy2, fz, u_cc, v_cc, acosp, dlat, rcap)

        # Final antidiffusive update
        dq_fin_int = (
            dq[:, 1:-1, :]
            + fx2[:, 1:-1, :] - jnp.roll(fx2[:, 1:-1, :], -1, axis=-1)
            + (fy2[:, 1:jm - 1, :] - fy2[:, 2:jm, :]) * fac_y
            + fz[:-1, 1:-1, :] - fz[1:, 1:-1, :]
        )
        dq_fin_sp = jnp.broadcast_to(
            (
                dq[:, 0, :1]
                - rcap * jnp.sum(fy2[:, j1, :], axis=-1, keepdims=True)
                + fz[:-1, 0, :1] - fz[1:, 0, :1]
            )[:, None, :],
            (nl, 1, im),
        )
        dq_fin_np = jnp.broadcast_to(
            (
                dq[:, jm - 1, :1]
                + rcap * jnp.sum(fy2[:, j2 + 1, :], axis=-1, keepdims=True)
                + fz[:-1, jm - 1, :1] - fz[1:, jm - 1, :1]
            )[:, None, :],
            (nl, 1, im),
        )
        dq = jnp.concatenate([dq_fin_sp, dq_fin_int, dq_fin_np], axis=1)

        if fill:
            dq = _qckxyz(dq)

        return (dq / delp2) if cnst == 1 else (dq / delp2dyn)

    return jax.vmap(_advect_one)(q_all)


def advect_tracers(
    tracers,
    grid0,
    grid1,
    consts,
    *,
    iord: int = 2,
    jord: int = 2,
    kord: int = 3,
    cnst: int = 1,
    zcross: bool = True,
    mfct: bool = True,
    fill: bool = True,
):
    """Advect 3D tracers ``(n_tracers, nlev, nlat, nlon)`` in North-to-South order.

    Returns ``None`` immediately with zero overhead if ``tracers is None``.
    Requires ``consts.tpcore`` (automatically initialized when ``nlev >= 6``).
    """
    if tracers is None:
        return None
    geom = consts.tpcore
    if geom is None:
        raise ValueError("TPCORE tracer advection requires nlev >= 6 (consts.tpcore is None).")

    # Convert North->South fields to TPCORE's internal South->North convention
    q_sn = tracers[:, :, ::-1, :]
    ps1_sn = grid0.ps[::-1, :]
    ps2_sn = grid1.ps[::-1, :]
    u_sn = 0.5 * (grid0.u + grid1.u)[:, ::-1, :]
    v_sn = 0.5 * (grid0.v + grid1.v)[:, ::-1, :]

    dt_scale = consts.dycore.dt / float(consts.cfg.dt)
    q_next_sn = _tpcore_impl(
        q_sn, ps1_sn, ps2_sn, u_sn, v_sn,
        geom.dap, geom.dbk, geom.cose, geom.acosp, geom.dlat,
        geom.dtdx * dt_scale, geom.dtoa * dt_scale, geom.rcap,
        js0=geom.js0, jn0=geom.jn0, j1=geom.j1, j2=geom.j2,
        iord=iord, jord=jord, kord=kord, cnst=cnst,
        zcross=zcross, mfct=mfct, fill=fill,
    )
    return q_next_sn[:, :, ::-1, :]
