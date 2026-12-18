"""Differentiable enthalpy-conserving dry convective adjustment (DCA).

Mixes any super-adiabatic vertical layers (``theta_k < theta_{k+1}``) to a
neutrally stratified potential temperature while conserving column dry enthalpy
and mixing any 3D tracers mass-conservingly. Uses a fixed-bound ``lax.scan``
instead of ``lax.while_loop`` so reverse-mode ``jax.grad`` works out of the box.
"""
from __future__ import annotations

from typing import Optional, Tuple
import jax
import jax.numpy as jnp
from jax import lax

from .types import GridFields, SlimConsts

jax.config.update("jax_enable_x64", True)


def dry_convection(
    grid: GridFields,
    tracers: Optional[jax.Array],
    dT_in: jax.Array,
    consts: SlimConsts,
) -> Tuple[jax.Array, Optional[jax.Array]]:
    """Apply dry convective adjustment to ``T + dT_in * dt2`` and optional ``tracers``.

    Returns:
      ``(dT_dca, tracers_next)`` where ``dT_dca`` has shape ``(nlev, nlat, nlon)``
      in ``[K s^-1]`` (additive tendency for ``dycore_finalize``).
    """
    dy = consts.dycore
    dt2 = dy.dt2
    akap = consts.planet.r_dry / consts.planet.cp_dry
    nlev, nlat, nlon = grid.T.shape
    ncol = nlat * nlon

    sig = dy.sigma
    dsig = dy.dsigma
    zskap = sig ** akap

    zt = (grid.T + dT_in * dt2).reshape((nlev, ncol))
    zth0 = zt / zskap[:, None]
    has_tr = tracers is not None
    ntr = tracers.shape[0] if has_tr else 0
    ztr0 = tracers.reshape((ntr, nlev, ncol)) if has_tr else jnp.zeros((1, nlev, ncol), dtype=zt.dtype)

    k_1b_all = jnp.arange(1, nlev + 1, dtype=jnp.int32)[:, None]
    k_1b_m = jnp.arange(1, nlev, dtype=jnp.int32)

    def _one_pass(carry, _):
        zth, ztr = carry
        icon = jnp.zeros((ncol,), dtype=jnp.int32)
        ibase = jnp.zeros((ncol,), dtype=jnp.int32)
        itop = jnp.full((ncol,), nlev, dtype=jnp.int32)
        ztht = jnp.zeros((ncol,), dtype=jnp.float64)
        zsum1 = jnp.ones((ncol,), dtype=jnp.float64)
        zsum2 = jnp.zeros((ncol,), dtype=jnp.float64)
        zsumq1 = jnp.ones((ncol,), dtype=jnp.float64)
        zsumq2 = jnp.zeros((ztr.shape[0], ncol), dtype=jnp.float64)
        ztrt = jnp.zeros((ztr.shape[0], ncol), dtype=jnp.float64)

        # Find lowest super-adiabatic adjacent pair
        def _find(c, xs):
            ic, ib, it, s1, s2, sq1, sq2, tht, trt = c
            jlev_1b, sk_k, sk_kp, ds_k, ds_kp, th_k, th_kp, tr_k, tr_kp = xs
            unst = th_k < th_kp
            ns1 = sk_kp * ds_kp + sk_k * ds_k
            ns2 = sk_kp * ds_kp * th_kp + sk_k * ds_k * th_k
            nsq1 = ds_kp + ds_k
            nsq2 = ds_kp * tr_kp + ds_k * tr_k
            return (
                jnp.where(unst, 1, ic),
                jnp.where(unst, jlev_1b + 1, ib),
                jnp.where(unst, jlev_1b - 1, it),
                jnp.where(unst, ns1, s1),
                jnp.where(unst, ns2, s2),
                jnp.where(unst, nsq1, sq1),
                jnp.where(unst[None, :], nsq2, sq2),
                jnp.where(unst, ns2 / ns1, tht),
                jnp.where(unst[None, :], nsq2 / nsq1, trt),
            ), None

        (icon, ibase, itop, zsum1, zsum2, zsumq1, zsumq2, ztht, ztrt), _ = lax.scan(
            _find,
            (icon, ibase, itop, zsum1, zsum2, zsumq1, zsumq2, ztht, ztrt),
            (
                k_1b_m, zskap[:-1], zskap[1:], dsig[:-1], dsig[1:],
                zth[:-1, :], zth[1:, :],
                jnp.swapaxes(ztr[:, :-1, :], 0, 1),
                jnp.swapaxes(ztr[:, 1:, :], 0, 1),
            ),
        )

        # Extend convective top upward while layers above remain unstable w.r.t. mixed theta
        if nlev > 2:
            def _ext(c, xs):
                it, s1, s2, sq1, sq2, tht, trt = c
                jlev_1b, sk_k, ds_k, th_k, tr_k = xs
                ext = (it == jlev_1b) & (th_k < tht)
                ns1 = s1 + sk_k * ds_k
                ns2 = s2 + sk_k * ds_k * th_k
                nsq1 = sq1 + ds_k
                nsq2 = sq2 + ds_k * tr_k
                return (
                    jnp.where(ext, jlev_1b - 1, it),
                    jnp.where(ext, ns1, s1),
                    jnp.where(ext, ns2, s2),
                    jnp.where(ext, nsq1, sq1),
                    jnp.where(ext[None, :], nsq2, sq2),
                    jnp.where(ext, ns2 / ns1, tht),
                    jnp.where(ext[None, :], nsq2 / nsq1, trt),
                ), None

            (itop, zsum1, zsum2, zsumq1, zsumq2, ztht, ztrt), _ = lax.scan(
                _ext,
                (itop, zsum1, zsum2, zsumq1, zsumq2, ztht, ztrt),
                (
                    jnp.arange(nlev - 2, 0, -1, dtype=jnp.int32),
                    zskap[:-2][::-1],
                    dsig[:-2][::-1],
                    zth[:-2, :][::-1],
                    jnp.swapaxes(ztr[:, :-2, :], 0, 1)[::-1],
                ),
            )

        in_mix = (icon[None, :] > 0) & (k_1b_all > itop[None, :]) & (k_1b_all <= ibase[None, :])
        zth_n = jnp.where(in_mix, ztht[None, :], zth)
        ztr_n = jnp.where(in_mix[None, :, :], ztrt[:, None, :], ztr) if has_tr else ztr
        return (zth_n, ztr_n), None

    (zth_f, ztr_f), _ = lax.scan(_one_pass, (zth0, ztr0), None, length=2 * nlev)
    dT_dca = ((zth_f * zskap[:, None] - zt) / dt2).reshape((nlev, nlat, nlon))
    tracers_next = ztr_f.reshape((ntr, nlev, nlat, nlon)) if has_tr else None
    return dT_dca, tracers_next
