"""Continuous-time Keplerian orbital geometry and stellar insolation.

Provides independent, switch-free pure functions for:
  - ``kepler_insolation``: diurnal-cycle insolation for any eccentricity,
    obliquity, solar day, and orbital period.
  - ``daily_mean_insolation``: analytical diurnally averaged insolation.
  - ``tidally_locked_insolation``: synchronous-rotation permanent dayside.
"""
from __future__ import annotations

from typing import Tuple
import jax
import jax.numpy as jnp

from .types import OrbitParams, SlimConsts

jax.config.update("jax_enable_x64", True)


def _solve_kepler(mean_anomaly: jax.Array, eccen: jax.Array) -> jax.Array:
    """Solve Kepler's equation ``E - e * sin(E) = M`` via 8 differentiable Newton steps."""
    m_wrap = jnp.mod(mean_anomaly + jnp.pi, 2.0 * jnp.pi) - jnp.pi
    e = m_wrap + eccen * jnp.sin(m_wrap)
    for _ in range(8):
        e = e - (e - eccen * jnp.sin(e) - m_wrap) / (1.0 - eccen * jnp.cos(e))
    return e


def orbital_state(time: jax.Array, orbit: OrbitParams) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """Compute ``(declination [rad], dist2 = (a/r)^2, solar_longitude L_s [rad])`` at ``time`` [s]."""
    e = orbit.eccen
    sqrt_1me = jnp.sqrt(jnp.maximum(1.0 - e, 1.0e-12))
    sqrt_1pe = jnp.sqrt(1.0 + e)

    # Mean anomaly at vernal equinox (L_s = 0 => true anomaly nu = -lon_peri)
    nu_ve = -orbit.lon_peri
    E_ve = 2.0 * jnp.arctan2(sqrt_1me * jnp.sin(0.5 * nu_ve), sqrt_1pe * jnp.cos(0.5 * nu_ve))
    M_ve = E_ve - e * jnp.sin(E_ve)

    M = M_ve + 2.0 * jnp.pi * (time - orbit.ve_time) / orbit.orbital_period
    E = _solve_kepler(M, e)

    nu = 2.0 * jnp.arctan2(sqrt_1pe * jnp.sin(0.5 * E), sqrt_1me * jnp.cos(0.5 * E))
    ls = jnp.mod(nu + orbit.lon_peri, 2.0 * jnp.pi)
    sin_decl = jnp.clip(jnp.sin(orbit.obliq) * jnp.sin(ls), -1.0, 1.0)
    decl = jnp.arcsin(sin_decl)
    r_over_a = 1.0 - e * jnp.cos(E)
    dist2 = 1.0 / (r_over_a * r_over_a)
    return decl, dist2, ls


def kepler_insolation(time: jax.Array, consts: SlimConsts) -> Tuple[jax.Array, jax.Array]:
    """Instantaneous cosine of solar zenith angle ``mu0 (nlat, nlon)`` and ``dist2``."""
    decl, dist2, _ = orbital_state(time, consts.orbit)
    sid = consts.dycore.sid[:, None]
    cola = consts.dycore.cola[:, None]
    lon = consts.dycore.lon[None, :]
    hour_angle = 2.0 * jnp.pi * (time / consts.orbit.solar_day) + lon - jnp.pi
    cos_z = sid * jnp.sin(decl) + cola * jnp.cos(decl) * jnp.cos(hour_angle)
    return jnp.maximum(cos_z, 0.0), dist2


def daily_mean_insolation(time: jax.Array, consts: SlimConsts) -> Tuple[jax.Array, jax.Array]:
    """Analytical diurnal-mean ``mu0 (nlat, nlon)`` and ``dist2`` (no diurnal cycle)."""
    decl, dist2, _ = orbital_state(time, consts.orbit)
    sid = consts.dycore.sid
    cola = consts.dycore.cola
    tan_lat = sid / jnp.maximum(cola, 1.0e-12)
    cos_h0 = jnp.clip(-tan_lat * jnp.tan(decl), -1.0, 1.0)
    h0 = jnp.arccos(cos_h0)
    mu0_1d = jnp.maximum((h0 * sid * jnp.sin(decl) + cola * jnp.cos(decl) * jnp.sin(h0)) / jnp.pi, 0.0)
    mu0 = jnp.broadcast_to(mu0_1d[:, None], (consts.cfg.nlat, consts.cfg.nlon))
    return mu0, dist2


def tidally_locked_insolation(
    consts: SlimConsts,
    substellar_lon: float | jax.Array = jnp.pi,
    substellar_lat: float | jax.Array = 0.0,
) -> Tuple[jax.Array, jax.Array]:
    """Permanent dayside ``mu0 (nlat, nlon)`` and ``dist2 = 1.0`` for synchronous rotators."""
    sid = consts.dycore.sid[:, None]
    cola = consts.dycore.cola[:, None]
    lon = consts.dycore.lon[None, :]
    cos_z = (
        sid * jnp.sin(substellar_lat)
        + cola * jnp.cos(substellar_lat) * jnp.cos(lon - substellar_lon)
    )
    return jnp.maximum(cos_z, 0.0), jnp.asarray(1.0, dtype=jnp.float64)
