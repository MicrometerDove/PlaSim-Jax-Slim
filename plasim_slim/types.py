"""Core PyTree data structures for PlaSim-Jax-Slim.

All physical fields exchanged between the dynamical core and physics functions
use SI units and North-to-South grid layout ``(nlev, nlat, nlon)`` / ``(nlat, nlon)``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, NamedTuple, Optional, Tuple
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

RESOLUTION_NLAT = {
    "T21": 32,
    "T31": 48,
    "T42": 64,
    "T63": 96,
    "T85": 128,
}


def default_sigmah(nlev: int) -> Tuple[float, ...]:
    """PlaSim smooth non-uniform half-level sigma interfaces in (0, 1]."""
    if nlev < 2:
        raise ValueError(f"nlev must be >= 2 (got {nlev})")
    s = np.arange(1, nlev + 1, dtype=np.float64) / float(nlev)
    sh = 0.75 * s + 1.75 * (s ** 3) - 1.5 * (s ** 4)
    sh[-1] = 1.0
    return tuple(float(x) for x in sh)


def default_dt_for_nlat(nlat: int) -> float:
    """CFL-safe default timestep [s] for Earth-scale planets by Gaussian latitude count."""
    if nlat <= 32:
        return 2700.0
    if nlat <= 48:
        return 2160.0
    return float((1800 * 64) // nlat)


@dataclass(frozen=True)
class GridConfig:
    """Static grid geometry and timestep (hashable PyTree auxiliary metadata)."""

    nlat: int = 32
    sigmah: Tuple[float, ...] = ()
    dt: float = 2700.0
    nlsoil: int = 5

    def __post_init__(self):
        if self.nlat < 4 or self.nlat % 2 != 0:
            raise ValueError(f"nlat must be an even integer >= 4 (got {self.nlat})")
        if not self.sigmah:
            object.__setattr__(self, "sigmah", default_sigmah(10))
        else:
            sh = tuple(float(x) for x in self.sigmah)
            if len(sh) < 2:
                raise ValueError(f"sigmah must have length >= 2 (got {len(sh)})")
            if sh[0] <= 0.0 or any(b <= a for a, b in zip(sh, sh[1:])) or abs(sh[-1] - 1.0) > 1e-6:
                raise ValueError(f"sigmah must be strictly increasing in (0, 1] ending at 1.0 (got {sh})")
            object.__setattr__(self, "sigmah", sh)
        if self.dt <= 0.0:
            raise ValueError(f"dt must be > 0 (got {self.dt})")
        if self.nlsoil < 1:
            raise ValueError(f"nlsoil must be >= 1 (got {self.nlsoil})")

    @classmethod
    def from_resolution(
        cls,
        resolution: str = "T21",
        nlev: int = 10,
        *,
        dt: Optional[float] = None,
        sigmah: Optional[Tuple[float, ...]] = None,
        nlsoil: int = 5,
    ) -> "GridConfig":
        key = resolution.upper()
        if key not in RESOLUTION_NLAT:
            raise ValueError(f"Unknown resolution {resolution!r}. Choose from {sorted(RESOLUTION_NLAT)}.")
        nlat = RESOLUTION_NLAT[key]
        sh = default_sigmah(nlev) if sigmah is None else tuple(float(x) for x in sigmah)
        step_dt = default_dt_for_nlat(nlat) if dt is None else float(dt)
        return cls(nlat=nlat, sigmah=sh, dt=step_dt, nlsoil=int(nlsoil))

    @property
    def nlon(self) -> int:
        return 2 * self.nlat

    @property
    def nhor(self) -> int:
        return self.nlon * self.nlat

    @property
    def ntru(self) -> int:
        return (self.nlon - 1) // 3

    @property
    def ntp1(self) -> int:
        return self.ntru + 1

    @property
    def ncsp(self) -> int:
        return (self.ntru + 1) * (self.ntru + 2) // 2

    @property
    def nesp(self) -> int:
        return 2 * self.ncsp

    @property
    def nlev(self) -> int:
        return len(self.sigmah)

    @property
    def resolution_name(self) -> str:
        return f"T{self.ntru}"


class PlanetParams(NamedTuple):
    """Differentiable planetary physical constants (SI units)."""

    radius: jax.Array    # Planetary radius a [m]
    gravity: jax.Array   # Surface gravity g [m s^-2]
    omega: jax.Array     # Sidereal rotation rate Omega [rad s^-1] (signed; 0 or <0 allowed)
    r_dry: jax.Array     # Dry gas constant R_d [J kg^-1 K^-1]
    cp_dry: jax.Array    # Dry specific heat c_p [J kg^-1 K^-1]
    p_ref: jax.Array     # Reference global mean surface pressure [Pa]
    t_ref: jax.Array     # Isothermal reference temperature T_0 [K]


def make_planet(
    *,
    radius: float = 6371220.0,
    gravity: float = 9.80665,
    omega: float = 2.0 * math.pi / 86164.0916,
    r_dry: float = 287.0,
    cp_dry: float = 1003.5,
    p_ref: float = 101100.0,
    t_ref: float = 250.0,
) -> PlanetParams:
    """Build differentiable ``PlanetParams`` (defaults to Earth-like dry constants)."""
    return PlanetParams(
        radius=jnp.asarray(float(radius), dtype=jnp.float64),
        gravity=jnp.asarray(float(gravity), dtype=jnp.float64),
        omega=jnp.asarray(float(omega), dtype=jnp.float64),
        r_dry=jnp.asarray(float(r_dry), dtype=jnp.float64),
        cp_dry=jnp.asarray(float(cp_dry), dtype=jnp.float64),
        p_ref=jnp.asarray(float(p_ref), dtype=jnp.float64),
        t_ref=jnp.asarray(float(t_ref), dtype=jnp.float64),
    )


class OrbitParams(NamedTuple):
    """Differentiable Keplerian orbital & stellar forcing parameters (SI + radians)."""

    solar_const: jax.Array     # Stellar flux at 1 semi-major axis S_0 [W m^-2]
    solar_day: jax.Array       # Mean solar day length [s]
    orbital_period: jax.Array  # Orbital period [s]
    eccen: jax.Array           # Orbital eccentricity e in [0, 1)
    obliq: jax.Array           # Planetary obliquity [rad]
    lon_peri: jax.Array        # Solar longitude L_s of perihelion [rad]
    ve_time: jax.Array         # Simulation time [s] of vernal equinox (L_s = 0)


def make_orbit(
    *,
    solar_const: float = 1361.0,
    solar_day: float = 86400.0,
    orbital_period: float = 360.0 * 86400.0,
    eccen: float = 0.0167,
    obliq_deg: float = 23.44,
    lon_peri_deg: float = 282.7,
    ve_time: float = 0.0,
) -> OrbitParams:
    """Build differentiable ``OrbitParams``."""
    return OrbitParams(
        solar_const=jnp.asarray(float(solar_const), dtype=jnp.float64),
        solar_day=jnp.asarray(float(solar_day), dtype=jnp.float64),
        orbital_period=jnp.asarray(float(orbital_period), dtype=jnp.float64),
        eccen=jnp.asarray(float(eccen), dtype=jnp.float64),
        obliq=jnp.asarray(math.radians(float(obliq_deg)), dtype=jnp.float64),
        lon_peri=jnp.asarray(math.radians(float(lon_peri_deg)), dtype=jnp.float64),
        ve_time=jnp.asarray(float(ve_time), dtype=jnp.float64),
    )


class PhysicsParams(NamedTuple):
    """Differentiable baseline dry terrestrial physics parameters."""

    # Two-stream semi-grey radiation
    tau_sw_0: jax.Array        # Column SW optical depth
    sw_exp: jax.Array          # SW vertical power-law exponent in sigma
    tau_lw_0: jax.Array        # Column LW diffuse optical depth
    lw_linear_frac: jax.Array  # Linear fraction f_l in f_l*sigma + (1-f_l)*sigma^4
    # Boundary layer & vertical diffusion
    u_min: jax.Array           # Minimum surface wind floor [m s^-1]
    vdiff_lamm: jax.Array      # Asymptotic Blackadar mixing length [m]
    vdiff_b: jax.Array         # Louis stability parameter b
    vdiff_c: jax.Array         # Louis stability parameter c
    vdiff_d: jax.Array         # Louis stability parameter d
    t_scale: jax.Array         # Reference temperature for mixing-length height [K]
    # Subsurface bottom boundary
    geothermal_flux: jax.Array # Upward geothermal heat flux [W m^-2]


def make_physics(
    *,
    tau_sw_0: float = 0.15,
    sw_exp: float = 1.0,
    tau_lw_0: float = 1.5,
    lw_linear_frac: float = 0.2,
    u_min: float = 1.0,
    vdiff_lamm: float = 160.0,
    vdiff_b: float = 5.0,
    vdiff_c: float = 5.0,
    vdiff_d: float = 5.0,
    t_scale: float = 250.0,
    geothermal_flux: float = 0.0,
) -> PhysicsParams:
    """Build differentiable baseline ``PhysicsParams``."""
    return PhysicsParams(
        tau_sw_0=jnp.asarray(float(tau_sw_0), dtype=jnp.float64),
        sw_exp=jnp.asarray(float(sw_exp), dtype=jnp.float64),
        tau_lw_0=jnp.asarray(float(tau_lw_0), dtype=jnp.float64),
        lw_linear_frac=jnp.asarray(float(lw_linear_frac), dtype=jnp.float64),
        u_min=jnp.asarray(float(u_min), dtype=jnp.float64),
        vdiff_lamm=jnp.asarray(float(vdiff_lamm), dtype=jnp.float64),
        vdiff_b=jnp.asarray(float(vdiff_b), dtype=jnp.float64),
        vdiff_c=jnp.asarray(float(vdiff_c), dtype=jnp.float64),
        vdiff_d=jnp.asarray(float(vdiff_d), dtype=jnp.float64),
        t_scale=jnp.asarray(float(t_scale), dtype=jnp.float64),
        geothermal_flux=jnp.asarray(float(geothermal_flux), dtype=jnp.float64),
    )


class StaticFields(NamedTuple):
    """Time-invariant 2D/3D planetary surface & subsurface properties (SI units)."""

    orography: jax.Array   # (nlat, nlon) surface geopotential Phi_s = g * z [m^2 s^-2]
    albedo: jax.Array      # (nlat, nlon) broadband SW surface albedo [0..1]
    emissivity: jax.Array  # (nlat, nlon) broadband LW surface emissivity [0..1]
    z0: jax.Array          # (nlat, nlon) aerodynamic roughness length [m]
    soil_cap: jax.Array    # (nlsoil, nlat, nlon) volumetric heat capacity [J m^-3 K^-1]
    soil_cond: jax.Array   # (nlsoil, nlat, nlon) thermal conductivity [W m^-1 K^-1]
    soil_dz: jax.Array     # (nlsoil,) subsurface layer thicknesses [m]


class LegendrePack(NamedTuple):
    """Pre-packed triangular Legendre tensors for zero-scatter spectral transforms."""

    qi_mn: jax.Array       # (nlat, ntp1, ntp1)
    qj_mn: jax.Array       # (nlat, ntp1, ntp1)
    qu_mn: jax.Array       # (nlat, ntp1, ntp1)
    qv_mn: jax.Array       # (nlat, ntp1, ntp1)
    qc_mn: jax.Array       # (nlat//2, ntp1, ntp1)
    qe_mn: jax.Array       # (nlat//2, ntp1, ntp1)
    qm_mn: jax.Array       # (nlat//2, ntp1, ntp1)
    qq_mn: jax.Array       # (nlat//2, ntp1, ntp1)
    tri_idx: jax.Array     # (ntp1, ntp1) int32
    tri_mask: jax.Array    # (ntp1, ntp1) bool
    m_idx: jax.Array       # (ncsp,) int32
    n_idx: jax.Array       # (ncsp,) int32
    sym_mn: jax.Array      # (ntp1, ntp1) bool
    m_vals: jax.Array      # (1, nlon//2) float64


class DycoreConsts(NamedTuple):
    """Precomputed spectral, vertical, semi-implicit, and dissipation operators."""

    # Coordinates & quadrature weights
    lat: jax.Array         # (nlat,) Gaussian latitudes [rad], North -> South
    lon: jax.Array         # (nlon,) longitudes [rad] in [0, 2*pi)
    sid: jax.Array         # (nlat,) sin(lat)
    cola: jax.Array        # (nlat,) cos(lat)
    gwd: jax.Array         # (nlat,) Gaussian quadrature weights (sum = 2)
    rcsq: jax.Array        # (nhor,) 1 / cos^2(lat)
    # Vertical sigma grid
    sigma: jax.Array       # (nlev,) full-level sigma
    sigmah: jax.Array      # (nlev,) bottom half-level sigma (ends at 1.0)
    sigma_i: jax.Array     # (nlev+1,) all half-level interfaces [0, sigmah...]
    dsigma: jax.Array      # (nlev,) layer sigma thicknesses
    rdsig: jax.Array       # (nlev,) 0.5 / dsigma
    # Semi-implicit Hoskins-Simmons matrices
    t0: jax.Array          # (nlev,) nondimensional reference temperature
    t01s2: jax.Array       # (nlev,) vertical reference T differences
    tkp: jax.Array         # (nlev,) kappa * t0
    c_mat: jax.Array       # (nlev, nlev)
    g_mat: jax.Array       # (nlev, nlev)
    tau_mat: jax.Array     # (nlev, nlev)
    bm1: jax.Array         # (ntru, nlev, nlev) Helmholtz inverse
    # Spectral topography, wavenumber & damping
    sop: jax.Array         # (nesp,) nondimensional spectral orography
    rnindex: jax.Array     # (nesp,) total wavenumber n
    sakpp: jax.Array       # (nlev, nesp) spectral hyperdiffusion operator
    tfrc: jax.Array        # (nlev,) nondimensional Rayleigh sponge friction
    tdissd: jax.Array      # (nlev,) divergence hyperdiffusion rate
    tdissz: jax.Array      # (nlev,) vorticity hyperdiffusion rate
    tdisst: jax.Array      # (nlev,) temperature hyperdiffusion rate
    # Dimensionless scalings & timestep
    omega_ref: jax.Array   # Reference inverse timescale [rad s^-1] (always > 0)
    cv: jax.Array          # Velocity scale a * omega_ref [m s^-1]
    ct: jax.Array          # Temperature scale cv^2 / r_dry [K]
    plavor: jax.Array      # Dimensionless planetary vorticity (omega / omega_ref) * sqrt(8/3)
    dt: jax.Array          # Physical timestep [s]
    dt2: jax.Array         # 2 * dt [s] (leapfrog atmospheric tendency step)
    delt: jax.Array        # Dimensionless timestep omega_ref * dt
    delt2: jax.Array       # 2 * delt
    pnu: jax.Array         # Robert-Asselin time filter coefficient
    pnu21: jax.Array       # 1 - 2 * pnu
    dampsp: jax.Array      # Optional top-level diffusive sponge coefficient
    # Pre-packed zero-scatter Legendre tensors
    lp: LegendrePack


_SLIM_CONST_FIELDS = ("planet", "orbit", "physics", "static", "dycore", "tpcore")


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SlimConsts:
    """Complete time-invariant model parameters and operators (JAX PyTree)."""

    cfg: GridConfig
    planet: PlanetParams
    orbit: OrbitParams
    physics: PhysicsParams
    static: StaticFields
    dycore: DycoreConsts
    tpcore: Optional[Any] = None  # TpcoreGeom (built when nlev >= 6)

    @property
    def dt(self) -> jax.Array:
        return self.dycore.dt

    @property
    def dt2(self) -> jax.Array:
        return self.dycore.dt2

    def tree_flatten(self):
        return tuple(getattr(self, f) for f in _SLIM_CONST_FIELDS), self.cfg

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(cfg=aux_data, **dict(zip(_SLIM_CONST_FIELDS, children)))


class DynState(NamedTuple):
    """Spectral leapfrog dynamical state: current level (t) and filtered previous (t - dt)."""

    sd: jax.Array   # (nlev, nesp) divergence
    st: jax.Array   # (nlev, nesp) temperature anomaly
    sz: jax.Array   # (nlev, nesp) absolute vorticity
    sp: jax.Array   # (nesp,) ln(ps / p_ref)
    sdm: jax.Array  # (nlev, nesp) previous filtered divergence
    stm: jax.Array  # (nlev, nesp) previous filtered temperature anomaly
    szm: jax.Array  # (nlev, nesp) previous filtered absolute vorticity
    spm: jax.Array  # (nesp,) previous filtered ln(ps / p_ref)


class SurfaceState(NamedTuple):
    """Surface skin and N-layer subsurface thermal state [K]."""

    ts: jax.Array     # (nlat, nlon) surface temperature [K]
    t_sub: jax.Array  # (nlsoil, nlat, nlon) subsurface layer temperatures [K]


class SlimState(NamedTuple):
    """Prognostic state for the baseline thin-atmosphere terrestrial planet GCM."""

    step: jax.Array                 # int32 scalar
    time: jax.Array                 # float64 scalar [s]
    dyn: DynState
    sfc: SurfaceState
    tracers: Optional[jax.Array] = None  # (n_tracers, nlev, nlat, nlon) or None


class GridFields(NamedTuple):
    """Physical grid-space atmospheric fields (SI units, North -> South)."""

    u: jax.Array        # (nlev, nlat, nlon) zonal wind [m s^-1]
    v: jax.Array        # (nlev, nlat, nlon) meridional wind [m s^-1]
    T: jax.Array        # (nlev, nlat, nlon) temperature [K]
    ps: jax.Array       # (nlat, nlon) surface pressure [Pa]
    omega_p: jax.Array  # (nlev, nlat, nlon) pressure vertical velocity dp/dt [Pa s^-1]


class SurfaceFluxes(NamedTuple):
    """Physical grid-space surface turbulent exchange diagnostics (SI units)."""

    sh: jax.Array     # (nlat, nlon) sensible heat flux INTO surface (+ downward) [W m^-2]
    taux: jax.Array   # (nlat, nlon) zonal surface wind stress [Pa]
    tauy: jax.Array   # (nlat, nlon) meridional surface wind stress [Pa]
    ustar: jax.Array  # (nlat, nlon) friction velocity [m s^-1]
    ch: jax.Array     # (nlat, nlon) scalar transfer velocity C_H * |V| [m s^-1]
    cm: jax.Array     # (nlat, nlon) momentum transfer velocity C_M * |V| [m s^-1]
