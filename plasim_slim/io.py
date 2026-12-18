"""Generic PyTree FP64 restart I/O, zero-dependency CF-1.8 NetCDF, and optional .sra reader.

``save_restart`` / ``load_restart`` operate on arbitrary JAX PyTrees (including
user-defined planetary ``State`` containers) via ``jax.tree_util``, guaranteeing
bit-for-bit FP64 continuation without hardcoding state field lists.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

_RESTART_VERSION = 1


# =============================================================================
# 1. Generic PyTree Lossless FP64 Restart (.npz)
# =============================================================================

def save_restart(
    path: Union[str, Path],
    state: Any,
    *,
    metadata: Optional[Mapping[str, Any]] = None,
    compressed: bool = True,
) -> Path:
    """Save any JAX PyTree ``state`` losslessly to a portable ``.npz`` checkpoint."""
    out_path = Path(path)
    if out_path.suffix != ".npz":
        out_path = out_path.with_suffix(".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    leaves, _ = jax.tree_util.tree_flatten(state)
    payload: Dict[str, np.ndarray] = {
        "__version__": np.asarray(_RESTART_VERSION, dtype=np.int32),
        "__n_leaves__": np.asarray(len(leaves), dtype=np.int32),
        "__metadata__": np.asarray(json.dumps(dict(metadata or {}), sort_keys=True)),
    }
    for i, leaf in enumerate(leaves):
        payload[f"leaf/{i:04d}"] = np.asarray(leaf)

    saver = np.savez_compressed if compressed else np.savez
    saver(out_path, **payload)
    return out_path


def load_restart(
    path: Union[str, Path],
    template_state: Any,
    *,
    return_metadata: bool = False,
) -> Any:
    """Restore a PyTree matching ``template_state`` bit-for-bit from a ``.npz`` checkpoint."""
    in_path = Path(path)
    if not in_path.exists() and in_path.with_suffix(".npz").exists():
        in_path = in_path.with_suffix(".npz")

    tmpl_leaves, treedef = jax.tree_util.tree_flatten(template_state)
    with np.load(in_path, allow_pickle=False) as z:
        ver = int(z["__version__"])
        if ver != _RESTART_VERSION:
            raise ValueError(f"Unsupported restart version {ver} in {in_path}")
        n_leaves = int(z["__n_leaves__"])
        if n_leaves != len(tmpl_leaves):
            raise ValueError(
                f"Checkpoint has {n_leaves} leaves, but template_state has {len(tmpl_leaves)}"
            )
        meta = json.loads(str(z["__metadata__"].item()))
        restored = []
        for i, tmpl in enumerate(tmpl_leaves):
            arr = z[f"leaf/{i:04d}"]
            restored.append(jnp.asarray(arr, dtype=jnp.asarray(tmpl).dtype))

    state = jax.tree_util.tree_unflatten(treedef, restored)
    return (state, meta) if return_metadata else state


# =============================================================================
# 2. Zero-Dependency NetCDF-3 (64-bit Offset, CDF-2) Writer & Reader
# =============================================================================

_MAGIC_CDF2 = b"CDF\x02"
_MAGIC_CDF1 = b"CDF\x01"
_NC_DIMENSION = 0x0000000A
_NC_VARIABLE = 0x0000000B
_NC_ATTRIBUTE = 0x0000000C
_ABSENT = b"\x00\x00\x00\x00\x00\x00\x00\x00"

_NC_BYTE, _NC_CHAR, _NC_SHORT, _NC_INT, _NC_FLOAT, _NC_DOUBLE = 1, 2, 3, 4, 5, 6

_NC_TYPE_TO_DTYPE = {
    _NC_BYTE: np.dtype(">i1"),
    _NC_CHAR: np.dtype("S1"),
    _NC_SHORT: np.dtype(">i2"),
    _NC_INT: np.dtype(">i4"),
    _NC_FLOAT: np.dtype(">f4"),
    _NC_DOUBLE: np.dtype(">f8"),
}

_NP_KIND_TO_NC_TYPE = {
    np.dtype("int8"): (_NC_BYTE, np.dtype(">i1")),
    np.dtype("int16"): (_NC_SHORT, np.dtype(">i2")),
    np.dtype("int32"): (_NC_INT, np.dtype(">i4")),
    np.dtype("int64"): (_NC_INT, np.dtype(">i4")),
    np.dtype("float32"): (_NC_FLOAT, np.dtype(">f4")),
    np.dtype("float64"): (_NC_DOUBLE, np.dtype(">f8")),
}


def _pad4(n: int) -> int:
    return (4 - (n % 4)) % 4


def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack(">I", len(raw)) + raw + (b"\x00" * _pad4(len(raw)))


def _pack_attr_value(val: Any) -> Tuple[int, int, bytes]:
    if isinstance(val, str):
        raw = val.encode("utf-8")
        return _NC_CHAR, len(raw), raw + (b"\x00" * _pad4(len(raw)))
    if isinstance(val, (bool, np.bool_, int, np.integer)):
        raw = np.asarray([int(val)], dtype=">i4").tobytes()
        return _NC_INT, 1, raw
    if isinstance(val, (float, np.floating)):
        raw = np.asarray([float(val)], dtype=">f8").tobytes()
        return _NC_DOUBLE, 1, raw
    arr = np.asarray(val)
    nc_t, be_dt = _NP_KIND_TO_NC_TYPE.get(arr.dtype, (_NC_DOUBLE, np.dtype(">f8")))
    raw = np.ascontiguousarray(arr.ravel(), dtype=be_dt).tobytes()
    return nc_t, int(arr.size), raw + (b"\x00" * _pad4(len(raw)))


def _pack_att_list(attrs: Mapping[str, Any]) -> bytes:
    if not attrs:
        return _ABSENT
    parts = [struct.pack(">II", _NC_ATTRIBUTE, len(attrs))]
    for k, v in attrs.items():
        nc_t, nelems, payload = _pack_attr_value(v)
        parts.append(_pack_string(str(k)))
        parts.append(struct.pack(">II", nc_t, nelems))
        parts.append(payload)
    return b"".join(parts)


def write_netcdf(
    path: Union[str, Path],
    dimensions: Mapping[str, int],
    variables: Mapping[str, Tuple[Sequence[str], np.ndarray, Mapping[str, Any]]],
    global_attrs: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write a NetCDF-3 64-bit-offset (``CDF-2``) file with zero external dependencies."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dim_names = list(dimensions.keys())
    dim_id = {name: i for i, name in enumerate(dim_names)}
    if dim_names:
        dim_parts = [struct.pack(">II", _NC_DIMENSION, len(dim_names))]
        for name in dim_names:
            length = int(dimensions[name])
            if length <= 0:
                raise ValueError(f"Dimension {name!r} must be > 0 (got {length})")
            dim_parts.append(_pack_string(name))
            dim_parts.append(struct.pack(">I", length))
        dim_bytes = b"".join(dim_parts)
    else:
        dim_bytes = _ABSENT

    gatt_bytes = _pack_att_list(global_attrs or {})
    var_entries: List[Tuple[str, List[int], Mapping[str, Any], int, bytes, int]] = []
    for vname, (vdims, arr, vattrs) in variables.items():
        a = np.asarray(arr)
        if a.dtype == np.dtype("bool"):
            a = a.astype(np.int32)
        vdim_list = list(vdims)
        expected = tuple(int(dimensions[d]) for d in vdim_list)
        if a.shape != expected:
            raise ValueError(f"Variable {vname!r} shape {a.shape} != dims {vdim_list} {expected}")
        nc_t, be_dt = _NP_KIND_TO_NC_TYPE.get(a.dtype, (_NC_DOUBLE, np.dtype(">f8")))
        raw = np.ascontiguousarray(a, dtype=be_dt).tobytes()
        padded = raw + (b"\x00" * _pad4(len(raw)))
        var_entries.append((vname, [dim_id[d] for d in vdim_list], vattrs or {}, nc_t, padded, len(padded)))

    def _build_header(begins: Sequence[int]) -> bytes:
        parts = [_MAGIC_CDF2, struct.pack(">I", 0), dim_bytes, gatt_bytes]
        if not var_entries:
            parts.append(_ABSENT)
        else:
            parts.append(struct.pack(">II", _NC_VARIABLE, len(var_entries)))
            for (vname, vdim_ids, vattrs, nc_t, _, vsize), begin in zip(var_entries, begins):
                parts.append(_pack_string(vname))
                parts.append(struct.pack(">I", len(vdim_ids)))
                if vdim_ids:
                    parts.append(struct.pack(f">{len(vdim_ids)}I", *vdim_ids))
                parts.append(_pack_att_list(vattrs))
                parts.append(struct.pack(">IIQ", nc_t, min(vsize, 0xFFFFFFFF), begin))
        return b"".join(parts)

    hdr_len = len(_build_header([0] * len(var_entries)))
    begins, offset = [], hdr_len
    for _, _, _, _, _, vsize in var_entries:
        begins.append(offset)
        offset += vsize
    header = _build_header(begins)
    with out_path.open("wb") as f:
        f.write(header)
        for _, _, _, _, padded, _ in var_entries:
            f.write(padded)
    return out_path


def read_netcdf(
    path: Union[str, Path],
) -> Tuple[Dict[str, int], Dict[str, Any], Dict[str, Tuple[Tuple[str, ...], np.ndarray, Dict[str, Any]]]]:
    """Read a NetCDF-3 (``CDF-1`` / ``CDF-2``) file."""
    buf = Path(path).read_bytes()
    magic = buf[:4]
    if magic not in (_MAGIC_CDF1, _MAGIC_CDF2):
        raise ValueError(f"Unsupported NetCDF magic {magic!r} in {path}")
    is_64 = magic == _MAGIC_CDF2
    pos = 8

    def _read_str() -> str:
        nonlocal pos
        (n,) = struct.unpack_from(">I", buf, pos)
        pos += 4
        s = buf[pos : pos + n].decode("utf-8")
        pos += n + _pad4(n)
        return s

    def _read_atts() -> Dict[str, Any]:
        nonlocal pos
        tag, nelems = struct.unpack_from(">II", buf, pos)
        pos += 8
        if tag == 0:
            return {}
        out: Dict[str, Any] = {}
        for _ in range(nelems):
            name = _read_str()
            nc_t, nval = struct.unpack_from(">II", buf, pos)
            pos += 8
            dt = _NC_TYPE_TO_DTYPE[nc_t]
            nbytes = nval * dt.itemsize
            raw = buf[pos : pos + nbytes]
            pos += nbytes + _pad4(nbytes)
            if nc_t == _NC_CHAR:
                out[name] = raw.decode("utf-8", errors="replace")
            else:
                arr = np.frombuffer(raw, dtype=dt).astype(dt.newbyteorder("="))
                out[name] = arr.item() if arr.size == 1 else arr
        return out

    tag, ndims = struct.unpack_from(">II", buf, pos)
    pos += 8
    dims: Dict[str, int] = {}
    dim_names: List[str] = []
    if tag == _NC_DIMENSION:
        for _ in range(ndims):
            dname = _read_str()
            (dlen,) = struct.unpack_from(">I", buf, pos)
            pos += 4
            dims[dname] = dlen
            dim_names.append(dname)

    global_attrs = _read_atts()
    tag, nvars = struct.unpack_from(">II", buf, pos)
    pos += 8
    variables: Dict[str, Tuple[Tuple[str, ...], np.ndarray, Dict[str, Any]]] = {}
    if tag == _NC_VARIABLE:
        for _ in range(nvars):
            vname = _read_str()
            (nvdims,) = struct.unpack_from(">I", buf, pos)
            pos += 4
            vdim_ids = struct.unpack_from(f">{nvdims}I", buf, pos) if nvdims else ()
            pos += 4 * nvdims
            vdims = tuple(dim_names[i] for i in vdim_ids)
            vattrs = _read_atts()
            if is_64:
                nc_t, _, begin = struct.unpack_from(">IIQ", buf, pos)
                pos += 16
            else:
                nc_t, _, begin = struct.unpack_from(">III", buf, pos)
                pos += 12
            shape = tuple(dims[d] for d in vdims)
            dt = _NC_TYPE_TO_DTYPE[nc_t]
            count = int(np.prod(shape)) if shape else 1
            raw = buf[begin : begin + count * dt.itemsize]
            arr = np.frombuffer(raw, dtype=dt).reshape(shape).astype(dt.newbyteorder("=")).copy()
            variables[vname] = (vdims, arr, vattrs)
    return dims, global_attrs, variables


def save_fields_netcdf(
    path: Union[str, Path],
    fields: Mapping[str, Any],
    consts: Any,
    *,
    time_coords: Optional[np.ndarray] = None,
    dtype: str = "float32",
    global_attrs: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Export a dict of arbitrary grid fields to a CF-1.8 NetCDF file.

    Automatically infers dimensions for ``(nlat, nlon)``, ``(nlev, nlat, nlon)``,
    ``(time, nlat, nlon)``, ``(time, nlev, nlat, nlon)``, and ``(n_tracers, nlev, nlat, nlon)``.
    """
    cfg = consts.cfg
    dy = consts.dycore
    out_dt = np.dtype(dtype)
    lat_deg = np.degrees(np.asarray(dy.lat, dtype=np.float64))
    lon_deg = np.degrees(np.asarray(dy.lon, dtype=np.float64))
    lev = np.asarray(dy.sigma, dtype=np.float64)
    gwd = np.asarray(dy.gwd, dtype=np.float64)

    dims: Dict[str, int] = {"lev": cfg.nlev, "lat": cfg.nlat, "lon": cfg.nlon}
    variables: Dict[str, Tuple[Sequence[str], np.ndarray, Mapping[str, Any]]] = {
        "lev": (("lev",), lev, {"standard_name": "atmosphere_sigma_coordinate", "units": "1", "positive": "down"}),
        "lat": (("lat",), lat_deg, {"standard_name": "latitude", "units": "degrees_north"}),
        "lon": (("lon",), lon_deg, {"standard_name": "longitude", "units": "degrees_east"}),
        "gwd": (("lat",), gwd, {"long_name": "Gaussian quadrature weights", "units": "1"}),
    }

    if time_coords is not None:
        tc = np.asarray(time_coords, dtype=np.float64)
        dims = {"time": int(tc.shape[0]), **dims}
        variables["time"] = (("time",), tc, {"standard_name": "time", "units": "seconds"})

    for name, raw in fields.items():
        arr = np.asarray(raw)
        if arr.shape == (cfg.nlat, cfg.nlon):
            vdims = ("lat", "lon")
        elif arr.shape == (cfg.nlev, cfg.nlat, cfg.nlon):
            vdims = ("lev", "lat", "lon")
        elif time_coords is not None and arr.shape == (dims["time"], cfg.nlat, cfg.nlon):
            vdims = ("time", "lat", "lon")
        elif time_coords is not None and arr.shape == (dims["time"], cfg.nlev, cfg.nlat, cfg.nlon):
            vdims = ("time", "lev", "lat", "lon")
        elif arr.ndim == 4 and arr.shape[1:] == (cfg.nlev, cfg.nlat, cfg.nlon):
            t_dim = f"tracer_{name}" if "tracer" in dims and dims["tracer"] != arr.shape[0] else "tracer"
            dims[t_dim] = int(arr.shape[0])
            vdims = (t_dim, "lev", "lat", "lon")
        else:
            raise ValueError(f"Cannot infer NetCDF dimensions for {name!r} with shape {arr.shape}")
        variables[name] = (vdims, arr.astype(out_dt), {"long_name": name})

    gattrs: Dict[str, Any] = {
        "Conventions": "CF-1.8",
        "source": "PlaSim-Jax-Slim",
        "resolution": cfg.resolution_name,
        "nlat": int(cfg.nlat),
        "nlon": int(cfg.nlon),
        "nlev": int(cfg.nlev),
    }
    if global_attrs:
        gattrs.update(global_attrs)
    return write_netcdf(path, dims, variables, global_attrs=gattrs)


# =============================================================================
# 3. Optional PlaSim .sra Surface File Reader
# =============================================================================

def read_sra(path: Union[str, Path], nlat: int) -> np.ndarray:
    """Read a PlaSim ASCII SERVICE (``.sra``) file into ``(nlat, 2*nlat)`` or ``(nrec, nlat, 2*nlat)``."""
    nlon = 2 * int(nlat)
    nhor = nlat * nlon
    tokens = Path(path).read_text().split()
    rec_len = 8 + nhor
    nrec = len(tokens) // rec_len
    if nrec < 1:
        raise ValueError(f"SRA file {path} truncated: expected >= {rec_len} tokens, got {len(tokens)}")
    out = np.empty((nrec, nlat, nlon), dtype=np.float64)
    for j in range(nrec):
        start = j * rec_len + 8
        out[j] = np.asarray(tokens[start : start + nhor], dtype=np.float64).reshape((nlat, nlon))
    return out[0] if nrec == 1 else out
