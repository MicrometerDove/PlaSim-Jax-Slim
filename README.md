# PlaSim-Jax-Slim

面向**薄大气类地行星**（火星、干/温带岩石系外行星、潮汐锁定及慢/零/逆行自转行星、理想化行星气候动力学等）的极简纯 JAX（FP64）大气环流模式基座。

本项目独立于地球系统版本 **PlaSim-JAX**，仅保留最核心、最通用的谱动力核与基础物理算子，避免堆砌大量布尔/字符串配置开关，改为以**物理 SI 单位、标准 `(nlev, nlat, nlon)` 网格布局的独立纯函数**组合而成：开箱即可运行基准干类地行星气候模拟，也无需修改基座源码即可在其上组装火星、泰坦、系外行星等定制模式，并原生支持 `jax.jit`、`lax.scan`、`jax.vmap` 与端到端 `jax.grad`。

---

## 安装

需要 Python >= 3.10，仅依赖 `jax` 与 `numpy`：

```bash
pip install -e .
```

运行前请开启 JAX 双精度（`JAX_ENABLE_X64=1` 或 `jax.config.update("jax_enable_x64", True)`）。

---

## 模块简介

| 模块 | 说明 |
| :--- | :--- |
| `plasim_slim/types.py` | 不可变网格配置 `GridConfig`，可微行星/轨道/物理参数 `PlanetParams`、`OrbitParams`、`PhysicsParams`，静态地表场 `StaticFields`，以及预报状态 `DynState`、`SurfaceState`、`SlimState` 与物理格点场 `GridFields`、`SurfaceFluxes`。 |
| `plasim_slim/dycore.py` | Hoskins–Simmons 半隐式静力谱动力核（零散射预打包 `LegendrePack` + 批量 FFT + 超扩散 + 任意 `nlev` 上层 $\sigma$ 海绵层 + 动能耗散加热）。提供两阶段接口 `dycore_advance` 与 `dycore_finalize`，采用 $\Omega_{\text{ref}}=\max(|\Omega|, \sqrt{R_d T_{\text{ref}}}/a)$ 兼容快/慢/零/逆行自转，并预留可选虚温/比热修正与可凝结大气气压源汇 `dps`。 |
| `plasim_slim/tpcore.py` | 物种无关的 TPCORE FFSL 三维守恒、单调、正定示踪物平流 `advect_tracers`（`jax.vmap` 并行任意数量示踪物，无示踪物时零开销）。 |
| `plasim_slim/orbit.py` | 连续物理时间开普勒轨道求解器（支持任意偏心率、倾角与太阳日长），提供 `kepler_insolation`（日循环）、`daily_mean_insolation`（日平均）与 `tidally_locked_insolation`（潮汐锁定）三个独立函数。 |
| `plasim_slim/radiation.py` | 双流半灰体短波+长波辐射求解器 `two_stream_grey` / `grey_radiation`（支持 1D 或 3D 示踪物耦合光学厚度）、通用通量散度加热 `rad_heating` 以及 Held–Suarez 基准强迫 `held_suarez_forcing`。 |
| `plasim_slim/pbl.py` | Louis 块体边界层动量拖曳与感热通量 `surface_fluxes`（输出 `ustar`、`ch`、`cm`）及 ECHAM 半隐式三对角垂直扩散 `vertical_diffusion`（自动扩散所有 3D 示踪物）。 |
| `plasim_slim/convection.py` | 干焓与示踪物守恒的干对流调整 `dry_convection`（定界 `lax.scan`，原生支持反向 `jax.grad`）。 |
| `plasim_slim/surface.py` | 隐式 $N$ 层风化层/次表层热传导 `regolith_step`（带线性化辐射阻尼无条件稳定；$N=1$ 退化为单层热板，支持底部地热通量）。 |
| `plasim_slim/step.py` | 约 25 行扁平零开关基准步长 `slim_step`、`init_slim`、`cold_start_warmup`，以及对任意自定义 `step_fn` 与状态 PyTree 泛型的 `integrate` / `run_mean`。 |
| `plasim_slim/io.py` | 泛型 PyTree 无损 FP64 `.npz` 断点续算（`save_restart` / `load_restart`）、零依赖 CF-1.8 NetCDF 读写（`save_fields_netcdf` / `read_netcdf`）及可选 `.sra` 读取器。 |
| `examples/custom_mars.py` | 二次开发示例：不改动 `plasim_slim` 源码，直接在其上组装含辐射活性尘埃与极冠 $\text{CO}_2$ 凝结质量交换的火星模式。 |

---

## 调用示例

### 1. 运行基准干类地行星模式

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

import plasim_slim as ps

# 1. 初始化 T21/L10 干岩石类地行星（5 层风化层，带冷启动预热）
consts, state0 = ps.init_slim("T21", nlev=10)

# 2. 在设备端推进 5 个太阳日并在线累积平均诊断
state_end, mean_diag = ps.run_mean(state0, consts, n_steps=32 * 5)
print("全球平均地表温度 [K]:", float(ps.global_mean(mean_diag["ts"], consts.dycore.gwd)))

# 3. 导出 CF-1.8 NetCDF 与无损 FP64 断点，并从断点续算
ps.save_fields_netcdf("baseline_mean.nc", mean_diag, consts)
ps.save_restart("ckpt.npz", state_end)
state_restored = ps.load_restart("ckpt.npz", state0)
state_next = ps.integrate(state_restored, consts, n_steps=32)

# 4. 多行星并行集合（jax.vmap）
ens0 = jax.tree.map(lambda x: jnp.broadcast_to(x, (16,) + x.shape).copy(), state0)
ens_out = jax.jit(jax.vmap(lambda s: ps.integrate(s, consts, 32)))(ens0)
```

### 2. 在基座上自定义新行星模式（无需修改 Slim）

只需组合 `dycore_advance`、`dycore_finalize` 与各独立物理函数，编写约 15–20 行的自定义步长，即可直接复用 `cold_start_warmup`、`integrate`、`run_mean` 与断点 I/O（完整火星尘埃 + $\text{CO}_2$ 循环示例见 [`examples/custom_mars.py`](examples/custom_mars.py)）：

```python
import math
import jax.numpy as jnp
import plasim_slim as ps

# 自定义慢自转潮汐锁定岩石行星
planet = ps.make_planet(omega=2.0 * math.pi / (20.0 * 86400.0), p_ref=50000.0)
orbit = ps.make_orbit(solar_const=900.0)
consts, state0 = ps.init_slim("T21", nlev=10, planet=planet, orbit=orbit, warmup=False)

def tidally_locked_step(state, c, *, ra_filter=True):
    dyn_mid, _, grid = ps.dycore_advance(state.dyn, c, ra_filter=ra_filter)
    mu0, dist2 = ps.tidally_locked_insolation(c, substellar_lon=math.pi)
    sw, lw, dT_rad = ps.grey_radiation(grid, state.sfc.ts, mu0, dist2, c)
    du_bl, dv_bl, dT_bl, sfc_flx = ps.surface_fluxes(grid, state.sfc.ts, c)
    du_vd, dv_vd, dT_vd, _ = ps.vertical_diffusion(grid, None, du_bl, dv_bl, dT_bl, c)
    dT_dca, _ = ps.dry_convection(grid, None, dT_rad + dT_vd, c)
    sfc_next = ps.regolith_step(state.sfc, sw[-1] + lw[-1] + sfc_flx.sh, c)
    dyn_next = ps.dycore_finalize(
        dyn_mid, grid, du=du_vd, dv=dv_vd, dT=dT_rad + dT_vd + dT_dca,
        consts=c, ra_filter=ra_filter,
    )
    next_state = ps.SlimState(
        step=state.step + jnp.int32(1) if ra_filter else state.step,
        time=state.time + c.dt if ra_filter else state.time,
        dyn=dyn_next, sfc=sfc_next, tracers=None,
    )
    return next_state, {"ts": sfc_next.ts, "T": grid.T}

state0 = ps.cold_start_warmup(state0, consts, step_fn=tidally_locked_step)
state_end, means = ps.run_mean(state0, consts, n_steps=64, step_fn=tidally_locked_step)
```

---

## 运行测试

```bash
python tests/test_slim.py
python examples/custom_mars.py
```
