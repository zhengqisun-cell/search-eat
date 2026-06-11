# MuJoCo 物体穿模 + 持续振动排查笔记

> 场景：`05_cat_sim` 用单个 spawn geom，在 runtime 通过 `randomize_spawn` 反复改它的
> `geom_type` / `geom_size`（box / sphere / tetra / octa）来生成不同物体。物体落到平台后
> **陷进平台约 5 mm 并持续高频抖动**，肉眼就是"穿模 + 振动"。

## 一句话根因

**MuJoCo 在 geom 总数较多（≥ 约 7）时使用 SAP/BVH broadphase，它用的包围盒是
*编译期* 从 XML 初始 geom 尺寸算定的；runtime 改 `geom_type`/`geom_size` 把物体改大后，
这个编译期包围盒不会更新（改 `geom_rbound`、`geom_aabb` 都无效）。** 于是 broadphase
仍按初始的小盒子判断，物体要多陷进去 `(新尺寸 − 旧尺寸)` 才被 narrowphase 检测到 →
穿模；在深穿透处接触力突变形成 limit-cycle → 高频弹跳 = 振动。

## 解决方案（直接可用）

把 XML 里那个会被 runtime 改尺寸的 geom 的**初始 `size` 设为所有可能形状的最大包围尺寸**。

```xml
<!-- 初始尺寸取所有随机形状的上界（box/sphere half ≤ 0.03、tetra 对角 0.043、octa 0.028
     → 用 0.035 覆盖）。randomize_spawn 在 runtime 缩小/改形，但 broadphase 包围盒在
     编译期定死、runtime 改不动，所以这里必须够大。 -->
<geom name="spawn" type="box" size="0.035 0.035 0.035" .../>
```

- 编译期包围盒够大 → broadphase 永不漏检。
- narrowphase 仍用 runtime 的精确 `geom_size`，所以**实际碰撞形状/尺寸是正确的**。
- 代价：broadphase 对缩小后的物体略微 over-detect（多算几次 narrowphase），单物体场景性能无感。

## 触发条件（什么时候会踩这个坑）

1. 用 **runtime 修改 `geom_type` 或 `geom_size`**（典型：单 geom 复用、过程化生成物体）。
2. **把 geom 改得比初始 XML 尺寸大**（改小不会穿，只会 broadphase 多余检测）。
3. 场景 geom 总数多到走 SAP broadphase（带机械臂/复杂模型几乎必然）。

> 关键陷阱：**geom 很少时（如最小复现只有 floor+ball 两个 geom）走 nxn broadphase，不看
> 包围盒，所以根本不复现。** 这就是为什么"单独写个最小测试一切正常、整场景却穿模"——
> 一定要在**完整场景**里验证。

## 踩过的误判（别再走这些弯路）

| 猜测 | 结果 |
|------|------|
| 接触太硬（solref/solimp） | 调软反而让重物穿得更深，治标不治本 |
| mesh 形状特有 | 错——改大的 **box 也中招**，sphere 更明显 |
| 积分器 Euler 不耗散能量 | 换 implicit / implicitfast **无效**，RK4 只把弹跳减半 |
| timestep 太大 | 细化到 1e-4 也只减半，没根治 |
| 机械臂挡住物体 | 不是，gripper 在物体上方很远 |
| `geom_rbound` 太小 | runtime 改它（甚至放大到 0.15）**对触发点无影响** |
| `geom_aabb` 没更新 | runtime 设它**也无效**（SAP 用的是另一套编译期 BVH bound） |

唯一有效的就是**初始 XML 尺寸**。

## 诊断方法（复用这套快速定位）

### 1. 静态逐高度查接触触发点（最有效）

不跑动力学，纯 `mj_forward` 把物体逐毫米下移，看 `data.ncon` 何时变非零：

```python
M.geom_type[gid] = mujoco.mjtGeom.mjGEOM_SPHERE
M.geom_size[gid] = [0.02, 0, 0]; M.geom_rbound[gid] = 0.02
for z in np.arange(0.072, 0.060, -0.0005):     # 平台顶 0.05，球半径 0.02
    data.qpos[obj_qpos_z] = z
    mujoco.mj_forward(M, data)
    print(z, z - 0.02, data.ncon)              # 底 = z-0.02；正常应在底≈0.05 就 ncon>0
```

正常：物体底刚触平台（穿 ~1 mm）就 `ncon=1`。
踩坑：要陷进 `(新尺寸−旧尺寸)` mm 才 `ncon=1`。

### 2. geom 数量二分（确认是 broadphase）

最小模型逐步加 dummy geom，看触发点何时从"正常"跳到"延迟"：

```python
# floor + ball + N 个 dummy box。N=0(共2geom) 正常，N≥5(共7geom) 就延迟 → 确认 SAP broadphase
```

### 3. 注意 `ncon` 与 `qpos` 不同步造成的假象

`mj_step` 后 `data.ncon` 是该步**开始时**的接触、`data.qpos` 是该步**结束后**的位置。
所以会看到"物体明明穿入、`ncon` 却是 0"的诡异现象——其实是 limit-cycle 弹跳：
某步开始时物体在表面上方（ncon=0）→ 这步落入穿透 → 下一步才检测到。别被它误导成
"无接触却不下落"。要查真实接触状态用 `mj_forward` 后立刻读 `ncon`。

## 相关的同类坑

- **runtime 改静态 geom（平台等）的 `size`/`pos` 也不更新其包围盒/BVH** → 同样穿模。
  本项目调试脚本里 runtime 改平台尺寸，导致 box 直接穿平台掉到地面，就是这个。
  对策：编译期把平台尺寸定好（改 XML），或改完 `reload` 整个 model；不要 runtime 改。
- `geom_rbound` 仍建议在 `randomize_spawn` 里按当前形状更新（某些 narrowphase culling /
  接触路径会用它），但要明白**它救不了 SAP broadphase**，那个只认编译期 bound。

## 一句话备忘

> MuJoCo 里凡是 runtime 改 geom 尺寸/类型，且场景 geom 多（走 SAP）、又把 geom 改大了 ——
> **务必把 XML 初始尺寸设成可能的最大值**，否则 broadphase 用旧的小包围盒，物体穿模 + 抖。
