# search-eat 修复包 r2（基于 periodic-stop-fixes-20261020）

本目录是在 [`periodic-stop-fixes-20261020`](../periodic-stop-fixes-20261020/README.md) 修复包之上的 r2 快照。`runtime/` 为完整运行时，
57 份源文件中只有 `simulation.py` 与修复包不同，差异见 `r2-carried-finger-tolerance.patch`（一处）。修复包和更早的快照均未修改。
本快照已在原 Linux GPU 环境按原六场条件跑过两轮（修复包本身此前只在无 GPU 容器中验证）。

## 改动

| 位置 | 问题 | 改法 |
|---|---|---|
| `simulation.py` `_start_pose_clearance` 携带目标分支 | 修复包第 5 条把合爪过盈 `GRASP_SQUEEZE` 从 0.1mm 加到 0.5mm 后，携带抬升检查同时按 0.5mm 计算合爪终点、并把持物盒沿闭爪轴放大 0.5mm（`_seat_grasp` 经 `grasp_contact_bounds` 推算）。动爪指身盒 `moving_finger_col` 与持物盒重叠 0.079mm，闭爪轴为 Y 的抓取姿态在无其他障碍时也不通过 → 橙色报 `grasp_planning_failed`（目标已定位，但无其他障碍的完整抓取预检未通过） | 仅在携带目标、且实体为被夹目标时，`fixed_finger_col`/`moving_finger_col` 与持物盒之间允许不超过 `GRASP_SQUEEZE` 的重叠；夹垫原有许可、合爪段、台面、其他实体和其他机器人几何体均不变 |

执行时的物理合爪不受影响：力反馈在双侧达阈值时停合（重放中合爪终点约 0.01159 rad，接近名义角，未合到 0.5mm 过盈对应的 0.00428 rad）。

## 定位过程（`validation/diagnosis/`）

1. **逐项关闭修复**（`orange-fix-variants.json`，`diagnostics/orange_fix_variants.py`）：同一规划状态下，只有把过盈改回 0.1mm 才能让 Y 向姿态的无障碍预检通过；关闭修复 4（固定夹垫贴靠）或修复 1（盒-盒距离修正）无影响。
2. **逐几何体距离**（`orange-finger-geoms.json`，`diagnostics/orange_finger_geoms.py`）：越界的只有 `moving_finger_col`（−0.079mm）；持物盒沿闭爪轴误差 0.5mm（0.1mm 过盈时为 0.1mm）。
3. **执行重放**（`replay-*.json`，`diagnostics/replay_sweep.py`，17 种目标偏移/转角，障碍放在原批次抓取开始时的位置）：

   | | 0.5mm | 0.1mm |
   |---|---|---|
   | 橙色控制器到位 | 16/17 | 16/17 |
   | 蓝色控制器到位 | 13/17 | 7/17 |

   修复 5 对蓝色有效，不宜撤回；0.5mm 下的失败均为动爪指身接触（修复包已知残留 1），与本次容差无关。重放只看控制器结果，不是外部物理验收。

## 原环境验证（六场 × 两轮，`validation/`）

条件与 `periodic-stop-20261019` 相同：同一 `cases.json` 场景、GPU 理想运动、最多 12 核、900 秒计算 + 60 秒归档、原 venv（MuJoCo 3.10.0）。
验收标准在出结果前写入 `validation/*/acceptance-criteria.json`；抓取成功以外部物理验收为准（提起 ≥10mm、保持 ≥1 秒、位置变化 ≤2mm）。

| 场次 | 原版 | 修复包（r1） | r2 第一轮 | r2 第二轮 |
|---|---|---|---|---|
| 无目标 ×3 | 3/3 正确停止 | 3/3 | 3/3 | 3/3 |
| 蓝色 | 抓取失败 | 成功 887s | 成功 614s | 成功 665s |
| 绿色 | 900s 超时 | 成功 696s | 成功 739s | 成功 799s |
| 橙色 | 成功 426s | **抓取规划失败** | 成功 422s | 成功 440s |
| 安全 / 归档核验 | 6/6 | 6/6 | 6/6 | 6/6 |

- r2 两轮均为 6/6，满足封存标准的“理想”；按标准两轮一致记为“已修复”（仅限本六场）。
- 两轮无安全停止、无意外抓取接触、无误报无目标；定位误差 ≤0.33mm；最大接触力 3.5–12.5N（第二轮蓝色 12.5N 超过记录关注线 10N，不计失败）。
- 绿色两轮离 900 秒上限分别约 160 秒和 100 秒，是余量最小的场次。
- 逐场数值：`validation/summary.json`；原始逐场指标：`validation/<run>/suite-progress.json`；r2 正式套件前的单独橙色确认：`validation/r2-orange-check/metrics.json`。

## 动作差异（`validation/diagnosis/action-comparison.json`、`r2-round-divergence.txt`）

- **r1 → r2**：Y 向闭爪姿态重新进入候选。橙色恢复原版路线（−Y 32mm、−X 28mm 后 Y 向闭爪抓取）；绿色第二次推动由 −X 改为 +Y 34mm，最终 +Y 闭爪；蓝色最终闭爪由 −X 改为 −Y。无目标场次不做抓取评估，r2 改动在其中不执行。
- **r2 两轮之间**：六场在第一次推动规划前的物理轨迹逐帧相同（无目标 repeat-02 全程相同）。分叉都来自推动候选评估的墙钟时间预算——两轮在预算内检查的候选数不同（如无目标 repeat-01 为 334 对 277），因而选出的推动不同。无目标时若先选“障碍 2 −Y 8mm”（得分 40，低于最优 49），会多推 1–2 次。原版三次无目标重复及 r1 无目标 repeat-01 推 4 次也属于同一来源。

## 已知残留与范围

1. 修复包残留 1（动爪指身在扰动下接触目标）仍在：重放中蓝 4/17、橙 1/17；两轮完整运行未遇到。根治方向仍是 D2（缩回动爪指身碰撞盒）。
2. 只覆盖对称三障碍一族与无目标重复；81 场基准（`benchmarks/frozen-20261013/uniform-81-baseline`）其余 78 个场景未用 r2 运行。稳定版中 6 场 `grasp_planning_failed` 卡在“下降”或“夹爪闭合”，不是携带抬升，本改动预计不影响它们。
3. 推动规划受墙钟预算影响，同版本重复运行结果不完全相同；比较版本时单次差异不能直接归因于代码。
4. 修复包 README 的验证环境为 MuJoCo 3.6，本机为 3.10.0；修复 1 所针对的盒-盒伪零在 3.10 上的发生率未单独测量。

## 运行

新增测试 `tests/test_carried_finger_tolerance.py`：在 r2 runtime 上通过，在修复包 runtime 上有 2 项失败。与修复包相同，把 `tests/` 复制到 `runtime/` 后执行 `python -m unittest`（本机 251+3 项，40 项按原条件跳过）。

`diagnostics/render/` 是复用项目英文四窗口模板（`render_english.py`，见 frozen-20261013 历史源码）渲染本批结果的加载入口；
两轮蓝/绿/橙的 `full-task-english.mp4`（每个 8–11MB）未放入仓库。诊断脚本中的实验目录名指本机 `~/Documents/Codex/2026-09-29/new-chat/experiments/` 下的
`periodic-stop-fixes-20261020-r1`、`-r2`、`-r2b`、`-r2-orange-check`、`-orange-diag`、`-orange-diag2`、`-r2-videos`，完整归档（轨迹、相机、地图）留在本机。
