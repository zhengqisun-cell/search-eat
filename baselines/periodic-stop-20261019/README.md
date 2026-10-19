# 带周期形状停止的基线更新（2026-10-19）

这是当前隔离验证中使用的源码快照。57份源码、机器人网格和配置逐字节复制；
仅 `runtime/planning.py`、`runtime/simulation.py` 与原稳定基线不同，其余55份一致。
本次上传不替换本地稳定版，也不修改旧冻结分支或已保存的历史基准。

## 停止行为

随新接受的观测，每1模拟秒检查累计目标搜索图的剩余未知区域。保持2毫米观测容差保守扩张，
使用实际未知形状的连续可内含圆半径上界，排除不能容纳18毫米目标的区域。
有目标信念、候选、正目标格、红色片段、未消除障碍不确定性或活动物理运动预测时不提交停止。
未完成扫描或无接触接近阶段可申请原控制器安全中断；只有停稳、取得新鲜帧、重算证书，
且原 `assess_route` 返回 `clear`（当前位置安全）后才返回 `target_search_exhausted`（目标搜索已穷尽）。
实际推动、回撤以及原连续路线、接触许可、姿态、零容差、限力和速度检查保持不变。

## 验证快照

快照时间：`2026-10-19T23:45:21.047036+00:00`；6份预定记录来自4个固定环境，已归档 5/6。

| 记录 | 终态 | 计算秒 | 模拟秒 | 推动开始/完成 | 安全 | 误报无目标 |
|---|---|---:|---:|---:|---|---|
| no-target/repeat-01 | target_search_exhausted | 314.933 | 153.638 | 2/2 | True | False |
| no-target/repeat-02 | target_search_exhausted | 311.340 | 155.538 | 2/2 | True | False |
| no-target/repeat-03 | target_search_exhausted | 320.907 | 157.438 | 2/2 | True | False |
| target-control/blue | grasp_failed | 572.185 | 185.911 | 2/2 | True | False |
| target-control/green | test_timeout | 900.001 | 271.300 | 5/5 | True | False |

无目标3次均正确、安全停止，原同初态900秒基线三次均超时。
蓝色有目标对照定位达标，但未建立同一实体的双侧夹持；它没有误报无目标。
蓝色上轮停止候选抓取成功，本次失败属于需保留的配对退化；单次差异不能直接归因新增停止逻辑。
各记录完整终态、严格1毫米定位、抓取、安全及超时见 `validation/checkpoint.json`。
本快照不宣称六场最终验收通过，也不证明普遍零误判或各场景稳定成功率。

已执行检查：20项定向与模拟组件通过；原245项中205通过、40按原条件跳过；8项被动日志检查通过。
原组件测试没有全局物理步计数，不能据此声称全部单元测试零物理步。
六场预启动编译初态时间均为0，环境和初态逐项匹配冻结参考。

## 资源与复核

- `runtime/`：正在测试的算法、模型、网格与原单元测试。
- `so101.urdf`、`so101.xrdf`：原GPU机器人配置。
- `source-manifest.json`：57份当前文件的SHA256及原稳定基线SHA256。
- `validation/original/`：请求、场景描述、修改差异、单元结果和启动前核验，保持原字节。
- `validation/completed/`：仅复制快照前已完整归档的指标与结果。活动记录不提前封为最终结果。

只读核验本快照：

```bash
python3 verify_source.py
```

运行环境为Linux、Python 3.12、NumPy、SciPy、MuJoCo；GPU候选后端为cuMotion 1.1.0 / CUDA 13，
可选GPU栅格依赖Warp 1.14.0。第三方环境、CUDA驱动和编译缓存不随源码提交。
任务接口为 `runtime/simulation.py` 的 `run_task(scene=..., arm_motion="ideal", max_pushes=6, max_planning_attempts=6)`。
57份源文件中的 `run_gpu.py` 保留原字节，仍引用原项目场景夹具，不能把其旧相对路径当成独立安装入口。
原测试脚本和请求中的绝对路径用于溯源；完整同环境重现实验需要原项目夹具、
依赖及归档。它们不在克隆或核验时自动启动。
本批预算保持900秒计算、60秒归档，GPU理想运动、最多12核、首候选300秒、比较30秒，
每轮规划6次、每障碍推动6次；无目标抓取率不适用。

旧冻结基准：[`baseline/frozen-20261013`](https://github.com/zhengqisun-cell/search-eat/tree/baseline/frozen-20261013)。
