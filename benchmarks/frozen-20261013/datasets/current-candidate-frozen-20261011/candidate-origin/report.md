双高03橙侧与07蓝侧的针对性修复

本轮结论：07蓝侧恢复定位与抓取，上一候选仅定位通过；本次完成3/3次推动，墙钟耗时比历史最佳增加约43.8%。03橙侧未恢复：900秒上限内仅完成1/1次推动，定位和抓取均失败，定位也由上一候选的通过变为失败。两场安全验收均通过；定位1/2、抓取1/2，超时仍计入计划2场分母。

03橙侧原始日志另有 `BrokenProcessPool`（规划进程池中的工作进程提前退出）记录；最终测试按900秒超时保存，完整归档通过。工作进程异常与超时的因果关系尚未核实，不能仅凭本次结果断言定位收益模型本身更差；未修改算法、未自动复跑。

完成 2/2；定位 1/2；抓取 1/2；安全 2/2；超时 1。
定位每轴真实误差及报告不确定性≤1毫米；抓取提起≥10毫米、保持≥1秒、位置两两最大变化≤2毫米。碰撞、返回路线、抓取预检及接触守卫沿用。
定位：按完整动力学预测后的全部占用重新计算收益；形状：实测水平外包作名义接触模型，阴影扩出的可能范围单独保留为占用误差，不放宽安全范围。
薄侧面不足以建立水平盒子，仍使用原保守外包。原已保存形状与未知高度处理保持原样。
每场900秒计算和60秒归档；完整物理、相机与地图归档，不导出视频，不覆盖历史记录。

[源码差异](diagnostics/source.patch)、[验证](diagnostics/validation.json)、[冻结请求](request.json)、[结果](results/)。

| 场次 | 版本 | 墙钟秒 | 模拟秒 | 推动开始/完成 | 定位 | 抓取 | 安全 |
|---|---|---:|---:|---|---|---|---|
| two-high-20/random-03-orange | 历史最佳 | 779.35 | 306.99 | 5/5 | 通过 | 通过 | 通过 |
| two-high-20/random-03-orange | 修复前 | 370.41 | 175.01 | 3/3 | 失败 | 失败 | 通过 |
| two-high-20/random-03-orange | 上一候选 | 899.85 | 321.00 | 6/6 | 通过 | 失败 | 通过 |
| two-high-20/random-03-orange | 本次修复 | 899.80 | 97.99 | 1/1 | 失败 | 失败 | 通过 |

two-high-20/random-03-orange：test_timeout（单场计算达到900秒上限）；真实误差毫米 [4.742941129799116, 6.144784446430123, 1.0012772372925554]；报告不确定性毫米 [5.043322258549556, 6.444146717273121, 1.3009751499658238]。
抓取物理验收：{'passed': False, 'samples': 0}；安全：{'passed': True, 'metrics_available': True, 'safety_stops': 0, 'unexpected_grasp_contacts': [], 'maximum_grasp_other_object_motion_mm': 0.0, 'rule': 'existing collision guards; zero safety stops; allowed pad/target grasp contacts; other-object motion reported separately without adding a threshold'}。

| 场次 | 版本 | 墙钟秒 | 模拟秒 | 推动开始/完成 | 定位 | 抓取 | 安全 |
|---|---|---:|---:|---|---|---|---|
| two-high-20/random-07-blue | 历史最佳 | 572.59 | 229.19 | 3/3 | 通过 | 通过 | 通过 |
| two-high-20/random-07-blue | 修复前 | 899.85 | 215.70 | 4/4 | 通过 | 失败 | 通过 |
| two-high-20/random-07-blue | 上一候选 | 263.81 | 89.70 | 1/1 | 通过 | 失败 | 通过 |
| two-high-20/random-07-blue | 本次修复 | 823.31 | 209.82 | 3/3 | 通过 | 通过 | 通过 |

two-high-20/random-07-blue：grasp_executed（目标已提起并稳定保持一秒）；真实误差毫米 [-0.0013322566769224942, -0.00012443441989307136, -0.02663593557226951]；报告不确定性毫米 [0.30031866848020955, 0.3008769686455027, 0.3]。
抓取物理验收：{'passed': True, 'samples': 102, 'hold_seconds': 1.0000000000047748, 'minimum_target_bottom_height_mm': 54.96226195743935, 'maximum_position_change_mm': 0.0060182079511241545}；安全：{'passed': True, 'metrics_available': True, 'safety_stops': 0, 'unexpected_grasp_contacts': [], 'maximum_grasp_other_object_motion_mm': 1.3877787807814457e-14, 'rule': 'existing collision guards; zero safety stops; allowed pad/target grasp contacts; other-object motion reported separately without adding a threshold'}。

历史最佳没有整场时限，这两场分别779.35及572.59秒完成，均在本轮900秒内。
修复前、上一候选和本候选均为900秒计算及60秒归档。每场一次，异步搜索存在时序方差。
候选仍在隔离目录；本次只复测两场，其他场景尚未完整复测。

回退：本候选仅改planning.py与belief_motion.py，原文件见rollback/；上一候选及其冻结122份输入未改。

完整归档、相机、地图、冻结输入及两场初态配对复核通过；初态均与历史最佳、修复前及上一候选逐项一致。[最终核验](diagnostics/final-verification.json)。
