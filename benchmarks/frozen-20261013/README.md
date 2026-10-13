# 冻结基准与配对对照（2026-10-13）

本目录保存已核验的源码、场景、指标、缺测说明和文件身份；完整物理/RGB归档通过同仓库的 `baseline-frozen-20261013` 发布附件保存。源码复制保持原字节，现有稳定版与原冻结目录未修改，没有启动或复跑测试。

| 批次 | 范围与原始结果 | 版本及预算 |
|---|---|---|
| 普通三障碍历史最佳 | 原计划15场、完整15场；定位15/15、抓取12/15、安全15/15 | 独立历史版本，未设整场上限 |
| 双高历史最佳 | 原计划18场、完整14场；完整配对记录定位12/14、抓取8/14、安全14/14 | 另一个独立历史版本，未设整场上限 |
| 冻结现候选 | 完整81场；原严格定位63/81、抓取44/81、安全80/81、严格联合43/81；操作成功44/81、未完成28、超时9 | 1800秒计算及60秒归档 |
| 同版81场基线 | 保存独立源码、81个固定场景、原指标和报告 | 900秒计算及60秒归档 |
| 对称三障碍复测 | 蓝、绿、橙各一次；定位3/3、抓取2/3、安全3/3；蓝侧超时，绿/橙成功 | 与同版基线57份源码/GPU配置一致，900秒计算及60秒归档 |

两套历史最佳不能拼成统一81场最佳。双高当前20场矩阵缺6份完整历史记录：05/06蓝橙四场预扫失败且归档不完整，10蓝橙两场没有该版本记录。原失败、不完整记录和未运行说明均保留；完整配对统计不替代原计划分母。75场主矩阵与6场历史颜色兼容在原报告中分列。

定位保留每轴真实误差及报告不确定性均不超过1毫米的严格字段。抓取验收为提起至少10毫米、保持至少1秒、两两最大位置变化不超过2毫米。安全操作成功与精度备注分开；原碰撞守卫、路线/姿态检查、接触许可和规划预算不放宽。真值只作验收及离线诊断。

## 内容

- [历史最佳冻结证据](datasets/historical-best-frozen-20261011/README.md)：两个场景族独立源码及29份完整记录证据。
- [冻结候选证据](datasets/current-candidate-frozen-20261011/README.md)：81场、212项输入与57份源码配置身份。
- [同版81场基线](uniform-81-baseline/report.md)：固定场景、原预算与原始指标。
- [对称三障碍复测](symmetric-retest/report.md)、[逐场对照](symmetric-retest/comparison.json)、[决策理由](symmetric-retest/diagnostics/decision-reasons.json)、[最终核验](symmetric-retest/diagnostics/final-verification.json)。共同未见目标阶段257帧动作一致，盲清障未触发；各一次不能证明每个场景成功率超过50%。
- `provenance.json`：每份复制文件的来源与SHA256；`frozen-input-index.json`：339项复测输入的完整副本位置。
- `assets.json`：无损归档及分卷的大小、顺序与SHA256；`publication-files.json`：本目录文件校验清单。

完整附件含两份原冻结存档、对称三障碍复测全部轨迹/实拍相机/占用图/目标图/日志，以及339项冻结输入的逐字节副本。已有历史视频随原存档保存，本次没有导出新视频。仓库内便于浏览的副本不替代完整附件。

## 下载与只读核验

需要已能访问此私有仓库的 GitHub CLI，以及 Python 标准库和 `zstd`。

```bash
gh release download baseline-frozen-20261013 --repo zhengqisun-cell/search-eat --dir downloaded-assets
PYTHONDONTWRITEBYTECODE=1 python benchmarks/frozen-20261013/verify.py --assets downloaded-assets
mkdir restored-baselines
cat downloaded-assets/frozen-benchmarks-20261013.tar.zst.part-* | zstd -d | tar -x -C restored-baselines
```

`verify.py` 只读校验，不导入机器人算法，不下载、解压或启动场次。按分卷序号拼接得到的文件SHA256也记录在 `assets.json`。解压目标应是新的空目录。

原存档中的 `verify_archive.py` 可在具备NumPy的Python下再次只读核验，设置 `PYTHONDONTWRITEBYTECODE=1`，默认不核对机器上的旧绝对路径。原启动脚本中的绝对路径作为历史证据保留；不能直接用它们在新机器启动原队列或覆盖原记录。跨机器复测应在新的可写隔离副本中另行核查路径、环境与输出目录。

GPU理想运动、最多12核、300秒首候选等待、30秒比较、原推动/规划次数保持。cuMotion发行包与GPU配置补充证据在完整存档中；驱动、操作系统和全部外部依赖没有打包，不承诺一键重现。GPU配置补充快照不冒充当年请求中未冻结的源码身份。预算、运动模式、9个早期起姿差异及旧scene-03轨迹缺测保留在原配对说明中，不能将预算增大带来的完成归为算法提升。
