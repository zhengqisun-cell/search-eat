两套历史最佳的独立冻结存档

普通三障碍 normal-random-15-20261007：原计划15场、15份完整记录；定位15/15、抓取12/15、安全15/15。
双高 two-high-random-18-grasp-fixed-20261007：原计划18场、14份完整记录；这14场定位12/14、抓取8/14、安全14/14。对应当前20场矩阵缺6份完整历史记录：05、06蓝/橙四场运行过但在预扫描失败后归档不完整，10蓝/橙两场没有该历史版本记录。四份不完整原始结果、日志和终态真值照原样保存，不能当成完整配对。

两个场景族来自不同版本，不能拼成统一81场历史最佳。原整体时间上限未设置；运行模式为GPU理想运动、最多12核、300秒首候选等待、30秒比较窗、每障碍6次推动。当前候选1800秒计算加60秒归档，先前81场和两场/七场候选为900秒；预算差异不能直接当作算法提升。

各目录的 records/ 保存原始测试目录全部文件，包括已有视频、相机、完整物理轨迹、编译场景、占用图与目标图、指标、审计和失败日志。没有导出新视频，也没有启动、复跑或覆盖测试。原请求、原指标、原报告保持原字节。
各目录的 source/workspace/ 保存当年 request.json 中全部源码和输入：普通61项、双高66项，逐项匹配当年SHA256；后续已改动的源码从SHA256相同的历史备份恢复到本存档，原运行目录没有恢复或修改。源路径、使用的备份路径和原哈希见 manifest.json 的 source_identity。
evidence.json 固定29场的环境、初态、历史指标、对应源码文件哈希和缺测说明。每场初态及编译环境对应当前81场已冻结的历史配对证据。

manifest.json 为逐文件大小、SHA256和来源清单；manifest.sha256 固定清单本身。verification.json 保存本次完整核验结果。整个存档完成后去除写权限；同盘只读副本与哈希可以检测变化，不等同于异地备份或硬件不可变存储。没有硬链接到原记录。

GPU相邻URDF/XRDF补充快照不在当年request源码哈希中，单独放在 supplement/，不能声称已由当年请求证明它们的历史逐字节身份。已保存SHA256匹配的cuMotion 1.1.0 CUDA 13发行包及其原下载记录；capture-environment.json记录的是采集时Python依赖，GPU驱动和操作系统没有打包，不承诺一键跨机器重现。

只读复核（只检查归档，不导入算法、不启动仿真）：

```bash
/home/zhengqi-sun/Documents/Codex/2026-09-29/new-chat/experiments/gpu-push-candidates-20261006/.venv/bin/python /home/zhengqi-sun/Documents/Codex/2026-09-29/new-chat/experiments/historical-best-frozen-20261011/verify_archive.py
```

加入 --check-originals 可同时核对原记录和所用备份是否仍与存档一致。核验输出到标准输出，不修改冻结存档。

恢复仅复制到新的隔离目录，再给新副本写权限。例如：

```bash
cp -a --reflink=auto /home/zhengqi-sun/Documents/Codex/2026-09-29/new-chat/experiments/historical-best-frozen-20261011/normal-random-15-20261007/source/workspace /tmp/normal-best-recovery-20261011
chmod -R u+w /tmp/normal-best-recovery-20261011
```

这里的复制命令没有在本次任务中执行。原启动脚本里的绝对路径只作为历史证据；恢复后需在新副本核查路径并另行指定新输出目录，不能从本存档直接启动原队列或覆盖原结果。
