当前候选独立冻结存档

来源：current-candidate-all-scenes-20261011的完整81场批次，以及remaining2-targeted-fix-20261010原候选目录。
records/与candidate-origin/保存原始目录全部文件；frozen-inputs/补齐原212项冻结输入中目录外的文件。共有2369份原始文件，8623872004字节；没有硬链接到来源。
81场完整物理轨迹、相机、占用图、目标图及冻结初态配对复核通过；212项输入身份、57份原候选与回归副本源码配置身份一致。
原始定位63/81、抓取44/81、安全80/81、严格联合43/81、超时9/81。按操作结果44/81抓取成功且安全、28场未完成、9场超时；双普通01蓝的提起后Z误差临界超标作为成功后的精度提醒，严格指标保留。
布局、目标、动力学、运行种子与原1800秒计算及60秒归档预算原样保存。真值仅用于验收和离线诊断。没有修改、同步算法，没有启动或复跑场景，没有导出新视频。
manifest.json逐项固定来源、大小、SHA256；manifest.sha256固定清单；seal.sha256固定管理文件。封存后全树去除写权限。同盘只读副本不等同于异地备份；驱动、操作系统及全部外部依赖未打包。

只读复核命令（不会导入算法或启动仿真）：
/home/zhengqi-sun/Documents/Codex/2026-09-29/new-chat/experiments/gpu-push-candidates-20261006/.venv/bin/python /home/zhengqi-sun/Documents/Codex/2026-09-29/new-chat/experiments/current-candidate-frozen-20261011/verify_archive.py
可加--check-originals核对来源；默认只核对冻结副本。

恢复时只复制到新的隔离目录，例如cp -a --reflink=auto /home/zhengqi-sun/Documents/Codex/2026-09-29/new-chat/experiments/current-candidate-frozen-20261011/records/workspace /tmp/current-candidate-recovery-20261011，再对新副本chmod -R u+w。此恢复命令没有执行；原启动文件内的绝对路径需在新副本重新核查，输出必须另建，不能覆盖原结果。
