"""后台生成本次十八场测试的指标和全部录像索引。"""
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent


def read(name, default):
    path = HERE / name
    return json.loads(path.read_text()) if path.exists() else default


def render(summary, video):
    records = {row['run_id']: row for row in summary.get('runs', [])}
    videos = {row['run_id']: row for row in video.get('runs', [])}
    finished = summary.get('finished_runs', 0)
    verified = sum(row.get('verified', False) for row in videos.values())
    complete = finished == 18 and verified == 18
    lines = ['# 合爪修复版：随机双高障碍18场完整任务', '',
             '状态：' + ('测试与全部录像已完成。' if complete else '后台测试或录像导出进行中。'), '',
             f'已结束 {finished}/18 场；正确定位 {summary.get("confirmed_target_positions", 0)} 场；'
             f'成功抓取 {summary.get("successful_grasps", 0)} 场；录像已验证 {verified}/18 个。', '',
             '两个障碍均为46×80×140毫米，蓝色与橙色，表面间距至少180毫米。'
             '9个独立场景种子，每组分别在两个障碍后方放置18毫米目标，运行一次。'
             '运行采样种子固定；理想机械臂模式、GPU、最多12核、300秒首候选等待及30秒比较窗沿用基线。', '',
             '复用旧批次的9个布局和18个目标条件；系统仅加入合爪减速与同步补偿修复，不根据结果筛选布局。真值仅用于验收。', '',
             '定位验收：每轴真实误差和报告不确定性均不超过1毫米。抓取验收：目标底面高出台面至少10毫米，'
             '连续保持1秒且位置变化不超过2毫米。墙钟时间不含录像导出。', '',
             f'[布局图]({HERE / "layouts-overview.png"}) · [全部指标]({HERE / "results.csv"}) · '
             f'[原始汇总]({HERE / "summary.json"}) · [录像校验]({HERE / "video-progress.json"})', '',
             '| 场景种子 | 目标后方障碍 | 墙钟秒 | 模拟秒 | 推动次数 | 定位/最大轴误差mm | 抓取 | 完整英文录像 |',
             '|---|---|---:|---:|---:|---|---|---|']
    for layout in read('layouts.json', []):
        for name, label in (('blue', '蓝'), ('orange', '橙')):
            identifier = layout['layout'] + '-' + name
            row = records.get(identifier)
            if row is None:
                cells = ['待运行'] * 5
            else:
                def number(key):
                    value = row.get(key)
                    return '未生成' if value is None else f'{value:.1f}'
                error = row.get('target_max_axis_error_mm')
                location = ('通过' if row.get('target_position_confirmed') else '未通过') + (
                    '/未定位' if error is None else f'/{error:.3f}')
                cells = [number('wall_seconds'), number('simulation_time'), str(row.get('push_count', '未生成')),
                         location, '成功' if row.get('grasp_success') else '未成功']
            clip = videos.get(identifier)
            video_cell = f'[MP4]({clip["video"]})' if clip and clip.get('verified') else '待导出'
            lines.append(f'| {layout["scene_seed"]} | {label} | ' + ' | '.join(cells + [video_cell]) + ' |')
    failures = [row for row in records.values() if not row.get('grasp_success')]
    if failures:
        lines += ['', '未成功场次的程序退出原因：', '']
        lines += [f'- {row["run_id"]}：`{row.get("reason")}`；[原始结果]({HERE / row["run_id"] / "result.json"})。'
                  for row in failures]
    lines += ['', '成功率按这18次单次测试统计，定位成功与抓取成功分别报告。所有失败场次的原始日志、'
              '状态录像和完整视频均保留；不以复跑替换结果。', '']
    temporary = HERE / 'report.md.tmp'
    temporary.write_text('\n'.join(lines))
    temporary.replace(HERE / 'report.md')


if __name__ == '__main__':
    previous = None
    while True:
        summary = read('summary.json', {})
        video = read('video-progress.json', {})
        signature = (summary, video)
        if signature != previous:
            render(summary, video)
            previous = signature
        if video.get('status') in ('complete', 'blocked'):
            break
        time.sleep(30)
