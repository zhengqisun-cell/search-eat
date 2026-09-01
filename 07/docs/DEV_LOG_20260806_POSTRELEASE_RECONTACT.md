# Post-release Recontact Guard / 接触释放后再碰撞守卫

## Failure / 失败

The first full-grasp retry never reached GraspNet. Its first push moved
`clutter_00` forward by 31.06 mm, but the interrupt recovery allowed the
selected blocker to contact the pusher again. The old approach path then moved
the blocker back to -3.66 mm. The following scan could not find the target and
eventually ended with `blocker_geometry_refinement_required`.

第一次完整抓取重试并未进入 GraspNet。第一次推动曾将 `clutter_00`
向前移动 31.06 mm，但中断回撤又允许所选障碍重新接触推力部件，
随后的旧接近路径将障碍拉回到 -3.66 mm。后续扫描因此无法找到目标，
最终以 `blocker_geometry_refinement_required` 结束。

Baseline / 基线：
`results/diagnostics/seed5006_full_grasp_after_recovery.json`

## Fix / 修复

- After unload confirms that contact is released, interrupt recovery receives
  no selected-blocker contact permission or shallow-contact tolerance.
- If a candidate already contains a validated endpoint-local unload route and
  measured robot TCP error is at most 8 mm, an interrupted push may use that
  local reverse-and-lift route. The decision uses robot state, not object pose.
- If no endpoint-local route exists, measured-history unload remains active;
  its following recovery is now strict and stops on any recontact.

- 卸力确认接触释放后，中断回撤不再获得当前障碍的接触白名单或浅接触容差。
- 若候选已包含通过验证的终点局部卸力路径，且机器人实测 TCP 误差不超过
  8 mm，则中断推动可使用局部后退并抬升。判断不使用物体位姿真值。
- 候选没有局部卸力路径时，继续使用实测历史卸力；其后的回撤已改为零容忍，
  任何再次接触都会停止路径。

## Verification / 验证

- Full test suite: `331 passed`.
- Seed 5006 no-grasp run: `grasp_ready` in 199.546 s.
- Push 1 retained 34.88 mm after unload and retreat.
- Interrupted push 2 ended at 48.58 mm and retained 48.60 mm after strict
  measured-history unload and retreat.
- Final evidence: 1676 target points, 0.833 observed surface ratio, clear 48 mm
  workspace, no unplanned contact, and no non-target displacement.
- The endpoint-local interrupt branch was unit tested but was not selected by
  this run because the push candidate had no prevalidated endpoint unload IK.
- A recorded validation attempt was manually interrupted after the recorder
  inflated perception/planning time and produced no output for over six
  minutes; no complete media artifact was produced.

- 完整测试：`331 passed`。
- seed 5006 无抓取运行：199.546 s 后达到 `grasp_ready`。
- 第一次推动在卸力和回撤后保留 34.88 mm 位移。
- 中断的第二次推动结束时为 48.58 mm，严格实测历史卸力和回撤后为
  48.60 mm，未被拉回。
- 最终证据：1676 个目标点、0.833 观测表面比、48 mm 工作区清空，
  无计划外接触或非目标位移。
- 终点局部中断分支已有单元测试，但本次候选没有预生成终点卸力 IK，
  因此实际执行的是严格实测历史分支。
- 带录像验证使感知/规划时间大幅增长，且连续六分钟无新输出，已手动安全中止；
  没有生成完整媒体文件。

Result / 结果：
`results/diagnostics/seed5006_postrelease_recontact_nograsp.json`

Rollback / 回退：
`backups/postrelease_recontact_20260806-184625/README.md`
