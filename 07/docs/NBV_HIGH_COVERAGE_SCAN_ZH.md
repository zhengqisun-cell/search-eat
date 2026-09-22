# NBV 如何完成高覆盖率扫描

本文只解释当前系统如何在腕部相机视野有限的情况下，逐步扫描工作平台。推动、搬移和抓取不在本文范围内。

## 一句话概括

系统先从唯一预设的 HOME 视角建立初始地图，然后不断执行下面的闭环：

```text
寻找尚未解释的平台区域
-> 生成能看见这些区域的相机候选
-> 排除不可达或会碰撞的候选
-> 选择预期收益最高的安全视角
-> 按安全路线移动并采集 RGB-D
-> 更新地图和覆盖率
-> 继续寻找下一视角
```

因此，HOME 之后的扫描姿态来自当前点云和未知区域，而不是预先为某个场景写好的固定姿态。

## 代码入口与职责

当前实现把 NBV 分成三层，避免主流程与算法互相缠绕：

- `core/workspace_nbv.py`：根据融合点云计算覆盖、frontier、候选姿态和安全路线，只负责规划。
- `core/observed_platform.py`：只用 RGB-D 和 platform geom-id 像素估计平台顶面、支撑域、外部证据和待探索边界。
- `core/workspace_nbv_controller.py`：公开 `run_workspace_survey()`，负责“规划一个视角、执行、采图、核算真实收益、必要时回退”的完整闭环。
- `workflow.py`：提供 MuJoCo 实测运动、RGB-D 采集、可视化和阶段日志适配器，然后调用控制器；不再保存 NBV 主循环。

控制器的输入是机器人状态、累计 RGB-D 视角、失败/访问记忆和四个小回调；输出是原有 JSON 安全审计字典。因此以后替换相机采集器或真实机器人运动接口时，不需要改动候选生成和扫描闭环本身。

## 1. 从 HOME 建立第一张地图

机械臂先移动到 HOME，腕部相机采集对齐的彩色图、深度图和分割图。系统将有效深度像素反投影到世界坐标系，得到平台、目标和各个障碍的三维点云。分割中的 platform geom-id 只回答“这个像素是平台”，不提供平台的位置、大小或转角。

HOME 只是统一的启动视角。它通常无法看完整个平台，但足以让系统知道哪些区域已经看到、哪些区域仍然未知。

所有扫描阶段统一使用 D435 深度相机的标称 `87° x 58°` 视场，不再让
HOME、工作区 NBV、阴影搜索或清障后重扫使用不同镜头。MuJoCo 使用
`58°` 垂直视场和约 1.72:1 图像近似该视锥；图像以 `248 x 144` 降采样采集，
因此只降低点云密度，不改变视野范围。`capture_view()` 会把旧记录中的逐视角
FOV 请求统一为这个值，避免历史 `128°` 参数重新进入执行流程。

D435 窄视场配置不会放宽 IK 或碰撞条件，而是额外奖励：预计
新增网格较多、能看见未闭合平台边、相机位置或视轴不同于历史视角的
候选；连续的小幅关节移动会被降分但不会被硬拒绝。窄视场最多允许
8 个成功动态视角。若安全候选提前耗尽，扫描仍会立即停止，因此 8 是
上限而不是必须执行的次数。

## 2. 先自主发现平台，再计算覆盖率

系统先在一个只由机械臂可达性定义的宽探索包络中建立 8 mm 网格。这个包络不是平台先验。每帧会：

- 用 platform geom-id 点的高度分布估计顶面高度；
- 把真正看到的平台顶面标为“平台支撑”；
- 把射线落到更远背景的位置标为“平台外”；
- 若平台顶面连续到画面边缘，向外生成待探索 frontier。

多视角融合后，系统从相邻的“平台支撑网格 -> 平台外网格”转换中提取边缘点。
它不再要求把一整条边逐点扫完：同一直线上的短边缘片段会合并成一条边线，
即使中间被障碍遮住也可以合并。系统假设工作平台是**凸多边形**；只有每条
物理边都至少留下足够短的观测片段，且相邻边线的交点能形成包含已观测支撑点
的闭合多边形时，才推测出完整平台。只看见一条边只能确认这一条直线，不能
凭空决定其余边。覆盖率的分母来自这个 RGB-D 重建多边形，而不是 MJCF 尺寸。

平台域内的每个网格大致属于三种状态：

- **已观察平台**：相机确实看到了平台表面。
- **已解释占用**：该位置被可靠的障碍占用覆盖。
- **未知区域**：目前没有足够证据判断这里是什么。

系统同时保留三个不同指标：

```text
plane coverage = 直接看见的平台 / 推测平台域
accounted coverage = (已观察平台 + 可靠障碍占用) / 推测平台域
free-space coverage = 直接看见的自由台面 / (推测平台域 - 可靠障碍占地)
```

大障碍底下的台面无法直接看见，因此它的可靠占地会从
`free-space coverage` 的分母中扣除。障碍 OBB 之外的后方阴影不会被扣除，
仍保留为未知区。`accounted coverage` 继续用于审计，但不再能单独
授权结束扫描。

## 3. 找到下一片值得扫描的区域

系统在已知区域和未知区域的交界处寻找 **frontier（探索边界）**。frontier 表示：相机已经看到这里，再向外一点仍有未解释的平台，因此继续从附近观察可能带来新信息。

为了避免相机不断抬头看平台上方的空气，系统还检查 RGB-D 图像边缘：只有图像内侧和外侧都呈现连续平台证据时，该方向才被认为值得继续探索；明显的平台边缘或深度突变不会被当成新 frontier。

已拟合的边线还会反向指导下一视角。若一个 frontier 仍主要贴着已经确认的
边线，它会在排序中被降权；远离所有已确认边线的 frontier 会先参与规划。
因此机器人会优先寻找“尚未留下短边证据”的方向，而不是反复沿同一条已知边
补扫。该规则只是软排序，不会绕过 IK、整机碰撞或已扫描自由空间检查。

## 4. 为 frontier 生成候选视角

系统围绕当前 frontier 生成多类候选：

- 根据 frontier 的世界坐标构造相机目标位姿；
- 在当前关节姿态附近生成朝向 frontier 的小幅关节变化；
- 在已验证的安全关节路网中继续向新方向展开。

这些候选都由本轮观测在线产生。局部路网会使用多种关节步长探索附近姿态，从而在直接移动不可行时寻找绕行角度。

## 5. 先保证安全，再比较收益

每个候选必须先通过硬性检查：

- 机械臂逆运动学可达；
- 相机朝向平台并能把 frontier 拍进画面；
- 预计能看到新的有效网格；
- 路线经过已经确认的自由空间；
- 完整机械臂、夹爪根部和两个爪尖 pad 代理不会碰撞平台或障碍；
- 候选没有与已经访问过的视角重复。

通过检查后，系统综合比较：预计新增覆盖、frontier 成像比例、视角多样性、关节运动距离、路线代价，以及该 frontier 是否重复贴近已确认边线。预计新增覆盖较大、观察角度有新意、指向缺失边且移动代价较低的候选会排在前面。平台边界尚未闭合时，候选可见集合同时包含“目标大小未知区”和“开放平台边界”，避免目标搜索分数把平台探索需求遮蔽。JSON 中的 `predicted_boundary_cells`、`camera_diversity`、`joint_step_distance`、`small_step_penalty` 和 `confirmed_edge_revisit_ratio` 用于审计这项选择。

每次决策的正常截止条件是确定性工作预算：最多检查 24 个笛卡尔相机候选，以及 48 个关节/局部路网候选。录像或其他 CPU 负载可以让这些检查变慢，但不会减少候选数量。`300 s` 墙钟上限只是异常卡死看门狗，正常决策不依赖它分配候选。若看门狗真的触发，本轮会明确失败，绝不使用已检查的半截候选集作决策。结果审计中会同时保存两类候选的实际检查数量。

## 6. 不只选择终点，也选择安全路线

同一个相机终点可以有多条到达路线。系统首先尝试从当前视角直接到达；若失败，则沿已经真实执行成功的路线边回到最近的安全扫描节点，再从该节点接向新视角。只有这些短路线都不可用时，才尝试在线计算的动态高位，最后才使用 HOME 恢复路线。每一段仍要通过相同的整机扫掠碰撞检查，复用历史节点不会放宽安全条件。

For one camera endpoint, the planner first tries a direct move. If that is
unsafe, it backtracks over previously executed roadmap edges to the nearest
verified scan node and connects the new view from there. A dynamic-high route
is a safety fallback, while HOME is reserved for route recovery. Every segment
still passes the same whole-arm swept collision checks.

清障也复用同一安全上下文：扫描结束时记录当前实测关节姿态作为
`start_anchor_qpose`。推动规划从该锚点开始；卸力后，执行器沿实测接近轨迹
返回锚点，并直接从那里进行 RGB-D 重扫。只有锚点记录失效、当前关节已经离开
锚点或锚点路线不可用时，系统才回 HOME。这样 HOME 仍是启动、紧急回撤和最终
恢复姿态，不再是每次扫描与清障之间的固定中转站。

Clearing uses the same context. The measured terminal scan pose becomes
`start_anchor_qpose`; push planning starts there, and post-contact recovery
retraces measured motion to that anchor before RGB-D verification. HOME remains
the startup, emergency retreat, and last-resort recovery pose.

执行时，系统根据实际测得的关节位置推进轨迹，而不是只假设机器人已经跟上命令。如果实际动作滞后，控制器会等待；路线中断时会沿已经执行的安全轨迹回撤，避免机械臂在两个规划点之间走捷径。

为了减少同一轮决策中的重复计算，规划器会在**单次 NBV 决策内**缓存三类结果：

- 完全相同的相机位姿 IK；
- 同一起点、终点和 frontier 的安全路线审计；多条候选路线共享的关节路线段会批量拆出并只审计一次；
- 同一终点的相机正运动学、取景、视锥和视线可见网格。

缓存不改变候选排序，也不跨观测保留。新 RGB-D 帧一到，下一次决策会重建缓存，因此不会使用过期占用。结果中的 `ik_cache_hits`、`route_cache_hits` 和 `visibility_cache_hits` 用于审计实际命中次数。

路线段复用同时覆盖“与已观测障碍保持净空”和“只能经过已确认自由空间”两种检查。输入是完整候选关节链，输出仍是原来的整链安全结果及失败采样位置。起点附近允许退出已有浅净空的规则仍由整链检查最终裁定，因此分段缓存既不会增加自由网格，也不会放宽碰撞条件。

Shared route-segment reuse covers both observed-occupancy clearance and
known-free-space checks. Its input is the complete candidate joint chain; its
output remains the original whole-chain safety result and rejection sample.
The unchanged whole-chain check still resolves the bounded start-clearance
escape case, so segment reuse adds neither free cells nor collision tolerance.

除了每个路径点的局部跟踪等待上限，整条扫描指令折线还共享 `6000` 个等待步的确定性工作预算。超出后返回 `path_tracking_total_wait_budget` 并沿实测历史回撤。这不会跳过路径点，只是防止很多局部计数反复清零后让一个无效视角无界占用时间。

## 7. 用真实观测闭环更新

到达候选视角后，系统重新采集 RGB-D，并将新点云与已有观测融合。随后它会重新计算：

- 哪些网格刚刚被观察或解释；
- 实际新增覆盖是否符合预测；
- frontier 是否缩小或移动；
- 哪些障碍后面仍存在未解释阴影；
- 下一批候选是否仍然有价值。

如果某个视角实际收益很低，系统不会继续盲目沿同一方向扫描。当前路网分支耗尽时，它可以退回最近的已验证安全节点，再尝试另一条尚未探索的分支。

### 清障后为什么不会重新从零扫描

覆盖记忆与障碍几何分开保存：

- `WorkspaceCoverageMemory` 只保存已经由 RGB-D 解释的平台网格和来源视角；
- 障碍点云、occupancy 和 OBB 仍然只由当前场景版本的新 RGB-D 构建；
- 有效推动后，根据推动前观测边界、实测方向、实际位移和横向漂移，计算障碍旧位置到新位置之间的局部扫掠网格；
- 只有这些局部网格会从覆盖记忆中失效，平台其它区域继续保留；
- 新视角看到失效区域后，它们才能重新成为已观察平台或已解释占用。

这避免了两种相反错误：既不会因为一个障碍移动而丢掉整个平台的扫描成果，也不会拿已经过期的障碍 OBB 继续规划。
若清障后的纯观测几何补扫已完成，但新场景版本的扫描门尚未恢复，
时序监督器只允许返回一轮新的动态扫描。它不会因为“补扫完成”而直接
授权下一个物理动作；新一轮仍不达标时，任务会明确失败。

After an observation-only geometry refinement, the temporal supervisor may
request one fresh dynamic survey, but it never treats refinement completion as
permission for another physical action. The task still fails explicitly if the
new survey cannot restore the gate.

## 8. 什么时候停止工作区扫描

正常情况下，系统先要求：

- free-space coverage 达到 80%；
- 平台外边界已由 RGB-D 证据闭合。
- 剩余未知区不再能容纳目标，或已明确归属于需要继续处理的障碍阴影。

其中“80% + 平台边界”只是质量门槛，不再能跳过目标尺寸未知区检查。
视角数量继续写入审计记录，但不能替代空间证据闭合。

高阴影收益障碍的 OBB 通常还必须同时通过多视角收敛、表面拟合和
未观测方向扩张受限三项检查。只有安全几何补扫路线已经耗尽，且某个障碍
仅缺“时序收敛”、已有至少 3 个来源视角、表面拟合和扩张约束均通过、
没有离散异常点团时，才允许使用已观测原始边界构成的保守几何进入后续
阴影探索。这不会把 OBB 标记为已收敛，也不会跳过后续推动规划的保守几何和
整机碰撞检查。`geometry_refinement_fallback_used` 和每个障碍的
`refinement_fallback_eligible` 保存该交接的审计证据。

Normally, a high-value shadow blocker's OBB must pass temporal convergence,
surface fitting, and constrained unseen-direction expansion. A conservative
handoff is allowed only after every safe refinement route is exhausted and the
sole failed gate is temporal convergence, with at least three source views and
no geometric anomaly. The OBB remains explicitly non-converged, and downstream
conservative geometry and whole-arm collision checks remain mandatory.

此外，单回合最多执行 6 个动态工作区 NBV。这是探索预算，不是完整覆盖的成功条件。

如果受机械臂结构和碰撞约束影响，80% 无法安全达到，系统还允许一种保守的语义交接：平台边界必须先闭合，覆盖率至少 75%、至少有 3 个不同视角、剩余目标大小未知区域都已经归属于某个障碍阴影，并且安全 NBV 分支确实耗尽。此时系统只表示“需要通过清障继续探索”，不会假装平台已经完整扫描，也不会直接授权抓取。

## 9. 主流程如何调用

`workflow.py` 在 HOME 采集完成后构造 `WorkspaceNBVRuntime` 和 `WorkspaceNBVRequest`，再调用：

```python
environment_survey = workspace_nbv_controller.run_workspace_survey(
    runtime,
    request,
)
```

控制器只通过适配器请求“移动一段路线”“采集一个候选”“记录失败”和“输出日志”。它不会调用固定 `env_*` 视角，也不会直接进入推动或抓取。返回的 `coverage_met` 表示证据允许转入下一阶段；完整覆盖和语义阴影交接仍分别保存在 `full_coverage_met` 与 `semantic_shadow_ready` 中。

若仍有无法归属的未知区域，则扫描以 `dynamic_coverage_unreachable` 结束；若平台外边界尚未闭合，则明确返回 `platform_boundary_unresolved`。两者都不会回退到场景专用固定视角。

## 为什么它能获得较高覆盖率

关键不是一次找到完美视角，而是四件事共同形成闭环：

1. **frontier 驱动**：始终优先观察已知区域旁边仍有平台证据的未知空间。
2. **物理可执行**：候选在选择前就检查逆运动学、整机碰撞和安全路线。
3. **观测反馈**：每次移动后用真实 RGB-D 收益更新地图，不长期相信预测。
4. **安全回溯**：一条探索分支走不通时回到已验证节点，继续搜索其他方向。

这使同一套代码能够根据障碍的位置和大小改变扫描路线，而不是依赖某个场景的固定动作序列。

## 运行与观察

下面的命令可运行一个完全遮挡场景，并在目标暴露后停止：

```bash
cd /home/zhengqi-sun/桌面/search-eat/07

PYTHONHASHSEED=0 MUJOCO_GL=egl ./run.sh \
  --case full_occlusion \
  --active-view-planning \
  --workspace-scan-policy dynamic_only \
  --nbv-backend safe_roadmap \
  --stop-after-target-exposed \
  --no-gui --hold-seconds 0 \
  --active-view-debug-dir results/active_view_debug/nbv_high_coverage \
  --result-json results/diagnostics/nbv_high_coverage.json
```

终端中最值得关注的是：

- `workspace nbv`：当前视角的预计收益、实际新增网格、覆盖率和路线；
- `workspace nbv backtrack`：当前分支耗尽后是否安全回溯；
- `workspace nbv unavailable`：候选被 IK、碰撞或取景检查拒绝的原因；
- `workspace nbv summary`：最终覆盖率、视角数和停止原因。

结果 JSON 的 `environment_survey` 会保存覆盖率、成功视角、每次 NBV 决策、停止原因，以及是否达到完整覆盖或语义阴影交接条件。

## 2026-08-27 平台边界推测

平台边界没有全部出现在相机中时，系统会建立一个与直接观测分开的
保守推测。它只使用 platform geom-id 点、已确认的平台外网格、
多视角一致性和未闭合 frontier，不读取 MJCF 平台位姿或尺寸。

- 局部“平台-平台外”相邻网格提供已测边缘；
- 未看见的边只收缩到已观测支撑极值，不向未知区域外推；
- 至少需要三条局部边缘、足够多视角且置信度达到 `0.78`，
  才能替代“直接边界闭合”参与扫描交接；
- 若已看见三条边，未闭合 frontier 不超过平台假设域的 `10%`，
  两个独立视角即可接受推测，避免为少量边界缺口单独移动一次；
- 该快速交接不会跳过目标搜索：只要还有未归属的目标大小未知区，
  系统仍会执行下一个 NBV；
- 只看见一个角或一条边时，仍返回 `platform_boundary_unresolved`。

`environment_survey` 记录推测边界、置信度和已观测边；
`offline_platform_boundary_audit` 则在回合结束后使用仿真真值计算中心、
尺寸、上下界、顶面高度误差及 XY IoU。该真值只用于离线评估，
不会返回 NBV 或清障规划器。

## 2026-08-21 边界可达性和目标补全

HOME 有时位于观测占用的保守安全余量内，但并未真正穿入障碍。
新路线规则只在起点允许最多 `1 mm` 的“余量债务”，且必须满足：

- 净空始终为正，即不允许真实穿入；
- 只能是起点同一个机器人部件和同一障碍对；
- 后续采样点的净空不得变小；
- 路线终点必须恢复到完整安全余量之外。

因此它是“从安全余量边界向外离开”，不是全局放宽碰撞容差。
若普通 frontier 候选全部失败，系统才会使用 frontier 切向的左/中/右注视点；
普通候选可行时，这些备用视角不参与竞争。关节位姿相同的候选会在贵的
路线检查前去重。

清障后若目标已无周边障碍、表面覆盖已达标，但真实独立目标点仍少于
`700`，系统会围绕 RGB-D 估计目标中心生成左、右和高位补全视角。
这些视角依然必须通过 IK、整臂/pad 碰撞和安全路线检查。
同一 `source_view_name` 的重拍只替换旧帧，不会把相同像素重复计为新表面点。

## 2026-08-24 宽净空路线加速

扫描路线的“已通过碰撞检查”不等于“可以高速执行”。系统因此使用
第二层观测认证：

1. 路线必须已通过原有整机、平台、pad 和 RGB-D 占用检查。
2. 只有关节行程至少 `0.15 rad` 的长转移才值得加速。
3. 系统将目标与障碍的观测占用扩张到 `20 mm` 总净空，并再次
   检查整条路径。
4. 只有扩张后仍安全，实测关节超前包络才由 `1 mrad`
   提高到 `2 mrad`。运行期接触守卫与实测轨迹回放不变。

运动日志中，``speed_profile=clearance_fast`` 表示使用了快速档；
``guarded`` 表示仍使用原有保守档。seed 5003 中一条高位转移的
指令采样数从约 `957` 降到 `482`，但整个回合因多执行了视角和推动，
到 `grasp_ready` 的总时间仍为 `88.08 s`，因此不将该单次结果宣称为整体加速。

回退时可将 ``GLOBAL_VIEW_FAST_TRACKING_MAX`` 设回
``ARM_PATH_TRACKING_MAX``，不需改变 NBV 候选、评分或路线选择。
