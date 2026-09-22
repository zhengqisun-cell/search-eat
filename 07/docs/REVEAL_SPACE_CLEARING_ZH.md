# 揭露空间清障：从“看不见目标”到“重新扫描”

## 1. 这份文档讲什么

这份文档只讲 `07` 当前版本里的“揭露空间清障”：

> 安全补扫之后仍然看不清目标时，系统怎样推测目标可能藏在哪里，
> 怎样挑出应该处理的障碍，怎样选择推动或搬移，以及动作后怎样重新扫描。

本文按当前代码的真实运行顺序来讲，不是未来设想。文末列出了这条
路径上每个直接相关函数的输入、工作、输出和失败含义。

关于 RGB-D 如何生成点云、累积多视角和建立占用，可先阅读
[`RGBD_OCCUPANCY_ACTIVE_VIEW.md`](RGBD_OCCUPANCY_ACTIVE_VIEW.md)。

## 2. 先记住一句话

系统不知道隐藏目标的真实位置。它只知道：

1. 相机在哪里；
2. RGB-D 看到了哪些障碍；
3. 障碍后面哪些空间还没被看过；
4. 机器人是否能安全地到达推动位置。

因此，“揭露空间”不是直接朝真实目标推，而是把观测到的遮挡物朝相机一侧
或侧向移开，让它后方原本看不见的空间暴露出来。

## 3. 一张图看完整流程

```mermaid
flowchart TD
    A[run: 开始新一轮] --> B[perceive_easy_scene: RGB-D扫描和主动补扫]
    B --> C[occluded_space_search_state: 目标仍不可靠吗?]
    C -->|No| D[进入目标工作区清理或抓取]
    C -->|Yes| E[target_search_hypotheses: 生成障碍后方的可能阴影]
    E --> F[execute_size_aware_clear: 选障碍和动作]
    F --> G{occupancy可信?}
    G -->|No| H[hidden_target_conservative_push_readiness]
    H -->|仍不足| I[拒绝物理清障]
    H -->|广域普查充足| J[用raw RGB-D边界保守复核]
    G -->|Yes| K[rank_blocker_actions]
    J --> K
    K --> L{推动还是搬移?}
    L -->|Push| M[execute_local_clear]
    L -->|Relocate| N[execute_blocker_relocation]
    M --> X{相邻大型障碍组?}
    X -->|Yes| Y[更高成员 + fixed_root严格直推]
    X -->|No| Z{紧凑单障碍?}
    Z -->|Yes| AA[fixed_pad爪尖推动]
    Z -->|No| AB[fixed_root根部宽面推动]
    Y --> O[plan_target_reveal_push]
    AA --> O
    AB --> O
    O --> P[平台/阴影/其他障碍/IK/机器人几何检查]
    P -->|No safe plan| I
    P -->|Safe plan| Q[execute_push_plan]
    Q --> R[接近 -> 预接触 -> 推动 -> 终点卸力 -> 回HOME]
    N --> S[夹起 -> 抬高 -> 搬运 -> 放置 -> 回撤]
    R --> T[必须重新RGB-D扫描]
    S --> T
    T --> U{目标已被发现或空间已改善?}
    U -->|Yes| D
    U -->|No| V{还有场景整理次数?}
    V -->|Yes| A
    V -->|No| W[target_search_exhausted]
```

## 4. 什么时候启动揭露空间清障

决定函数是 `workflow.occluded_space_search_state()`。

它不是一看不见目标就推。以下条件必须同时成立：

1. `OCCLUDED_SPACE_REVEAL_ENABLED=True`；
2. 安全主动视角已经用尽，即 `active_views_exhausted=True`；
3. RGB-D 至少观测到一个可能遮挡物；
4. 目标证据仍不可靠。

“目标证据不可靠”有两种情况：

- 目标点数少于 `80`，连基本位置都不可靠；
- 目标点数少于 `700`，并且未知表面比例大于 `0.35`。

这里的 `80` 是“最低可用点数”，`700` 是“比较可靠的目标证据”。
它们是机器人能力参数，不是某个场景的位置特判。
当点数少于 `80` 时，这些碎片不用来确定“唯一直接遮挡物”。
`rank_active_view_candidates()` 仍会为所有观测到的障碍阴影生成候选，
避免一次不稳定的最近邻判断消耗全部视角预算。

### 三障碍验收的顺序约束

使用 `--workspace-scan-policy dynamic_only` 时，系统必须先把已解释工作台覆盖率
提高到 80%，然后才能推动或搬移物体。HOME 后的扫描视角都由当前 RGB-D
生成；没有候选时返回 `dynamic_coverage_unreachable`，不使用预设环境视角。

覆盖达标后，`workspace_shadow_occluder_order()` 严格按 `hypothesis_cells`
从大到小排障碍，只在同分时用名称保证结果稳定。纯规划失败会立即检查
下一名。执行后实际位移为零时，当前障碍本轮冷却，机器人回撤并重扫；
它只消耗最多 2 次的恢复预算，不消耗最多 3 次的有效清障预算。

只有真实目标点至少 700 且观测表面至少 70% 时，系统才进入目标工作区
清理。当前配置的 48 mm 球形工作区内没有任何最新 occupancy 后，才输出
`grasp_ready`。

当前实现还在保守工作区清理前提供一次机会式直接抓取：目标点数足够时，
系统先运行 GraspNet 和完整整臂预抓取碰撞检查。若没有安全候选，但某个
高质量 GraspNet 候选只被一个已观测障碍挡住，系统会从该失败证据生成一次
“抓取通道短推”请求。推动距离由目标保护距离和障碍占用计算，单段最多
25 mm；随后必须重扫并重新运行 GraspNet。短推不安全时才回退到完整工作区
清理，且不会放宽 IK、两爪/连杆碰撞、平台、目标、推力或接触守卫。

推动时，指定推面与指定障碍的首次浅接触会把阶段从 `approach` 切换到
`precontact/push`，而不是误报碰撞。其它机器人部位的计划外接触最多允许 2 mm
浅侵入，随即暂停、回撤和重扫；物体位移达到 3 mm 时提前中止，达到 5 mm
时硬失败。每个实体用 10 ms 滑动平均检查速度：不得超过 0.05 m/s；相邻窗口
速度变化当前临时不得超过 0.04 m/s。该放宽只用于绕过第二次推动卸力瞬态，
并不表示问题已解决，详见 `DEV_LOG_20260811_PUSH_UNLOAD_MOTION_TOLERANCE.md`。
安全回撤是唯一个“越界后仍可继续”的阶段，否则机械臂会停在
接触中。继续回撤不会清除越界记录；回合末仍会以
`object_motion_envelope_violation` 否决该次验收。

### 遮挡物名单从哪里来

系统按以下顺序收集遮挡物：

1. `target_uncertainty["occluded_by"]`；
2. `scan["likely_occluders"]`；
3. 如果目标点还少于 `80`，就把当前看见的障碍都当作候选。

名单会去重，不会因同一个物体被多次提到而重复处理。

## 5. 系统怎样猜“目标可能在哪里”

主函数是 `active_view_planning.target_search_hypotheses()`。

可以把相机想成手电筒，障碍想成挡在手电筒前面的箱子。箱子后面没有
被光照到的部分，就是“搜索阴影”。

对每个已观测障碍，函数会：

1. 读取障碍的观测 `mins/maxs`；
2. 计算“相机 -> 障碍中心”的 XY 方向，叫 `away_direction`；
3. 计算与它垂直的侧向，叫 `tangent_direction`；
4. 估计障碍在这两个方向上的半宽；
5. 从障碍背面 `10 mm` 处开始，一直延伸到背面 `95 mm` 处；
6. 横向额外扩展 `30 mm`；
7. 把这片空间分成左、中、右三个相互重叠的小区域。

每个区域保存：

- 属于哪个障碍；
- 区域名称；
- 中心、最小角和最大角；
- `away_direction` 和 `tangent_direction`；
- 障碍中心、顶部高度和投影半宽；
- 左/中/右标记；
- 阴影的近端和远端深度。

重要：这些区域只表示“目标可能在这里”，并不表示目标真的在这里。

## 6. 怎样挑出先处理的障碍

`blocker_action_policy.rank_blocker_actions()` 对障碍排序：

1. 主动搜索认为最可能遮挡目标的物体优先；
2. 占用没被标记为 `uncertain` 的优先；
3. 置信度更高的优先；
4. 平面占地面积更大的优先；
5. 名称用于保证完全相同时结果可重现。

没有 `ObservedOccupancy` 的障碍会被直接略过，因为系统没有足够几何证据安全地
选择推或搬。

## 7. 选择“推动”还是“夹走”

主函数是 `blocker_action_policy.assess_blocker_action()`。

它使用观测 OBB（会跟着物体方向旋转的长方盒）和已知平台高度，计算：

- 最小夹取宽度；
- 最大平面尺寸；
- 稳健点云高度、原始点云高度、从平台到观测顶部的高度；
- 平面占地面积；
- `support_ratio`：底面半宽除以物体半高。这个数越大，推动时越不容易翻。

当前规则是：

- 紧凑、小、夹口放得下：优先 `relocate`，即夹起放到安全位置；
- 大而宽底：优先 `push`；
- 高窄但尺寸较大：搬运容易倾倒，只尝试受保护的推动；
- 既不好夹又不稳：若推动规划也过不了安全检查，就拒绝动作。

这里有两个不同层次的决定：

1. `assess_blocker_action()` 决定采用 `push` 还是 `relocate`；
2. 只有已经决定 `push` 后，`scale_aware_push_contact_mode()` 才决定使用
   爪尖垫片还是夹爪根部宽面。

因此“小障碍优先搬移”不等于“小障碍绝不推动”。目标工作区门控可要求先推，
搬移规划不可用时也可能回退到推动；这时紧凑单障碍会采用爪尖推动。

`TARGET_SEARCH_RESPECT_SIZE_AWARE_ACTION=True` 表示：即使正在找隐藏目标，也依然尊重
这个尺寸分类，不会无条件把所有障碍都推走。

## 8. 占用不确定时为什么不能鲁莽地推

`blocker_push_readiness()` 默认要求：

- 障碍有 occupancy；
- `occupancy.uncertain=False`。

多视角只看到障碍顶部薄薄一层时，系统不会用这个薄层估计推动高度。
`blocker_push_contact_height()` 会把机器人已知的平台顶面当作物体底部，再结合原始
点云的 95% 顶部高度估计整体高度。接触高度通常在物体高度的 `50%`，
并被限制在离平台 `12 mm` 到 `50 mm` 之间。

对“已经完成广域环境普查，但 OBB 仍因多视角表面不一致而不确定”的大障碍，
`hidden_target_conservative_push_readiness()` 允许一个严格的保守回退：

1. 开关必须开启；
2. 环境普查必须已完成；
3. 至少有 `2` 个来源视角；
4. 至少有 `200` 个原始观测点；
5. 原始观测边界仍证明它是大物体，并且底部支撑适合推动。

通过后，`conservative_push_proxy()` 用全部分割 RGB-D 点的原始边界生成一个保守代理。
它不用 MuJoCo 物体尺寸或位姿来“修正”观测。

## 9. 单个障碍的揭露推动怎样规划

主函数是 `push_planning.plan_target_reveal_push()`。

### 9.1 先准备障碍几何

`_prepared_group_members()` 将直接接触障碍和可选整组成员去重。每个成员都要通过
`blocker_push_readiness()`。只有第 8 节的保守回退已通过时，才能把不确定成员换成
`conservative_push_proxy()`。

### 9.2 生成推动方向

`straight_reveal_direction_candidates()` 生成观测 OBB 四个侧面的法向，因此候选都是
垂直于某个推面的正推。朝相机、更可能露出阴影的方向先测，但入口不再
预先删掉另外两个方向。

`push_sweep_avoids_search_shadows()` 把障碍的观测 OBB 沿整段计划平移，并与每个定向
目标阴影单元做连续分离轴相交检查。只有实际扫入目标可能区域的方向才会被
`possible_target_shadow` 拒绝；没有进入阴影的侧向正推可继续参加 IK 和完整路径检查。

### 9.3 生成接触点和距离

单障碍的距离候选为 `35 mm` 和 `50 mm`。这是从小到大的尝试表，不是一律只推
`35 mm`。但只要小距离已经找到可行规划，当前排序就会优先选小距离，
动作后再通过重扫决定是否需要下一次清障。

### 5.1 为什么重扫不再立即重复处理同一障碍

推动或搬移会让旧障碍点云失效，因此下一轮仍从新的 RGB-D 重新建立占用，
不会把旧几何拼进新场景。对推动后的障碍，系统另外用“旧观测 OBB +
规划推动方向和距离”预测一个低置信大致位置。它只用来把相机朝向障碍可能出现的
新位置，不参与碰撞检测、推面选择或下一次推动。新 RGB-D 实际重新观测后，
该提示立即由新点云取代。预测不读取 MuJoCo 物体位姿或实际推动距离。

工作流还会跨轮保存一个很小的符号记忆：

- 每个障碍在本回合已安全完成多少次搜索清障；
- 本轮观测给出的疑似遮挡物顺序；
- 每次实际动作选择了哪些单体或组合障碍。

`clear_action_coordinator.rank_search_occluders()` 先按“已完成次数少”排序，再用最新观测顺序
打破平局。例如观测顺序为 `00,01,02`，而 `00` 已推动一次，则下一轮顺序为
`01,02,00`。当三者都处理过一次后，次数重新相同，系统又恢复最新观测顺序，
所以旧障碍只是暂时降级，不会被永久禁止回访。

该记忆不保存点、AABB、OBB 或物体位姿，也不读取 MuJoCo 物体真值。
`SEARCH_CLEAR_EXPLORATION_MEMORY_ENABLED=False` 可恢复原来的逐轮纯观测顺序。

接触点会组合：

- 横向位置：中心、左右半宽、左右边缘；
- 高度：物体高度的 `50%`、`35%` 和 `65%`；
- 腕部倾角：`0°`、`30°`、`60°` 和 `90°`；
- 多个 IK 初始关节角。

`_observed_upstream_surface()` 用观测点云找到迎着推动器的物体表面；
`_pad_contact_target()` 把“物体表面点”换成“固定夹垫中心应该到达的点”；
`_commanded_pad_travel()` 把希望的物体位移加上预接触缝隙补偿，得到夹垫的指令行程。

夹爪不会大幅张开。`CLUTTER_PUSH_CENTERED_GRIP=True` 时使用 `CLUTTER_PUSH_GRIP_TARGET=0.28`，
让固定夹垫能成为明确的推动接触面。

### 9.4 每个候选必须过哪些检查

1. `_translated_aabb_on_platform()`：推后障碍仍完整留在平台内；
2. `push_sweep_avoids_search_shadows()`：连续检查障碍 OBB 是否真正扫入隐藏目标可能区；
3. `_push_corridor()`：建立夹爪接近和推动扫过的立体走廊；
4. `_corridor_blocker_name()`：走廊不能穿过其他障碍；
5. `solve_push_waypoints()`：把夹爪世界坐标点换成关节角；
6. 接触与推动路点的 IK 最大位置误差不得超过 `10 mm`；上方非接触转向
   路点可使用独立的 `20 mm` 门限，但仍须通过完整扫掠几何检查；
7. `push_geometry_path_reason()`：检查整个机器人的几何体，不只是夹爪尖；
8. 不允许目标、其他障碍、夹爪根部或其他机器人部件非法接触。

最多测试 `192` 个 IK 组合，保留最多 `8` 个可行候选。候选按以下顺序排序：

1. 推动距离更小；
2. 露出阴影的分数更高；
3. IK 误差更小；
4. 关节总行程更小；
5. 接触点更靠近物体侧面中心。

## 10. 两个相邻大障碍怎样一起推

`select_adjacent_large_push_group()` 只会选两个大障碍，并且至少一个已被认为遮挡目标。

成组条件：

- 两者都有 occupancy；
- 两者都不是小物体；
- 考虑稳健边界内缩后，间隙不超过 `18 mm`；
- 矮的障碍高度至少是高的一半，即高度比不小于 `0.50`。

系统总是选更高的那个作为机器人直接接触点，另一个通过物体之间的接触
被带动。若高度完全相同，名称用于确定性选择。

`adjacent_group_direction_candidates()` 当前只生成“高障碍 -> 被动障碍”的中心
传力方向，不再生成斜推。`_group_direction_is_transmissive()` 要求推动方向与
传力方向的余弦至少为 `0.999`。这是稳定优先模式：斜推容易让相邻障碍发生
剪切、旋转或分离；严格直推不可达时，系统安全拒绝整组推动。

整组推动距离不再固定为 `50 mm` 或 `80 mm`。系统用
`required_group_workspace_exit_distance()` 计算让两个障碍都退出目标工作区所需
的最小距离；`130 mm` 只是机械臂和平台允许的长行程上限。超过旧 `50 mm`
短行程后，规划器至少每 `25 mm` 插入一个 IK 路点，并至少每 `4 mm` 检查一次
整机、目标和障碍几何。

整组推动明确使用 `fixed_root`，即 `fixed_root_col` 是直接接触较高障碍的计划
推面，不再被描述为“意外轻擦”。`fixed_pad_col`、`moving_pad_col` 和
`moving_root_col` 仍被禁止接触；目标和被动障碍也始终受保护。已废弃的
“竖直双爪尖整组推动”已经从活动配置、规划、执行和测试中移除，防止
5 自由度 SO-101 再次进入不可实现的固定竖直爪尖姿态分支。

### 10.1 单障碍怎样选择爪尖或根部

`scale_aware_push_contact_mode(blocker, member_count, estimated_height)` 只使用
RGB-D 分割点云建立的占用尺寸：

```text
成员数 = 1
且观测高度 <= 80 mm
且稳健 XY 最大尺寸 <= 65 mm
    -> fixed_pad（固定爪尖垫片）
否则
    -> fixed_root（固定夹爪根部宽面）
```

- `fixed_pad` 仍以 `fixed_pad_col` 作为唯一主推面。单障碍闭爪推动进入计划接触包络后，`fixed_finger_col` 和 `moving_finger_col` 可作为有界辅助成员：规划器将其交给执行期守卫，执行器仍限制最多 `2 mm` 侵入，并要求当前障碍已开始移动。自由空间接近、目标和其他障碍不获得该豁免；
- `fixed_root` 仍只把 `fixed_root_col` 当作计划推面；垫片始终禁用。单障碍
  推动和安全回撤阶段可由 `CLUTTER_PUSH_MOVING_ROOT_GRAZE_ENABLED` 允许
  `moving_root_col` 对当前障碍发生最多 `1 mm` 的被动浅擦碰，但接近阶段、
  成组推动、目标及其它障碍仍严格禁止该接触；
- 成组障碍的 `member_count > 1`，因此一定不会误入爪尖模式；
- 设置 `CLUTTER_PUSH_SCALE_AWARE_CONTACT=False` 可恢复全局统一接触模式。

两个 pad collision geom 的闭合轴完整厚度保持 `3.5 mm`，因此内侧接触面、
pad site 和夹取闭合标定不变；仅把切向完整横截面由约
`12–14 × 12.5 mm` 缩为 `4 × 4 mm`。它们是局部接触代理，不应以过宽的
不可见体积阻挡合法的根部推轨迹。视觉网格、根部碰撞体、摩擦参数和抓取双侧
接触判定均未删除。

平台安全不使用缩小后的 pad 体积。`_robot_platform_contact_reason()` 会把
原标定指尖半尺寸按当前姿态投影到世界 Z 轴，计算真实指尖最低点；最低点进入
平台时仍返回 `platform_geometry:fixed_pad_col/moving_pad_col`。因此缩小的是
障碍接触代理，不是机器人穿桌保护范围。

2026-07-30 的同场景递进验证表明：缩到 `8 × 8 mm` 后，`local_7` 的
`fixed_pad_col` 拒绝由 `6` 次降到 `3` 次；缩到 `4 × 4 mm` 后，该方向的
固定 pad 拒绝消失，但主拒绝转为 `moving_root_col:shove_lag_guard`，另一个
方向仍由活动 pad 的中心路径穿过障碍。说明缩小夹垫修掉了一层假碰撞，却不能
解决活动根部的真实结构扫掠，因此不继续把 pad 缩成失去抓取接触意义的近零体积。

受力面选定后，同一个 `contact_mode` 会传给接触间隙、TCP site、IK、硬姿态
复核、整机路径碰撞检查和执行器，避免“规划按爪尖、执行却碰根部”。
活动根部容差也由 `moving_root_shove_graze_tolerance()` 同时提供给规划和
执行：常规膨胀占用只报告邻近时可以继续，向内缩小 `1 mm` 后仍有观测点
落入活动根部则拒绝。关闭 `CLUTTER_PUSH_MOVING_ROOT_GRAZE_ENABLED` 可恢复
原来的零容忍行为。

实验开关 `CLUTTER_PUSH_ROOT_ROLL_SEARCH_ENABLED` 可让单障碍 `fixed_root`
调用 `fixed_root_roll_seed_candidates()`：保持推面位置和法向不变，只把当前
腕部滚转角分别作为 `0°`、`-45°`、`+45°` 偏移的三个确定性 IK 初值。这样
活动夹爪可绕推力轴落在不同方位。每个解仍须通过同一套 IK、平台、目标、其它
障碍和整机插值路径守卫；这不是碰撞豁免。诊断会记录
`ik_seed_wrist_roll` 与 `solution_wrist_roll`。

该开关默认关闭。2026-07-30 在相同 `full_occlusion` 场景的严格 A/B 中，启用
后通过 IK 的候选由 `18` 增至 `24`，清障规划耗时由 `4.30 s` 增至
`14.86 s`，但两组都没有安全推动计划。剩余拒绝来自固定/活动夹垫扫掠及接近
平台几何，因此不能把“更多可达 IK”误写成任务能力提升。

## 11. 推动是怎样实际执行的

对外入口是 `push_clearance.execute_push_plan()`，阶段编排实现在
`push_plan_executor.execute_push_plan()`。

### 11.1 四个关节路点

`solve_push_waypoints()` 生成：

1. `q_above`：到推动起点上方；
2. `q_pre`：下降到推动起点前方；
3. `q_contact`：走到预接触位置；
4. `q_end`：走到计划终点。

如果规划时已缓存这些关节点，执行时直接使用；否则现场再求一次。

### 11.2 四个执行阶段

1. **approach**：`HOME -> q_above -> q_pre`。这一段不应真正推动物体。
2. **precontact**：慢速走到 `q_contact`，步长更小，等关节跟踪稳定。
3. **push**：带力/努力量反馈走到 `q_end`。
4. **retreat**：无论推动成功与否，都回到 `HOME`。

`run_joint_path()` 是每个阶段的底层执行器。它用三次平滑曲线
`r*r*(3-2*r)` 在关节点之间插值，而不是突然跳变关节指令。

### 11.3 通过关节电机努力量猜物体是否开始滑动

`motor_effort_proxy()` 读取机械臂执行器的力/电机努力量代理值；
`EffortMotionObserver` 根据夹垫前进距离和努力量变化估计：

- `free_space`：还没碰到物体；
- `loading`：正在建立接触力；
- `sliding`：努力量先升高后回落，推测物体已克服静摩擦并滑动；
- `low_resistance_progress`：夹垫已明显前进，但阻力很小；
- `stuck/loading`：力在增大，但没有可信的运动证据。

这是为真机关节电流反馈预留的仿真对应。物体的 MuJoCo 真实位置只用于视频字幕和
离线评估，不参与规划或停止决策。

### 11.4 靠近终点时怎样慢下来

距离计划终点还有 `12 mm` 时，`terminal_push_advance_cap()` 开始按剩余距离缩小
每次控制前进量。`terminal_effort_envelope()` 同时把允许努力量逐渐收紧。

到达计划投影终点后，`terminal_release()` 逐步把位置控制指令拉回当前关节位置，
直到当前努力量低于估计滑动努力量的 `95%`，并连续稳定 `4` 个样本。
终点位置误差还必须不超过 `1.5 mm`。

白话说：机器人快到目的地时越推越轻，到位后主动卸力，避免因为持续用力把
障碍多推一段。

### 11.5 什么情况会立即停止

- 超过力上限；
- 目标或无关障碍发生接触；
- 非允许的机器人部件接触障碍；
- 关节跟踪无法稳定；
- 夹垫已前进超过有界滞后包络，但努力量仍没证明物体在动；
- viewer 被用户关闭。

整组推动的力代理中止上限是 `30 N`，且前进步进更细。它是安全停止上限，
不是机器人主动施加的固定推力。长行程到达终点后先局部反向 `6 mm` 卸力，
再原地抬高 `45 mm`，然后才严格返回 `HOME`，避免沿整段路径把障碍拖回目标区。
单障碍使用独立的常规上限。

## 12. 什么是“有界滞后包络”

夹垫前进 `x` 米，物体不一定也立刻前进 `x` 米。中间可能有预接触缝隙、表面噪声、
夹垫压缩和静摩擦。这个“夹垫已走，物体还没完全跟上”的最大可合理距离，
就是有界滞后。

`bounded_push_lag_limit()` 只在 occupancy 置信度至少 `0.80` 且支撑稳定时启用，
范围被夹在 `8 mm` 到 `18 mm` 之间。`shove_lag_translations()` 在“物体完全跟随”和
“物体落后最大距离”之间取多个样本，规划时每个样本都要安全。

如果 occupancy 不确定、置信度低或物体容易倾倒，就不使用这个放宽，而是使用
“物体可能根本没动”的静止最坏情况检查。

## 13. 小障碍的夹起搬移

如果 `assess_blocker_action()` 认为障碍小、紧凑且夹爪放得下，
`execute_size_aware_clear()` 可以进入 `execute_blocker_relocation()`。

### 13.1 放到哪里

`plan_blocker_relocation()` 以 `20 mm` 网格遍历平台。`placement_is_free()` 要求：

- 障碍 OBB 的四个角都留在平台内，边缘余量 `12 mm`；
- 不与目标 OBB 相交，目标余量 `35 mm`；
- 不与其他障碍 OBB 相交，物体余量 `12 mm`。

`polygons_intersect()` 使用分离轴方法判断两个旋转长方形是否相交；
`translated_polygon()` 计算障碍移到候选中心后的 OBB 四角。

放置点首先选搬运距离最近的；距离相同时，选离目标更远的。

### 13.2 怎样夹

`_jaw_candidates()` 先使用 GraspNet 提供的候选方向，再加入 OBB 短轴/长轴和
`0°`、`±15°`、`±30°` 偏转。夹爪不对称，所以正反方向会保留为两个不同候选。

`support_anchored_pickup_height()` 使用平台顶面和观测到的物体顶面计算侧面中心高度，
避免因为只看到顶面而把夹取点放到物体顶端。

`make_reachability_checker()` 检查预抓取、夹取、抬起和搬运 IK，并检查接近走廊是否穿过
目标或其他障碍。同一夹取方向的预抓取/夹取/抬起结果会缓存，避免对每个放置网格
重复计算。

### 13.3 怎样执行

`execute_relocation_plan()` 按以下顺序执行：

1. 带安全守卫到预抓取点；
2. 下降到障碍侧面中心；
3. `_close_until_bilateral()` 逐步力控闭合，直到左右两个 pad 连续 `5` 步都接触；
4. 锁存实际夹口开度，避免恢复位置伺服后夹爪弹开；
5. `_move_holding_blocker()` 慢速抬高、水平搬运；
6. 下降到平台，感知支撑接触；
7. 松开障碍并回撤。

`blocker_pad_support()` 只把 `fixed_pad_col` 和 `moving_pad_col` 的双侧接触当成有效夹持。
夹爪根部接触不能证明物体被夹稳。

## 14. 为什么动作后一定要重新扫描

规划器不使用 MuJoCo 物体真实位移来宣布清障成功。物理动作完成后，`run()` 会进入
新一轮 `perceive_easy_scene()`，从新 RGB-D 点云重建障碍占用和目标证据。

重扫后可能出现：

- 目标点超过 `80`：目标已被发现，进入工作区清理/抓取；
- 目标仍不可见，但障碍占用已变：在场景动作预算内继续搜索；
- 搬移后障碍中心与计划放置点相差超过 `30 mm`：`relocation_verification_failed`；
- 达到 `--max-scene-actions`：`target_search_exhausted`。

`interrupted_push_should_rescan()` 也处理“推动被中断，但障碍可能已经动了”的情况。
它不把中断当成成功，而是在接触仅涉及计划障碍、或无碰撞的整组力上限探测已有
足够夹垫前进时，要求立即重扫。

## 15. 函数逐个索引

下表覆盖揭露空间清障直接调用链及其安全计算辅助函数。“返回空”通常表示
当前观测下无法证明动作安全，不是程序崩溃。

### 15.1 `workflow.py`

| 函数 | 输入 | 白话工作 | 输出/失败 |
|---|---|---|---|
| `run()` | 命令行参数 | 管理扫描、清障、重扫、抓取和结果 | 成功 `0`，任务失败 `1`，中断 `130` |
| `perceive_easy_scene()` | 模型、当前状态、参数 | 获取和融合 RGB-D，运行主动补扫，生成占用和搜索字段 | `scan` 字典；视角或感知失败抛错 |
| `observed_target_summary()` | `scan` | 仅用最新目标点云计算点数、中心和 AABB | 少于 3 点时 `valid=False` |
| `occluded_space_search_state()` | `scan, args` | 判断是否需要物理暴露空间 | `reveal_required`、理由和门限证据 |
| `observed_target_change()` | 清障前后目标摘要 | 用中心偏移、点数保留和 XY 重叠检查是否意外推动目标 | `accepted` 和各项观测差值 |
| `hidden_target_conservative_push_readiness()` | `scan, blocker` | 复核不确定大障碍是否可用 raw RGB-D 保守推 | `(allowed, reason)` |
| `execute_size_aware_clear()` | `scan`、参数、可选 GraspNet | 排序障碍，决定先推还是先搬，必要时用兼容回退 | `(acted, info)`，`kind` 为 `search_push/search_relocation` 等 |
| `execute_local_clear()` | 最新占用和候选障碍 | 规划单体/整组推动，最多轮换尝试 3 次 | 已推或详细拒绝原因 |
| `interrupted_push_should_rescan()` | 推动执行结果 | 判断安全中断后是否应立即重扫 | 布尔值 |
| `target_search_proxy_points()` | `scan, blocker_name` | 把一个障碍的阴影盒采样成保守避让点 | `N x 3` 点；无匹配时空数组 |
| `execute_blocker_relocation()` | 观测占用、GraspNet、运行参数 | 产生障碍夹取方向，规划平台放置点并执行 | 搬移记录或明确失败码 |
| `relocation_verification_metrics()` | 计划中心和重扫中心 | 计算 XY 放置误差和垂直偏差 | 误差字段；未观测时为无穷大 |

### 15.2 `core/active_view_planning.py`

| 函数 | 作用 |
|---|---|
| `_box_surface_samples()` | 在一个搜索盒表面上取稀疏点，用于判断相机能看到多少。 |
| `_projected_half_extent()` | 计算轴对齐半宽在任意 XY 方向上有多宽。 |
| `target_search_hypotheses()` | 为每个障碍生成左/中/右三个背后阴影。 |
| `target_search_union_vantage()` | 多障碍时生成一个覆盖整个障碍群的高位观测点。 |
| `camera_look_at_ik()` | 只调整相机朝向，让镜头对准阴影。 |
| `camera_pose_ik()` | 同时求相机位置和朝向；返回位置和角度误差。 |
| `_rank_target_search_candidates()` | 对搜索视角计算视锥覆盖、视线和新工作区覆盖分数。 |
| `rank_active_view_candidates()` | 入口：有目标点时查未知面，无目标点时转入障碍后搜索。 |
| `workflow.py` 主动视角循环 | 在通过 mask 的排序结果中选择第一个达到最小收益的视角，并记录失败视角反馈。 |

### 15.3 `core/blocker_action_policy.py`

| 函数/类 | 作用 |
|---|---|
| `BlockerActionAssessment` | 保存推/搬建议、尺寸、稳定性、置信度和理由。 |
| `BlockerActionAssessment.to_log()` | 把评估变成稳定的 JSON/终端字段。 |
| `assess_blocker_action()` | 仅用观测占用和夹爪能力判断推还是搬。 |
| `conservative_raw_push_stability()` | 用 raw RGB-D 宽度和平台支撑高度复核不确定大障碍。 |
| `rank_blocker_actions()` | 按遮挡关系、占用稳定性、置信度和占地面积排序。 |

### 15.4 `core/push_planning.py` 和 `core/push_execution.py`

| 函数/类 | 作用和返回含义 |
|---|---|
| `PushPlan` | 一个完整推动计划：接触点、终点、方向、高度、关节路点、距离、滞后上限等。 |
| `AdjacentPushGroup` | 记录直接接触障碍、被动障碍、间隙和传力方向。 |
| `push_progress_metrics()` | 仅用于录像/离线审计：计算计划距离、实际位移、侧滑和误差。 |
| `PushExecutionTelemetry` | 在视频上显示阶段、力、努力量、计划/实际距离；不参与决策。 |
| `blocker_push_readiness()` | 只允许有占用且占用可信的障碍进入常规推动。 |
| `conservative_push_proxy()` | 用 raw RGB-D 边界替代不可信 OBB，仅用于已通过普查门控的回退。 |
| `blocker_push_contact_height()` | 根据平台支撑面和观测顶面估计侧面接触高度。 |
| `select_adjacent_large_push_group()` | 找到符合间隙和高度比的最近大障碍对，选更高者直接接触。 |
| `_prepared_group_members()` | 去重组成员，检查占用，必要时建立 raw-bounds 代理。 |
| `_group_direction_is_transmissive()` | 用余弦 `0.999` 门限检查推力是否沿高障碍到被动障碍的中心传力线。 |
| `adjacent_group_direction_candidates()` | 当前稳定模式只返回严格直推传力方向；斜推偏移为空。 |
| `push_contact_mode()` | 读取全局 `fixed_pad/fixed_root` 接触配置，并对非法值安全回退。 |
| `scale_aware_push_contact_mode()` | 根据成员数、观测高度和 XY 尺寸为当前推动选择爪尖或根部。 |
| `adjacent_group_push_distance_limit()` | 仅给多成员 `fixed_root` 计划开放最高 `130 mm` 长行程。 |
| `planned_push_geometry_samples()` | 让长推至少每 `4 mm` 做一次完整几何复核。 |
| `_planned_push_segment_count()` | 让长推至少每 `25 mm` 拆出一个笛卡尔 IK 线段。 |
| `_push_geometry_samples_per_segment()` | 把全程几何采样要求平均分配到各个 IK 线段。 |
| `_translated_aabb_on_platform()` | 检查推后物体轮廓仍在平台内。有 occupancy 时实际用 OBB 角点。 |
| `_unit()` / `_unique_dirs()` | 单位化方向，并删除几乎相同的方向。 |
| `reveal_direction_candidates()` | 在 `-away` 周围生成揭露方向锥。 |
| `reveal_contact_heights()` | 依支撑面高度生成 35%/50%/65% 接触高度。 |
| `_push_position_site_name()` | 按 `contact_mode` 选择 `fixed_pad` 或 `fixed_root_push` site。 |
| `_push_position_target()` / `_push_stop_projection()` | 把几何接触/终点换成被追踪 site 的目标和停止投影。 |
| `_push_grip_target()` | 返回推动时的有限夹口开度，避免夹爪中心偏离接触面。 |
| `_push_lateral_offsets()` | 根据物体宽度把横向分数换成米制偏移。 |
| `_pad_contact_target()` | 由物体表面点计算固定夹垫中心目标。 |
| `_commanded_pad_travel()` | 在物体期望位移上加入预接触缝隙补偿。 |
| `_observed_upstream_surface()` | 用观测点云找推动器首先碰到的侧面。 |
| `_push_corridor()` | 建立接近和推动的立体扫掠走廊。 |
| `_corridor_blocker_name()` | 返回第一个占据走廊的其他障碍名；无障碍返回 `None`。 |
| `solve_push_waypoints()` | 对 above/pre/contact/end 四个点求 IK，返回关节路点和误差。 |
| `push_ik_seed_candidates()` | 生成当前、HOME、中点和肩/肘偏转等确定性 IK 初值。 |
| `fixed_root_roll_seed_candidates()` | 单障碍根部推保持推面法向不变，仅改变腕滚初值以探索不同镜像姿态；可由配置开关关闭。 |
| `_reveal_search_variants()` | 把横向、高度、接近间隙、上方高度、倾角和 IK 初值组合成搜索表。 |
| `push_geometry_path_reason()` | 沿关节路径采样整机几何，返回首个碰撞/目标保护/推面错误理由。 |
| `_push_forbidden_contact_geom_ids()` | 按 `contact_mode` 取得除当前计划推面之外的禁用夹爪 geom。 |
| `bounded_push_lag_limit()` | 根据占用置信度和支撑稳定性计算 8–18 mm 滞后上限。 |
| `shove_lag_translations()` | 生成从最大滞后到理想跟随的多个物体位移样本。 |
| `plan_target_reveal_push()` | 组合上述方向、接触、IK 和安全检查，返回最优 `PushPlan` 或 `None`。 |
| `_push_guard_geom_ids()` / `_push_contact_geom_ids()` | 分别取得执行时需监视的场景 geom 和允许的夹垫 geom。 |
| `guarded_robot_contacts()` | 检查实时接触，区分允许接触、有限轻擦和必须停止的接触。 |
| `felt_force()` | 读取当前障碍接触力，用于超限保护和日志。 |
| `motor_effort_proxy()` | 返回关节执行器努力量的均值和最大值。 |
| `joint_tracking_error()` | 计算关节命令与实际位置的均值/最大误差。 |
| `terminal_push_advance_cap()` | 越接近终点，越缩小每次前进量。 |
| `terminal_effort_envelope()` | 越接近终点，越降低允许努力量。 |
| `EffortMotionObserver` | 用夹垫位置和努力量状态判断加载、滑动、低阻力或卡住。 |
| `_step_with_viewer()` | 执行一个 MuJoCo 步，同步 viewer/录像字幕和 telemetry。 |
| `run_joint_path()` | 平滑执行关节路径，同时做力限、接触、努力量、终点减力和稳定检查。 |
| `execute_push_plan()` | 串联 approach/precontact/push/retreat，返回状态、力、碰撞、距离和停止原因。 |
| `workflow.push_consumes_scene_action()` | 用沿程、横向和竖直观测位移判断推动是否真正改变场景；不足 1 mm 的安全中止不扣预算。 |
| `workflow.scene_action_count()` | 统计有效推动与搬移动作；完整失败尝试仍留在日志，但不再直接用列表长度冒充预算。 |

### 15.4.1 `core/observed_path_safety.py`：整机观测路径守卫

| 函数 | 作用 |
|---|---|
| `robot_collision_geom_ids()` | 找出机器人所有参与碰撞的实体，而不是只取末端或 TCP。 |
| `check_robot_pose_against_points()` | 在一个关节姿态下，把每个机器人实体与一组 RGB-D 世界点比较；只有调用者明确列出的计划接触实体可豁免。 |
| `check_robot_pose_against_known_environment()` | 用临时 MuJoCo 状态只检查机器人和静态平台；不会用可动物体 qpos 或接触身份帮助规划。 |
| `check_observed_qpose_chain()` | 对多段关节路点逐段插值，在每个采样点检查整机、平台和所有观测占用，并返回首个障碍名、机器人实体和路径进度。 |
| `check_observed_joint_path()` | 两端点路径的兼容接口，内部复用 `check_observed_qpose_chain()`。 |

应用范围：扫描路径；推动的接近、接触、长行程推动和回撤；目标抓取的
current-to-pregrasp-to-grasp 预检；障碍搬移的拾取、抬升和高位转运规划。
平台和无关障碍始终执行整机硬避碰。直接推动的障碍使用观测表面而不做实体
补全，并区分三类情况：最多 1 mm 的 RGB-D 表面误差；配置指定的
`fixed_pad`/`fixed_root` 计划接触；以及保守网格 AABB 无法精确裁决的手腕和
夹爪网格重叠。最后一类必须在执行期用真实接触守卫裁决：手腕最多 2 mm，
未命名固定/活动夹爪网格为零容差。目标没有任何此类豁免。搬移的放置和
回撤目前仍由执行期接触守卫保护，不属于这里宣称的完整预规划范围。

### 15.5 `core/blocker_relocation.py` 和 `core/blocker_relocation_execution.py`

| 函数/类 | 作用 |
|---|---|
| `RelocationPlan` | 保存障碍名、夹取中心/方向、放置中心、平移量、搬运高度和评分。 |
| `support_anchored_pickup_height()` | 由平台支撑面和观测顶面估计侧面中心夹取高度。 |
| `_polygon_axes()` | 生成旋转多边形的分离轴。 |
| `polygons_intersect()` | 判断两个带安全余量的凸多边形是否相交。 |
| `translated_polygon()` | 得到障碍移到新中心后的 OBB 四角。 |
| `placement_is_free()` | 检查放置后不越界、不碰目标、不碰其他障碍。 |
| `_jaw_candidates()` | 合并 GraspNet 方向和 OBB 轴方向，保留非对称夹爪的正反接近。 |
| `plan_blocker_relocation()` | 搜索最近安全放置网格和可达夹取方向，返回最低代价计划。 |
| `blocker_geom_ids()` | 找到当前障碍的所有 MuJoCo geom，仅用于执行期接触守卫。 |
| `_guard_for_geoms()` | 生成目标/无关障碍零容忍接触守卫。 |
| `_pickup_approach_guard()` | 接近当前障碍时只容忍夹垫的数值级浅接触。 |
| `_pickup_descend_guard()` | 下降时允许当前障碍的预期接触，但目标/其他障碍仍禁止。 |
| `_placement_descend_guard()` | 放置下降时识别平台支撑，同时保护其他物体。 |
| `pickup_pad_contact_is_tolerable()` | 只承认 pad 与当前障碍的浅接触；根部或深穿透不容忍。 |
| `_pickup_geometry()` | 把 occupancy 和 jaw 方向换成 engage/approach 点。 |
| `blocker_pad_support()` / `_retention_result()` | 检查当前障碍是否同时接触两个夹垫。 |
| `force_controlled_gripper()` | 临时释放夹爪位置伺服，让力控闭合生效；退出时必定恢复。 |
| `_gripper_close_diagnostics()` | 记录夹爪关节和两夹垫距离。 |
| `_move_holding_blocker()` | 在持续夹持力下慢速搬运和阻尼稳定。 |
| `_close_until_bilateral()` | 逐步闭合，双侧 pad 连续稳定后立即停止加夹。 |
| `make_reachability_checker()` | 多初值 IK 与观测占用路径守卫；缓存与放置点无关的抬起链。 |
| `execute_relocation_plan()` | 执行完整夹起、抬高、搬运、放置和回撤，返回阶段化失败码。 |

## 16. 常见日志怎么看

| 日志 | 意思 |
|---|---|
| `search clear` | 安全视角已用尽，准备物理暴露空间。 |
| `clear action decision` | 尺寸策略选了推还是搬，并列出几何理由。 |
| `conservative search push` | OBB 不确定，但广域普查和 raw RGB-D 已通过保守门控。 |
| `adjacent group push candidate` | 两个大障碍符合整组推动条件。 |
| `local clear candidate unavailable` | 该障碍的候选在平台、阴影、走廊、IK 或几何检查中被拒绝。 |
| `local clear push` | 已选定一个可执行推动，`contact_mode` 明确显示 `fixed_pad` 或 `fixed_root`，后面列出距离、方向、滞后和 IK 误差。 |
| `local clear result` | 执行状态、力、实际位移、侧滑、努力量和停止原因。 |
| `local clear rescan required` | 中断不被当成成功，但需用新 RGB-D 判断场景是否已改善。 |
| `rescan after search clear` | 物理动作后已完成重扫，报告新目标点数。 |
| `clear action unavailable` | 当前观测不足以证明任何物理清障动作安全。 |

## 17. 2026-07-28 尺度分流回归结果

这轮只验收“目标是否充分暴露”，不要求 GraspNet 和 GPU 抓取阶段完成：

| 场景 | 结果 | 推动模式 |
|---|---|---|
| `adjacent_touching` | 目标暴露 | 1 次 `fixed_pad` |
| `partial_occlusion` | 目标暴露 | 1 次 `fixed_pad` |
| `x_partial_occlusion` | 目标暴露 | 2 次闭环 `fixed_pad` |
| `dual_full_occlusion` | 目标暴露 | 1 次 `fixed_root` 整组推动 |

原先六个 `root_contact_surface_too_short` 失败全部消失。未通过的 Y 向和多障碍
场景现在停在真实的 IK、方向、目标保护区或第二障碍通道门控，而不是因为把小障碍
错误分配给根部推面。完整数据见：

```text
results/exposure_regression/scale_aware_contact_20260728/SUMMARY.md
```

## 18. 重要的当前局限

1. 搜索阴影是几何可能区域，不是目标概率地图。
2. 单障碍仍可能先执行有明确进展的短推，再依靠重扫决定第二段；组合根部推动才允许一次连续长行程。
3. 电机努力量只能间接推断滑动，不能直接给出物体位移。
4. 整组推动假设两物体的接触能稳定传力；实际滑动仍可能不对称。
5. 搬移只适用于紧凑、可双侧夹持的障碍，不应用于大而高的遮挡物。

## 19. 运行时允许和禁止的信息

允许：RGB-D、segmentation、多视角点云、观测 occupancy、相机位姿、机器人关节状态、
机器人运动学、平台边界、执行期碰撞守卫和电机努力量。

禁止作为规划输入：MuJoCo 物体 body 真实位姿、物体 qpos、真实摩擦系数、真实质量、
隐藏目标的真实位置和场景名特判。

例外：MuJoCo 真实障碍位移可用于视频字幕和离线审计，但不能反馈给规划器或停止逻辑。

## 20. 最小调试命令

```bash
cd /home/zhengqi-sun/桌面/search-eat/07

MUJOCO_GL=egl ./run.sh \
  --case median_full_multi_occlusion \
  --no-gui --hold-seconds 0 \
  --search-candidates 96 \
  --record-width 640 --record-height 480 \
  --record-path results/videos/median_full_reveal_debug.mp4 \
  --result-json results/diagnostics/median_full_reveal_debug.json
```

观看时重点对照第 16 节的日志，不要只用“物体最后看起来动了”来判断规划是否合法。

## 21. 回退说明

最初建立本说明时的 README 副本、SHA256 和恢复命令保存在：

```text
recycle/reveal_space_clearing_zh_20260722_160557/
```

本次多障碍、严格直推和尺度感知接触说明修改前的五份文档保存在：

```text
recycle/rollback_docs_multi_obstacle_20260728/
```

目录内 `README.md` 给出了逐文件恢复命令。
