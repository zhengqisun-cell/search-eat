"use strict";
window.PROJECT_SYMBOL_CATALOG = {
  "meta": {
    "pythonFiles": 33,
    "entries": 1005,
    "functions": 516,
    "classes": 35,
    "constants": 357,
    "cli": 97,
    "scopes": {
      "运行时": 778,
      "场景": 44,
      "工具": 52,
      "测试": 131
    },
    "sourceRoot": "07",
    "coverage": "全部 Python 源码；排除 results、outputs、虚拟环境和缓存目录"
  },
  "entries": [
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "FACE_SPECS",
      "meaning": "按名称直接表示：FACE、SPECS",
      "detail": "(('x_min', 0, -1.0), ('x_max', 0, 1.0), ('y_min', 1, -1.0), ('y_max', 1, 1.0), ('z_min', 2, -1.0), ('z_max', 2, 1.0))",
      "source": "core/active_view_planning.py",
      "line": 25,
      "id": 1
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "ActiveViewCandidate",
      "meaning": "One robot-generated scan candidate.",
      "detail": "class ActiveViewCandidate",
      "source": "core/active_view_planning.py",
      "line": 36,
      "id": 2
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "VoxelOcclusionGrid",
      "meaning": "Sparse obstacle occupancy reconstructed from observed point clouds.",
      "detail": "class VoxelOcclusionGrid",
      "source": "core/active_view_planning.py",
      "line": 428,
      "id": 3
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_completion_bounds",
      "meaning": "按名称直接表示：completion、边界",
      "detail": "_completion_bounds(scan: dict[str, object], points: np.ndarray)",
      "source": "core/active_view_planning.py",
      "line": 73,
      "id": 4
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_face_coverage",
      "meaning": "按名称直接表示：face、coverage",
      "detail": "_face_coverage(points: np.ndarray, mins: np.ndarray, maxs: np.ndarray)",
      "source": "core/active_view_planning.py",
      "line": 88,
      "id": 5
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "target_surface_uncertainty",
      "meaning": "Estimate which completed target surfaces still lack observed points.",
      "detail": "target_surface_uncertainty(scan: dict[str, object])",
      "source": "core/active_view_planning.py",
      "line": 117,
      "id": 6
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_candidate_directions",
      "meaning": "按名称直接表示：候选、directions",
      "detail": "_candidate_directions(scan: dict[str, object], uncertainty: dict[str, object])",
      "source": "core/active_view_planning.py",
      "line": 181,
      "id": 7
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_aabb_cells",
      "meaning": "Return workspace cell ids overlapping an XY AABB.",
      "detail": "_aabb_cells(mins: np.ndarray, maxs: np.ndarray, pad: float=0.0)",
      "source": "core/active_view_planning.py",
      "line": 240,
      "id": 8
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_target_visibility_cells",
      "meaning": "Return target-region cells that a useful active view should see.",
      "detail": "_target_visibility_cells(scan: dict[str, object], uncertainty: dict[str, object])",
      "source": "core/active_view_planning.py",
      "line": 268,
      "id": 9
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_boundary_visibility_cells",
      "meaning": "Return target-clutter boundary cells for occlusion-oriented scans.",
      "detail": "_boundary_visibility_cells(scan: dict[str, object], uncertainty: dict[str, object])",
      "source": "core/active_view_planning.py",
      "line": 283,
      "id": 10
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_overlap_ratio",
      "meaning": "Return required-cell coverage by a candidate camera footprint.",
      "detail": "_overlap_ratio(visible_cells: set[int], required_cells: set[int])",
      "source": "core/active_view_planning.py",
      "line": 318,
      "id": 11
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_target_surface_samples",
      "meaning": "Sample the estimated target AABB surface for visibility prediction.",
      "detail": "_target_surface_samples(uncertainty: dict[str, object], samples_per_axis: int=3)",
      "source": "core/active_view_planning.py",
      "line": 326,
      "id": 12
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_camera_frustum_mask",
      "meaning": "Return which world points fall inside the candidate wrist-camera view.",
      "detail": "_camera_frustum_mask(camera_position: np.ndarray, camera_matrix: np.ndarray, points: np.ndarray, fovy_degrees: float, width: int=cfg.RGBD_WIDTH, height: int=cfg.RGBD_HEIGHT, far: float=1.0)",
      "source": "core/active_view_planning.py",
      "line": 363,
      "id": 13
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_segment_intersects_aabb",
      "meaning": "Return whether an open camera-to-target segment enters an observed AABB.",
      "detail": "_segment_intersects_aabb(origin: np.ndarray, endpoint: np.ndarray, mins: np.ndarray, maxs: np.ndarray, margin: float=0.0)",
      "source": "core/active_view_planning.py",
      "line": 394,
      "id": 14
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_symmetry_complete_obstacle_points",
      "meaning": "Complete a partially observed obstacle cloud by axis reflection.",
      "detail": "_symmetry_complete_obstacle_points(points: np.ndarray, mins: np.ndarray, maxs: np.ndarray)",
      "source": "core/active_view_planning.py",
      "line": 476,
      "id": 15
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_build_voxel_occlusion_grid",
      "meaning": "Build sparse named occupancy from visible/completed clutter point clouds.",
      "detail": "_build_voxel_occlusion_grid(blockers: Iterable[object])",
      "source": "core/active_view_planning.py",
      "line": 505,
      "id": 16
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_candidate_target_visibility",
      "meaning": "Estimate target-surface visibility using only camera and scan geometry.",
      "detail": "_candidate_target_visibility(camera_position: np.ndarray, camera_matrix: np.ndarray, fovy_degrees: float, target_samples: np.ndarray, blockers: Iterable[object], voxel_grid: VoxelOcclusionGrid | None=None)",
      "source": "core/active_view_planning.py",
      "line": 541,
      "id": 17
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_qposes_from_direction",
      "meaning": "按名称直接表示：qposes、from、direction",
      "detail": "_qposes_from_direction(model, label: str, direction: np.ndarray, weight: float)",
      "source": "core/active_view_planning.py",
      "line": 598,
      "id": 18
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_box_surface_samples",
      "meaning": "Return sparse surface samples for an observation-derived search box.",
      "detail": "_box_surface_samples(mins: np.ndarray, maxs: np.ndarray, count: int=3)",
      "source": "core/active_view_planning.py",
      "line": 650,
      "id": 19
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_projected_half_extent",
      "meaning": "Project an axis-aligned XY half extent onto a unit direction.",
      "detail": "_projected_half_extent(half_extent: np.ndarray, direction: np.ndarray)",
      "source": "core/active_view_planning.py",
      "line": 660,
      "id": 20
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "known_target_vantage_specs",
      "meaning": "Generate over/side camera goals from observed target-blocker geometry.",
      "detail": "known_target_vantage_specs(target_center: np.ndarray, blocker)",
      "source": "core/active_view_planning.py",
      "line": 668,
      "id": 21
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "target_search_hypotheses",
      "meaning": "Estimate a shadow volume behind each visible occluder.",
      "detail": "target_search_hypotheses(scan: dict[str, object], camera_position: np.ndarray)",
      "source": "core/active_view_planning.py",
      "line": 719,
      "id": 22
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "target_search_union_vantage",
      "meaning": "Build one overhead camera goal covering the observed occluder cluster.",
      "detail": "target_search_union_vantage(hypotheses: list[dict[str, object]])",
      "source": "core/active_view_planning.py",
      "line": 805,
      "id": 23
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "camera_look_at_ik",
      "meaning": "Orient the wrist camera toward an observation-derived search point.",
      "detail": "camera_look_at_ik(mujoco, model, data, camera_id: int, look_at: np.ndarray, seed: np.ndarray, *, iters: int=180, damping: float=0.08)",
      "source": "core/active_view_planning.py",
      "line": 847,
      "id": 24
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "camera_pose_ik",
      "meaning": "Solve an observation-derived wrist-camera position and look direction.",
      "detail": "camera_pose_ik(mujoco, model, data, camera_id: int, camera_position: np.ndarray, look_at: np.ndarray, seed: np.ndarray, *, iters: int=320, damping: float=0.06, orientation_weight: float=0.55)",
      "source": "core/active_view_planning.py",
      "line": 915,
      "id": 25
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_rank_target_search_candidates",
      "meaning": "Rank dynamic views when the target has not yet been observed.",
      "detail": "_rank_target_search_candidates(mujoco, model, data, scan: dict[str, object], visited_qposes: list[np.ndarray], visited_names: set[str])",
      "source": "core/active_view_planning.py",
      "line": 995,
      "id": 26
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "rank_active_view_candidates",
      "meaning": "Rank dynamic next-best-view candidates from the current scan.",
      "detail": "rank_active_view_candidates(mujoco, model, data, scan: dict[str, object], visited_qposes: list[np.ndarray], visited_names: set[str] | None=None, failed_faces: set[str] | None=None)",
      "source": "core/active_view_planning.py",
      "line": 1228,
      "id": 27
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "choose_active_view",
      "meaning": "Return the best dynamic view if its expected gain is high enough.",
      "detail": "choose_active_view(mujoco, model, data, scan: dict[str, object], visited_qposes: list[np.ndarray], min_gain: float, visited_names: set[str] | None=None)",
      "source": "core/active_view_planning.py",
      "line": 1406,
      "id": 28
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "ActiveViewCandidate.to_json",
      "meaning": "按名称直接表示：to、json",
      "detail": "to_json(self)",
      "source": "core/active_view_planning.py",
      "line": 67,
      "id": 29
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "VoxelOcclusionGrid.ray_blockers",
      "meaning": "Return blocker names in voxels traversed by an open line segment.",
      "detail": "ray_blockers(self, origin: np.ndarray, endpoint: np.ndarray, allowed_names: set[str] | None=None)",
      "source": "core/active_view_planning.py",
      "line": 443,
      "id": 30
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "_rank_target_search_candidates.add_search_candidate",
      "meaning": "Look at, score, and append one target-search pose.",
      "detail": "add_search_candidate(name: str, q: np.ndarray, face: str, face_weight: float, look_at: np.ndarray, *, refine_look_at: bool=True)",
      "source": "core/active_view_planning.py",
      "line": 1049,
      "id": 31
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "rank_active_view_candidates.append_candidate",
      "meaning": "Score one kinematically generated known-target camera pose.",
      "detail": "append_candidate(name: str, q: np.ndarray, face: str, face_weight: float, *, reason: str | None=None)",
      "source": "core/active_view_planning.py",
      "line": 1284,
      "id": 32
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "BlockerActionAssessment",
      "meaning": "Observation-only recommendation for clearing one blocker.",
      "detail": "class BlockerActionAssessment",
      "source": "core/blocker_action_policy.py",
      "line": 29,
      "id": 33
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "assess_blocker_action",
      "meaning": "紧凑且可夹取的障碍优先搬移；大型或高窄障碍只尝试受保护推动。后者即使",
      "detail": "assess_blocker_action(occupancy: ObservedOccupancy, *, max_grasp_width: float=cfg.BLOCKER_MAX_GRASP_WIDTH, grasp_width_margin: float=cfg.BLOCKER_GRASP_WIDTH_MARGIN, small_extent_ratio: float=cfg.BLOCKER_SMALL_EXTENT_RATIO, push_stability_min: float=cfg.BLOCKER_PUSH_STABILITY_MIN)",
      "source": "core/blocker_action_policy.py",
      "line": 71,
      "id": 34
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "conservative_raw_push_stability",
      "meaning": "仅用多视角原始 RGB-D 边界复核大型障碍的支撑稳定性。",
      "detail": "conservative_raw_push_stability(occupancy: ObservedOccupancy, *, push_stability_min: float=cfg.BLOCKER_PUSH_STABILITY_MIN, small_extent_limit: float | None=None)",
      "source": "core/blocker_action_policy.py",
      "line": 151,
      "id": 35
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "rank_blocker_actions",
      "meaning": "Rank observed blockers, prioritizing those implicated by active search.",
      "detail": "rank_blocker_actions(blockers: Iterable[object], *, likely_occluders: Iterable[str]=())",
      "source": "core/blocker_action_policy.py",
      "line": 203,
      "id": 36
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "BlockerActionAssessment.to_log",
      "meaning": "Return stable scalar fields suitable for console/JSON logging.",
      "detail": "to_log(self)",
      "source": "core/blocker_action_policy.py",
      "line": 49,
      "id": 37
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "RelocationPlan",
      "meaning": "按名称直接表示：RelocationPlan",
      "detail": "class RelocationPlan",
      "source": "core/blocker_relocation.py",
      "line": 26,
      "id": 38
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "support_anchored_pickup_height",
      "meaning": "Estimate a stable side-centre grasp height from observed support/top.",
      "detail": "support_anchored_pickup_height(occupancy: ObservedOccupancy)",
      "source": "core/blocker_relocation.py",
      "line": 37,
      "id": 39
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_polygon_axes",
      "meaning": "按名称直接表示：polygon、axes",
      "detail": "_polygon_axes(polygon: np.ndarray)",
      "source": "core/blocker_relocation.py",
      "line": 55,
      "id": 40
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "polygons_intersect",
      "meaning": "Return whether two convex XY polygons overlap under a safety margin.",
      "detail": "polygons_intersect(a: np.ndarray, b: np.ndarray, margin: float=0.0)",
      "source": "core/blocker_relocation.py",
      "line": 66,
      "id": 41
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "translated_polygon",
      "meaning": "按名称直接表示：translated、polygon",
      "detail": "translated_polygon(occupancy: ObservedOccupancy, center_xy: np.ndarray)",
      "source": "core/blocker_relocation.py",
      "line": 79,
      "id": 42
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "placement_is_free",
      "meaning": "Validate an on-platform OBB placement against observed occupancies.",
      "detail": "placement_is_free(blocker: ObservedOccupancy, center_xy: np.ndarray, target: ObservedOccupancy, others: Iterable[ObservedOccupancy], platform_bounds: tuple[tuple[float, float], tuple[float, float]], *, edge_margin: float=0.012, target_margin: float=0.035, object_margin: float=0.012)",
      "source": "core/blocker_relocation.py",
      "line": 84,
      "id": 43
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_jaw_candidates",
      "meaning": "按名称直接表示：jaw、candidates",
      "detail": "_jaw_candidates(occupancy: ObservedOccupancy, candidate_jaws: Iterable[np.ndarray] | None)",
      "source": "core/blocker_relocation.py",
      "line": 116,
      "id": 44
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "plan_blocker_relocation",
      "meaning": "Plan the nearest safe blocker pickup and on-platform placement.",
      "detail": "plan_blocker_relocation(blocker_occupancy: ObservedOccupancy, target_occupancy: ObservedOccupancy, other_occupancies: Iterable[ObservedOccupancy], robot_state: np.ndarray, platform_bounds: tuple[tuple[float, float], tuple[float, float]], *, candidate_jaws: Iterable[np.ndarray] | None=None, reachability: Callable[[np.ndarray, np.ndarray, np.ndarray, float], tuple[bool, dict[str, object]]] | None=None, diagnostics: dict[str, object] | None=None, grid_step: float=0.02, max_grasp_width: float=cfg.BLOCKER_MAX_GRASP_WIDTH)",
      "source": "core/blocker_relocation.py",
      "line": 155,
      "id": 45
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "blocker_geom_ids",
      "meaning": "按名称直接表示：障碍物、geom、ids",
      "detail": "blocker_geom_ids(model, blocker_name: str)",
      "source": "core/blocker_relocation_execution.py",
      "line": 33,
      "id": 46
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_guard_for_geoms",
      "meaning": "Return the zero-argument guard required by move_to/settle.",
      "detail": "_guard_for_geoms(model, data, watched: set[int])",
      "source": "core/blocker_relocation_execution.py",
      "line": 42,
      "id": 47
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_pickup_descend_guard",
      "meaning": "Stop at first blocker touch while rejecting every unsafe contact.",
      "detail": "_pickup_descend_guard(model, data, unsafe_ids: set[int], selected_ids: set[int])",
      "source": "core/blocker_relocation_execution.py",
      "line": 51,
      "id": 48
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_selected_platform_contacts",
      "meaning": "Return support contacts between the carried blocker and platform.",
      "detail": "_selected_platform_contacts(model, data, selected_ids: set[int])",
      "source": "core/blocker_relocation_execution.py",
      "line": 71,
      "id": 49
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_placement_descend_guard",
      "meaning": "Stop placement descent on support while preserving collision guards.",
      "detail": "_placement_descend_guard(model, data, unsafe_ids: set[int], selected_ids: set[int])",
      "source": "core/blocker_relocation_execution.py",
      "line": 90,
      "id": 50
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "pickup_pad_contact_is_tolerable",
      "meaning": "Allow only shallow selected-blocker contact on an actual finger pad.",
      "detail": "pickup_pad_contact_is_tolerable(label: str)",
      "source": "core/blocker_relocation_execution.py",
      "line": 105,
      "id": 51
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_pickup_approach_guard",
      "meaning": "Guard pregrasp motion while tolerating numerical pad seating.",
      "detail": "_pickup_approach_guard(model, data, unsafe_ids: set[int], selected_ids: set[int])",
      "source": "core/blocker_relocation_execution.py",
      "line": 118,
      "id": 52
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_pickup_geometry",
      "meaning": "仅观测到顶面时，robust Z 中位数会把抓取点误放到物体顶部。",
      "detail": "_pickup_geometry(occupancy: ObservedOccupancy, jaw: np.ndarray)",
      "source": "core/blocker_relocation_execution.py",
      "line": 137,
      "id": 53
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "blocker_pad_support",
      "meaning": "输入：`robot_contacts_with_geoms()` 返回的当前障碍接触文本。",
      "detail": "blocker_pad_support(contact_labels: Iterable[str])",
      "source": "core/blocker_relocation_execution.py",
      "line": 165,
      "id": 54
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_retention_result",
      "meaning": "Read current selected-blocker contacts and summarize pad retention.",
      "detail": "_retention_result(model, data, selected_ids: set[int])",
      "source": "core/blocker_relocation_execution.py",
      "line": 186,
      "id": 55
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "force_controlled_gripper",
      "meaning": "输入：包含 ``gripper`` actuator 的 MuJoCo 模型。",
      "detail": "force_controlled_gripper(model)",
      "source": "core/blocker_relocation_execution.py",
      "line": 194,
      "id": 56
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_gripper_close_diagnostics",
      "meaning": "Return observed robot-only jaw closure measurements / 返回夹口闭合量。",
      "detail": "_gripper_close_diagnostics(model, data, jaw: np.ndarray)",
      "source": "core/blocker_relocation_execution.py",
      "line": 222,
      "id": 57
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_move_holding_blocker",
      "meaning": "输入：目标关节姿态、非目标/目标碰撞守卫和可选 viewer。",
      "detail": "_move_holding_blocker(mujoco, model, data, q_target, guard, *, viewer=None)",
      "source": "core/blocker_relocation_execution.py",
      "line": 237,
      "id": 58
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_close_until_bilateral",
      "meaning": "输入：选中障碍 geom、非目标安全守卫和可选 viewer。",
      "detail": "_close_until_bilateral(mujoco, model, data, selected_ids: set[int], guard, *, viewer=None)",
      "source": "core/blocker_relocation_execution.py",
      "line": 272,
      "id": 59
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "make_reachability_checker",
      "meaning": "同一 jaw 下的 pregrasp/pickup/lift 几何与放置点无关，因此在闭包",
      "detail": "make_reachability_checker(mujoco, model, data, blocker: ObservedOccupancy, target: ObservedOccupancy, others: Iterable[ObservedOccupancy])",
      "source": "core/blocker_relocation_execution.py",
      "line": 315,
      "id": 60
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "execute_relocation_plan",
      "meaning": "Pick the selected blocker, move it high, place it, and retreat.",
      "detail": "execute_relocation_plan(mujoco, model, data, plan: RelocationPlan, blocker: ClutterAABB, all_clutter: list[ClutterAABB], *, viewer=None)",
      "source": "core/blocker_relocation_execution.py",
      "line": 482,
      "id": 61
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "_guard_for_geoms.guard",
      "meaning": "按名称直接表示：守卫",
      "detail": "guard()",
      "source": "core/blocker_relocation_execution.py",
      "line": 45,
      "id": 62
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "_pickup_descend_guard.guard",
      "meaning": "按名称直接表示：守卫",
      "detail": "guard()",
      "source": "core/blocker_relocation_execution.py",
      "line": 59,
      "id": 63
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "_placement_descend_guard.guard",
      "meaning": "按名称直接表示：守卫",
      "detail": "guard()",
      "source": "core/blocker_relocation_execution.py",
      "line": 93,
      "id": 64
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "_pickup_approach_guard.guard",
      "meaning": "按名称直接表示：守卫",
      "detail": "guard()",
      "source": "core/blocker_relocation_execution.py",
      "line": 126,
      "id": 65
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "make_reachability_checker.check",
      "meaning": "按名称直接表示：检查",
      "detail": "check(pickup: np.ndarray, placement: np.ndarray, jaw: np.ndarray, transit_z: float)",
      "source": "core/blocker_relocation_execution.py",
      "line": 338,
      "id": 66
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PLAT_TOP",
      "meaning": "按名称直接表示：PLAT、TOP",
      "detail": "cfg.PLAT_TOP",
      "source": "core/clutter_perception.py",
      "line": 15,
      "id": 67
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "WRIST_CAMERA_NAME",
      "meaning": "按名称直接表示：WRIST、相机、NAME",
      "detail": "'wrist_cam'",
      "source": "core/clutter_perception.py",
      "line": 16,
      "id": 68
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "ClutterAABB",
      "meaning": "按名称直接表示：ClutterAABB",
      "detail": "class ClutterAABB",
      "source": "core/clutter_perception.py",
      "line": 20,
      "id": 69
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "ObjectCloud",
      "meaning": "Visible point cloud for one object observed by wrist RGB-D scans.",
      "detail": "class ObjectCloud",
      "source": "core/clutter_perception.py",
      "line": 40,
      "id": 70
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "blocker_name_from_geom",
      "meaning": "按名称直接表示：障碍物、name、from、geom",
      "detail": "blocker_name_from_geom(name: str)",
      "source": "core/clutter_perception.py",
      "line": 68,
      "id": 71
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_clutter_geom_ids",
      "meaning": "按名称直接表示：障碍物、geom、ids",
      "detail": "_clutter_geom_ids(model)",
      "source": "core/clutter_perception.py",
      "line": 77,
      "id": 72
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_object_cloud",
      "meaning": "按名称直接表示：物体、点云",
      "detail": "_object_cloud(name: str, geom_id: int | None, points: np.ndarray, colors: np.ndarray | None=None, source_views: tuple[str, ...]=(), is_target: bool=False, view_centers: np.ndarray | None=None)",
      "source": "core/clutter_perception.py",
      "line": 86,
      "id": 73
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "workspace_grid",
      "meaning": "Return XY cell centers covering the platform scan area.",
      "detail": "workspace_grid(x_range: tuple[float, float]=cfg.PLATFORM_X_RANGE, y_range: tuple[float, float]=cfg.PLATFORM_Y_RANGE, resolution: float=cfg.WORKSPACE_SCAN_GRID_RESOLUTION)",
      "source": "core/clutter_perception.py",
      "line": 112,
      "id": 74
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_points_in_polygon",
      "meaning": "按名称直接表示：点、in、polygon",
      "detail": "_points_in_polygon(points: np.ndarray, polygon: np.ndarray)",
      "source": "core/clutter_perception.py",
      "line": 125,
      "id": 75
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "camera_workspace_cells",
      "meaning": "Return platform grid cell ids inside the wrist-camera frustum footprint.",
      "detail": "camera_workspace_cells(mujoco, model, data, camera_name: str='wrist_cam', width: int=cfg.RGBD_WIDTH, height: int=cfg.RGBD_HEIGHT, plane_z: float=PLAT_TOP, far: float=1.0)",
      "source": "core/clutter_perception.py",
      "line": 139,
      "id": 76
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "render_wrist_rgbd_segmentation",
      "meaning": "按名称直接表示：渲染、wrist、RGB-D、分割",
      "detail": "render_wrist_rgbd_segmentation(mujoco, model, data, camera_name: str='wrist_cam', width: int=cfg.RGBD_WIDTH, height: int=cfg.RGBD_HEIGHT)",
      "source": "core/clutter_perception.py",
      "line": 168,
      "id": 77
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "perceive_current_view",
      "meaning": "按名称直接表示：感知、current、视角",
      "detail": "perceive_current_view(mujoco, model, data, camera_name: str='wrist_cam', width: int=cfg.RGBD_WIDTH, height: int=cfg.RGBD_HEIGHT, min_z: float=PLAT_TOP - 0.01)",
      "source": "core/clutter_perception.py",
      "line": 197,
      "id": 78
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "aabb_intersects",
      "meaning": "按名称直接表示：aabb、intersects",
      "detail": "aabb_intersects(mins: np.ndarray, maxs: np.ndarray, region: tuple[np.ndarray, np.ndarray])",
      "source": "core/clutter_perception.py",
      "line": 256,
      "id": 79
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "merge_views",
      "meaning": "按名称直接表示：融合、views",
      "detail": "merge_views(view_outputs: list[dict[str, object]])",
      "source": "core/clutter_perception.py",
      "line": 261,
      "id": 80
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "complete_target_cloud_symmetric",
      "meaning": "Estimate a full symmetric target cloud from visible target points.",
      "detail": "complete_target_cloud_symmetric(points: np.ndarray, min_extent: tuple[float, float, float] | np.ndarray=cfg.TARGET_SYMMETRIC_COMPLETION_MIN_EXTENT, grid: tuple[int, int, int]=cfg.TARGET_SYMMETRIC_COMPLETION_GRID, z_anchor: float=cfg.TARGET_SYMMETRIC_COMPLETION_Z_ANCHOR)",
      "source": "core/clutter_perception.py",
      "line": 370,
      "id": 81
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "target_aabb",
      "meaning": "按名称直接表示：目标、aabb",
      "detail": "target_aabb(points: np.ndarray)",
      "source": "core/clutter_perception.py",
      "line": 442,
      "id": 82
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "xy_aabb_gap",
      "meaning": "按名称直接表示：xy、aabb、gap",
      "detail": "xy_aabb_gap(a_mins: np.ndarray, a_maxs: np.ndarray, b_mins: np.ndarray, b_maxs: np.ndarray)",
      "source": "core/clutter_perception.py",
      "line": 449,
      "id": 83
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "blockers_for_grasp",
      "meaning": "按名称直接表示：blockers、for、抓取",
      "detail": "blockers_for_grasp(target_points: np.ndarray, clutter: list[ClutterAABB], clearance: float=cfg.CLUTTER_GRASP_CLEARANCE)",
      "source": "core/clutter_perception.py",
      "line": 460,
      "id": 84
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "blockers_near_target",
      "meaning": "按名称直接表示：blockers、near、目标",
      "detail": "blockers_near_target(target_points: np.ndarray, clutter: list[ClutterAABB], radius: float=cfg.CLUTTER_CLEAR_RADIUS)",
      "source": "core/clutter_perception.py",
      "line": 493,
      "id": 85
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "ClutterAABB.center",
      "meaning": "按名称直接表示：中心",
      "detail": "center(self)",
      "source": "core/clutter_perception.py",
      "line": 31,
      "id": 86
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "ClutterAABB.half",
      "meaning": "按名称直接表示：half",
      "detail": "half(self)",
      "source": "core/clutter_perception.py",
      "line": 35,
      "id": 87
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "ObjectCloud.point_count",
      "meaning": "按名称直接表示：点、count",
      "detail": "point_count(self)",
      "source": "core/clutter_perception.py",
      "line": 64,
      "id": 88
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PLAT_TOP",
      "meaning": "1. Platform geometry",
      "detail": "0.05",
      "source": "core/config.py",
      "line": 12,
      "id": 89
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PLATFORM_X_RANGE",
      "meaning": "按名称直接表示：PLATFORM、X、RANGE",
      "detail": "(0.13, 0.33)",
      "source": "core/config.py",
      "line": 13,
      "id": 90
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PLATFORM_Y_RANGE",
      "meaning": "按名称直接表示：PLATFORM、Y、RANGE",
      "detail": "(-0.27, 0.27)",
      "source": "core/config.py",
      "line": 14,
      "id": 91
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PLATFORM_FRICTION",
      "meaning": "按名称直接表示：PLATFORM、FRICTION",
      "detail": "'0.3 0.005 0.0001'",
      "source": "core/config.py",
      "line": 15,
      "id": 92
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "HOME",
      "meaning": "2. Robot observation poses",
      "detail": "(0.0, -0.8, 0.6, 0.6, 0.0, 0.5)",
      "source": "core/config.py",
      "line": 23,
      "id": 93
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "OBSERVATION_OFFSETS",
      "meaning": "Active RGB-D observation offsets from HOME. Each view is rendered from the",
      "detail": "{'home': (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 'left_pan': (0.22, -0.03, 0.04, -0.03, 0.0, 0.0), 'high': (0.0, -0.15, 0.18, -0.03, 0.0, 0.0), 'wrist_roll': (0.0, 0.0, 0.0, 0.0, 0.35, ...",
      "source": "core/config.py",
      "line": 27,
      "id": 94
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ENVIRONMENT_SCAN_FOVY",
      "meaning": "Wider platform survey used by the cluttered scene before push planning. These",
      "detail": "130.0",
      "source": "core/config.py",
      "line": 37,
      "id": 95
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "WORKSPACE_SCAN_GRID_RESOLUTION",
      "meaning": "按名称直接表示：工作区、SCAN、网格、RESOLUTION",
      "detail": "0.025",
      "source": "core/config.py",
      "line": 38,
      "id": 96
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "WORKSPACE_SCAN_MIN_PLANE_COVERAGE",
      "meaning": "按名称直接表示：工作区、SCAN、MIN、PLANE、COVERAGE",
      "detail": "0.95",
      "source": "core/config.py",
      "line": 39,
      "id": 97
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "WORKSPACE_SCAN_MAX_EXTRA_VIEWS",
      "meaning": "按名称直接表示：工作区、SCAN、MAX、EXTRA、VIEWS",
      "detail": "8",
      "source": "core/config.py",
      "line": 40,
      "id": 98
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "HIDDEN_TARGET_ENVIRONMENT_SURVEY_ENABLED",
      "meaning": "仅在常规启动视角无法看到足够目标点时执行广角普查。即使单个广角",
      "detail": "True",
      "source": "core/config.py",
      "line": 47,
      "id": 99
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ENVIRONMENT_SCAN_MIN_VIEWS",
      "meaning": "按名称直接表示：ENVIRONMENT、SCAN、MIN、VIEWS",
      "detail": "3",
      "source": "core/config.py",
      "line": 48,
      "id": 100
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ENVIRONMENT_OBSERVATION_OFFSETS",
      "meaning": "按名称直接表示：ENVIRONMENT、OBSERVATION、OFFSETS",
      "detail": "{'env_home': (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 'env_pan_left': (0.8, 0.0, 0.0, 0.0, 0.0, 0.0), 'env_pan_right': (-0.8, 0.0, 0.0, 0.0, 0.0, 0.0), 'env_left_pan': (0.22, -0.03, 0.04...",
      "source": "core/config.py",
      "line": 49,
      "id": 101
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ENVIRONMENT_SUPPLEMENTAL_OFFSETS",
      "meaning": "Extra safe wrist-camera poses used only when the initial environment survey",
      "detail": "{'env_left_edge_fill': (0.0, -0.25, 0.47, 0.2, 1.2, 0.0), 'env_sweep_left_low': (1.05, -0.2, 0.35, -0.35, 0.45, 0.0), 'env_sweep_right_low': (-1.05, -0.2, 0.35, -0.35, -0.45, 0....",
      "source": "core/config.py",
      "line": 64,
      "id": 102
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "RGBD_WIDTH",
      "meaning": "3. RGB-D perception",
      "detail": "240",
      "source": "core/config.py",
      "line": 81,
      "id": 103
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "RGBD_HEIGHT",
      "meaning": "按名称直接表示：RGB-D、HEIGHT",
      "detail": "180",
      "source": "core/config.py",
      "line": 82,
      "id": 104
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PERCEPTION_MODE",
      "meaning": "按名称直接表示：PERCEPTION、MODE",
      "detail": "'rgbd'",
      "source": "core/config.py",
      "line": 83,
      "id": 105
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "OBSERVATION_MODE",
      "meaning": "按名称直接表示：OBSERVATION、MODE",
      "detail": "'active'",
      "source": "core/config.py",
      "line": 84,
      "id": 106
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "MIN_TARGET_POINTS",
      "meaning": "按名称直接表示：MIN、目标、点",
      "detail": "80",
      "source": "core/config.py",
      "line": 85,
      "id": 107
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_SYMMETRIC_COMPLETION_ENABLED",
      "meaning": "Observation-limited target completion used by easy-task planning. GraspNet",
      "detail": "True",
      "source": "core/config.py",
      "line": 91,
      "id": 108
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_SYMMETRIC_COMPLETION_MIN_EXTENT",
      "meaning": "按名称直接表示：目标、SYMMETRIC、COMPLETION、MIN、EXTENT",
      "detail": "(0.024, 0.024, 0.025)",
      "source": "core/config.py",
      "line": 92,
      "id": 109
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_SYMMETRIC_COMPLETION_GRID",
      "meaning": "按名称直接表示：目标、SYMMETRIC、COMPLETION、网格",
      "detail": "(5, 5, 4)",
      "source": "core/config.py",
      "line": 93,
      "id": 110
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_SYMMETRIC_COMPLETION_Z_ANCHOR",
      "meaning": "按名称直接表示：目标、SYMMETRIC、COMPLETION、Z、ANCHOR",
      "detail": "PLAT_TOP",
      "source": "core/config.py",
      "line": 94,
      "id": 111
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_PLANNING_ENABLED",
      "meaning": "Active next-best-view sensing for easy tasks. The initial scan still uses the",
      "detail": "True",
      "source": "core/config.py",
      "line": 99,
      "id": 112
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_MAX_VIEWS",
      "meaning": "按名称直接表示：主动、视角、MAX、VIEWS",
      "detail": "4",
      "source": "core/config.py",
      "line": 100,
      "id": 113
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_MIN_GAIN",
      "meaning": "按名称直接表示：主动、视角、MIN、GAIN",
      "detail": "0.12",
      "source": "core/config.py",
      "line": 101,
      "id": 114
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_MAX_UNKNOWN_SURFACE_RATIO",
      "meaning": "按名称直接表示：主动、视角、MAX、UNKNOWN、表面、RATIO",
      "detail": "0.35",
      "source": "core/config.py",
      "line": 102,
      "id": 115
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_FACE_GRID",
      "meaning": "按名称直接表示：主动、视角、FACE、网格",
      "detail": "(3, 3)",
      "source": "core/config.py",
      "line": 103,
      "id": 116
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_FACE_MIN_COVERAGE",
      "meaning": "按名称直接表示：主动、视角、FACE、MIN、COVERAGE",
      "detail": "0.25",
      "source": "core/config.py",
      "line": 104,
      "id": 117
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_MIN_FACE_POINTS",
      "meaning": "按名称直接表示：主动、视角、MIN、FACE、点",
      "detail": "12",
      "source": "core/config.py",
      "line": 105,
      "id": 118
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_OCCLUSION_FILTER_ENABLED",
      "meaning": "Observation-only line-of-sight filter for dynamic next-best views. Candidate",
      "detail": "True",
      "source": "core/config.py",
      "line": 111,
      "id": 119
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_OCCLUSION_GEOMETRY",
      "meaning": "`voxel` uses completed obstacle point clouds for final ray tests while AABBs",
      "detail": "'voxel'",
      "source": "core/config.py",
      "line": 114,
      "id": 120
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_OCCLUSION_AABB_MARGIN",
      "meaning": "按名称直接表示：主动、视角、OCCLUSION、AABB、MARGIN",
      "detail": "0.003",
      "source": "core/config.py",
      "line": 115,
      "id": 121
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_OCCLUSION_VOXEL_SIZE",
      "meaning": "按名称直接表示：主动、视角、OCCLUSION、体素、SIZE",
      "detail": "0.005",
      "source": "core/config.py",
      "line": 116,
      "id": 122
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_OCCLUSION_VOXEL_DILATION",
      "meaning": "按名称直接表示：主动、视角、OCCLUSION、体素、DILATION",
      "detail": "1",
      "source": "core/config.py",
      "line": 117,
      "id": 123
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_OCCLUSION_SYMMETRIC_COMPLETION",
      "meaning": "按名称直接表示：主动、视角、OCCLUSION、SYMMETRIC、COMPLETION",
      "detail": "True",
      "source": "core/config.py",
      "line": 118,
      "id": 124
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_OCCLUSION_ENDPOINT_CLEARANCE",
      "meaning": "按名称直接表示：主动、视角、OCCLUSION、ENDPOINT、CLEARANCE",
      "detail": "0.004",
      "source": "core/config.py",
      "line": 119,
      "id": 125
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_MIN_SURFACE_FRUSTUM_RATIO",
      "meaning": "按名称直接表示：主动、视角、MIN、表面、视锥、RATIO",
      "detail": "0.05",
      "source": "core/config.py",
      "line": 120,
      "id": 126
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_MIN_LINE_OF_SIGHT_RATIO",
      "meaning": "按名称直接表示：主动、视角、MIN、LINE、OF、SIGHT、RATIO",
      "detail": "0.1",
      "source": "core/config.py",
      "line": 121,
      "id": 127
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "OCCLUDED_SPACE_REVEAL_ENABLED",
      "meaning": "Occluded-space search fallback / 遮挡空间搜索回退",
      "detail": "True",
      "source": "core/config.py",
      "line": 134,
      "id": 128
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_BOX_PERCENTILES",
      "meaning": "Point-cloud box estimation used by the live overlay only. Planning uses the",
      "detail": "(5.0, 95.0)",
      "source": "core/config.py",
      "line": 138,
      "id": 129
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_BOX_ANCHOR_BOTTOM",
      "meaning": "按名称直接表示：目标、包围盒、ANCHOR、BOTTOM",
      "detail": "True",
      "source": "core/config.py",
      "line": 139,
      "id": 130
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_MAX_H",
      "meaning": "按名称直接表示：目标、MAX、H",
      "detail": "0.055",
      "source": "core/config.py",
      "line": 140,
      "id": 131
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_MIN_OBJECTS",
      "meaning": "3b. Cluttered scene challenge",
      "detail": "20",
      "source": "core/config.py",
      "line": 147,
      "id": 132
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_MAX_OBJECTS",
      "meaning": "按名称直接表示：障碍物、MAX、OBJECTS",
      "detail": "35",
      "source": "core/config.py",
      "line": 148,
      "id": 133
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_DROP_SECONDS",
      "meaning": "按名称直接表示：障碍物、DROP、SECONDS",
      "detail": "30.0",
      "source": "core/config.py",
      "line": 149,
      "id": 134
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_SPAWN_X_RANGE",
      "meaning": "按名称直接表示：障碍物、SPAWN、X、RANGE",
      "detail": "(0.16, 0.31)",
      "source": "core/config.py",
      "line": 150,
      "id": 135
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_SPAWN_Y_RANGE",
      "meaning": "按名称直接表示：障碍物、SPAWN、Y、RANGE",
      "detail": "(-0.18, 0.18)",
      "source": "core/config.py",
      "line": 151,
      "id": 136
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_SPAWN_Z_RANGE",
      "meaning": "按名称直接表示：障碍物、SPAWN、Z、RANGE",
      "detail": "(0.16, 0.34)",
      "source": "core/config.py",
      "line": 152,
      "id": 137
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_TARGET_SPAWN_KEEP_OUT",
      "meaning": "按名称直接表示：障碍物、目标、SPAWN、KEEP、OUT",
      "detail": "0.06",
      "source": "core/config.py",
      "line": 153,
      "id": 138
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_TARGET_NEAR_SPAWN_PROB",
      "meaning": "按名称直接表示：障碍物、目标、NEAR、SPAWN、PROB",
      "detail": "0.3",
      "source": "core/config.py",
      "line": 154,
      "id": 139
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_TARGET_NEAR_SPAWN_RADIUS",
      "meaning": "按名称直接表示：障碍物、目标、NEAR、SPAWN、RADIUS",
      "detail": "(0.012, 0.06)",
      "source": "core/config.py",
      "line": 155,
      "id": 140
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_CLEAR_RADIUS",
      "meaning": "按名称直接表示：障碍物、CLEAR、RADIUS",
      "detail": "0.08",
      "source": "core/config.py",
      "line": 156,
      "id": 141
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_GRASP_CLEARANCE",
      "meaning": "按名称直接表示：障碍物、抓取、CLEARANCE",
      "detail": "0.035",
      "source": "core/config.py",
      "line": 157,
      "id": 142
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_GRASP_READY_TARGET_POINTS",
      "meaning": "按名称直接表示：障碍物、抓取、READY、目标、点",
      "detail": "700",
      "source": "core/config.py",
      "line": 158,
      "id": 143
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "OCCLUDED_SPACE_MIN_RELIABLE_TARGET_POINTS",
      "meaning": "按名称直接表示：OCCLUDED、SPACE、MIN、RELIABLE、目标、点",
      "detail": "CLUTTER_GRASP_READY_TARGET_POINTS",
      "source": "core/config.py",
      "line": 159,
      "id": 144
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_MIN_SCAN_COVERAGE",
      "meaning": "按名称直接表示：障碍物、MIN、SCAN、COVERAGE",
      "detail": "0.7",
      "source": "core/config.py",
      "line": 160,
      "id": 145
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_MAX_CLEAR_PUSHES",
      "meaning": "按名称直接表示：障碍物、MAX、CLEAR、PUSHES",
      "detail": "6",
      "source": "core/config.py",
      "line": 161,
      "id": 146
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_WORKSPACE_CLEAR_ENABLED",
      "meaning": "Target-centred workspace gate / 目标中心工作区门控。",
      "detail": "True",
      "source": "core/config.py",
      "line": 172,
      "id": 147
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_WORKSPACE_RADIUS",
      "meaning": "按名称直接表示：目标、工作区、RADIUS",
      "detail": "0.06",
      "source": "core/config.py",
      "line": 173,
      "id": 148
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_WORKSPACE_UNCERTAINTY_BUFFER_MAX",
      "meaning": "推动终点在名义边界外增加观测不确定性余量：跨视角中心离散度的一半",
      "detail": "0.015",
      "source": "core/config.py",
      "line": 180,
      "id": 149
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_WORKSPACE_MAX_PUSH_SEGMENT",
      "meaning": "按名称直接表示：目标、工作区、MAX、推动、SEGMENT",
      "detail": "0.08",
      "source": "core/config.py",
      "line": 181,
      "id": 150
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_WORKSPACE_MIN_PROGRESS",
      "meaning": "按名称直接表示：目标、工作区、MIN、PROGRESS",
      "detail": "0.004",
      "source": "core/config.py",
      "line": 182,
      "id": 151
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_WORKSPACE_PUSH_FIRST",
      "meaning": "按名称直接表示：目标、工作区、推动、FIRST",
      "detail": "True",
      "source": "core/config.py",
      "line": 183,
      "id": 152
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_CONTACT_HEIGHT_CAP",
      "meaning": "按名称直接表示：障碍物、接触、HEIGHT、CAP",
      "detail": "0.012",
      "source": "core/config.py",
      "line": 184,
      "id": 153
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_APPROACH_GAP",
      "meaning": "按名称直接表示：障碍物、APPROACH、GAP",
      "detail": "0.05",
      "source": "core/config.py",
      "line": 185,
      "id": 154
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_APPROACH_LIFT",
      "meaning": "按名称直接表示：障碍物、APPROACH、LIFT",
      "detail": "0.07",
      "source": "core/config.py",
      "line": 186,
      "id": 155
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_APPROACH_GAP_OPTIONS",
      "meaning": "50 mm 仍是首选；35 mm 仅在远侧低位姿态 IK 超限时尝试，且必须通过完整几何守卫。",
      "detail": "(0.05, 0.035, 0.075, 0.1)",
      "source": "core/config.py",
      "line": 188,
      "id": 156
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_APPROACH_LIFT_OPTIONS",
      "meaning": "按名称直接表示：障碍物、APPROACH、LIFT、OPTIONS",
      "detail": "(0.07, 0.1, 0.13)",
      "source": "core/config.py",
      "line": 189,
      "id": 157
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_APPROACH_BLOCKER_CONTACT_TOLERANCE",
      "meaning": "The guarded approach may graze the blocker it is explicitly preparing to",
      "detail": "0.0015",
      "source": "core/config.py",
      "line": 193,
      "id": 158
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_END_OVERSHOOT",
      "meaning": "按名称直接表示：障碍物、END、OVERSHOOT",
      "detail": "0.04",
      "source": "core/config.py",
      "line": 194,
      "id": 159
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_STEP",
      "meaning": "按名称直接表示：障碍物、推动、STEP",
      "detail": "0.0025",
      "source": "core/config.py",
      "line": 195,
      "id": 160
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_IK_MAX_ERR",
      "meaning": "按名称直接表示：障碍物、推动、IK、MAX、ERR",
      "detail": "0.008",
      "source": "core/config.py",
      "line": 196,
      "id": 161
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_ROTATION_WEIGHT",
      "meaning": "IK 中的姿态项是软目标，以优先满足 8 mm 接触位置精度；",
      "detail": "0.1",
      "source": "core/config.py",
      "line": 199,
      "id": 162
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_MIN_AXIS_ALIGNMENT",
      "meaning": "按名称直接表示：障碍物、推动、MIN、AXIS、ALIGNMENT",
      "detail": "0.97",
      "source": "core/config.py",
      "line": 200,
      "id": 163
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_START_ADVANCE",
      "meaning": "Reuse the gentler 06_active_search sweep schedule: slow first contact, earlier",
      "detail": "0.15",
      "source": "core/config.py",
      "line": 204,
      "id": 164
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_CONTACT_SLOW_DISTANCE",
      "meaning": "按名称直接表示：障碍物、推动、接触、SLOW、距离",
      "detail": "0.015",
      "source": "core/config.py",
      "line": 205,
      "id": 165
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_CONTACT_ADVANCE",
      "meaning": "按名称直接表示：障碍物、推动、接触、ADVANCE",
      "detail": "0.08",
      "source": "core/config.py",
      "line": 206,
      "id": 166
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_EFFORT_LOADING_RATIO",
      "meaning": "按名称直接表示：障碍物、推动、EFFORT、LOADING、RATIO",
      "detail": "1.1",
      "source": "core/config.py",
      "line": 207,
      "id": 167
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_EFFORT_LOADING_DELTA",
      "meaning": "按名称直接表示：障碍物、推动、EFFORT、LOADING、DELTA",
      "detail": "0.4",
      "source": "core/config.py",
      "line": 208,
      "id": 168
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_EFFORT_RELEASE_RATIO",
      "meaning": "按名称直接表示：障碍物、推动、EFFORT、RELEASE、RATIO",
      "detail": "0.78",
      "source": "core/config.py",
      "line": 209,
      "id": 169
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_EFFORT_MIN_FOLLOW",
      "meaning": "按名称直接表示：障碍物、推动、EFFORT、MIN、FOLLOW",
      "detail": "0.003",
      "source": "core/config.py",
      "line": 210,
      "id": 170
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_EFFORT_RELEASE_SAMPLES",
      "meaning": "按名称直接表示：障碍物、推动、EFFORT、RELEASE、SAMPLES",
      "detail": "3",
      "source": "core/config.py",
      "line": 211,
      "id": 171
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_EFFORT_CLEAR_RATIO",
      "meaning": "按名称直接表示：障碍物、推动、EFFORT、CLEAR、RATIO",
      "detail": "1.2",
      "source": "core/config.py",
      "line": 212,
      "id": 172
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_LOW_RESISTANCE_PROGRESS",
      "meaning": "12 mm minimum useful gap progress plus one 4 mm occupancy voxel.",
      "detail": "0.016",
      "source": "core/config.py",
      "line": 214,
      "id": 173
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_STOP_ON_MOTION_INFERENCE",
      "meaning": "Motion inference confirms that the blocker is yielding; it is not evidence",
      "detail": "False",
      "source": "core/config.py",
      "line": 219,
      "id": 174
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_FORCE_SLOW_THRESH",
      "meaning": "按名称直接表示：障碍物、FORCE、SLOW、THRESH",
      "detail": "4.0",
      "source": "core/config.py",
      "line": 220,
      "id": 175
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_FORCE_ABORT_THRESH",
      "meaning": "按名称直接表示：障碍物、FORCE、ABORT、THRESH",
      "detail": "160.0",
      "source": "core/config.py",
      "line": 221,
      "id": 176
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_SLOW_FACTOR",
      "meaning": "按名称直接表示：障碍物、SLOW、FACTOR",
      "detail": "0.5",
      "source": "core/config.py",
      "line": 222,
      "id": 177
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_MIN_ADVANCE",
      "meaning": "按名称直接表示：障碍物、MIN、ADVANCE",
      "detail": "0.08",
      "source": "core/config.py",
      "line": 223,
      "id": 178
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_RECOVER_FACTOR",
      "meaning": "按名称直接表示：障碍物、RECOVER、FACTOR",
      "detail": "1.08",
      "source": "core/config.py",
      "line": 224,
      "id": 179
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_SUPPORT_ANCHORED_HEIGHT",
      "meaning": "Push safety profile. The legacy path estimated contact height from the",
      "detail": "True",
      "source": "core/config.py",
      "line": 229,
      "id": 180
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_CONTACT_HEIGHT_FRACTION",
      "meaning": "按名称直接表示：障碍物、推动、接触、HEIGHT、FRACTION",
      "detail": "0.5",
      "source": "core/config.py",
      "line": 230,
      "id": 181
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_CONTACT_HEIGHT_MIN",
      "meaning": "按名称直接表示：障碍物、推动、接触、HEIGHT、MIN",
      "detail": "0.012",
      "source": "core/config.py",
      "line": 231,
      "id": 182
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_CONTACT_HEIGHT_MAX",
      "meaning": "按名称直接表示：障碍物、推动、接触、HEIGHT、MAX",
      "detail": "0.05",
      "source": "core/config.py",
      "line": 232,
      "id": 183
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_REQUIRE_CONFIDENT_OCCUPANCY",
      "meaning": "按名称直接表示：障碍物、推动、REQUIRE、CONFIDENT、占用",
      "detail": "True",
      "source": "core/config.py",
      "line": 233,
      "id": 184
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_USE_FIXED_PAD_TCP",
      "meaning": "按名称直接表示：障碍物、推动、USE、FIXED、PAD、TCP",
      "detail": "True",
      "source": "core/config.py",
      "line": 234,
      "id": 185
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_CONTACT_SITE",
      "meaning": "按名称直接表示：障碍物、推动、接触、SITE",
      "detail": "'fixed_pad'",
      "source": "core/config.py",
      "line": 235,
      "id": 186
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_ALLOWED_CONTACT_GEOMS",
      "meaning": "按名称直接表示：障碍物、推动、ALLOWED、接触、GEOMS",
      "detail": "('fixed_pad_col', 'moving_pad_col')",
      "source": "core/config.py",
      "line": 236,
      "id": 187
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_CENTERED_GRIP",
      "meaning": "推动时不要把夹爪张到物块外侧：SO-101 的 0.28 指令约对应 41 mm 垫片间距，",
      "detail": "True",
      "source": "core/config.py",
      "line": 240,
      "id": 188
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_GRIP_TARGET",
      "meaning": "按名称直接表示：障碍物、推动、GRIP、目标",
      "detail": "0.28",
      "source": "core/config.py",
      "line": 241,
      "id": 189
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_LEGACY_GRIP_TARGET",
      "meaning": "按名称直接表示：障碍物、推动、LEGACY、GRIP、目标",
      "detail": "0.6",
      "source": "core/config.py",
      "line": 242,
      "id": 190
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_EDGE_CONTACT_ENABLED",
      "meaning": "按名称直接表示：障碍物、推动、EDGE、接触、ENABLED",
      "detail": "True",
      "source": "core/config.py",
      "line": 243,
      "id": 191
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_EDGE_CONTACT_OVERHANG",
      "meaning": "按名称直接表示：障碍物、推动、EDGE、接触、OVERHANG",
      "detail": "0.003",
      "source": "core/config.py",
      "line": 244,
      "id": 192
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_PAD_HALF_DEPTH",
      "meaning": "Ported from 06_active_search CONTACT_GAP. The original value describes the",
      "detail": "0.006",
      "source": "core/config.py",
      "line": 248,
      "id": 193
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_PRECONTACT_FACE_GAP",
      "meaning": "按名称直接表示：障碍物、推动、PRECONTACT、FACE、GAP",
      "detail": "0.008",
      "source": "core/config.py",
      "line": 249,
      "id": 194
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_PAD_CONTACT_GAP",
      "meaning": "按名称直接表示：障碍物、推动、PAD、接触、GAP",
      "detail": "CLUTTER_PUSH_PAD_HALF_DEPTH + CLUTTER_PUSH_PRECONTACT_FACE_GAP",
      "source": "core/config.py",
      "line": 250,
      "id": 195
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_COMPENSATE_PRECONTACT_GAP",
      "meaning": "`shove_distance` 表示物块需要移动的距离。夹爪指令额外加入 8 mm 接触间隙，",
      "detail": "True",
      "source": "core/config.py",
      "line": 253,
      "id": 196
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_SURFACE_PERCENTILE",
      "meaning": "Estimate the upstream contact face from the outer observed cloud rather than",
      "detail": "1.0",
      "source": "core/config.py",
      "line": 256,
      "id": 197
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_PRECONTACT_MAX_HOLD",
      "meaning": "Settle at the outside contact waypoint before beginning the shove. The gate",
      "detail": "200",
      "source": "core/config.py",
      "line": 259,
      "id": 198
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_PRECONTACT_TRACKING_MAX",
      "meaning": "按名称直接表示：障碍物、推动、PRECONTACT、TRACKING、MAX",
      "detail": "0.003",
      "source": "core/config.py",
      "line": 260,
      "id": 199
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_PRECONTACT_SETTLE_SAMPLES",
      "meaning": "按名称直接表示：障碍物、推动、PRECONTACT、SETTLE、SAMPLES",
      "detail": "8",
      "source": "core/config.py",
      "line": 261,
      "id": 200
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_PRECONTACT_STEP",
      "meaning": "按名称直接表示：障碍物、推动、PRECONTACT、STEP",
      "detail": "0.001",
      "source": "core/config.py",
      "line": 262,
      "id": 201
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_PRECONTACT_ADVANCE",
      "meaning": "按名称直接表示：障碍物、推动、PRECONTACT、ADVANCE",
      "detail": "0.03",
      "source": "core/config.py",
      "line": 263,
      "id": 202
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_PRECONTACT_MIN_ADVANCE",
      "meaning": "按名称直接表示：障碍物、推动、PRECONTACT、MIN、ADVANCE",
      "detail": "0.02",
      "source": "core/config.py",
      "line": 264,
      "id": 203
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_FORCE_TAPER_ENABLED",
      "meaning": "精确终点控制：最后 12 mm 平滑缩小关节指令超前量，并逐步降低允许电机努力量。",
      "detail": "True",
      "source": "core/config.py",
      "line": 268,
      "id": 204
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_TERMINAL_TAPER_DISTANCE",
      "meaning": "按名称直接表示：障碍物、推动、TERMINAL、TAPER、距离",
      "detail": "0.012",
      "source": "core/config.py",
      "line": 269,
      "id": 205
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_TERMINAL_MIN_ADVANCE",
      "meaning": "按名称直接表示：障碍物、推动、TERMINAL、MIN、ADVANCE",
      "detail": "0.02",
      "source": "core/config.py",
      "line": 270,
      "id": 206
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_TERMINAL_EFFORT_RATIO",
      "meaning": "按名称直接表示：障碍物、推动、TERMINAL、EFFORT、RATIO",
      "detail": "0.95",
      "source": "core/config.py",
      "line": 271,
      "id": 207
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_TERMINAL_RELEASE_BLEND",
      "meaning": "按名称直接表示：障碍物、推动、TERMINAL、RELEASE、BLEND",
      "detail": "0.85",
      "source": "core/config.py",
      "line": 272,
      "id": 208
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_TERMINAL_RELEASE_STEPS",
      "meaning": "按名称直接表示：障碍物、推动、TERMINAL、RELEASE、STEPS",
      "detail": "40",
      "source": "core/config.py",
      "line": 273,
      "id": 209
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_TERMINAL_STABLE_SAMPLES",
      "meaning": "按名称直接表示：障碍物、推动、TERMINAL、STABLE、SAMPLES",
      "detail": "4",
      "source": "core/config.py",
      "line": 274,
      "id": 210
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_TERMINAL_POSITION_TOLERANCE",
      "meaning": "按名称直接表示：障碍物、推动、TERMINAL、POSITION、TOLERANCE",
      "detail": "0.0015",
      "source": "core/config.py",
      "line": 275,
      "id": 211
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_GEOMETRY_GUARD",
      "meaning": "Planning-time geometry guard. It uses only robot FK and segmented RGB-D",
      "detail": "True",
      "source": "core/config.py",
      "line": 280,
      "id": 212
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_FORBIDDEN_CONTACT_GEOMS",
      "meaning": "按名称直接表示：障碍物、推动、FORBIDDEN、接触、GEOMS",
      "detail": "('fixed_root_col', 'moving_root_col')",
      "source": "core/config.py",
      "line": 281,
      "id": 213
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_GEOMETRY_MARGIN",
      "meaning": "按名称直接表示：障碍物、推动、几何、MARGIN",
      "detail": "0.001",
      "source": "core/config.py",
      "line": 282,
      "id": 214
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_TARGET_GEOMETRY_MARGIN",
      "meaning": "按名称直接表示：障碍物、推动、目标、几何、MARGIN",
      "detail": "0.002",
      "source": "core/config.py",
      "line": 283,
      "id": 215
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_GEOMETRY_SAMPLES",
      "meaning": "按名称直接表示：障碍物、推动、几何、SAMPLES",
      "detail": "7",
      "source": "core/config.py",
      "line": 284,
      "id": 216
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_BOUNDED_LAG_ENABLED",
      "meaning": "Bounded friction-lag envelope / 有界摩擦滞后包络",
      "detail": "True",
      "source": "core/config.py",
      "line": 295,
      "id": 217
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_BOUNDED_LAG_MIN_CONFIDENCE",
      "meaning": "按名称直接表示：障碍物、推动、BOUNDED、LAG、MIN、CONFIDENCE",
      "detail": "0.8",
      "source": "core/config.py",
      "line": 296,
      "id": 218
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_BOUNDED_LAG_MIN_DISTANCE",
      "meaning": "按名称直接表示：障碍物、推动、BOUNDED、LAG、MIN、距离",
      "detail": "0.008",
      "source": "core/config.py",
      "line": 297,
      "id": 219
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_BOUNDED_LAG_MAX_DISTANCE",
      "meaning": "按名称直接表示：障碍物、推动、BOUNDED、LAG、MAX、距离",
      "detail": "0.018",
      "source": "core/config.py",
      "line": 298,
      "id": 220
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_BOUNDED_LAG_SAMPLES",
      "meaning": "按名称直接表示：障碍物、推动、BOUNDED、LAG、SAMPLES",
      "detail": "4",
      "source": "core/config.py",
      "line": 299,
      "id": 221
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_BOUNDED_LAG_CONFIRMATION_MARGIN",
      "meaning": "按名称直接表示：障碍物、推动、BOUNDED、LAG、CONFIRMATION、MARGIN",
      "detail": "0.004",
      "source": "core/config.py",
      "line": 300,
      "id": 222
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PUSH_ROOT_GRAZE_TOLERANCE",
      "meaning": "Runtime-only numerical graze tolerance / 仅执行期的数值轻擦容差",
      "detail": "0.0002",
      "source": "core/config.py",
      "line": 311,
      "id": 223
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_MIN_BLOCKER_POINTS",
      "meaning": "按名称直接表示：障碍物、MIN、障碍物、点",
      "detail": "40",
      "source": "core/config.py",
      "line": 312,
      "id": 224
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_LOCAL_CLEAR_ENABLED",
      "meaning": "按名称直接表示：障碍物、LOCAL、CLEAR、ENABLED",
      "detail": "True",
      "source": "core/config.py",
      "line": 313,
      "id": 225
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_LOCAL_CLEAR_SHOVES",
      "meaning": "按名称直接表示：障碍物、LOCAL、CLEAR、SHOVES",
      "detail": "(0.035, 0.05, 0.07, 0.11, 0.16)",
      "source": "core/config.py",
      "line": 314,
      "id": 226
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_LOCAL_CLEAR_KEEP_OUT",
      "meaning": "按名称直接表示：障碍物、LOCAL、CLEAR、KEEP、OUT",
      "detail": "0.018",
      "source": "core/config.py",
      "line": 315,
      "id": 227
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_LOCAL_CLEAR_INCREMENTAL",
      "meaning": "A local clear may make safe partial progress and then rescan instead of",
      "detail": "True",
      "source": "core/config.py",
      "line": 319,
      "id": 228
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_LOCAL_CLEAR_SINGLE_SHOVE_MAX",
      "meaning": "按名称直接表示：障碍物、LOCAL、CLEAR、SINGLE、SHOVE、MAX",
      "detail": "0.035",
      "source": "core/config.py",
      "line": 320,
      "id": 229
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_LOCAL_CLEAR_INCREMENTAL_MAX_SHOVE",
      "meaning": "按名称直接表示：障碍物、LOCAL、CLEAR、INCREMENTAL、MAX、SHOVE",
      "detail": "0.035",
      "source": "core/config.py",
      "line": 321,
      "id": 230
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_LOCAL_CLEAR_MIN_GAP_PROGRESS",
      "meaning": "按名称直接表示：障碍物、LOCAL、CLEAR、MIN、GAP、PROGRESS",
      "detail": "0.012",
      "source": "core/config.py",
      "line": 322,
      "id": 231
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_LOCAL_CLEAR_MAX_TARGET_LOSS",
      "meaning": "按名称直接表示：障碍物、LOCAL、CLEAR、MAX、目标、LOSS",
      "detail": "0.35",
      "source": "core/config.py",
      "line": 323,
      "id": 232
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_PLATFORM_KEEP_MARGIN",
      "meaning": "按名称直接表示：障碍物、PLATFORM、KEEP、MARGIN",
      "detail": "0.012",
      "source": "core/config.py",
      "line": 324,
      "id": 233
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_MIN_PUSH_TRAVEL",
      "meaning": "按名称直接表示：障碍物、MIN、推动、TRAVEL",
      "detail": "0.012",
      "source": "core/config.py",
      "line": 325,
      "id": 234
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLUTTER_LOCAL_CLEAR_PLAN_ATTEMPTS",
      "meaning": "按名称直接表示：障碍物、LOCAL、CLEAR、规划、ATTEMPTS",
      "detail": "3",
      "source": "core/config.py",
      "line": 326,
      "id": 235
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_ENABLED",
      "meaning": "Adjacent large-blocker group push / 相邻大型障碍整体推动。",
      "detail": "True",
      "source": "core/config.py",
      "line": 339,
      "id": 236
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_MAX_GAP",
      "meaning": "按名称直接表示：ADJACENT、GROUP、推动、MAX、GAP",
      "detail": "0.018",
      "source": "core/config.py",
      "line": 340,
      "id": 237
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_MIN_HEIGHT_RATIO",
      "meaning": "按名称直接表示：ADJACENT、GROUP、推动、MIN、HEIGHT、RATIO",
      "detail": "0.5",
      "source": "core/config.py",
      "line": 341,
      "id": 238
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_MIN_DIRECTION_COS",
      "meaning": "按名称直接表示：ADJACENT、GROUP、推动、MIN、DIRECTION、COS",
      "detail": "0.5",
      "source": "core/config.py",
      "line": 342,
      "id": 239
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_DIRECTION_OFFSETS_DEG",
      "meaning": "target's outer side without weakening any safety guard. / 围绕“高障碍",
      "detail": "(0.0, -15.0, 15.0, -30.0, 30.0, -45.0, 45.0, -55.0, 55.0)",
      "source": "core/config.py",
      "line": 346,
      "id": 240
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_SHOVES",
      "meaning": "按名称直接表示：ADJACENT、GROUP、推动、SHOVES",
      "detail": "(0.05, 0.08)",
      "source": "core/config.py",
      "line": 357,
      "id": 241
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_MAX_SEGMENT",
      "meaning": "the complete endpoint remains on-platform. / 双障碍组可能明显长于单物体；仅当",
      "detail": "0.05",
      "source": "core/config.py",
      "line": 362,
      "id": 242
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_MIN_TARGET_GAP",
      "meaning": "按名称直接表示：ADJACENT、GROUP、推动、MIN、目标、GAP",
      "detail": "0.006",
      "source": "core/config.py",
      "line": 363,
      "id": 243
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_CONTACT_HEIGHT_FRACTION",
      "meaning": "tall blocker. / 在较高障碍的竖直侧面中心附近接触，以减小倾倒力矩；",
      "detail": "0.55",
      "source": "core/config.py",
      "line": 368,
      "id": 244
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_CONTACT_HEIGHT_MAX",
      "meaning": "按名称直接表示：ADJACENT、GROUP、推动、接触、HEIGHT、MAX",
      "detail": "0.065",
      "source": "core/config.py",
      "line": 369,
      "id": 245
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_ROOT_GRAZE_TOLERANCE",
      "meaning": "仅限整组推动的受控根部轻擦：规划时去掉通用膨胀余量，但仍拒绝",
      "detail": "0.004",
      "source": "core/config.py",
      "line": 377,
      "id": 246
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_MAX_UNCONFIRMED_TRAVEL",
      "meaning": "envelope. / 夹垫最多先进一个占用体素，之后必须由电机努力量",
      "detail": "0.004",
      "source": "core/config.py",
      "line": 382,
      "id": 247
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_START_ADVANCE",
      "meaning": "Lower-rate, lower-force execution for coupled bodies. / 双物体耦合推动",
      "detail": "0.05",
      "source": "core/config.py",
      "line": 385,
      "id": 248
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_MIN_ADVANCE",
      "meaning": "按名称直接表示：ADJACENT、GROUP、推动、MIN、ADVANCE",
      "detail": "0.02",
      "source": "core/config.py",
      "line": 386,
      "id": 249
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_CONTACT_ADVANCE",
      "meaning": "按名称直接表示：ADJACENT、GROUP、推动、接触、ADVANCE",
      "detail": "0.03",
      "source": "core/config.py",
      "line": 387,
      "id": 250
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ADJACENT_GROUP_PUSH_FORCE_ABORT_THRESHOLD",
      "meaning": "按名称直接表示：ADJACENT、GROUP、推动、FORCE、ABORT、THRESHOLD",
      "detail": "12.0",
      "source": "core/config.py",
      "line": 388,
      "id": 251
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ROBUST_OBJECT_OCCUPANCY",
      "meaning": "Observation-limited occupancy used by grasp, push, and relocation planning.",
      "detail": "True",
      "source": "core/config.py",
      "line": 392,
      "id": 252
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "OCCUPANCY_VOXEL_SIZE",
      "meaning": "按名称直接表示：占用、体素、SIZE",
      "detail": "0.004",
      "source": "core/config.py",
      "line": 393,
      "id": 253
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "OCCUPANCY_ROBUST_PERCENTILES",
      "meaning": "按名称直接表示：占用、ROBUST、PERCENTILES",
      "detail": "(5.0, 95.0)",
      "source": "core/config.py",
      "line": 394,
      "id": 254
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "OCCUPANCY_CENTER_SPREAD_LIMIT",
      "meaning": "按名称直接表示：占用、中心、SPREAD、LIMIT",
      "detail": "0.015",
      "source": "core/config.py",
      "line": 395,
      "id": 255
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "OCCUPANCY_CENTER_SPREAD_RELATIVE_LIMIT",
      "meaning": "Per-view visible-surface medians move naturally when opposite object faces",
      "detail": "0.85",
      "source": "core/config.py",
      "line": 399,
      "id": 256
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "OCCUPANCY_MIN_POINTS",
      "meaning": "按名称直接表示：占用、MIN、点",
      "detail": "40",
      "source": "core/config.py",
      "line": 400,
      "id": 257
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SIDE_CENTER_GRASP_RANKING",
      "meaning": "Independent rollback switches for this end-to-end optimization batch.",
      "detail": "True",
      "source": "core/config.py",
      "line": 403,
      "id": 258
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_RELOCATION_ENABLED",
      "meaning": "按名称直接表示：障碍物、RELOCATION、ENABLED",
      "detail": "True",
      "source": "core/config.py",
      "line": 404,
      "id": 259
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRASPNET_SESSION_CACHE",
      "meaning": "按名称直接表示：GRASPNET、SESSION、CACHE",
      "detail": "True",
      "source": "core/config.py",
      "line": 405,
      "id": 260
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SIZE_AWARE_CLEAR_ACTIONS",
      "meaning": "Observation-driven clear-action selector. Disable this switch to restore the",
      "detail": "True",
      "source": "core/config.py",
      "line": 408,
      "id": 261
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_SEARCH_CLEAR_ENABLED",
      "meaning": "按名称直接表示：目标、搜索、CLEAR、ENABLED",
      "detail": "True",
      "source": "core/config.py",
      "line": 409,
      "id": 262
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_SEARCH_RESPECT_SIZE_AWARE_ACTION",
      "meaning": "目标搜索阶段遵守观测尺寸/稳定性评估，不再无条件“先推”。",
      "detail": "True",
      "source": "core/config.py",
      "line": 415,
      "id": 263
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_SEARCH_CONSERVATIVE_PUSH_ENABLED",
      "meaning": "仅对已完成环境普查的场景生效：宽底大型遮挡物可用原始观测边界",
      "detail": "True",
      "source": "core/config.py",
      "line": 422,
      "id": 264
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_SEARCH_CONSERVATIVE_PUSH_MIN_VIEWS",
      "meaning": "按名称直接表示：目标、搜索、CONSERVATIVE、推动、MIN、VIEWS",
      "detail": "2",
      "source": "core/config.py",
      "line": 423,
      "id": 265
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_SEARCH_CONSERVATIVE_PUSH_MIN_POINTS",
      "meaning": "按名称直接表示：目标、搜索、CONSERVATIVE、推动、MIN、点",
      "detail": "200",
      "source": "core/config.py",
      "line": 424,
      "id": 266
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_SEARCH_CONSERVATIVE_PUSH_CONTACT_FRACTION",
      "meaning": "对已普查的高障碍，夹垫提高到观测高度的 60% 以让夹爪根部",
      "detail": "0.6",
      "source": "core/config.py",
      "line": 430,
      "id": 267
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_SEARCH_CONSERVATIVE_PUSH_CONTACT_MAX",
      "meaning": "按名称直接表示：目标、搜索、CONSERVATIVE、推动、接触、MAX",
      "detail": "0.065",
      "source": "core/config.py",
      "line": 431,
      "id": 268
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_PATH_OCCUPANCY_GUARD",
      "meaning": "Pre-execution scan-motion safety. The planner checks interpolated robot",
      "detail": "True",
      "source": "core/config.py",
      "line": 435,
      "id": 269
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_PATH_SAMPLE_STEP",
      "meaning": "按名称直接表示：主动、视角、路径、SAMPLE、STEP",
      "detail": "0.035",
      "source": "core/config.py",
      "line": 436,
      "id": 270
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ACTIVE_VIEW_PATH_OCCUPANCY_MARGIN",
      "meaning": "按名称直接表示：主动、视角、路径、占用、MARGIN",
      "detail": "0.002",
      "source": "core/config.py",
      "line": 437,
      "id": 271
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_MAX_GRASP_WIDTH",
      "meaning": "The relocation planner already used 75 mm as its mechanical width limit.",
      "detail": "0.075",
      "source": "core/config.py",
      "line": 441,
      "id": 272
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_GRASP_WIDTH_MARGIN",
      "meaning": "按名称直接表示：障碍物、抓取、WIDTH、MARGIN",
      "detail": "0.9",
      "source": "core/config.py",
      "line": 442,
      "id": 273
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_SMALL_EXTENT_RATIO",
      "meaning": "按名称直接表示：障碍物、SMALL、EXTENT、RATIO",
      "detail": "0.6",
      "source": "core/config.py",
      "line": 443,
      "id": 274
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_PUSH_STABILITY_MIN",
      "meaning": "按名称直接表示：障碍物、推动、STABILITY、MIN",
      "detail": "0.45",
      "source": "core/config.py",
      "line": 444,
      "id": 275
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_RELOCATION_COMPACT_ONLY",
      "meaning": "大/高障碍即使夹口宽度足够，双指搬运的抗倾覆能力仍不足；仅搬移紧凑物体。",
      "detail": "True",
      "source": "core/config.py",
      "line": 449,
      "id": 276
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_REVEAL_SHOVES",
      "meaning": "按名称直接表示：障碍物、REVEAL、SHOVES",
      "detail": "(0.035, 0.05)",
      "source": "core/config.py",
      "line": 450,
      "id": 277
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_REVEAL_DIRECTION_STEP_DEG",
      "meaning": "揭露推动的可达性搜索：方向只在朝向相机的安全半平面内展开，",
      "detail": "15.0",
      "source": "core/config.py",
      "line": 456,
      "id": 278
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_REVEAL_DIRECTION_MAX_DEG",
      "meaning": "按名称直接表示：障碍物、REVEAL、DIRECTION、MAX、DEG",
      "detail": "75.0",
      "source": "core/config.py",
      "line": 457,
      "id": 279
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_REVEAL_LATERAL_FRACTIONS",
      "meaning": "中心、半边缘和完整边缘接触与普通局部推动共用同一几何意义。",
      "detail": "(0.0, -0.5, 0.5, -1.0, 1.0)",
      "source": "core/config.py",
      "line": 462,
      "id": 280
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_REVEAL_CONTACT_HEIGHT_FRACTIONS",
      "meaning": "按名称直接表示：障碍物、REVEAL、接触、HEIGHT、FRACTIONS",
      "detail": "(0.5, 0.35, 0.65)",
      "source": "core/config.py",
      "line": 463,
      "id": 281
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_REVEAL_TILT_DEGREES",
      "meaning": "按名称直接表示：障碍物、REVEAL、TILT、DEGREES",
      "detail": "(0, 30, 60, 90)",
      "source": "core/config.py",
      "line": 464,
      "id": 282
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_REVEAL_MAX_IK_CONFIGURATIONS",
      "meaning": "按名称直接表示：障碍物、REVEAL、MAX、IK、CONFIGURATIONS",
      "detail": "192",
      "source": "core/config.py",
      "line": 465,
      "id": 283
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_REVEAL_MAX_FEASIBLE_CANDIDATES",
      "meaning": "按名称直接表示：障碍物、REVEAL、MAX、FEASIBLE、CANDIDATES",
      "detail": "8",
      "source": "core/config.py",
      "line": 466,
      "id": 284
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_RELOCATION_MIN_CONFIDENCE",
      "meaning": "按名称直接表示：障碍物、RELOCATION、MIN、CONFIDENCE",
      "detail": "0.45",
      "source": "core/config.py",
      "line": 467,
      "id": 285
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_RELOCATION_APPROACH_DZ",
      "meaning": "Relocation approach/transit geometry / 障碍搬移接近与搬运几何。",
      "detail": "0.01",
      "source": "core/config.py",
      "line": 472,
      "id": 286
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_RELOCATION_MIN_LIFT",
      "meaning": "按名称直接表示：障碍物、RELOCATION、MIN、LIFT",
      "detail": "0.025",
      "source": "core/config.py",
      "line": 473,
      "id": 287
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_RELOCATION_TOP_CLEARANCE",
      "meaning": "按名称直接表示：障碍物、RELOCATION、TOP、CLEARANCE",
      "detail": "0.015",
      "source": "core/config.py",
      "line": 474,
      "id": 288
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_RELOCATION_JAW_OFFSETS_DEG",
      "meaning": "按名称直接表示：障碍物、RELOCATION、JAW、OFFSETS、DEG",
      "detail": "(0, -15, 15, -30, 30)",
      "source": "core/config.py",
      "line": 475,
      "id": 289
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_RELOCATION_MOVE_STEP",
      "meaning": "搬运受夹物体时使用更细的关节步长，并在各段末端短暂力控稳定。",
      "detail": "0.002",
      "source": "core/config.py",
      "line": 478,
      "id": 290
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_RELOCATION_HOLD_STEPS",
      "meaning": "按名称直接表示：障碍物、RELOCATION、HOLD、STEPS",
      "detail": "80",
      "source": "core/config.py",
      "line": 479,
      "id": 291
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_RELOCATION_PLACE_SEAT_DZ",
      "meaning": "名义放置高度下方的搜索余量；障碍接触平台后由接触/电流反馈立即停止。",
      "detail": "0.01",
      "source": "core/config.py",
      "line": 483,
      "id": 292
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BLOCKER_RELOCATION_BILATERAL_STABLE_STEPS",
      "meaning": "双侧夹垫接触连续稳定后立即停止闭合，避免高障碍被持续挤出夹口。",
      "detail": "5",
      "source": "core/config.py",
      "line": 487,
      "id": 293
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GEOMETRIC_PREGRASP_MAX_ERR",
      "meaning": "按名称直接表示：GEOMETRIC、PREGRASP、MAX、ERR",
      "detail": "0.018",
      "source": "core/config.py",
      "line": 488,
      "id": 294
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GEOMETRIC_GRASP_MAX_ERR",
      "meaning": "按名称直接表示：GEOMETRIC、抓取、MAX、ERR",
      "detail": "0.014",
      "source": "core/config.py",
      "line": 489,
      "id": 295
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "IK_MULTI_SEED_PERTURBATION_DEG",
      "meaning": "按名称直接表示：IK、MULTI、SEED、PERTURBATION、DEG",
      "detail": "15.0",
      "source": "core/config.py",
      "line": 490,
      "id": 296
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "IK_MULTI_SEED_REFINE_CANDIDATES",
      "meaning": "按名称直接表示：IK、MULTI、SEED、REFINE、CANDIDATES",
      "detail": "12",
      "source": "core/config.py",
      "line": 491,
      "id": 297
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SIDE_CENTER_DEADZONE",
      "meaning": "按名称直接表示：SIDE、中心、DEADZONE",
      "detail": "0.25",
      "source": "core/config.py",
      "line": 492,
      "id": 298
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SIDE_CENTER_WEIGHT",
      "meaning": "按名称直接表示：SIDE、中心、WEIGHT",
      "detail": "0.025",
      "source": "core/config.py",
      "line": 493,
      "id": 299
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ONE_SHOT_GRASP_PREFLIGHT",
      "meaning": "One-shot grasp preflight / 一次抓取预检",
      "detail": "True",
      "source": "core/config.py",
      "line": 504,
      "id": 300
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRASP_PREFLIGHT_PATH_SAMPLES",
      "meaning": "按名称直接表示：抓取、PREFLIGHT、路径、SAMPLES",
      "detail": "12",
      "source": "core/config.py",
      "line": 505,
      "id": 301
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRASP_PREFLIGHT_CLOSURE_SAMPLES",
      "meaning": "按名称直接表示：抓取、PREFLIGHT、CLOSURE、SAMPLES",
      "detail": "33",
      "source": "core/config.py",
      "line": 506,
      "id": 302
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRASP_PREFLIGHT_PATH_MARGIN",
      "meaning": "按名称直接表示：抓取、PREFLIGHT、路径、MARGIN",
      "detail": "0.001",
      "source": "core/config.py",
      "line": 507,
      "id": 303
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRASP_PREFLIGHT_ROOT_MARGIN",
      "meaning": "按名称直接表示：抓取、PREFLIGHT、ROOT、MARGIN",
      "detail": "0.001",
      "source": "core/config.py",
      "line": 508,
      "id": 304
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRASP_PREFLIGHT_WIDTH_TOLERANCE",
      "meaning": "按名称直接表示：抓取、PREFLIGHT、WIDTH、TOLERANCE",
      "detail": "0.004",
      "source": "core/config.py",
      "line": 509,
      "id": 305
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRASP_PREFLIGHT_MAX_TARGET_SHIFT",
      "meaning": "按名称直接表示：抓取、PREFLIGHT、MAX、目标、SHIFT",
      "detail": "0.018",
      "source": "core/config.py",
      "line": 510,
      "id": 306
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRASP_PREFLIGHT_MIN_PAD_POINTS",
      "meaning": "按名称直接表示：抓取、PREFLIGHT、MIN、PAD、点",
      "detail": "1",
      "source": "core/config.py",
      "line": 511,
      "id": 307
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRASP_PREFLIGHT_SHIFT_WEIGHT",
      "meaning": "按名称直接表示：抓取、PREFLIGHT、SHIFT、WEIGHT",
      "detail": "0.5",
      "source": "core/config.py",
      "line": 512,
      "id": 308
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRASP_PREFLIGHT_GEOMS",
      "meaning": "按名称直接表示：抓取、PREFLIGHT、GEOMS",
      "detail": "('fixed_pad_col', 'moving_pad_col', 'fixed_root_col', 'moving_root_col')",
      "source": "core/config.py",
      "line": 513,
      "id": 309
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRIP_OPEN",
      "meaning": "4. Grasp execution",
      "detail": "0.55",
      "source": "core/config.py",
      "line": 525,
      "id": 310
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GFC",
      "meaning": "按名称直接表示：GFC",
      "detail": "-8.0",
      "source": "core/config.py",
      "line": 526,
      "id": 311
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLOSE_STEPS",
      "meaning": "按名称直接表示：CLOSE、STEPS",
      "detail": "1000",
      "source": "core/config.py",
      "line": 527,
      "id": 312
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "APPROACH_DZ",
      "meaning": "按名称直接表示：APPROACH、DZ",
      "detail": "0.055",
      "source": "core/config.py",
      "line": 528,
      "id": 313
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRASP_GAP",
      "meaning": "按名称直接表示：抓取、GAP",
      "detail": "0.01",
      "source": "core/config.py",
      "line": 529,
      "id": 314
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRASP_Z_BIAS",
      "meaning": "按名称直接表示：抓取、Z、BIAS",
      "detail": "0.004",
      "source": "core/config.py",
      "line": 530,
      "id": 315
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "MOVE_STEP",
      "meaning": "按名称直接表示：MOVE、STEP",
      "detail": "0.006",
      "source": "core/config.py",
      "line": 531,
      "id": 316
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "LIFT_STEP",
      "meaning": "按名称直接表示：LIFT、STEP",
      "detail": "0.006",
      "source": "core/config.py",
      "line": 532,
      "id": 317
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PRECLOSE_CLEARANCE",
      "meaning": "Extra outward offset for the pre-close gripper pose. This gives the fixed pad",
      "detail": "0.003",
      "source": "core/config.py",
      "line": 537,
      "id": 318
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PRECLOSE_COLLISION_DISTANCE",
      "meaning": "Safety gate before the gripper starts closing. MuJoCo can report micron-scale",
      "detail": "-0.00025",
      "source": "core/config.py",
      "line": 544,
      "id": 319
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SEARCH_CANDIDATES",
      "meaning": "按名称直接表示：搜索、CANDIDATES",
      "detail": "48",
      "source": "core/config.py",
      "line": 546,
      "id": 320
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SELECTION_MODE",
      "meaning": "按名称直接表示：SELECTION、MODE",
      "detail": "'physical'",
      "source": "core/config.py",
      "line": 547,
      "id": 321
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "OBSERVE_STEPS",
      "meaning": "按名称直接表示：OBSERVE、STEPS",
      "detail": "220",
      "source": "core/config.py",
      "line": 548,
      "id": 322
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "HOLD_SECONDS",
      "meaning": "按名称直接表示：HOLD、SECONDS",
      "detail": "30.0",
      "source": "core/config.py",
      "line": 549,
      "id": 323
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "RANK_CANDIDATES_BY_STABILITY",
      "meaning": "Candidate ranking before physical execution. GraspNet sometimes puts visually",
      "detail": "True",
      "source": "core/config.py",
      "line": 557,
      "id": 324
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CANDIDATE_CENTER_WEIGHT",
      "meaning": "按名称直接表示：候选、中心、WEIGHT",
      "detail": "0.015",
      "source": "core/config.py",
      "line": 558,
      "id": 325
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CANDIDATE_CENTER_DEADZONE",
      "meaning": "按名称直接表示：候选、中心、DEADZONE",
      "detail": "0.25",
      "source": "core/config.py",
      "line": 559,
      "id": 326
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CANDIDATE_Z_CENTER_WEIGHT",
      "meaning": "按名称直接表示：候选、Z、中心、WEIGHT",
      "detail": "0.002",
      "source": "core/config.py",
      "line": 560,
      "id": 327
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CANDIDATE_Z_DEADZONE",
      "meaning": "按名称直接表示：候选、Z、DEADZONE",
      "detail": "1.0",
      "source": "core/config.py",
      "line": 561,
      "id": 328
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CANDIDATE_ORDER_WEIGHT",
      "meaning": "按名称直接表示：候选、ORDER、WEIGHT",
      "detail": "0.0005",
      "source": "core/config.py",
      "line": 562,
      "id": 329
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PAD_PROXY_RANKING",
      "meaning": "按名称直接表示：PAD、PROXY、RANKING",
      "detail": "True",
      "source": "core/config.py",
      "line": 564,
      "id": 330
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PAD_PROXY_MARGIN",
      "meaning": "按名称直接表示：PAD、PROXY、MARGIN",
      "detail": "0.003",
      "source": "core/config.py",
      "line": 565,
      "id": 331
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PAD_PROXY_NEAR_MARGIN",
      "meaning": "按名称直接表示：PAD、PROXY、NEAR、MARGIN",
      "detail": "0.006",
      "source": "core/config.py",
      "line": 566,
      "id": 332
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PAD_PROXY_NO_CONTACT_PENALTY",
      "meaning": "按名称直接表示：PAD、PROXY、NO、接触、PENALTY",
      "detail": "0.08",
      "source": "core/config.py",
      "line": 567,
      "id": 333
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PAD_PROXY_SINGLE_PAD_PENALTY",
      "meaning": "按名称直接表示：PAD、PROXY、SINGLE、PAD、PENALTY",
      "detail": "0.035",
      "source": "core/config.py",
      "line": 568,
      "id": 334
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PAD_PROXY_BALANCE_WEIGHT",
      "meaning": "按名称直接表示：PAD、PROXY、BALANCE、WEIGHT",
      "detail": "0.015",
      "source": "core/config.py",
      "line": 569,
      "id": 335
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PAD_PROXY_COLUMN_XY_RATIO_MIN",
      "meaning": "按名称直接表示：PAD、PROXY、COLUMN、XY、RATIO、MIN",
      "detail": "0.75",
      "source": "core/config.py",
      "line": 570,
      "id": 336
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PAD_PROXY_COLUMN_Z_RATIO_MIN",
      "meaning": "按名称直接表示：PAD、PROXY、COLUMN、Z、RATIO、MIN",
      "detail": "1.05",
      "source": "core/config.py",
      "line": 571,
      "id": 337
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PAD_PROXY_COLUMN_Z_RATIO_MAX",
      "meaning": "按名称直接表示：PAD、PROXY、COLUMN、Z、RATIO、MAX",
      "detail": "1.8",
      "source": "core/config.py",
      "line": 572,
      "id": 338
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PAD_PROXY_COLUMN_POSITIVE_JAW_Y_PENALTY",
      "meaning": "按名称直接表示：PAD、PROXY、COLUMN、POSITIVE、JAW、Y、PENALTY",
      "detail": "0.07",
      "source": "core/config.py",
      "line": 573,
      "id": 339
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SUCCESS_MIN_LIFT",
      "meaning": "Success must be a real grasp, not an object launched by a collision impulse.",
      "detail": "0.055",
      "source": "core/config.py",
      "line": 580,
      "id": 340
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SUCCESS_MIN_LIFT_FLOOR",
      "meaning": "按名称直接表示：成功、MIN、LIFT、FLOOR",
      "detail": "0.035",
      "source": "core/config.py",
      "line": 581,
      "id": 341
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SUCCESS_LIFT_CLEARANCE",
      "meaning": "按名称直接表示：成功、LIFT、CLEARANCE",
      "detail": "0.015",
      "source": "core/config.py",
      "line": 582,
      "id": 342
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SUCCESS_MIN_CLOSE_CONTACTS",
      "meaning": "按名称直接表示：成功、MIN、CLOSE、CONTACTS",
      "detail": "1",
      "source": "core/config.py",
      "line": 583,
      "id": 343
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SUCCESS_MAX_FINAL_Z",
      "meaning": "按名称直接表示：成功、MAX、FINAL、Z",
      "detail": "0.45",
      "source": "core/config.py",
      "line": 584,
      "id": 344
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SHOW_TARGET_UNDERSTANDING",
      "meaning": "5. Live MuJoCo GUI overlay",
      "detail": "True",
      "source": "core/config.py",
      "line": 591,
      "id": 345
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SHOW_TARGET_EXTENT_AXES",
      "meaning": "按名称直接表示：SHOW、目标、EXTENT、AXES",
      "detail": "True",
      "source": "core/config.py",
      "line": 592,
      "id": 346
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SHOW_CAM_FRUSTUM",
      "meaning": "按名称直接表示：SHOW、CAM、视锥",
      "detail": "True",
      "source": "core/config.py",
      "line": 593,
      "id": 347
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "FRUSTUM_FAR",
      "meaning": "按名称直接表示：视锥、FAR",
      "detail": "0.35",
      "source": "core/config.py",
      "line": 594,
      "id": 348
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "OVERLAY_RADIUS",
      "meaning": "按名称直接表示：OVERLAY、RADIUS",
      "detail": "0.0014",
      "source": "core/config.py",
      "line": 595,
      "id": 349
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GUI_VIEWER_LOOKAT",
      "meaning": "按名称直接表示：GUI、VIEWER、LOOKAT",
      "detail": "(0.25, 0.0, 0.08)",
      "source": "core/config.py",
      "line": 597,
      "id": 350
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GUI_VIEWER_DISTANCE",
      "meaning": "按名称直接表示：GUI、VIEWER、距离",
      "detail": "0.75",
      "source": "core/config.py",
      "line": 598,
      "id": 351
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GUI_VIEWER_AZIMUTH",
      "meaning": "按名称直接表示：GUI、VIEWER、AZIMUTH",
      "detail": "125",
      "source": "core/config.py",
      "line": 599,
      "id": 352
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GUI_VIEWER_ELEVATION",
      "meaning": "按名称直接表示：GUI、VIEWER、ELEVATION",
      "detail": "-25",
      "source": "core/config.py",
      "line": 600,
      "id": 353
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_CENTER_RGBA",
      "meaning": "按名称直接表示：目标、中心、RGBA",
      "detail": "(1.0, 0.05, 0.85, 0.7)",
      "source": "core/config.py",
      "line": 602,
      "id": 354
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_BOX_RGBA",
      "meaning": "按名称直接表示：目标、包围盒、RGBA",
      "detail": "(1.0, 0.15, 1.0, 0.72)",
      "source": "core/config.py",
      "line": 603,
      "id": 355
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_EXTENT_X_RGBA",
      "meaning": "按名称直接表示：目标、EXTENT、X、RGBA",
      "detail": "(1.0, 0.05, 0.85, 0.45)",
      "source": "core/config.py",
      "line": 604,
      "id": 356
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_EXTENT_Y_RGBA",
      "meaning": "按名称直接表示：目标、EXTENT、Y、RGBA",
      "detail": "(0.05, 0.9, 1.0, 0.45)",
      "source": "core/config.py",
      "line": 605,
      "id": 357
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "TARGET_EXTENT_Z_RGBA",
      "meaning": "按名称直接表示：目标、EXTENT、Z、RGBA",
      "detail": "(1.0, 0.9, 0.05, 0.45)",
      "source": "core/config.py",
      "line": 606,
      "id": 358
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "FRUSTUM_EDGE_RGBA",
      "meaning": "按名称直接表示：视锥、EDGE、RGBA",
      "detail": "(1.0, 0.85, 0.2, 0.88)",
      "source": "core/config.py",
      "line": 608,
      "id": 359
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "FRUSTUM_CENTER_RGBA",
      "meaning": "按名称直接表示：视锥、中心、RGBA",
      "detail": "(1.0, 0.85, 0.2, 0.95)",
      "source": "core/config.py",
      "line": 609,
      "id": 360
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BEST_GRASP_CENTER_RGBA",
      "meaning": "按名称直接表示：BEST、抓取、中心、RGBA",
      "detail": "(1.0, 0.05, 0.05, 1.0)",
      "source": "core/config.py",
      "line": 611,
      "id": 361
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BEST_GRASP_JAW_RGBA",
      "meaning": "按名称直接表示：BEST、抓取、JAW、RGBA",
      "detail": "(0.1, 0.95, 0.25, 1.0)",
      "source": "core/config.py",
      "line": 612,
      "id": 362
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BEST_GRASP_APPROACH_RGBA",
      "meaning": "按名称直接表示：BEST、抓取、APPROACH、RGBA",
      "detail": "(0.1, 0.35, 1.0, 1.0)",
      "source": "core/config.py",
      "line": 613,
      "id": 363
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "STAGE_BEACON_POS",
      "meaning": "按名称直接表示：STAGE、BEACON、POS",
      "detail": "(0.18, -0.18, 0.17)",
      "source": "core/config.py",
      "line": 615,
      "id": 364
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "STAGE_BEACON_HEIGHT",
      "meaning": "按名称直接表示：STAGE、BEACON、HEIGHT",
      "detail": "0.045",
      "source": "core/config.py",
      "line": 616,
      "id": 365
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "STAGE_COLORS",
      "meaning": "按名称直接表示：STAGE、COLORS",
      "detail": "{'observe': (0.8, 0.8, 0.8, 0.85), 'compute candidates': (0.25, 0.55, 1.0, 0.9), 'select best': (1.0, 0.75, 0.1, 0.9), 'pregrasp': (1.0, 0.55, 0.05, 0.95), 'descend': (0.95, 0.2...",
      "source": "core/config.py",
      "line": 618,
      "id": 366
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "require_mujoco",
      "meaning": "按名称直接表示：require、mujoco",
      "detail": "require_mujoco()",
      "source": "core/dependencies.py",
      "line": 9,
      "id": 367
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "load_thinkgrasp",
      "meaning": "按名称直接表示：加载、thinkgrasp",
      "detail": "load_thinkgrasp(root: Path)",
      "source": "core/dependencies.py",
      "line": 21,
      "id": 368
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SCRIPT_DIR",
      "meaning": "按名称直接表示：SCRIPT、DIR",
      "detail": "Path(__file__).resolve().parent",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 19,
      "id": 369
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "BASE_XML",
      "meaning": "按名称直接表示：BASE、XML",
      "detail": "SCRIPT_DIR / 'model' / 'grasp_scene.xml'",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 20,
      "id": 370
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "RESULTS_DIR",
      "meaning": "按名称直接表示：RESULTS、DIR",
      "detail": "SCRIPT_DIR / 'results'",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 21,
      "id": 371
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PLAT_TOP",
      "meaning": "按名称直接表示：PLAT、TOP",
      "detail": "cfg.PLAT_TOP",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 22,
      "id": 372
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "HOME",
      "meaning": "按名称直接表示：HOME",
      "detail": "np.array(cfg.HOME, dtype=float)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 23,
      "id": 373
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRIP_OPEN",
      "meaning": "按名称直接表示：GRIP、OPEN",
      "detail": "cfg.GRIP_OPEN",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 24,
      "id": 374
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GFC",
      "meaning": "按名称直接表示：GFC",
      "detail": "cfg.GFC",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 25,
      "id": 375
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CLOSE_STEPS",
      "meaning": "按名称直接表示：CLOSE、STEPS",
      "detail": "cfg.CLOSE_STEPS",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 26,
      "id": 376
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "APPROACH_DZ",
      "meaning": "按名称直接表示：APPROACH、DZ",
      "detail": "cfg.APPROACH_DZ",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 27,
      "id": 377
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRASP_GAP",
      "meaning": "按名称直接表示：抓取、GAP",
      "detail": "cfg.GRASP_GAP",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 28,
      "id": 378
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "GRASP_Z_BIAS",
      "meaning": "按名称直接表示：抓取、Z、BIAS",
      "detail": "cfg.GRASP_Z_BIAS",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 29,
      "id": 379
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PRECLOSE_CLEARANCE",
      "meaning": "按名称直接表示：PRECLOSE、CLEARANCE",
      "detail": "cfg.PRECLOSE_CLEARANCE",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 30,
      "id": 380
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "MOVE_STEP",
      "meaning": "按名称直接表示：MOVE、STEP",
      "detail": "cfg.MOVE_STEP",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 31,
      "id": 381
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "LIFT_STEP",
      "meaning": "按名称直接表示：LIFT、STEP",
      "detail": "cfg.LIFT_STEP",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 32,
      "id": 382
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SOFT_GRIP_MARGIN",
      "meaning": "按名称直接表示：SOFT、GRIP、MARGIN",
      "detail": "0.0006",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 33,
      "id": 383
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SOFT_GRIP_GAP",
      "meaning": "按名称直接表示：SOFT、GRIP、GAP",
      "detail": "0.0001",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 34,
      "id": 384
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SOFT_GRIP_SOLREF",
      "meaning": "按名称直接表示：SOFT、GRIP、SOLREF",
      "detail": "'0.006 1'",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 35,
      "id": 385
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SOFT_GRIP_SOLIMP",
      "meaning": "按名称直接表示：SOFT、GRIP、SOLIMP",
      "detail": "'0.94 0.995 0.0005'",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 36,
      "id": 386
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "STAGE_COLORS",
      "meaning": "按名称直接表示：STAGE、COLORS",
      "detail": "{stage: np.array(rgba, dtype=float) for stage, rgba in cfg.STAGE_COLORS.items()}",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1259,
      "id": 387
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "PerceivedTarget",
      "meaning": "按名称直接表示：PerceivedTarget",
      "detail": "class PerceivedTarget",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 40,
      "id": 388
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "CandidateRank",
      "meaning": "按名称直接表示：CandidateRank",
      "detail": "class CandidateRank",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 55,
      "id": 389
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "OffscreenRecorder",
      "meaning": "Capture MuJoCo frames and write GIF or H.264 MP4 by file suffix.",
      "detail": "class OffscreenRecorder",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1533,
      "id": 390
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "runtime_params",
      "meaning": "按名称直接表示：runtime、params",
      "detail": "runtime_params()",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 89,
      "id": 391
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "apply_runtime_params",
      "meaning": "按名称直接表示：apply、runtime、params",
      "detail": "apply_runtime_params(args)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 102,
      "id": 392
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "ik_tcp",
      "meaning": "按名称直接表示：ik、tcp",
      "detail": "ik_tcp(mujoco, model, data, tcp_id, gripper_body_id, pos, jaw_axis, grip, seed, iters=700, lam=0.06)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 114,
      "id": 393
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "visual_finger_geom",
      "meaning": "按名称直接表示：visual、finger、geom",
      "detail": "visual_finger_geom(model, mesh_name: str)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 141,
      "id": 394
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "finger_tip",
      "meaning": "按名称直接表示：finger、tip",
      "detail": "finger_tip(model, data, geom_id: int)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 149,
      "id": 395
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "ik_fixed_tip",
      "meaning": "按名称直接表示：ik、fixed、tip",
      "detail": "ik_fixed_tip(mujoco, model, data, fixed_geom_id: int, gripper_body_id: int, pos: np.ndarray, jaw_axis: np.ndarray, grip: float, seed: np.ndarray, iters: int=900, lam: float=0.06)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 156,
      "id": 396
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "ik_site",
      "meaning": "按名称直接表示：ik、site",
      "detail": "ik_site(mujoco, model, data, site_id: int, gripper_body_id: int, pos: np.ndarray, jaw_axis: np.ndarray, grip: float, seed: np.ndarray, iters: int=900, lam: float=0.06)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 197,
      "id": 397
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "ik_seed_candidates",
      "meaning": "Return deterministic IK starts using only robot state and joint limits.",
      "detail": "ik_seed_candidates(model, data, preferred: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 244,
      "id": 398
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "ik_site_multiseed",
      "meaning": "Solve IK from several robot-only seeds and return the best solution.",
      "detail": "ik_site_multiseed(mujoco, model, data, site_id: int, gripper_body_id: int, pos: np.ndarray, jaw_axis: np.ndarray, grip: float, seed: np.ndarray, max_pos_err: float, max_rot_err: float=0.4)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 268,
      "id": 399
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "is_target_geom_name",
      "meaning": "按名称直接表示：is、目标、geom、name",
      "detail": "is_target_geom_name(name: str)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 311,
      "id": 400
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "target_geom_ids",
      "meaning": "按名称直接表示：目标、geom、ids",
      "detail": "target_geom_ids(model)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 315,
      "id": 401
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "target_center",
      "meaning": "按名称直接表示：目标、中心",
      "detail": "target_center(model, data)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 319,
      "id": 402
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_geom_support_along",
      "meaning": "按名称直接表示：geom、support、along",
      "detail": "_geom_support_along(model, data, mujoco, gid: int, axis: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 329,
      "id": 403
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "target_half_along",
      "meaning": "按名称直接表示：目标、half、along",
      "detail": "target_half_along(model, data, mujoco, jaw_axis: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 348,
      "id": 404
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "target_extent_from_cloud",
      "meaning": "按名称直接表示：目标、extent、from、点云",
      "detail": "target_extent_from_cloud(points: np.ndarray, jaw_axis: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 361,
      "id": 405
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "candidate_grasp_center_from_cloud",
      "meaning": "Project a GraspNet center onto the observed target side-grasp volume.",
      "detail": "candidate_grasp_center_from_cloud(points: np.ndarray, candidate_center: np.ndarray, jaw_axis: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 381,
      "id": 406
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "candidate_engage_point_from_cloud",
      "meaning": "Convert an observed GraspNet center into the fixed-pad engage point.",
      "detail": "candidate_engage_point_from_cloud(points: np.ndarray, candidate_center: np.ndarray, jaw_axis: np.ndarray, target_half_along_jaw: float)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 418,
      "id": 407
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "candidate_center_metrics",
      "meaning": "按名称直接表示：候选、中心、metrics",
      "detail": "candidate_center_metrics(pose: np.ndarray, target_points: np.ndarray | None, target_center: np.ndarray | None=None)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 448,
      "id": 408
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_box_point_metrics",
      "meaning": "按名称直接表示：包围盒、点、metrics",
      "detail": "_box_point_metrics(points: np.ndarray, center: np.ndarray, rot: np.ndarray, half_size: np.ndarray, margin: float)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 488,
      "id": 409
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_cloud_column_like",
      "meaning": "按名称直接表示：点云、column、like",
      "detail": "_cloud_column_like(points: np.ndarray | None)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 504,
      "id": 410
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "side_center_contact_metrics",
      "meaning": "Score how close predicted pad contacts are to target side-face centers.",
      "detail": "side_center_contact_metrics(target_points: np.ndarray, fixed_pad_center: np.ndarray, moving_pad_center: np.ndarray, jaw_axis: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 520,
      "id": 411
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "pad_proxy_metrics",
      "meaning": "按名称直接表示：pad、proxy、metrics",
      "detail": "pad_proxy_metrics(mujoco, model, data, q_grasp: np.ndarray, target_points: np.ndarray | None, jaw_axis: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 558,
      "id": 412
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_geom_support_on_axis",
      "meaning": "Return a box geom's projected half-extent / 返回盒体投影半尺寸。",
      "detail": "_geom_support_on_axis(model, data, geom_id: int, axis: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 660,
      "id": 413
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "target_preclose_path_metrics",
      "meaning": "Inputs / 输入:",
      "detail": "target_preclose_path_metrics(mujoco, model, data, q_start: np.ndarray, q_pre: np.ndarray, q_grasp: np.ndarray, target_points: np.ndarray | None)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 668,
      "id": 414
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "grasp_closure_preflight_metrics",
      "meaning": "允许目标仅沿夹爪轴被活动夹垫轻推到固定夹垫；在夹口最接近",
      "detail": "grasp_closure_preflight_metrics(mujoco, model, data, q_grasp: np.ndarray, target_points: np.ndarray | None, jaw_axis: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 742,
      "id": 415
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "grasp_preflight_metrics",
      "meaning": "Run open-path and closure checks / 执行张开路径与闭合可夹持性预检。",
      "detail": "grasp_preflight_metrics(mujoco, model, data, q_start: np.ndarray, q_pre: np.ndarray, q_grasp: np.ndarray, target_points: np.ndarray | None, jaw_axis: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 938,
      "id": 416
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "score_candidate_for_stability",
      "meaning": "按名称直接表示：评分、候选、for、stability",
      "detail": "score_candidate_for_stability(mujoco, model, data, pose: np.ndarray, target_points: np.ndarray | None, perception_mode: str, index: int)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 960,
      "id": 417
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "rank_grasp_candidates",
      "meaning": "按名称直接表示：排序、抓取、candidates",
      "detail": "rank_grasp_candidates(mujoco, model, data, poses, target_points: np.ndarray | None, perception_mode: str, max_candidates: int)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1067,
      "id": 418
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_cloud_stats",
      "meaning": "按名称直接表示：点云、stats",
      "detail": "_cloud_stats(points: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1085,
      "id": 419
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_object_pose_from_center",
      "meaning": "按名称直接表示：物体、位姿、from、中心",
      "detail": "_object_pose_from_center(center: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1097,
      "id": 420
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_preview_path",
      "meaning": "按名称直接表示：preview、路径",
      "detail": "_preview_path(base: Path, shape_name: str, trial: int)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1103,
      "id": 421
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_pin_freejoint",
      "meaning": "按名称直接表示：pin、freejoint",
      "detail": "_pin_freejoint(data, qadr: int, pos: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1109,
      "id": 422
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_mat_to_mj_quat",
      "meaning": "按名称直接表示：mat、to、mj、quat",
      "detail": "_mat_to_mj_quat(mat: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1114,
      "id": 423
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "target_finger_contact_count",
      "meaning": "按名称直接表示：目标、finger、接触、count",
      "detail": "target_finger_contact_count(model, data)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1119,
      "id": 424
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "robot_body_ids",
      "meaning": "按名称直接表示：机器人、body、ids",
      "detail": "robot_body_ids(model)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1136,
      "id": 425
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_contact_label",
      "meaning": "按名称直接表示：接触、label",
      "detail": "_contact_label(model, geom_id: int)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1149,
      "id": 426
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "robot_contacts_with_geoms",
      "meaning": "按名称直接表示：机器人、contacts、with、geoms",
      "detail": "robot_contacts_with_geoms(model, data, geom_ids: set[int] | list[int], max_distance: float | None=None)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1155,
      "id": 427
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "preclose_target_robot_contacts",
      "meaning": "按名称直接表示：preclose、目标、机器人、contacts",
      "detail": "preclose_target_robot_contacts(model, data, max_distance: float | None=None)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1178,
      "id": 428
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "clone_data_state",
      "meaning": "按名称直接表示：clone、data、state",
      "detail": "clone_data_state(mujoco, model, source_data)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1182,
      "id": 429
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "contact_details",
      "meaning": "Return contact labels relevant to grasp scoring.",
      "detail": "contact_details(model, data)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1199,
      "id": 430
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "make_grasp_latch",
      "meaning": "按名称直接表示：创建、抓取、latch",
      "detail": "make_grasp_latch(model, data)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1230,
      "id": 431
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "apply_grasp_latch",
      "meaning": "按名称直接表示：apply、抓取、latch",
      "detail": "apply_grasp_latch(model, data, latch)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1245,
      "id": 432
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "make_grasp_overlay",
      "meaning": "按名称直接表示：创建、抓取、overlay",
      "detail": "make_grasp_overlay(pose: np.ndarray | None, jaw: np.ndarray | None, *, stage: str='pregrasp', target_center: np.ndarray | None=None, target_extent: np.ndarray | None=None, target_box_min: np.ndarray | None=None, target_box_max: np.ndarray | None=None, camera_frustum: dict[str, np.ndarray] | None=None, status_lines: list[str] | None=None)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1262,
      "id": 433
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "target_overlay_from_points",
      "meaning": "按名称直接表示：目标、overlay、from、点",
      "detail": "target_overlay_from_points(points: np.ndarray | None)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1287,
      "id": 434
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_overlay_dict",
      "meaning": "按名称直接表示：overlay、dict",
      "detail": "_overlay_dict(overlay)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1305,
      "id": 435
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_add_sphere",
      "meaning": "按名称直接表示：添加、sphere",
      "detail": "_add_sphere(mujoco, scene, point: np.ndarray, radius: float, rgba: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1313,
      "id": 436
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_add_capsule",
      "meaning": "按名称直接表示：添加、capsule",
      "detail": "_add_capsule(mujoco, scene, p0: np.ndarray, p1: np.ndarray, radius: float, rgba: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1327,
      "id": 437
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_add_wire_box",
      "meaning": "按名称直接表示：添加、wire、包围盒",
      "detail": "_add_wire_box(mujoco, scene, box_min: np.ndarray, box_max: np.ndarray, radius: float, rgba: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1335,
      "id": 438
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_add_camera_frustum",
      "meaning": "按名称直接表示：添加、相机、视锥",
      "detail": "_add_camera_frustum(mujoco, scene, frustum: dict[str, np.ndarray], radius: float, rgba: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1368,
      "id": 439
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "draw_scene_overlay",
      "meaning": "按名称直接表示：draw、场景、overlay",
      "detail": "draw_scene_overlay(mujoco, viewer, overlay, reset: bool=True)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1380,
      "id": 440
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "draw_grasp_overlay",
      "meaning": "按名称直接表示：draw、抓取、overlay",
      "detail": "draw_grasp_overlay(mujoco, viewer, pose: np.ndarray | None, jaw: np.ndarray | None, reset: bool=True)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1476,
      "id": 441
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "burn_status_lines",
      "meaning": "Burn recorder status text into one RGB frame.",
      "detail": "burn_status_lines(frame: np.ndarray, overlay)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1480,
      "id": 442
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "sync_viewer",
      "meaning": "按名称直接表示：sync、viewer",
      "detail": "sync_viewer(viewer, mujoco=None, overlay=None, data=None)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1635,
      "id": 443
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "move_to",
      "meaning": "按名称直接表示：move、to",
      "detail": "move_to(mujoco, model, data, q, stepscale=MOVE_STEP, force_close=None, pin=None, latch=None, viewer=None, overlay=None, guard=None)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1650,
      "id": 444
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "settle",
      "meaning": "按名称直接表示：settle",
      "detail": "settle(mujoco, model, data, steps=350, force_close=None, pin=None, latch=None, viewer=None, overlay=None, guard=None)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1672,
      "id": 445
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_horizontal_axis",
      "meaning": "按名称直接表示：horizontal、axis",
      "detail": "_horizontal_axis(axis: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1689,
      "id": 446
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "candidate_jaw_axes",
      "meaning": "按名称直接表示：候选、jaw、axes",
      "detail": "candidate_jaw_axes(pose: np.ndarray)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1698,
      "id": 447
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "attempt_candidate",
      "meaning": "按名称直接表示：attempt、候选",
      "detail": "attempt_candidate(mujoco, model, pose: np.ndarray, target_points: np.ndarray | None=None, perception_mode: str='privileged', preferred_jaw: np.ndarray | None=None, overlay_context: dict[str, object] | None=None, status_callback=None, gui: bool=False, hold_seconds: float=3.0, latch_grasp: bool=False, show_collision: bool=False, record_path: Path | None=None, record_every: int=40, record_width: int=480, record_height: int=360, preclose_extra_geom_ids: set[int] | list[int] | None=None, preclose_extra_max_penetration: float=0.0)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1717,
      "id": 448
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "attempt_candidate_from_state",
      "meaning": "按名称直接表示：attempt、候选、from、state",
      "detail": "attempt_candidate_from_state(mujoco, model, source_data, pose: np.ndarray, target_points: np.ndarray | None=None, perception_mode: str='privileged', preferred_jaw: np.ndarray | None=None, overlay_context: dict[str, object] | None=None, status_callback=None, viewer=None, hold_seconds: float=3.0, latch_grasp: bool=False, preclose_extra_geom_ids: set[int] | list[int] | None=None, preclose_extra_max_penetration: float=0.0)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1791,
      "id": 449
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "required_lift_distance",
      "meaning": "Compute the task-success lift distance from observed target geometry.",
      "detail": "required_lift_distance(target_points: np.ndarray | None)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1826,
      "id": 450
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_attempt_candidate_live",
      "meaning": "按名称直接表示：attempt、候选、live",
      "detail": "_attempt_candidate_live(mujoco, model, data, pose: np.ndarray, target_points: np.ndarray | None=None, perception_mode: str='privileged', preferred_jaw: np.ndarray | None=None, overlay_context: dict[str, object] | None=None, status_callback=None, viewer=None, hold_seconds: float=3.0, latch_grasp: bool=False, preclose_extra_geom_ids: set[int] | list[int] | None=None, preclose_extra_max_penetration: float=0.0)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1855,
      "id": 451
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "evaluate_shape",
      "meaning": "按名称直接表示：评估、形状",
      "detail": "evaluate_shape(mujoco, Graspnet, shape_name: str, xml_path: Path, args)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 2326,
      "id": 452
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "aggregate_rows",
      "meaning": "按名称直接表示：aggregate、rows",
      "detail": "aggregate_rows(rows: list[dict[str, object]])",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 2501,
      "id": 453
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "write_summary_png",
      "meaning": "按名称直接表示：写入、summary、png",
      "detail": "write_summary_png(path: Path, rows: list[dict[str, object]])",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 2521,
      "id": 454
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "OffscreenRecorder.__init__",
      "meaning": "按名称直接表示：init",
      "detail": "__init__(self, mujoco, model, path: Path, width: int=480, height: int=360, every: int=40, show_collision: bool=False)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1541,
      "id": 455
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "OffscreenRecorder.user_scn",
      "meaning": "按名称直接表示：user、scn",
      "detail": "user_scn(self)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1562,
      "id": 456
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "OffscreenRecorder.is_running",
      "meaning": "按名称直接表示：is、running",
      "detail": "is_running(self)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1565,
      "id": 457
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "OffscreenRecorder.capture",
      "meaning": "按名称直接表示：采集",
      "detail": "capture(self, data, overlay=None)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1568,
      "id": 458
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "OffscreenRecorder.close",
      "meaning": "按名称直接表示：close",
      "detail": "close(self)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1579,
      "id": 459
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "_attempt_candidate_live.emit",
      "meaning": "按名称直接表示：emit",
      "detail": "emit(stage: str, **fields)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1873,
      "id": 460
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "_attempt_candidate_live.stage_overlay",
      "meaning": "按名称直接表示：stage、overlay",
      "detail": "stage_overlay(stage: str, overlay_pose=None, overlay_jaw=None)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 1877,
      "id": 461
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "_attempt_candidate_live.execution_observer",
      "meaning": "Record transient clutter contacts/motion without changing control.",
      "detail": "execution_observer(stage: str)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 2038,
      "id": 462
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "_attempt_candidate_live.execution_motion_summary",
      "meaning": "按名称直接表示：execution、motion、summary",
      "detail": "execution_motion_summary()",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 2088,
      "id": 463
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "_attempt_candidate_live.contact_penetration",
      "meaning": "Return positive penetration depth from a contact label.",
      "detail": "contact_penetration(label: str)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 2096,
      "id": 464
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "_attempt_candidate_live.preclose_guard",
      "meaning": "按名称直接表示：preclose、守卫",
      "detail": "preclose_guard()",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 2105,
      "id": 465
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "_attempt_candidate_live.preclose_failure",
      "meaning": "按名称直接表示：preclose、失败",
      "detail": "preclose_failure(stage: str, result: dict[str, object])",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 2124,
      "id": 466
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "_attempt_candidate_live.audited_preclose_guard",
      "meaning": "按名称直接表示：audited、preclose、守卫",
      "detail": "audited_preclose_guard(stage: str)",
      "source": "core/evaluate_grasp_shapes.py",
      "line": 2146,
      "id": 467
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "point_cloud",
      "meaning": "按名称直接表示：点、点云",
      "detail": "point_cloud(points: np.ndarray, colors: np.ndarray | None=None)",
      "source": "core/geometry_cloud.py",
      "line": 8,
      "id": 468
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "sample_box_surface",
      "meaning": "按名称直接表示：sample、包围盒、表面",
      "detail": "sample_box_surface(center: np.ndarray, rot: np.ndarray, half: np.ndarray, count: int)",
      "source": "core/geometry_cloud.py",
      "line": 19,
      "id": 469
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "sample_sphere_surface",
      "meaning": "按名称直接表示：sample、sphere、表面",
      "detail": "sample_sphere_surface(center: np.ndarray, radius: float, count: int)",
      "source": "core/geometry_cloud.py",
      "line": 38,
      "id": 470
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "sample_ellipsoid_surface",
      "meaning": "按名称直接表示：sample、ellipsoid、表面",
      "detail": "sample_ellipsoid_surface(center: np.ndarray, rot: np.ndarray, size: np.ndarray, count: int)",
      "source": "core/geometry_cloud.py",
      "line": 44,
      "id": 471
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "sample_cylinder_surface",
      "meaning": "按名称直接表示：sample、cylinder、表面",
      "detail": "sample_cylinder_surface(center: np.ndarray, rot: np.ndarray, size: np.ndarray, count: int)",
      "source": "core/geometry_cloud.py",
      "line": 51,
      "id": 472
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "sample_capsule_surface",
      "meaning": "按名称直接表示：sample、capsule、表面",
      "detail": "sample_capsule_surface(center: np.ndarray, rot: np.ndarray, size: np.ndarray, count: int)",
      "source": "core/geometry_cloud.py",
      "line": 70,
      "id": 473
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_geom_ids_for_name",
      "meaning": "按名称直接表示：geom、ids、for、name",
      "detail": "_geom_ids_for_name(mujoco, model, name: str)",
      "source": "core/geometry_cloud.py",
      "line": 90,
      "id": 474
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "scene_point_cloud",
      "meaning": "按名称直接表示：场景、点、点云",
      "detail": "scene_point_cloud(mujoco, model, data, geom_names: list[str], points_per_geom: int)",
      "source": "core/geometry_cloud.py",
      "line": 107,
      "id": 475
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "CandidateChoice",
      "meaning": "按名称直接表示：CandidateChoice",
      "detail": "class CandidateChoice",
      "source": "core/grasp_execution.py",
      "line": 27,
      "id": 476
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "settle_home",
      "meaning": "按名称直接表示：settle、home",
      "detail": "settle_home(mujoco, model, data)",
      "source": "core/grasp_execution.py",
      "line": 58,
      "id": 477
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "set_default_viewer_camera",
      "meaning": "按名称直接表示：设置、默认、viewer、相机",
      "detail": "set_default_viewer_camera(mujoco, viewer)",
      "source": "core/grasp_execution.py",
      "line": 65,
      "id": 478
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "observe_overlay",
      "meaning": "按名称直接表示：observe、overlay",
      "detail": "observe_overlay(points: np.ndarray | None, stage: str='observe', frustum: dict[str, np.ndarray] | None=None)",
      "source": "core/grasp_execution.py",
      "line": 75,
      "id": 479
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "live_observe_overlay",
      "meaning": "按名称直接表示：live、observe、overlay",
      "detail": "live_observe_overlay(mujoco, model, data, points_getter, stage: str='observe')",
      "source": "core/grasp_execution.py",
      "line": 91,
      "id": 480
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "active_perceive_target",
      "meaning": "按名称直接表示：主动、感知、目标",
      "detail": "active_perceive_target(mujoco, model, data, args, viewer=None)",
      "source": "core/grasp_execution.py",
      "line": 100,
      "id": 481
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "perceive_target",
      "meaning": "按名称直接表示：感知、目标",
      "detail": "perceive_target(mujoco, model, data, args, viewer=None)",
      "source": "core/grasp_execution.py",
      "line": 160,
      "id": 482
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "graspnet_candidates",
      "meaning": "Run GraspNet using a caller session or the process-local cache.",
      "detail": "graspnet_candidates(Graspnet, cloud, target_pose: np.ndarray, thinkgrasp_root: Path)",
      "source": "core/grasp_execution.py",
      "line": 181,
      "id": 483
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "score_candidate",
      "meaning": "按名称直接表示：评分、候选",
      "detail": "score_candidate(mujoco, model, data, pose: np.ndarray, target_points: np.ndarray | None, perception: str, index: int, rank_stability: bool=True)",
      "source": "core/grasp_execution.py",
      "line": 192,
      "id": 484
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "select_best_candidate",
      "meaning": "按名称直接表示：选择、best、候选",
      "detail": "select_best_candidate(mujoco, model, data, poses: list[np.ndarray], target_points: np.ndarray | None, args)",
      "source": "core/grasp_execution.py",
      "line": 238,
      "id": 485
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "candidate_choices",
      "meaning": "按名称直接表示：候选、choices",
      "detail": "candidate_choices(mujoco, model, data, poses: list[np.ndarray], target_points: np.ndarray | None, args)",
      "source": "core/grasp_execution.py",
      "line": 253,
      "id": 486
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "clutter_names_from_contacts",
      "meaning": "按名称直接表示：障碍物、names、from、contacts",
      "detail": "clutter_names_from_contacts(contacts: list[str] | tuple[str, ...])",
      "source": "core/grasp_execution.py",
      "line": 265,
      "id": 487
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "select_candidate_with_physics",
      "meaning": "按名称直接表示：选择、候选、with、physics",
      "detail": "select_candidate_with_physics(mujoco, model, data, poses: list[np.ndarray], target_points: np.ndarray | None, args)",
      "source": "core/grasp_execution.py",
      "line": 279,
      "id": 488
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "overlay_context",
      "meaning": "按名称直接表示：overlay、context",
      "detail": "overlay_context(shape: str, args, visible_points: int, candidate_count: int, choice: CandidateChoice, points: np.ndarray | None, cloud, views: list[dict[str, object]])",
      "source": "core/grasp_execution.py",
      "line": 342,
      "id": 489
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "print_stage",
      "meaning": "按名称直接表示：print、stage",
      "detail": "print_stage(stage: str, fields: dict[str, object] | None=None)",
      "source": "core/grasp_execution.py",
      "line": 369,
      "id": 490
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "live_observe_overlay._overlay",
      "meaning": "按名称直接表示：overlay",
      "detail": "_overlay()",
      "source": "core/grasp_execution.py",
      "line": 92,
      "id": 491
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "active_perceive_target.fused_points",
      "meaning": "按名称直接表示：fused、点",
      "detail": "fused_points()",
      "source": "core/grasp_execution.py",
      "line": 107,
      "id": 492
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "body_pose",
      "meaning": "按名称直接表示：body、位姿",
      "detail": "body_pose(mujoco, model, data, body_name: str)",
      "source": "core/grasp_io.py",
      "line": 11,
      "id": 493
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "write_candidates",
      "meaning": "按名称直接表示：写入、candidates",
      "detail": "write_candidates(path: Path, poses: list[np.ndarray], object_pose: np.ndarray)",
      "source": "core/grasp_io.py",
      "line": 21,
      "id": 494
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "save_preview",
      "meaning": "按名称直接表示：保存、preview",
      "detail": "save_preview(path: Path, cloud, poses: list[np.ndarray], max_poses: int=20)",
      "source": "core/grasp_io.py",
      "line": 33,
      "id": 495
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_load_scene",
      "meaning": "按名称直接表示：加载、场景",
      "detail": "_load_scene(mujoco, xml: Path)",
      "source": "core/graspnet_from_mujoco.py",
      "line": 33,
      "id": 496
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_target_cloud_from_args",
      "meaning": "按名称直接表示：目标、点云、from、args",
      "detail": "_target_cloud_from_args(mujoco, model, data, args)",
      "source": "core/graspnet_from_mujoco.py",
      "line": 46,
      "id": 497
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "run_graspnet",
      "meaning": "按名称直接表示：运行、graspnet",
      "detail": "run_graspnet(Graspnet, cloud, target_pose: np.ndarray, thinkgrasp_root: Path)",
      "source": "core/graspnet_from_mujoco.py",
      "line": 71,
      "id": 498
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "_SESSIONS",
      "meaning": "按名称直接表示：SESSIONS",
      "detail": "{}",
      "source": "core/graspnet_session.py",
      "line": 44,
      "id": 499
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "GraspNetSession",
      "meaning": "Own one loaded GraspNet instance for all inference calls in an episode.",
      "detail": "class GraspNetSession",
      "source": "core/graspnet_session.py",
      "line": 20,
      "id": 500
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "get_graspnet_session",
      "meaning": "Return a cached session, or a fresh one when rollback mode is requested.",
      "detail": "get_graspnet_session(graspnet_class, thinkgrasp_root: Path, enabled: bool=True)",
      "source": "core/graspnet_session.py",
      "line": 47,
      "id": 501
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "GraspNetSession.__init__",
      "meaning": "按名称直接表示：init",
      "detail": "__init__(self, graspnet_class, thinkgrasp_root: Path)",
      "source": "core/graspnet_session.py",
      "line": 23,
      "id": 502
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "GraspNetSession.detect",
      "meaning": "按名称直接表示：detect",
      "detail": "detect(self, cloud, target_pose: np.ndarray)",
      "source": "core/graspnet_session.py",
      "line": 33,
      "id": 503
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "ObservedOccupancy",
      "meaning": "Observation-limited spatial representation of one segmented object.",
      "detail": "class ObservedOccupancy",
      "source": "core/observed_occupancy.py",
      "line": 26,
      "id": 504
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_finite_points",
      "meaning": "按名称直接表示：finite、点",
      "detail": "_finite_points(points: np.ndarray)",
      "source": "core/observed_occupancy.py",
      "line": 75,
      "id": 505
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "voxel_downsample",
      "meaning": "Return one centroid and integer key for every occupied voxel.",
      "detail": "voxel_downsample(points: np.ndarray, voxel_size: float)",
      "source": "core/observed_occupancy.py",
      "line": 80,
      "id": 506
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_xy_obb",
      "meaning": "按名称直接表示：xy、obb",
      "detail": "_xy_obb(points: np.ndarray)",
      "source": "core/observed_occupancy.py",
      "line": 96,
      "id": 507
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "build_occupancy",
      "meaning": "Build a robust occupancy without consulting simulator object truth.",
      "detail": "build_occupancy(name: str, points: np.ndarray, *, source_views: Iterable[str]=(), view_centers: np.ndarray | None=None, voxel_size: float=0.004, center_spread_limit: float=0.015, center_spread_relative_limit: float=0.85, min_points: int=40)",
      "source": "core/observed_occupancy.py",
      "line": 116,
      "id": 508
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "build_observed_occupancy",
      "meaning": "Build occupancies from objects exposing name/points/source_views.",
      "detail": "build_observed_occupancy(object_clouds: Iterable[object], voxel_size: float=0.004, center_spread_limit: float=0.015, center_spread_relative_limit: float=0.85)",
      "source": "core/observed_occupancy.py",
      "line": 184,
      "id": 509
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "segment_distance_xy",
      "meaning": "Return vectorized point-to-segment distances in the platform plane.",
      "detail": "segment_distance_xy(points_xy: np.ndarray, start: np.ndarray, end: np.ndarray)",
      "source": "core/observed_occupancy.py",
      "line": 210,
      "id": 510
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "corridor_intersects",
      "meaning": "Check a swept cylindrical corridor against observed occupied voxels.",
      "detail": "corridor_intersects(occupancy: ObservedOccupancy, start: np.ndarray, end: np.ndarray, radius: float, z_min: float, z_max: float)",
      "source": "core/observed_occupancy.py",
      "line": 224,
      "id": 511
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "point_sets_distance_xy",
      "meaning": "Return minimum XY distance using bounded chunks to avoid large matrices.",
      "detail": "point_sets_distance_xy(a: np.ndarray, b: np.ndarray, stop_below: float | None=None)",
      "source": "core/observed_occupancy.py",
      "line": 246,
      "id": 512
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "translated_occupancy_on_platform",
      "meaning": "Check every translated OBB corner against the known platform bounds.",
      "detail": "translated_occupancy_on_platform(occupancy: ObservedOccupancy, translation_xy: np.ndarray, x_range: tuple[float, float], y_range: tuple[float, float], margin: float)",
      "source": "core/observed_occupancy.py",
      "line": 263,
      "id": 513
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "ObservedOccupancy.center",
      "meaning": "按名称直接表示：中心",
      "detail": "center(self)",
      "source": "core/observed_occupancy.py",
      "line": 52,
      "id": 514
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "ObservedOccupancy.half",
      "meaning": "按名称直接表示：half",
      "detail": "half(self)",
      "source": "core/observed_occupancy.py",
      "line": 59,
      "id": 515
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "ObservedOccupancy.obb_corners_xy",
      "meaning": "按名称直接表示：obb、corners、xy",
      "detail": "obb_corners_xy(self)",
      "source": "core/observed_occupancy.py",
      "line": 66,
      "id": 516
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "ObservedOccupancy.translated_corners_xy",
      "meaning": "按名称直接表示：translated、corners、xy",
      "detail": "translated_corners_xy(self, translation_xy: np.ndarray)",
      "source": "core/observed_occupancy.py",
      "line": 71,
      "id": 517
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "ObservedPathCheck",
      "meaning": "按名称直接表示：ObservedPathCheck",
      "detail": "class ObservedPathCheck",
      "source": "core/observed_path_safety.py",
      "line": 30,
      "id": 518
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "robot_collision_geom_ids",
      "meaning": "Return collidable geoms in the robot base subtree.",
      "detail": "robot_collision_geom_ids(model)",
      "source": "core/observed_path_safety.py",
      "line": 58,
      "id": 519
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_points_touch_geom",
      "meaning": "Test observed world points against one MuJoCo primitive geometry.",
      "detail": "_points_touch_geom(mujoco, geom_type: int, size: np.ndarray, position: np.ndarray, rotation: np.ndarray, rbound: float, points: np.ndarray, margin: float)",
      "source": "core/observed_path_safety.py",
      "line": 81,
      "id": 520
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "check_observed_joint_path",
      "meaning": "Check a joint-interpolated scan path against observed object voxels.",
      "detail": "check_observed_joint_path(mujoco, model, data, goal_q: np.ndarray, occupancies: Iterable[ObservedOccupancy], *, sample_step: float=cfg.ACTIVE_VIEW_PATH_SAMPLE_STEP, margin: float=cfg.ACTIVE_VIEW_PATH_OCCUPANCY_MARGIN)",
      "source": "core/observed_path_safety.py",
      "line": 122,
      "id": 521
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "ObservedPathCheck.to_log",
      "meaning": "按名称直接表示：to、log",
      "detail": "to_log(self)",
      "source": "core/observed_path_safety.py",
      "line": 39,
      "id": 522
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SCRIPT_DIR",
      "meaning": "按名称直接表示：SCRIPT、DIR",
      "detail": "Path(__file__).resolve().parent",
      "source": "core/project_paths.py",
      "line": 9,
      "id": 523
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "MODEL_DIR",
      "meaning": "按名称直接表示：MODEL、DIR",
      "detail": "SCRIPT_DIR / 'model'",
      "source": "core/project_paths.py",
      "line": 10,
      "id": 524
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "RESULTS_DIR",
      "meaning": "按名称直接表示：RESULTS、DIR",
      "detail": "SCRIPT_DIR / 'results'",
      "source": "core/project_paths.py",
      "line": 11,
      "id": 525
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "DEFAULT_XML",
      "meaning": "按名称直接表示：默认、XML",
      "detail": "MODEL_DIR / 'grasp_scene.xml'",
      "source": "core/project_paths.py",
      "line": 12,
      "id": 526
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "DEFAULT_THINKGRASP_ROOT",
      "meaning": "按名称直接表示：默认、THINKGRASP、ROOT",
      "detail": "Path(os.environ.get('THINKGRASP_ROOT', '/home/zhengqi-sun/桌面/ThinkGrasp-git'))",
      "source": "core/project_paths.py",
      "line": 13,
      "id": 527
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PLAT_TOP",
      "meaning": "按名称直接表示：PLAT、TOP",
      "detail": "cfg.PLAT_TOP",
      "source": "core/push_clearance.py",
      "line": 17,
      "id": 528
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PLATFORM_X",
      "meaning": "按名称直接表示：PLATFORM、X",
      "detail": "(0.13, 0.33)",
      "source": "core/push_clearance.py",
      "line": 18,
      "id": 529
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PLATFORM_Y",
      "meaning": "按名称直接表示：PLATFORM、Y",
      "detail": "(-0.27, 0.27)",
      "source": "core/push_clearance.py",
      "line": 19,
      "id": 530
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PUSH_GRIP_CLOSED",
      "meaning": "按名称直接表示：推动、GRIP、CLOSED",
      "detail": "-0.1",
      "source": "core/push_clearance.py",
      "line": 20,
      "id": 531
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "FINGER_OFFSET",
      "meaning": "按名称直接表示：FINGER、OFFSET",
      "detail": "0.065",
      "source": "core/push_clearance.py",
      "line": 21,
      "id": 532
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "HORIZ_REACH",
      "meaning": "按名称直接表示：HORIZ、REACH",
      "detail": "0.4",
      "source": "core/push_clearance.py",
      "line": 22,
      "id": 533
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "PushPlan",
      "meaning": "按名称直接表示：PushPlan",
      "detail": "class PushPlan",
      "source": "core/push_clearance.py",
      "line": 26,
      "id": 534
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "AdjacentPushGroup",
      "meaning": "Inputs / 输入:",
      "detail": "class AdjacentPushGroup",
      "source": "core/push_clearance.py",
      "line": 65,
      "id": 535
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "PushExecutionTelemetry",
      "meaning": "Read-only live telemetry used by recordings and execution summaries.",
      "detail": "class PushExecutionTelemetry",
      "source": "core/push_clearance.py",
      "line": 129,
      "id": 536
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "EffortMotionObserver",
      "meaning": "Infer push loading and sliding from robot actuator effort only.",
      "detail": "class EffortMotionObserver",
      "source": "core/push_clearance.py",
      "line": 3172,
      "id": 537
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "push_progress_metrics",
      "meaning": "Compute display-only push progress from an execution snapshot.",
      "detail": "push_progress_metrics(direction: np.ndarray, planned_distance: float, blocker_start: np.ndarray, blocker_current: np.ndarray, pad_start_projection: float | None, pad_current_projection: float)",
      "source": "core/push_clearance.py",
      "line": 94,
      "id": 538
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_target_xy",
      "meaning": "按名称直接表示：目标、xy",
      "detail": "_target_xy(points: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 238,
      "id": 539
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_target_aabb",
      "meaning": "按名称直接表示：目标、aabb",
      "detail": "_target_aabb(points: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 245,
      "id": 540
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "blocker_push_readiness",
      "meaning": "Return whether observation quality is sufficient for a physical push.",
      "detail": "blocker_push_readiness(blocker: ClutterAABB)",
      "source": "core/push_clearance.py",
      "line": 252,
      "id": 541
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "conservative_push_proxy",
      "meaning": "为多视角中心不一致的已观测障碍构建保守推动代理。",
      "detail": "conservative_push_proxy(blocker: ClutterAABB)",
      "source": "core/push_clearance.py",
      "line": 272,
      "id": 542
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "blocker_push_contact_height",
      "meaning": "Estimate a low side-contact height from support and observed top surface.",
      "detail": "blocker_push_contact_height(blocker: ClutterAABB)",
      "source": "core/push_clearance.py",
      "line": 322,
      "id": 543
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_xy_aabb_gap",
      "meaning": "按名称直接表示：xy、aabb、gap",
      "detail": "_xy_aabb_gap(a_mins: np.ndarray, a_maxs: np.ndarray, b_mins: np.ndarray, b_maxs: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 365,
      "id": 544
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "select_adjacent_large_push_group",
      "meaning": "Inputs / 输入:",
      "detail": "select_adjacent_large_push_group(blockers: list[ClutterAABB], clutter: list[ClutterAABB])",
      "source": "core/push_clearance.py",
      "line": 371,
      "id": 545
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_prepared_group_members",
      "meaning": "返回去重后的整体推动成员。只有已完成环境普查时，才允许将不确定",
      "detail": "_prepared_group_members(blocker: ClutterAABB, group_members: tuple[ClutterAABB, ...] | None, allow_conservative_uncertain: bool)",
      "source": "core/push_clearance.py",
      "line": 448,
      "id": 546
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_group_direction_is_transmissive",
      "meaning": "Require the pusher to drive the contact member into the passive group.",
      "detail": "_group_direction_is_transmissive(direction: np.ndarray, contact: ClutterAABB, members: list[ClutterAABB])",
      "source": "core/push_clearance.py",
      "line": 479,
      "id": 547
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "adjacent_group_direction_candidates",
      "meaning": "Inputs / 输入:",
      "detail": "adjacent_group_direction_candidates(transfer_direction: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 496,
      "id": 548
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_translated_aabb_on_platform",
      "meaning": "按名称直接表示：translated、aabb、on、platform",
      "detail": "_translated_aabb_on_platform(blocker: ClutterAABB, translation_xy: np.ndarray, margin: float | None=None)",
      "source": "core/push_clearance.py",
      "line": 533,
      "id": 549
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_max_platform_travel",
      "meaning": "按名称直接表示：max、platform、travel",
      "detail": "_max_platform_travel(blocker: ClutterAABB, direction: np.ndarray, margin: float | None=None)",
      "source": "core/push_clearance.py",
      "line": 553,
      "id": 550
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "target_workspace_center",
      "meaning": "Inputs / 输入:",
      "detail": "target_workspace_center(target_points: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 577,
      "id": 551
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "blocker_workspace_distance",
      "meaning": "优先使用观测点云 PCA-OBB 计算 XY 距离，Z 范围保守地锚定到已知",
      "detail": "blocker_workspace_distance(blocker: ClutterAABB, target_center: np.ndarray, translation_xy: np.ndarray | None=None)",
      "source": "core/push_clearance.py",
      "line": 598,
      "id": 552
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "target_workspace_blockers",
      "meaning": "intrusion to shallowest. / 输出为 ``(障碍, 目标中心到占用的距离)``，",
      "detail": "target_workspace_blockers(target_points: np.ndarray, clutter: list[ClutterAABB], radius: float | None=None)",
      "source": "core/push_clearance.py",
      "line": 636,
      "id": 553
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "required_workspace_exit_distance",
      "meaning": "该搜索只使用观测占用和已知平台边界。返回 ``None`` 表示该方向会先",
      "detail": "required_workspace_exit_distance(blocker: ClutterAABB, target_center: np.ndarray, direction: np.ndarray, radius: float | None=None, max_travel: float | None=None)",
      "source": "core/push_clearance.py",
      "line": 663,
      "id": 554
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "required_group_workspace_exit_distance",
      "meaning": "与单障碍不同，整组可能需要先横向经过目标附近再完全退出工作区。该搜索允许",
      "detail": "required_group_workspace_exit_distance(members: list[ClutterAABB], target_center: np.ndarray, direction: np.ndarray, radius: float)",
      "source": "core/push_clearance.py",
      "line": 714,
      "id": 555
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "workspace_push_planning_radius",
      "meaning": "capped by robot configuration. / 余量由跨视角占用中心离散度的",
      "detail": "workspace_push_planning_radius(blocker: ClutterAABB, nominal_radius: float)",
      "source": "core/push_clearance.py",
      "line": 768,
      "id": 556
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_unit",
      "meaning": "按名称直接表示：unit",
      "detail": "_unit(vec: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 787,
      "id": 557
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_unique_dirs",
      "meaning": "对方向归一化并按余弦阈值去重。普通推动保留原有",
      "detail": "_unique_dirs(candidates: list[np.ndarray], cosine_threshold: float=0.97)",
      "source": "core/push_clearance.py",
      "line": 795,
      "id": 558
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "reveal_direction_candidates",
      "meaning": "Inputs / 输入:",
      "detail": "reveal_direction_candidates(away_direction: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 819,
      "id": 559
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "reveal_contact_heights",
      "meaning": "根据支撑平面和观测顶面生成多个接触高度，不读取物体真值位姿。",
      "detail": "reveal_contact_heights(blocker: ClutterAABB)",
      "source": "core/push_clearance.py",
      "line": 856,
      "id": 560
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_segment_distance_xy",
      "meaning": "按名称直接表示：segment、距离、xy",
      "detail": "_segment_distance_xy(point: np.ndarray, a: np.ndarray, b: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 886,
      "id": 561
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_gf_for_fingertip",
      "meaning": "按名称直接表示：gf、for、fingertip",
      "detail": "_gf_for_fingertip(ft: np.ndarray, z: float, push_dir: np.ndarray, theta: float)",
      "source": "core/push_clearance.py",
      "line": 895,
      "id": 562
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_push_position_site_name",
      "meaning": "Return the site whose world position is controlled during a push.",
      "detail": "_push_position_site_name(model)",
      "source": "core/push_clearance.py",
      "line": 900,
      "id": 563
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_push_position_target",
      "meaning": "Return the IK position target for the selected pushing contact site.",
      "detail": "_push_position_target(model, fingertip_xy: np.ndarray, z: float, push_dir: np.ndarray, theta: float)",
      "source": "core/push_clearance.py",
      "line": 913,
      "id": 564
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_push_stop_projection",
      "meaning": "Return the selected contact site's planned terminal projection.",
      "detail": "_push_stop_projection(model, end: np.ndarray, direction: np.ndarray, theta: float)",
      "source": "core/push_clearance.py",
      "line": 927,
      "id": 565
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_push_grip_target",
      "meaning": "Return the configured jaw opening for pad-only pushing.",
      "detail": "_push_grip_target()",
      "source": "core/push_clearance.py",
      "line": 935,
      "id": 566
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_push_lateral_offsets",
      "meaning": "Generate object-relative fixed-pad offsets across the upstream side.",
      "detail": "_push_lateral_offsets(blocker: ClutterAABB, direction: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 943,
      "id": 567
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_pad_contact_target",
      "meaning": "Offset the pad-centre target upstream of an observed object surface.",
      "detail": "_pad_contact_target(surface_xy: np.ndarray, direction: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 964,
      "id": 568
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_commanded_pad_travel",
      "meaning": "Convert planned object travel into pad travel including free standoff.",
      "detail": "_commanded_pad_travel(object_travel: float)",
      "source": "core/push_clearance.py",
      "line": 971,
      "id": 569
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_observed_upstream_surface",
      "meaning": "Return a near-side surface point from the outer observed point cloud.",
      "detail": "_observed_upstream_surface(blocker: ClutterAABB, direction: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 981,
      "id": 570
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_platform_push_edges",
      "meaning": "按名称直接表示：platform、推动、edges",
      "detail": "_platform_push_edges(center: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 1008,
      "id": 571
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_aabb_intersects",
      "meaning": "按名称直接表示：aabb、intersects",
      "detail": "_aabb_intersects(mins: np.ndarray, maxs: np.ndarray, region: tuple[np.ndarray, np.ndarray])",
      "source": "core/push_clearance.py",
      "line": 1017,
      "id": 572
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_push_corridor",
      "meaning": "按名称直接表示：推动、corridor",
      "detail": "_push_corridor(blocker: ClutterAABB, pre: np.ndarray, contact: np.ndarray, end: np.ndarray, height: float, radius: float)",
      "source": "core/push_clearance.py",
      "line": 1022,
      "id": 573
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_corridor_blocker_name",
      "meaning": "按名称直接表示：corridor、障碍物、name",
      "detail": "_corridor_blocker_name(pre: np.ndarray, contact: np.ndarray, end: np.ndarray, height: float, radius: float, blocker_name: str, clutter: list[ClutterAABB] | None, ignored_names: set[str] | None=None)",
      "source": "core/push_clearance.py",
      "line": 1045,
      "id": 574
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_segment_intersects_rect",
      "meaning": "按名称直接表示：segment、intersects、rect",
      "detail": "_segment_intersects_rect(a: np.ndarray, b: np.ndarray, rect_min: np.ndarray, rect_max: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 1077,
      "id": 575
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "ik_push_pose",
      "meaning": "``jaw_side_sign`` 显式选择夹爪横轴的两个镜像姿态；",
      "detail": "ik_push_pose(mujoco, model, pos: np.ndarray, push_dir: np.ndarray, theta: float, seed: np.ndarray, iters: int=500, lam: float=0.1, w_rot: float | None=None, grip_target: float | None=None, jaw_side_sign: float | None=None)",
      "source": "core/push_clearance.py",
      "line": 1100,
      "id": 576
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "ik_position_pose",
      "meaning": "Solve position-only IK for a raised push stand-off.",
      "detail": "ik_position_pose(mujoco, model, pos: np.ndarray, seed: np.ndarray, iters: int=300, lam: float=0.1, grip_target: float | None=None)",
      "source": "core/push_clearance.py",
      "line": 1167,
      "id": 577
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_tilt_for",
      "meaning": "按名称直接表示：tilt、for",
      "detail": "_tilt_for(mujoco, model, ft: np.ndarray, push_dir: np.ndarray, z: float, seed: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 1213,
      "id": 578
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "solve_push_waypoints",
      "meaning": "Solve IK for the complete push approach and contact path.",
      "detail": "solve_push_waypoints(mujoco, model, above_pre: np.ndarray, pre: np.ndarray, contact: np.ndarray, end: np.ndarray, height: float, direction: np.ndarray, theta: float, seed_q: np.ndarray, iters: int=500, grip_target: float | None=None, jaw_side_sign: float | None=None)",
      "source": "core/push_clearance.py",
      "line": 1226,
      "id": 579
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "push_ik_seed_candidates",
      "meaning": "Inputs / 输入:",
      "detail": "push_ik_seed_candidates(model, preferred: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 1300,
      "id": 580
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_reveal_search_variants",
      "meaning": "Build a breadth-first parameter schedule for reveal-push IK.",
      "detail": "_reveal_search_variants(model, seed_q: np.ndarray)",
      "source": "core/push_clearance.py",
      "line": 1335,
      "id": 581
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_push_forbidden_contact_geom_ids",
      "meaning": "Return gripper geoms that must never be the planned pushing surface.",
      "detail": "_push_forbidden_contact_geom_ids(model)",
      "source": "core/push_clearance.py",
      "line": 1383,
      "id": 582
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_forbidden_push_contact_reason",
      "meaning": "Check jaw-root clearance against observation-derived blocker occupancy.",
      "detail": "_forbidden_push_contact_reason(mujoco, model, q: np.ndarray, blocker: ClutterAABB, translation_xy: np.ndarray, probe=None, fixed_root_graze_tolerance: float=0.0)",
      "source": "core/push_clearance.py",
      "line": 1400,
      "id": 583
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_target_push_contact_reason",
      "meaning": "the target as a pushing support. / 夹垫可以有意接触当前障碍，但机器人",
      "detail": "_target_push_contact_reason(mujoco, model, q: np.ndarray, target_points: np.ndarray | None, probe=None)",
      "source": "core/push_clearance.py",
      "line": 1478,
      "id": 584
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "bounded_push_lag_limit",
      "meaning": "仅根据观测占用置信度和支撑稳定性估计障碍最多落后夹垫多少。",
      "detail": "bounded_push_lag_limit(blocker: ClutterAABB, shove_distance: float)",
      "source": "core/push_clearance.py",
      "line": 1517,
      "id": 585
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "shove_lag_translations",
      "meaning": "有限滞后时，在“夹垫进度减最大滞后”与理想随动位置之间均匀采样；",
      "detail": "shove_lag_translations(translation: np.ndarray, fraction: float, lag_bound: float | None)",
      "source": "core/push_clearance.py",
      "line": 1589,
      "id": 586
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "push_geometry_path_reason",
      "meaning": "Reject a push path entering observed blocker roots or target occupancy.",
      "detail": "push_geometry_path_reason(mujoco, model, blocker: ClutterAABB, waypoints: list[np.ndarray], contact: np.ndarray, end: np.ndarray, target_points: np.ndarray | None=None, theta: float | None=None, jaw_side_sign: float | None=None, fixed_root_graze_tolerance: float=0.0, lag_bound_override: float | None=None)",
      "source": "core/push_clearance.py",
      "line": 1623,
      "id": 587
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_approach_options",
      "meaning": "Return low-push approach gap/lift options in preferred order.",
      "detail": "_approach_options()",
      "source": "core/push_clearance.py",
      "line": 1735,
      "id": 588
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_approach_gaps",
      "meaning": "Return low approach gaps without duplicating lift-only variants.",
      "detail": "_approach_gaps()",
      "source": "core/push_clearance.py",
      "line": 1743,
      "id": 589
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "incremental_clearance_allowed",
      "meaning": "Check whether a short push makes enough safe progress to justify a rescan.",
      "detail": "incremental_clearance_allowed(gap_before: float, gap_after: float, shove_distance: float)",
      "source": "core/push_clearance.py",
      "line": 1749,
      "id": 590
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_default_approach_lift",
      "meaning": "Return the preferred lift for the selected low push approach.",
      "detail": "_default_approach_lift()",
      "source": "core/push_clearance.py",
      "line": 1772,
      "id": 591
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "plan_local_clear_push",
      "meaning": "可选的相邻大型障碍组；``blocker`` 仍是唯一预期机械臂接触对象。",
      "detail": "plan_local_clear_push(mujoco, model, blocker: ClutterAABB, target_points: np.ndarray, seed_q: np.ndarray, clutter: list[ClutterAABB] | None=None, target_keepout: float | None=None, grasp_clearance: float | None=None, engage_xy: np.ndarray | None=None, jaw_axis: np.ndarray | None=None, avoid_clutter: bool=True, exclude_edges: set[str] | None=None, diagnostics: dict[str, object] | None=None, allow_conservative_uncertain: bool=False, group_members: tuple[ClutterAABB, ...] | None=None)",
      "source": "core/push_clearance.py",
      "line": 1779,
      "id": 592
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_segment_overlaps_search_region",
      "meaning": "Conservatively test an XY swept segment against a possible target box.",
      "detail": "_segment_overlaps_search_region(start: np.ndarray, end: np.ndarray, region: tuple[np.ndarray, np.ndarray], radius: float)",
      "source": "core/push_clearance.py",
      "line": 2437,
      "id": 593
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "push_retreats_from_search_shadows",
      "meaning": "搜索阴影沿相机到障碍的 ``away`` 轴生成，存储的 min/max 只是世界坐标",
      "detail": "push_retreats_from_search_shadows(direction: np.ndarray, shove_distance: float, hypotheses: list[dict[str, object]])",
      "source": "core/push_clearance.py",
      "line": 2458,
      "id": 594
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "plan_target_reveal_push",
      "meaning": "可选的相邻大型障碍组；机械臂仍只应接触 ``blocker``。",
      "detail": "plan_target_reveal_push(mujoco, model, blocker: ClutterAABB, seed_q: np.ndarray, search_hypotheses: list[dict[str, object]], *, clutter: list[ClutterAABB] | None=None, avoid_clutter: bool=True, diagnostics: dict[str, object] | None=None, allow_conservative_uncertain: bool=False, group_members: tuple[ClutterAABB, ...] | None=None)",
      "source": "core/push_clearance.py",
      "line": 2490,
      "id": 595
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "plan_push",
      "meaning": "Plan a low push for one blocker.",
      "detail": "plan_push(mujoco, model, blocker: ClutterAABB, target_points: np.ndarray, seed_q: np.ndarray, exclude: set[str] | None=None, target_keepout: float | None=None, clutter: list[ClutterAABB] | None=None, avoid_clutter: bool=True)",
      "source": "core/push_clearance.py",
      "line": 2833,
      "id": 596
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_finger_geom_ids",
      "meaning": "按名称直接表示：finger、geom、ids",
      "detail": "_finger_geom_ids(model)",
      "source": "core/push_clearance.py",
      "line": 2996,
      "id": 597
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_push_contact_geom_ids",
      "meaning": "Return collision geoms permitted to touch the blocker during a push.",
      "detail": "_push_contact_geom_ids(model)",
      "source": "core/push_clearance.py",
      "line": 3005,
      "id": 598
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_robot_geom_ids",
      "meaning": "Return collision geoms that belong to the robot body tree.",
      "detail": "_robot_geom_ids(model)",
      "source": "core/push_clearance.py",
      "line": 3016,
      "id": 599
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_push_guard_geom_ids",
      "meaning": "Return target and clutter geoms guarded during local-clear motion.",
      "detail": "_push_guard_geom_ids(model)",
      "source": "core/push_clearance.py",
      "line": 3032,
      "id": 600
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_label",
      "meaning": "按名称直接表示：label",
      "detail": "_label(model, geom_id: int)",
      "source": "core/push_clearance.py",
      "line": 3042,
      "id": 601
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "guarded_robot_contacts",
      "meaning": "Report hard robot contacts with guarded observed-object geoms.",
      "detail": "guarded_robot_contacts(model, data, guard_geom_ids: set[int] | list[int], allowed_geom_ids: set[int] | list[int] | None=None, tolerated_geom_ids: set[int] | list[int] | None=None, max_tolerated_penetration: float=0.0, max_distance: float | None=None, allowed_robot_geom_ids: set[int] | list[int] | None=None, tolerated_robot_geom_ids: set[int] | list[int] | None=None)",
      "source": "core/push_clearance.py",
      "line": 3048,
      "id": 602
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "felt_force",
      "meaning": "按名称直接表示：felt、force",
      "detail": "felt_force(mujoco, model, data, blocker_geom_id: int)",
      "source": "core/push_clearance.py",
      "line": 3106,
      "id": 603
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "motor_effort_proxy",
      "meaning": "Return robot-observable actuator effort proxies for push feedback.",
      "detail": "motor_effort_proxy(data, arm_dofs: int=5)",
      "source": "core/push_clearance.py",
      "line": 3120,
      "id": 604
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "joint_tracking_error",
      "meaning": "Return L2 and max absolute position-control errors for arm joints.",
      "detail": "joint_tracking_error(data, arm_dofs: int=5)",
      "source": "core/push_clearance.py",
      "line": 3132,
      "id": 605
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "terminal_push_advance_cap",
      "meaning": "Return a smooth command-step cap for the final push segment.",
      "detail": "terminal_push_advance_cap(remaining: float, taper_distance: float, start_advance: float, minimum_advance: float)",
      "source": "core/push_clearance.py",
      "line": 3139,
      "id": 606
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "terminal_effort_envelope",
      "meaning": "Decrease allowable effort from sliding level to just below friction.",
      "detail": "terminal_effort_envelope(sliding_effort: float, remaining: float, taper_distance: float, terminal_ratio: float)",
      "source": "core/push_clearance.py",
      "line": 3156,
      "id": 607
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_step_with_viewer",
      "meaning": "按名称直接表示：step、with、viewer",
      "detail": "_step_with_viewer(mujoco, model, data, viewer=None, overlay=None, telemetry: PushExecutionTelemetry | None=None, phase: str='path')",
      "source": "core/push_clearance.py",
      "line": 3257,
      "id": 608
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "run_joint_path",
      "meaning": "按名称直接表示：运行、关节、路径",
      "detail": "run_joint_path(mujoco, model, data, waypoints: list[np.ndarray], blocker_geom_id: int, hold: int=60, track_force: bool=False, step_size: float=0.005, guard_geom_ids: set[int] | list[int] | None=None, allowed_contact_geom_ids: set[int] | list[int] | None=None, tolerated_contact_geom_ids: set[int] | list[int] | None=None, max_tolerated_penetration: float=0.0, allowed_robot_contact_geom_ids: set[int] | list[int] | None=None, tolerated_robot_contact_geom_ids: set[int] | list[int] | None=None, stop_direction: np.ndarray | None=None, stop_projection: float | None=None, stop_site_name: str='gripperframe', initial_advance: float=1.0, min_advance: float | None=None, max_advance: float=1.0, contact_advance: float | None=None, force_abort_threshold: float | None=None, effort_feedback: bool=False, contact_projection: float | None=None, motion_confirmation_distance: float | None=None, terminal_force_taper: bool=False, settle_tracking_max: float | None=None, settle_samples: int=1, phase: str='path', viewer=None, overlay=None, telemetry: PushExecutionTelemetry | None=None)",
      "source": "core/push_clearance.py",
      "line": 3272,
      "id": 609
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "execute_push_plan",
      "meaning": "Execute one guarded push and return planning plus measured audit data.",
      "detail": "execute_push_plan(mujoco, model, data, plan: PushPlan, blocker_geom_id: int, viewer=None, overlay=None, telemetry_callback=None)",
      "source": "core/push_clearance.py",
      "line": 3655,
      "id": 610
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "AdjacentPushGroup.members",
      "meaning": "按名称直接表示：members",
      "detail": "members(self)",
      "source": "core/push_clearance.py",
      "line": 86,
      "id": 611
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "AdjacentPushGroup.names",
      "meaning": "按名称直接表示：names",
      "detail": "names(self)",
      "source": "core/push_clearance.py",
      "line": 90,
      "id": 612
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "PushExecutionTelemetry.__post_init__",
      "meaning": "按名称直接表示：post、init",
      "detail": "__post_init__(self)",
      "source": "core/push_clearance.py",
      "line": 154,
      "id": 613
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "PushExecutionTelemetry.begin_phase",
      "meaning": "按名称直接表示：begin、phase",
      "detail": "begin_phase(self, phase: str)",
      "source": "core/push_clearance.py",
      "line": 166,
      "id": 614
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "PushExecutionTelemetry._pad_projection",
      "meaning": "按名称直接表示：pad、projection",
      "detail": "_pad_projection(self)",
      "source": "core/push_clearance.py",
      "line": 173,
      "id": 615
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "PushExecutionTelemetry.metrics",
      "meaning": "按名称直接表示：metrics",
      "detail": "metrics(self)",
      "source": "core/push_clearance.py",
      "line": 177,
      "id": 616
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "PushExecutionTelemetry.observe",
      "meaning": "按名称直接表示：observe",
      "detail": "observe(self, mujoco, phase: str)",
      "source": "core/push_clearance.py",
      "line": 190,
      "id": 617
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "PushExecutionTelemetry.set_outcome",
      "meaning": "按名称直接表示：设置、outcome",
      "detail": "set_outcome(self, result: dict[str, object])",
      "source": "core/push_clearance.py",
      "line": 199,
      "id": 618
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "PushExecutionTelemetry.status_lines",
      "meaning": "按名称直接表示：status、lines",
      "detail": "status_lines(self)",
      "source": "core/push_clearance.py",
      "line": 204,
      "id": 619
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "PushExecutionTelemetry.overlay",
      "meaning": "按名称直接表示：overlay",
      "detail": "overlay(self)",
      "source": "core/push_clearance.py",
      "line": 220,
      "id": 620
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "PushExecutionTelemetry.summary",
      "meaning": "按名称直接表示：summary",
      "detail": "summary(self)",
      "source": "core/push_clearance.py",
      "line": 227,
      "id": 621
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "EffortMotionObserver.in_contact_zone",
      "meaning": "按名称直接表示：in、接触、zone",
      "detail": "in_contact_zone(self, projection: float)",
      "source": "core/push_clearance.py",
      "line": 3198,
      "id": 622
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "EffortMotionObserver.update",
      "meaning": "按名称直接表示：更新",
      "detail": "update(self, projection: float, effort_max: float)",
      "source": "core/push_clearance.py",
      "line": 3201,
      "id": 623
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "EffortMotionObserver.sliding_effort_estimate",
      "meaning": "Estimate the effort needed to sustain sliding from robot signals.",
      "detail": "sliding_effort_estimate(self, current_effort: float | None=None)",
      "source": "core/push_clearance.py",
      "line": 3245,
      "id": 624
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "plan_local_clear_push.note_rejection",
      "meaning": "累计每条候选边的拒绝原因，避免最后一次失败覆盖真实瓶颈。",
      "detail": "note_rejection(edge: str, reason: str)",
      "source": "core/push_clearance.py",
      "line": 1955,
      "id": 625
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "plan_target_reveal_push.reject",
      "meaning": "按名称直接表示：reject",
      "detail": "reject(edge: str, reason: str)",
      "source": "core/push_clearance.py",
      "line": 2606,
      "id": 626
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "run_joint_path.terminal_release",
      "meaning": "Relax position-control effort at the endpoint without object truth.",
      "detail": "terminal_release(stop_reason: str)",
      "source": "core/push_clearance.py",
      "line": 3337,
      "id": 627
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PLAT_TOP",
      "meaning": "按名称直接表示：PLAT、TOP",
      "detail": "cfg.PLAT_TOP",
      "source": "core/rgbd_perception.py",
      "line": 14,
      "id": 628
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "RGBD_WIDTH",
      "meaning": "按名称直接表示：RGB-D、WIDTH",
      "detail": "cfg.RGBD_WIDTH",
      "source": "core/rgbd_perception.py",
      "line": 15,
      "id": 629
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "RGBD_HEIGHT",
      "meaning": "按名称直接表示：RGB-D、HEIGHT",
      "detail": "cfg.RGBD_HEIGHT",
      "source": "core/rgbd_perception.py",
      "line": 16,
      "id": 630
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "camera_points",
      "meaning": "按名称直接表示：相机、点",
      "detail": "camera_points(mujoco, model, data, rgb: np.ndarray, depth: np.ndarray, camera_name: str)",
      "source": "core/rgbd_perception.py",
      "line": 19,
      "id": 631
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "camera_frustum_world",
      "meaning": "按名称直接表示：相机、视锥、世界坐标",
      "detail": "camera_frustum_world(mujoco, model, data, camera_name: str='wrist_cam', width: int=RGBD_WIDTH, height: int=RGBD_HEIGHT, far: float=cfg.FRUSTUM_FAR)",
      "source": "core/rgbd_perception.py",
      "line": 34,
      "id": 632
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "render_wrist_rgbd",
      "meaning": "按名称直接表示：渲染、wrist、RGB-D",
      "detail": "render_wrist_rgbd(mujoco, model, data, camera_name: str='wrist_cam', width: int=RGBD_WIDTH, height: int=RGBD_HEIGHT)",
      "source": "core/rgbd_perception.py",
      "line": 63,
      "id": 633
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "magenta_target_mask",
      "meaning": "按名称直接表示：magenta、目标、掩码",
      "detail": "magenta_target_mask(rgb: np.ndarray)",
      "source": "core/rgbd_perception.py",
      "line": 87,
      "id": 634
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "rgbd_target_point_cloud",
      "meaning": "按名称直接表示：RGB-D、目标、点、点云",
      "detail": "rgbd_target_point_cloud(mujoco, model, data, camera_name: str='wrist_cam', width: int=RGBD_WIDTH, height: int=RGBD_HEIGHT, min_z: float=PLAT_TOP - 0.01)",
      "source": "core/rgbd_perception.py",
      "line": 94,
      "id": 635
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "rgbd_target_point_cloud_multiview",
      "meaning": "按名称直接表示：RGB-D、目标、点、点云、multiview",
      "detail": "rgbd_target_point_cloud_multiview(mujoco, model, data, qposes: list[tuple[str, np.ndarray]] | None=None, camera_name: str='wrist_cam', width: int=RGBD_WIDTH, height: int=RGBD_HEIGHT, min_z: float=PLAT_TOP - 0.01)",
      "source": "core/rgbd_perception.py",
      "line": 123,
      "id": 636
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "rgbd_scene_point_cloud",
      "meaning": "按名称直接表示：RGB-D、场景、点、点云",
      "detail": "rgbd_scene_point_cloud(mujoco, model, data, camera_name: str='wrist_cam', width: int=RGBD_WIDTH, height: int=RGBD_HEIGHT, min_z: float=PLAT_TOP - 0.01)",
      "source": "core/rgbd_perception.py",
      "line": 182,
      "id": 637
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "save_perception_preview",
      "meaning": "按名称直接表示：保存、perception、preview",
      "detail": "save_perception_preview(path: Path, rgb: np.ndarray, mask: np.ndarray, points: np.ndarray)",
      "source": "core/rgbd_perception.py",
      "line": 197,
      "id": 638
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "HOME",
      "meaning": "按名称直接表示：HOME",
      "detail": "np.array(cfg.HOME, dtype=float)",
      "source": "core/robot_observation.py",
      "line": 10,
      "id": 639
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "OBSERVATION_OFFSETS",
      "meaning": "按名称直接表示：OBSERVATION、OFFSETS",
      "detail": "{name: np.array(offset, dtype=float) for name, offset in cfg.OBSERVATION_OFFSETS.items()}",
      "source": "core/robot_observation.py",
      "line": 11,
      "id": 640
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ENVIRONMENT_OBSERVATION_OFFSETS",
      "meaning": "按名称直接表示：ENVIRONMENT、OBSERVATION、OFFSETS",
      "detail": "{name: np.array(offset, dtype=float) for name, offset in cfg.ENVIRONMENT_OBSERVATION_OFFSETS.items()}",
      "source": "core/robot_observation.py",
      "line": 15,
      "id": 641
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ENVIRONMENT_SUPPLEMENTAL_OFFSETS",
      "meaning": "按名称直接表示：ENVIRONMENT、SUPPLEMENTAL、OFFSETS",
      "detail": "{name: np.array(offset, dtype=float) for name, offset in cfg.ENVIRONMENT_SUPPLEMENTAL_OFFSETS.items()}",
      "source": "core/robot_observation.py",
      "line": 19,
      "id": 642
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "set_home_and_settle",
      "meaning": "Put the wrist camera in the nominal observation pose.",
      "detail": "set_home_and_settle(mujoco, model, data, steps: int=300)",
      "source": "core/robot_observation.py",
      "line": 25,
      "id": 643
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_offset_qposes",
      "meaning": "将相对 ``HOME`` 的具名偏移转换为经关节限位裁剪的",
      "detail": "_offset_qposes(model, offsets: dict[str, np.ndarray], names: list[str] | None=None)",
      "source": "core/robot_observation.py",
      "line": 40,
      "id": 644
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "observation_qposes",
      "meaning": "返回常规的目标导向启动扫描位姿。",
      "detail": "observation_qposes(model, names: list[str] | None=None)",
      "source": "core/robot_observation.py",
      "line": 70,
      "id": 645
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "environment_qposes",
      "meaning": "返回广角环境普查候选位姿；``supplemental=True`` 时返回",
      "detail": "environment_qposes(model, *, supplemental: bool=False)",
      "source": "core/robot_observation.py",
      "line": 79,
      "id": 646
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "PLAT_TOP",
      "meaning": "按名称直接表示：PLAT、TOP",
      "detail": "cfg.PLAT_TOP",
      "source": "core/shape_scene.py",
      "line": 12,
      "id": 647
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SOFT_GRIP_MARGIN",
      "meaning": "按名称直接表示：SOFT、GRIP、MARGIN",
      "detail": "0.0006",
      "source": "core/shape_scene.py",
      "line": 13,
      "id": 648
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SOFT_GRIP_GAP",
      "meaning": "按名称直接表示：SOFT、GRIP、GAP",
      "detail": "0.0001",
      "source": "core/shape_scene.py",
      "line": 14,
      "id": 649
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SOFT_GRIP_SOLREF",
      "meaning": "按名称直接表示：SOFT、GRIP、SOLREF",
      "detail": "'0.006 1'",
      "source": "core/shape_scene.py",
      "line": 15,
      "id": 650
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SOFT_GRIP_SOLIMP",
      "meaning": "按名称直接表示：SOFT、GRIP、SOLIMP",
      "detail": "'0.94 0.995 0.0005'",
      "source": "core/shape_scene.py",
      "line": 16,
      "id": 651
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SHAPES",
      "meaning": "按名称直接表示：SHAPES",
      "detail": "{'box': {'type': 'box', 'size': '0.012 0.012 0.0125', 'half_z': 0.0125}, 'wide_box': {'type': 'box', 'size': '0.020 0.014 0.010', 'half_z': 0.01}, 'tall_box': {'type': 'box', 's...",
      "source": "core/shape_scene.py",
      "line": 18,
      "id": 652
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_target_part_specs",
      "meaning": "按名称直接表示：目标、part、specs",
      "detail": "_target_part_specs(spec: dict[str, object])",
      "source": "core/shape_scene.py",
      "line": 37,
      "id": 653
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "make_shape_xml",
      "meaning": "按名称直接表示：创建、形状、xml",
      "detail": "make_shape_xml(shape_name: str, spec: dict[str, object], out_dir: Path, soft_grip_contact: bool=False, base_xml: Path=DEFAULT_XML)",
      "source": "core/shape_scene.py",
      "line": 50,
      "id": 654
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "main",
      "meaning": "Forward the operator's arguments through the single workflow seam.",
      "detail": "main()",
      "source": "main.py",
      "line": 23,
      "id": 655
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--case",
      "meaning": "按名称直接表示：case",
      "detail": "default='single_cube'; choices=sorted(CASES)",
      "source": "workflow.py",
      "line": 86,
      "id": 656
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--xml",
      "meaning": "Direct MJCF scene path. Overrides --case.",
      "detail": "type=Path",
      "source": "workflow.py",
      "line": 87,
      "id": 657
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--model-dir",
      "meaning": "按名称直接表示：model、dir",
      "detail": "default=SCENES_DIR / 'model'; type=Path",
      "source": "workflow.py",
      "line": 88,
      "id": 658
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--randomize-scene",
      "meaning": "Generate a reproducible geometry variation for the selected case. This affects environment generation only and is not a policy observation.",
      "detail": "action='store_true'",
      "source": "workflow.py",
      "line": 89,
      "id": 659
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--scene-seed",
      "meaning": "Environment seed used with --randomize-scene; defaults to --seed.",
      "detail": "type=int",
      "source": "workflow.py",
      "line": 97,
      "id": 660
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--generated-scene-dir",
      "meaning": "Output directory for randomized MJCF and offline scene metadata.",
      "detail": "default=ROOT_07 / 'results' / 'generated_scenes'; type=Path",
      "source": "workflow.py",
      "line": 102,
      "id": 661
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--thinkgrasp-root",
      "meaning": "按名称直接表示：thinkgrasp、root",
      "detail": "default=Path(os.environ.get('THINKGRASP_ROOT', bridge.DEFAULT_THINKGRASP_ROOT)); type=Path",
      "source": "workflow.py",
      "line": 108,
      "id": 662
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--seed",
      "meaning": "按名称直接表示：seed",
      "detail": "type=int",
      "source": "workflow.py",
      "line": 109,
      "id": 663
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--perception",
      "meaning": "按名称直接表示：perception",
      "detail": "default=cfg.PERCEPTION_MODE; choices=('rgbd', 'privileged')",
      "source": "workflow.py",
      "line": 110,
      "id": 664
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--observation-mode",
      "meaning": "按名称直接表示：observation、mode",
      "detail": "default=cfg.OBSERVATION_MODE; choices=('active', 'single')",
      "source": "workflow.py",
      "line": 111,
      "id": 665
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--min-target-points",
      "meaning": "按名称直接表示：min、目标、点",
      "detail": "default=cfg.MIN_TARGET_POINTS; type=int",
      "source": "workflow.py",
      "line": 112,
      "id": 666
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--points-per-geom",
      "meaning": "按名称直接表示：点、per、geom",
      "detail": "default=2000; type=int",
      "source": "workflow.py",
      "line": 113,
      "id": 667
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--search-candidates",
      "meaning": "按名称直接表示：搜索、candidates",
      "detail": "default=cfg.SEARCH_CANDIDATES; type=int",
      "source": "workflow.py",
      "line": 114,
      "id": 668
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--disable-target-completion",
      "meaning": "Disable symmetric target-cloud completion for planning. When enabled, GraspNet still receives visible points, but avoidance and pushing use completed points.",
      "detail": "default=cfg.TARGET_SYMMETRIC_COMPLETION_ENABLED; action='store_false'; dest='target_completion'",
      "source": "workflow.py",
      "line": 115,
      "id": 669
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--active-view-planning",
      "meaning": "Enable observation-limited next-best-view scans before grasping or clearing.",
      "detail": "default=cfg.ACTIVE_VIEW_PLANNING_ENABLED; action='store_true'; dest='active_view_planning'",
      "source": "workflow.py",
      "line": 125,
      "id": 670
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--disable-active-view-planning",
      "meaning": "Disable dynamic next-best-view scans and use only the bootstrap observation poses.",
      "detail": "action='store_false'; dest='active_view_planning'",
      "source": "workflow.py",
      "line": 132,
      "id": 671
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--max-active-views",
      "meaning": "按名称直接表示：max、主动、views",
      "detail": "default=cfg.ACTIVE_VIEW_MAX_VIEWS; type=int",
      "source": "workflow.py",
      "line": 138,
      "id": 672
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--min-view-gain",
      "meaning": "按名称直接表示：min、视角、gain",
      "detail": "default=cfg.ACTIVE_VIEW_MIN_GAIN; type=float",
      "source": "workflow.py",
      "line": 139,
      "id": 673
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--max-unknown-surface-ratio",
      "meaning": "按名称直接表示：max、unknown、表面、ratio",
      "detail": "default=cfg.ACTIVE_VIEW_MAX_UNKNOWN_SURFACE_RATIO; type=float",
      "source": "workflow.py",
      "line": 140,
      "id": 674
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--active-view-debug-dir",
      "meaning": "Optional directory for next-best-view uncertainty and candidate JSON records.",
      "detail": "type=Path",
      "source": "workflow.py",
      "line": 141,
      "id": 675
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--selection-mode",
      "meaning": "Candidate selection policy. geometric uses only scanned point clouds/AABBs; physical uses MuJoCo clone probes and is an oracle upper bound.",
      "detail": "default='geometric'; choices=('physical', 'geometric', 'ik')",
      "source": "workflow.py",
      "line": 146,
      "id": 676
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--rank-candidates",
      "meaning": "按名称直接表示：排序、candidates",
      "detail": "default=cfg.RANK_CANDIDATES_BY_STABILITY; action='store_true'",
      "source": "workflow.py",
      "line": 155,
      "id": 677
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--no-rank-candidates",
      "meaning": "按名称直接表示：no、排序、candidates",
      "detail": "action='store_false'; dest='rank_candidates'",
      "source": "workflow.py",
      "line": 156,
      "id": 678
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--observe-steps",
      "meaning": "按名称直接表示：observe、steps",
      "detail": "default=cfg.OBSERVE_STEPS; type=int",
      "source": "workflow.py",
      "line": 157,
      "id": 679
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--hold-seconds",
      "meaning": "按名称直接表示：hold、seconds",
      "detail": "default=cfg.HOLD_SECONDS; type=float",
      "source": "workflow.py",
      "line": 158,
      "id": 680
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--enhanced-gui",
      "meaning": "按名称直接表示：enhanced、gui",
      "detail": "default=True; action='store_true'",
      "source": "workflow.py",
      "line": 159,
      "id": 681
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--basic-gui",
      "meaning": "按名称直接表示：basic、gui",
      "detail": "action='store_false'; dest='enhanced_gui'",
      "source": "workflow.py",
      "line": 160,
      "id": 682
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--show-collision",
      "meaning": "按名称直接表示：show、collision",
      "detail": "action='store_true'",
      "source": "workflow.py",
      "line": 161,
      "id": 683
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--latch-grasp",
      "meaning": "按名称直接表示：latch、抓取",
      "detail": "action='store_true'",
      "source": "workflow.py",
      "line": 162,
      "id": 684
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--no-gui",
      "meaning": "按名称直接表示：no、gui",
      "detail": "action='store_true'",
      "source": "workflow.py",
      "line": 163,
      "id": 685
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--record-path",
      "meaning": "Optional .gif or .mp4 path. In --no-gui mode this records the offscreen run instead of opening a viewer.",
      "detail": "type=Path",
      "source": "workflow.py",
      "line": 164,
      "id": 686
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--result-json",
      "meaning": "Optional offline audit JSON containing per-attempt contacts and clutter motion. MuJoCo position truth is written only after execution and is never used for planning.",
      "detail": "type=Path",
      "source": "workflow.py",
      "line": 169,
      "id": 687
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--record-every",
      "meaning": "Capture one video frame every N simulation sync steps.",
      "detail": "default=24; type=int",
      "source": "workflow.py",
      "line": 177,
      "id": 688
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--record-width",
      "meaning": "Offscreen recording width.",
      "detail": "default=640; type=int",
      "source": "workflow.py",
      "line": 180,
      "id": 689
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--record-height",
      "meaning": "Offscreen recording height.",
      "detail": "default=480; type=int",
      "source": "workflow.py",
      "line": 181,
      "id": 690
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--max-easy-pushes",
      "meaning": "Compatibility alias for the maximum number of scene-clearing actions.",
      "detail": "default=3; type=int",
      "source": "workflow.py",
      "line": 182,
      "id": 691
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--max-scene-actions",
      "meaning": "Maximum total local pushes plus blocker relocations before stopping.",
      "detail": "default=3; type=int",
      "source": "workflow.py",
      "line": 188,
      "id": 692
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--max-grasp-attempts",
      "meaning": "Maximum distinct real grasp candidates per episode.",
      "detail": "default=3; type=int",
      "source": "workflow.py",
      "line": 194,
      "id": 693
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--max-postclose-failures",
      "meaning": "Maximum failed attempts that reached gripper close.",
      "detail": "default=2; type=int",
      "source": "workflow.py",
      "line": 195,
      "id": 694
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--disable-easy-clear",
      "meaning": "Disable local clutter clearing after all grasp candidates are blocked.",
      "detail": "action='store_true'",
      "source": "workflow.py",
      "line": 196,
      "id": 695
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--enable-edge-clear-fallback",
      "meaning": "Experimental high-disturbance fallback: after every short local push is blocked, allow a strict platform-edge push that still avoids target and other clutter. Disabled by defau...",
      "detail": "action='store_true'",
      "source": "workflow.py",
      "line": 201,
      "id": 696
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--blocker-axis-weight",
      "meaning": "Soft ranking penalty for closing the gripper along the target-to-blocker direction.",
      "detail": "default=0.08; type=float",
      "source": "workflow.py",
      "line": 210,
      "id": 697
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--blocker-axis-hard-threshold",
      "meaning": "Quick-reject candidates whose jaw axis is almost parallel to a nearby blocker direction.",
      "detail": "default=0.92; type=float",
      "source": "workflow.py",
      "line": 216,
      "id": 698
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--max-geometric-pre-err",
      "meaning": "Reject geometric candidates whose pregrasp IK position error is larger than this. This uses only robot kinematics, not simulator object truth.",
      "detail": "default=cfg.GEOMETRIC_PREGRASP_MAX_ERR; type=float",
      "source": "workflow.py",
      "line": 222,
      "id": 699
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--max-geometric-grasp-err",
      "meaning": "Reject geometric candidates whose grasp IK position error is larger than this. This uses only robot kinematics, not simulator object truth.",
      "detail": "default=cfg.GEOMETRIC_GRASP_MAX_ERR; type=float",
      "source": "workflow.py",
      "line": 231,
      "id": 700
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--max-geometric-fallback-pre-err",
      "meaning": "Deprecated compatibility alias. Fallback and GraspNet candidates now use the same reality-oriented pregrasp IK limit.",
      "detail": "default=cfg.GEOMETRIC_PREGRASP_MAX_ERR; type=float",
      "source": "workflow.py",
      "line": 240,
      "id": 701
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--disable-geometric-axis-fallback",
      "meaning": "Disable observed-cloud x/y side-grasp fallback candidates. The fallback uses only target point clouds and robot IK, not object truth.",
      "detail": "default=True; action='store_false'; dest='geometric_axis_fallback'",
      "source": "workflow.py",
      "line": 249,
      "id": 702
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--no-opposite-jaw-probe",
      "meaning": "Disable retrying the opposite jaw direction for blocker-aware candidates.",
      "detail": "default=True; action='store_false'; dest='opposite_jaw_probe'",
      "source": "workflow.py",
      "line": 259,
      "id": 703
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--side-grasp-gap-candidates",
      "meaning": "Comma-separated extra GRASP_GAP values for easy-task side-grasp probes. The primary --grasp-gap is always tried first.",
      "detail": "default='0.006,0.004,0.002'",
      "source": "workflow.py",
      "line": 266,
      "id": 704
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--side-grasp-z-bias-candidates",
      "meaning": "Comma-separated extra GRASP_Z_BIAS values for easy-task side-grasp probes. The primary --grasp-z-bias is always tried first.",
      "detail": "default='-0.006,0.000'",
      "source": "workflow.py",
      "line": 274,
      "id": 705
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--allow-non-target-contact",
      "meaning": "Allow gripper contact with clutter during close/lift. Disabled by default for benchmark scoring.",
      "detail": "action='store_true'",
      "source": "workflow.py",
      "line": 282,
      "id": 706
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--non-target-contact-tolerance",
      "meaning": "Allow shallow robot-vs-clutter contact up to this penetration depth in meters. Target pre-close contact remains forbidden; clutter motion limits still apply.",
      "detail": "default=0.0015; type=float",
      "source": "workflow.py",
      "line": 287,
      "id": 707
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--max-non-target-lift",
      "meaning": "Reject a grasp if any clutter body rises more than this many meters.",
      "detail": "default=0.015; type=float",
      "source": "workflow.py",
      "line": 296,
      "id": 708
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--max-non-target-displacement",
      "meaning": "Reject a grasp if any clutter body moves farther than this many meters.",
      "detail": "default=0.025; type=float",
      "source": "workflow.py",
      "line": 302,
      "id": 709
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--max-observed-target-shift",
      "meaning": "Observed target-cloud center shift that is considered suspicious after local clear. A larger shift is allowed when the old and new target AABBs still overlap, because clearing ...",
      "detail": "default=0.012; type=float",
      "source": "workflow.py",
      "line": 308,
      "id": 710
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--min-observed-target-overlap",
      "meaning": "Minimum XY AABB overlap ratio between target scans before and after local clear when center shift exceeds --max-observed-target-shift.",
      "detail": "default=0.2; type=float",
      "source": "workflow.py",
      "line": 319,
      "id": 711
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--gfc",
      "meaning": "按名称直接表示：gfc",
      "detail": "default=eval_shapes.GFC; type=float",
      "source": "workflow.py",
      "line": 328,
      "id": 712
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--grip-open",
      "meaning": "按名称直接表示：grip、open",
      "detail": "default=eval_shapes.GRIP_OPEN; type=float",
      "source": "workflow.py",
      "line": 329,
      "id": 713
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--close-steps",
      "meaning": "按名称直接表示：close、steps",
      "detail": "default=eval_shapes.CLOSE_STEPS; type=int",
      "source": "workflow.py",
      "line": 330,
      "id": 714
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--grasp-gap",
      "meaning": "按名称直接表示：抓取、gap",
      "detail": "default=eval_shapes.GRASP_GAP; type=float",
      "source": "workflow.py",
      "line": 331,
      "id": 715
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--grasp-z-bias",
      "meaning": "按名称直接表示：抓取、z、bias",
      "detail": "default=eval_shapes.GRASP_Z_BIAS; type=float",
      "source": "workflow.py",
      "line": 332,
      "id": 716
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--move-step",
      "meaning": "按名称直接表示：move、step",
      "detail": "default=eval_shapes.MOVE_STEP; type=float",
      "source": "workflow.py",
      "line": 333,
      "id": 717
    },
    {
      "kind": "cli",
      "scope": "运行时",
      "name": "--lift-step",
      "meaning": "按名称直接表示：lift、step",
      "detail": "default=eval_shapes.LIFT_STEP; type=float",
      "source": "workflow.py",
      "line": 334,
      "id": 718
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "ROOT_07",
      "meaning": "按名称直接表示：ROOT、07",
      "detail": "Path(__file__).resolve().parent",
      "source": "workflow.py",
      "line": 46,
      "id": 719
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "CORE_DIR",
      "meaning": "按名称直接表示：CORE、DIR",
      "detail": "ROOT_07 / 'core'",
      "source": "workflow.py",
      "line": 47,
      "id": 720
    },
    {
      "kind": "constant",
      "scope": "运行时",
      "name": "SCENES_DIR",
      "meaning": "按名称直接表示：SCENES、DIR",
      "detail": "ROOT_07 / 'scenes'",
      "source": "workflow.py",
      "line": 48,
      "id": 721
    },
    {
      "kind": "class",
      "scope": "运行时",
      "name": "TemporaryGraspParams",
      "meaning": "在一次候选尝试期间临时覆盖核心夹取参数，并在退出上下文时恢复，",
      "detail": "class TemporaryGraspParams",
      "source": "workflow.py",
      "line": 434,
      "id": 722
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "make_parser",
      "meaning": "创建工作流命令行接口，集中定义场景、感知、清障、抓取、录制和",
      "detail": "make_parser()",
      "source": "workflow.py",
      "line": 70,
      "id": 723
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "parse_gap_candidates",
      "meaning": "解析侧向夹取间隙候选，并始终把操作者指定的默认间隙放在首位。",
      "detail": "parse_gap_candidates(args: argparse.Namespace)",
      "source": "workflow.py",
      "line": 338,
      "id": 724
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "parse_z_bias_candidates",
      "meaning": "解析侧向夹取高度偏置候选，并保留运行时默认值为首选。",
      "detail": "parse_z_bias_candidates(args: argparse.Namespace)",
      "source": "workflow.py",
      "line": 372,
      "id": 725
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "parse_grasp_probe_params",
      "meaning": "组合紧凑的 ``(夹取间隙, 高度偏置)`` 回退参数，避免无意义的完整",
      "detail": "parse_grasp_probe_params(args: argparse.Namespace)",
      "source": "workflow.py",
      "line": 403,
      "id": 726
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "resolve_scene_xml",
      "meaning": "解析自定义 XML，或根据场景名和可选随机种子生成本次 MJCF。",
      "detail": "resolve_scene_xml(args: argparse.Namespace)",
      "source": "workflow.py",
      "line": 483,
      "id": 727
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "load_scene",
      "meaning": "加载一个任务场景，将机器人设置到 HOME，并等待物理状态稳定。",
      "detail": "load_scene(mujoco, xml_path: Path)",
      "source": "workflow.py",
      "line": 525,
      "id": 728
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "clutter_geom_ids",
      "meaning": "查找所有 ``clutter_*`` 非目标几何体 ID，供接触守卫和审计使用。",
      "detail": "clutter_geom_ids(model)",
      "source": "workflow.py",
      "line": 551,
      "id": 729
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "clutter_body_positions",
      "meaning": "快照记录所有非目标物体的位置，用于执行后判断是否被意外移动。",
      "detail": "clutter_body_positions(model, data)",
      "source": "workflow.py",
      "line": 568,
      "id": 730
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "_json_safe",
      "meaning": "递归把 NumPy 标量、数组和 ``Path`` 转为 JSON 可序列化值。",
      "detail": "_json_safe(value)",
      "source": "workflow.py",
      "line": 590,
      "id": 731
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "record_timing",
      "meaning": "使用单调墙钟记录一个工作流阶段的耗时，同时输出稳定日志并",
      "detail": "record_timing(records: list[dict[str, object]], stage: str, started_at: float, episode_started_at: float, **metadata: object)",
      "source": "workflow.py",
      "line": 615,
      "id": 732
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "episode_safety_summary",
      "meaning": "汇总整段 episode 内所有真实夹取尝试造成的非目标接触与运动，避免",
      "detail": "episode_safety_summary(attempts: list[dict[str, object]])",
      "source": "workflow.py",
      "line": 662,
      "id": 733
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "observed_target_summary",
      "meaning": "仅从最新目标点云计算点数、AABB 和中心，不读取目标真值位姿。",
      "detail": "observed_target_summary(scan: dict[str, object])",
      "source": "workflow.py",
      "line": 709,
      "id": 734
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "occluded_space_search_state",
      "meaning": "区分“已看到少量目标点”和“遮挡物后方空间已探索”。",
      "detail": "occluded_space_search_state(scan: dict[str, object], args: argparse.Namespace)",
      "source": "workflow.py",
      "line": 738,
      "id": 735
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "observed_target_change",
      "meaning": "仅利用清障前后的重扫点云判断目标是否仍然兼容，防止清障时意外",
      "detail": "observed_target_change(before: dict[str, object], after: dict[str, object], args: argparse.Namespace)",
      "source": "workflow.py",
      "line": 815,
      "id": 736
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "can_reactive_clear",
      "meaning": "根据失败原因与剩余动作预算，判断是否应从夹取失败转入局部清障。",
      "detail": "can_reactive_clear(info: dict[str, object], args: argparse.Namespace, push_count: int)",
      "source": "workflow.py",
      "line": 879,
      "id": 737
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "candidate_signature",
      "meaning": "用抓取中心和归一化夹爪轴构造候选签名，避免重复执行相似失败姿态。",
      "detail": "candidate_signature(choice)",
      "source": "workflow.py",
      "line": 912,
      "id": 738
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "candidate_matches_failed",
      "meaning": "若候选中心距离不超过 15 mm 且夹爪方向差不超过 15 度，则视为",
      "detail": "candidate_matches_failed(choice, failed: list[tuple[np.ndarray, np.ndarray]])",
      "source": "workflow.py",
      "line": 930,
      "id": 739
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "live_scene_overlay",
      "meaning": "创建实时扫描叠加层回调，每次绘制时读取最新融合点云与相机视锥。",
      "detail": "live_scene_overlay(mujoco, model, data, points_getter, stage: str)",
      "source": "workflow.py",
      "line": 953,
      "id": 740
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "perceive_easy_scene",
      "meaning": "执行初始视角与动态主动补扫，融合目标和障碍点云，并构建规划占用",
      "detail": "perceive_easy_scene(mujoco, model, data, args: argparse.Namespace, viewer=None)",
      "source": "workflow.py",
      "line": 981,
      "id": 741
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "robot_clutter_contacts_from_info",
      "meaning": "从一次抓取执行结果中提取机器人与非目标障碍的接触记录。",
      "detail": "robot_clutter_contacts_from_info(info: dict[str, object])",
      "source": "workflow.py",
      "line": 1656,
      "id": 742
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "contact_penetration",
      "meaning": "从接触标签中解析正值穿透深度。",
      "detail": "contact_penetration(label: str)",
      "source": "workflow.py",
      "line": 1680,
      "id": 743
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "severe_robot_clutter_contacts",
      "meaning": "保留穿透深度超过允许轻微碰触阈值的机器人-障碍接触。",
      "detail": "severe_robot_clutter_contacts(contacts: list[str], tolerance: float)",
      "source": "workflow.py",
      "line": 1703,
      "id": 744
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "clutter_motion_failures",
      "meaning": "比较抓取前后的位置快照，报告被过度带动的非目标物体。",
      "detail": "clutter_motion_failures(before: dict[str, np.ndarray], after: dict[str, np.ndarray], max_lift: float, max_displacement: float)",
      "source": "workflow.py",
      "line": 1722,
      "id": 745
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "apply_easy_task_constraints",
      "meaning": "对原始抓取结果应用 easy-task 安全约束，拒绝与非目标障碍",
      "detail": "apply_easy_task_constraints(model, data, ok: bool, info: dict[str, object], clutter_before: dict[str, np.ndarray], args: argparse.Namespace)",
      "source": "workflow.py",
      "line": 1763,
      "id": 746
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "choice_clutter_conflict",
      "meaning": "使用观测占用快速估计候选夹爪闭合通道是否穿过非目标物体。",
      "detail": "choice_clutter_conflict(choice, target_points: np.ndarray, clutter: list[object])",
      "source": "workflow.py",
      "line": 1816,
      "id": 747
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "blocker_axis_penalty",
      "meaning": "计算候选夹爪的闭合轴是否指向某个可见障碍，用于偏好对",
      "detail": "blocker_axis_penalty(choice, target_points: np.ndarray, clutter: list[object])",
      "source": "workflow.py",
      "line": 1885,
      "id": 748
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "geometric_axis_fallback_choices",
      "meaning": "从观测目标点云构建明确的 X/Y 侧向抓取候选，作为 GraspNet",
      "detail": "geometric_axis_fallback_choices(mujoco, model, data, target_points: np.ndarray, args: argparse.Namespace)",
      "source": "workflow.py",
      "line": 1929,
      "id": 749
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "attempt_candidate_with_easy_constraints",
      "meaning": "以指定的夹爪方向和抓取参数执行一个候选，然后应用 easy-task",
      "detail": "attempt_candidate_with_easy_constraints(mujoco, model, source_data, pose: np.ndarray, target_points: np.ndarray, args: argparse.Namespace, preferred_jaw: np.ndarray | None, overlay_context: dict[str, object] | None=None, status_callback=None, viewer=None, hold_seconds: float=0.0, grasp_param_options: list[tuple[float, float]] | None=None, allow_alternative_jaws: bool=True)",
      "source": "workflow.py",
      "line": 2074,
      "id": 750
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "grasp_stability_rank_key",
      "meaning": "生成以稳定性为首要目标的字典序排名键，依次考虑双侧支撑、",
      "detail": "grasp_stability_rank_key(choice, axis_alignment: float, total_score: float)",
      "source": "workflow.py",
      "line": 2182,
      "id": 751
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "recoverable_graspnet_runtime_error",
      "meaning": "仅当 PointNet2 明确报告 CPU 后端不受支持时回退。其他模型、",
      "detail": "recoverable_graspnet_runtime_error(error: RuntimeError)",
      "source": "workflow.py",
      "line": 2212,
      "id": 752
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "select_candidate_with_easy_constraints",
      "meaning": "对 GraspNet 与观测几何回退候选进行统一排序，过滤不可达、",
      "detail": "select_candidate_with_easy_constraints(mujoco, model, data, poses: list[np.ndarray], target_points: np.ndarray, scan: dict[str, object], args: argparse.Namespace)",
      "source": "workflow.py",
      "line": 2223,
      "id": 753
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "hidden_target_conservative_push_readiness",
      "meaning": "仅在广角环境普查已经完成、且障碍具有足够多视角",
      "detail": "hidden_target_conservative_push_readiness(scan: dict[str, object], blocker)",
      "source": "workflow.py",
      "line": 2416,
      "id": 754
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "execute_local_clear",
      "meaning": "根据最新观测占用，为最相关抓取阻挡物规划并执行最小的局部",
      "detail": "execute_local_clear(mujoco, model, data, scan: dict[str, object], args: argparse.Namespace, preferred_blocker_names: list[str] | None=None, viewer=None)",
      "source": "workflow.py",
      "line": 2466,
      "id": 755
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "interrupted_push_should_rescan",
      "meaning": "推动中断可能发生在障碍已经移动之后。只要所有接触都属于当前计划",
      "detail": "interrupted_push_should_rescan(result: dict[str, object], blocker_name: str)",
      "source": "workflow.py",
      "line": 2890,
      "id": 756
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "target_search_proxy_points",
      "meaning": "当目标尚未被分割时，在指定遮挡物后方的可能目标阴影区域内",
      "detail": "target_search_proxy_points(scan: dict[str, object], blocker_name: str)",
      "source": "workflow.py",
      "line": 2935,
      "id": 757
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "execute_blocker_relocation",
      "meaning": "当短距离推动不可行或多障碍互锁时，根据观测点云抓起一个",
      "detail": "execute_blocker_relocation(mujoco, model, data, scan: dict[str, object], args: argparse.Namespace, graspnet_class, preferred_blocker_names: list[str] | None=None, viewer=None)",
      "source": "workflow.py",
      "line": 2966,
      "id": 758
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "relocation_verification_metrics",
      "meaning": "输入：规划物体中心和重扫点云中心；缺失观测传入 ``None``。",
      "detail": "relocation_verification_metrics(expected_center: np.ndarray, observed_center: np.ndarray | None)",
      "source": "workflow.py",
      "line": 3164,
      "id": 759
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "execute_size_aware_clear",
      "meaning": "根据观测到的障碍尺寸、占用置信度和动作能力，在局部推动",
      "detail": "execute_size_aware_clear(mujoco, model, data, scan: dict[str, object], args: argparse.Namespace, graspnet_class=None, preferred_blocker_names: list[str] | None=None, prefer_push: bool=False, viewer=None)",
      "source": "workflow.py",
      "line": 3199,
      "id": 760
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "print_summary",
      "meaning": "在真实执行抓取前，输出稳定、便于脚本解析的场景和候选摘要。",
      "detail": "print_summary(case_name: str, xml_path: Path, perception: str, visible_points: int, candidate_count: int, choice)",
      "source": "workflow.py",
      "line": 3387,
      "id": 761
    },
    {
      "kind": "function",
      "scope": "运行时",
      "name": "run",
      "meaning": "执行一个完整的“扫描 -> 必要时清障 -> 抓取 -> 全回合安全审计”",
      "detail": "run(argv: Sequence[str] | None=None)",
      "source": "workflow.py",
      "line": 3435,
      "id": 762
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "TemporaryGraspParams.__init__",
      "meaning": "保存本次请求值，同时记录进入上下文前的原始参数以便恢复。",
      "detail": "__init__(self, gap: float, z_bias: float)",
      "source": "workflow.py",
      "line": 450,
      "id": 763
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "TemporaryGraspParams.__enter__",
      "meaning": "应用临时夹取参数，并返回当前上下文管理器。",
      "detail": "__enter__(self)",
      "source": "workflow.py",
      "line": 461,
      "id": 764
    },
    {
      "kind": "method",
      "scope": "运行时",
      "name": "TemporaryGraspParams.__exit__",
      "meaning": "无论候选尝试是否抛出异常，都恢复进入前的参数；返回 ``False``",
      "detail": "__exit__(self, exc_type, exc, tb)",
      "source": "workflow.py",
      "line": 471,
      "id": 765
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "live_scene_overlay._overlay",
      "meaning": "从当前点云和相机位姿生成一帧叠加层描述。",
      "detail": "_overlay()",
      "source": "workflow.py",
      "line": 968,
      "id": 766
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "perceive_easy_scene.scan_motion_guard",
      "meaning": "扫描运动期间一旦机器人接触目标或障碍就停止该动作。这里使用",
      "detail": "scan_motion_guard()",
      "source": "workflow.py",
      "line": 1040,
      "id": 767
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "perceive_easy_scene.fused_points",
      "meaning": "返回当前最新的融合目标点云，供实时可视化回调读取。",
      "detail": "fused_points()",
      "source": "workflow.py",
      "line": 1058,
      "id": 768
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "perceive_easy_scene.complete_scan",
      "meaning": "为融合扫描结果添加对称补全点云、抓取阻挡物和目标",
      "detail": "complete_scan(scan: dict[str, object])",
      "source": "workflow.py",
      "line": 1069,
      "id": 769
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "perceive_easy_scene.write_active_debug",
      "meaning": "启用调试目录时，将一次主动视角决策写入 JSON 文件。",
      "detail": "write_active_debug(index: int, record: dict[str, object])",
      "source": "workflow.py",
      "line": 1097,
      "id": 770
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "perceive_easy_scene.capture_view",
      "meaning": "执行一个扫描位姿，在运动前和运动中执行占用/碰撞安全",
      "detail": "capture_view(name: str, q: np.ndarray, index: int, total: int, mode: str, reason: str, *, camera_fovy: float | None=None)",
      "source": "workflow.py",
      "line": 1119,
      "id": 771
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "perceive_easy_scene.predicted_environment_cells",
      "meaning": "使用机器人运动学和广角相机视锥预测候选位姿的平台",
      "detail": "predicted_environment_cells(q: np.ndarray)",
      "source": "workflow.py",
      "line": 1265,
      "id": 772
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "perceive_easy_scene.run_hidden_target_environment_survey",
      "meaning": "常规启动扫描仍无法看到目标时，从广角基础与补充",
      "detail": "run_hidden_target_environment_survey()",
      "source": "workflow.py",
      "line": 1293,
      "id": 773
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "perceive_easy_scene.run_hidden_target_environment_survey.current_cells",
      "meaning": "按名称直接表示：current、网格",
      "detail": "current_cells()",
      "source": "workflow.py",
      "line": 1310,
      "id": 774
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "perceive_easy_scene.run_hidden_target_environment_survey.coverage_ratio",
      "meaning": "按名称直接表示：coverage、ratio",
      "detail": "coverage_ratio()",
      "source": "workflow.py",
      "line": 1313,
      "id": 775
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "perceive_easy_scene.run_hidden_target_environment_survey.distinct",
      "meaning": "按名称直接表示：distinct",
      "detail": "distinct(candidates: list[tuple[str, np.ndarray]])",
      "source": "workflow.py",
      "line": 1316,
      "id": 776
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "perceive_easy_scene.run_hidden_target_environment_survey.execute_pool",
      "meaning": "按名称直接表示：执行、pool",
      "detail": "execute_pool(candidates: list[tuple[str, np.ndarray]], max_attempts: int | None=None)",
      "source": "workflow.py",
      "line": 1324,
      "id": 777
    },
    {
      "kind": "nested",
      "scope": "运行时",
      "name": "attempt_candidate_with_easy_constraints.failure_rank",
      "meaning": "对失败尝试排序，优先保留已实际接近或接触物体的物理",
      "detail": "failure_rank(info: dict[str, object])",
      "source": "workflow.py",
      "line": 2114,
      "id": 778
    },
    {
      "kind": "cli",
      "scope": "场景",
      "name": "--case",
      "meaning": "Generate only one case.",
      "detail": "choices=sorted(CASES)",
      "source": "scenes/generate.py",
      "line": 718,
      "id": 779
    },
    {
      "kind": "cli",
      "scope": "场景",
      "name": "--out-dir",
      "meaning": "按名称直接表示：out、dir",
      "detail": "default=SCENES_DIR / 'model'; type=Path",
      "source": "scenes/generate.py",
      "line": 719,
      "id": 780
    },
    {
      "kind": "cli",
      "scope": "场景",
      "name": "--randomize",
      "meaning": "Generate a seeded scene variation instead of the canonical XML.",
      "detail": "action='store_true'",
      "source": "scenes/generate.py",
      "line": 720,
      "id": 781
    },
    {
      "kind": "cli",
      "scope": "场景",
      "name": "--seed",
      "meaning": "Scene seed used with --randomize.",
      "detail": "default=0; type=int",
      "source": "scenes/generate.py",
      "line": 721,
      "id": 782
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "SCENES_DIR",
      "meaning": "按名称直接表示：SCENES、DIR",
      "detail": "Path(__file__).resolve().parent",
      "source": "scenes/generate.py",
      "line": 28,
      "id": 783
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "ROOT_07",
      "meaning": "按名称直接表示：ROOT、07",
      "detail": "SCENES_DIR.parent",
      "source": "scenes/generate.py",
      "line": 29,
      "id": 784
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "CORE_DIR",
      "meaning": "按名称直接表示：CORE、DIR",
      "detail": "ROOT_07 / 'core'",
      "source": "scenes/generate.py",
      "line": 30,
      "id": 785
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "CORE_MODEL",
      "meaning": "按名称直接表示：CORE、MODEL",
      "detail": "CORE_DIR / 'model'",
      "source": "scenes/generate.py",
      "line": 31,
      "id": 786
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "PLAT_TOP",
      "meaning": "按名称直接表示：PLAT、TOP",
      "detail": "cfg.PLAT_TOP",
      "source": "scenes/generate.py",
      "line": 38,
      "id": 787
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "TARGET_HALF",
      "meaning": "按名称直接表示：目标、HALF",
      "detail": "(0.012, 0.012, 0.0125)",
      "source": "scenes/generate.py",
      "line": 39,
      "id": 788
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "TARGET_POS",
      "meaning": "按名称直接表示：目标、POS",
      "detail": "(0.3, 0.0, PLAT_TOP + TARGET_HALF[2])",
      "source": "scenes/generate.py",
      "line": 40,
      "id": 789
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "LARGE_BLOCK_HALF",
      "meaning": "按名称直接表示：LARGE、BLOCK、HALF",
      "detail": "(0.022, 0.024, 0.028)",
      "source": "scenes/generate.py",
      "line": 41,
      "id": 790
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "PARTIAL_OCCLUSION_SCALE",
      "meaning": "按名称直接表示：PARTIAL、OCCLUSION、SCALE",
      "detail": "4.0 / 3.0",
      "source": "scenes/generate.py",
      "line": 42,
      "id": 791
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "PARTIAL_TARGET_HALF",
      "meaning": "按名称直接表示：PARTIAL、目标、HALF",
      "detail": "tuple((value * PARTIAL_OCCLUSION_SCALE for value in TARGET_HALF))",
      "source": "scenes/generate.py",
      "line": 43,
      "id": 792
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "PARTIAL_BLOCK_HALF",
      "meaning": "按名称直接表示：PARTIAL、BLOCK、HALF",
      "detail": "tuple((value * PARTIAL_OCCLUSION_SCALE for value in LARGE_BLOCK_HALF))",
      "source": "scenes/generate.py",
      "line": 44,
      "id": 793
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "PARTIAL_TARGET_POS",
      "meaning": "按名称直接表示：PARTIAL、目标、POS",
      "detail": "(TARGET_POS[0], TARGET_POS[1], PLAT_TOP + PARTIAL_TARGET_HALF[2])",
      "source": "scenes/generate.py",
      "line": 45,
      "id": 794
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "BASE_XML",
      "meaning": "按名称直接表示：BASE、XML",
      "detail": "CORE_MODEL / 'grasp_scene.xml'",
      "source": "scenes/generate.py",
      "line": 46,
      "id": 795
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "INCLUDE_FROM_EASY_MODEL",
      "meaning": "按名称直接表示：INCLUDE、FROM、EASY、MODEL",
      "detail": "'so101_new_calib.xml'",
      "source": "scenes/generate.py",
      "line": 47,
      "id": 796
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "PLATFORM_CLUTTER_PAIR_CONDIM",
      "meaning": "按名称直接表示：PLATFORM、障碍物、PAIR、CONDIM",
      "detail": "'3'",
      "source": "scenes/generate.py",
      "line": 48,
      "id": 797
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "PLATFORM_CLUTTER_PAIR_FRICTION",
      "meaning": "按名称直接表示：PLATFORM、障碍物、PAIR、FRICTION",
      "detail": "'0.3 0.3 0.005 0.0001 0.0001'",
      "source": "scenes/generate.py",
      "line": 49,
      "id": 798
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "CASES",
      "meaning": "按名称直接表示：CASES",
      "detail": "{'single_cube': EasyTaskCase(name='single_cube', description='Pick up a visible cube with no nearby blocker.', objects=(), family='visible'), 'adjacent_touching': EasyTaskCase(n...",
      "source": "scenes/generate.py",
      "line": 187,
      "id": 799
    },
    {
      "kind": "constant",
      "scope": "场景",
      "name": "DEFAULT_TRAINING_CASES",
      "meaning": "按名称直接表示：默认、TRAINING、CASES",
      "detail": "('single_cube', 'adjacent_touching', 'y_adjacent_touching', 'x_partial_occlusion', 'y_partial_occlusion', 'full_occlusion', 'median_partial_multi_occlusion', 'median_full_multi_...",
      "source": "scenes/generate.py",
      "line": 425,
      "id": 800
    },
    {
      "kind": "class",
      "scope": "场景",
      "name": "GeomSpec",
      "meaning": "单个基准障碍物的几何定义。",
      "detail": "class GeomSpec",
      "source": "scenes/generate.py",
      "line": 53,
      "id": 801
    },
    {
      "kind": "class",
      "scope": "场景",
      "name": "EasyTaskCase",
      "meaning": "确定性基准场景模板。",
      "detail": "class EasyTaskCase",
      "source": "scenes/generate.py",
      "line": 74,
      "id": 802
    },
    {
      "kind": "class",
      "scope": "场景",
      "name": "SceneInstance",
      "meaning": "由场景模板生成的具体、可复现实例。",
      "detail": "class SceneInstance",
      "source": "scenes/generate.py",
      "line": 97,
      "id": 803
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "_box_z",
      "meaning": "按名称直接表示：包围盒、z",
      "detail": "_box_z(half_z: float)",
      "source": "scenes/generate.py",
      "line": 134,
      "id": 804
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "_x_adjacent_pos",
      "meaning": "沿世界 X 轴把障碍放到目标左侧。",
      "detail": "_x_adjacent_pos(blocker_half: tuple[float, float, float], gap: float=0.002, y: float=0.0, *, target_half: tuple[float, float, float]=TARGET_HALF, target_pos: tuple[float, float, float]=TARGET_POS)",
      "source": "scenes/generate.py",
      "line": 138,
      "id": 805
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "_y_adjacent_pos",
      "meaning": "沿世界正 Y 轴把障碍放到目标旁边。",
      "detail": "_y_adjacent_pos(blocker_half: tuple[float, float, float], gap: float=0.002, x: float=0.0)",
      "source": "scenes/generate.py",
      "line": 160,
      "id": 806
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "_negative_y_adjacent_pos",
      "meaning": "把障碍放到目标负 Y 侧，并按半尺寸保证不重叠。",
      "detail": "_negative_y_adjacent_pos(blocker_half: tuple[float, float, float], gap: float=0.002, x: float=0.0)",
      "source": "scenes/generate.py",
      "line": 175,
      "id": 807
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "instantiate_case",
      "meaning": "实例化标准场景或可复现的随机场景。",
      "detail": "instantiate_case(case: EasyTaskCase, seed: int | None=None)",
      "source": "scenes/generate.py",
      "line": 437,
      "id": 808
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "_fmt",
      "meaning": "按名称直接表示：fmt",
      "detail": "_fmt(values: tuple[float, ...])",
      "source": "scenes/generate.py",
      "line": 496,
      "id": 809
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "ensure_model_links",
      "meaning": "创建本地模型链接，使 easy-task XML 的引用路径保持简单。",
      "detail": "ensure_model_links(out_dir: Path)",
      "source": "scenes/generate.py",
      "line": 500,
      "id": 810
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "_remove_existing_task_objects",
      "meaning": "按名称直接表示：移除、existing、task、objects",
      "detail": "_remove_existing_task_objects(worldbody: ET.Element)",
      "source": "scenes/generate.py",
      "line": 531,
      "id": 811
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "_set_include",
      "meaning": "按名称直接表示：设置、include",
      "detail": "_set_include(root: ET.Element)",
      "source": "scenes/generate.py",
      "line": 538,
      "id": 812
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "_set_platform_friction",
      "meaning": "按名称直接表示：设置、platform、friction",
      "detail": "_set_platform_friction(worldbody: ET.Element)",
      "source": "scenes/generate.py",
      "line": 547,
      "id": 813
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "_set_target_cube",
      "meaning": "按名称直接表示：设置、目标、cube",
      "detail": "_set_target_cube(worldbody: ET.Element, target_pos: tuple[float, float, float], target_size: tuple[float, float, float])",
      "source": "scenes/generate.py",
      "line": 553,
      "id": 814
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "_add_task_object",
      "meaning": "按名称直接表示：添加、task、物体",
      "detail": "_add_task_object(worldbody: ET.Element, spec: GeomSpec)",
      "source": "scenes/generate.py",
      "line": 582,
      "id": 815
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "_contact_element",
      "meaning": "返回 MJCF contact 节点；不存在时创建。",
      "detail": "_contact_element(root: ET.Element)",
      "source": "scenes/generate.py",
      "line": 610,
      "id": 816
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "_set_platform_clutter_pairs",
      "meaning": "为平台与障碍接触设置明确的低摩擦测试参数。",
      "detail": "_set_platform_clutter_pairs(root: ET.Element, case: EasyTaskCase)",
      "source": "scenes/generate.py",
      "line": 629,
      "id": 817
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "build_case_xml",
      "meaning": "写入一个 easy-task MJCF 文件。",
      "detail": "build_case_xml(case: EasyTaskCase, out_dir: Path, *, instance: SceneInstance | None=None)",
      "source": "scenes/generate.py",
      "line": 664,
      "id": 818
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "make_parser",
      "meaning": "定义场景选择、输出目录和可复现随机化命令行接口。",
      "detail": "make_parser()",
      "source": "scenes/generate.py",
      "line": 714,
      "id": 819
    },
    {
      "kind": "function",
      "scope": "场景",
      "name": "main",
      "meaning": "解析参数，实例化所选模板并写出 XML。",
      "detail": "main()",
      "source": "scenes/generate.py",
      "line": 725,
      "id": 820
    },
    {
      "kind": "method",
      "scope": "场景",
      "name": "SceneInstance.scene_instance_id",
      "meaning": "按名称直接表示：场景、instance、id",
      "detail": "scene_instance_id(self)",
      "source": "scenes/generate.py",
      "line": 117,
      "id": 821
    },
    {
      "kind": "method",
      "scope": "场景",
      "name": "SceneInstance.metadata",
      "meaning": "返回仅供数据分组和审计使用的离线来源信息。",
      "detail": "metadata(self)",
      "source": "scenes/generate.py",
      "line": 121,
      "id": 822
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--cases",
      "meaning": "按名称直接表示：cases",
      "detail": "default=list(DEFAULT_TRAINING_CASES)",
      "source": "tools/evaluate_end_to_end.py",
      "line": 372,
      "id": 823
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--seed-start",
      "meaning": "按名称直接表示：seed、start",
      "detail": "default=400; type=int",
      "source": "tools/evaluate_end_to_end.py",
      "line": 373,
      "id": 824
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--seed-count",
      "meaning": "按名称直接表示：seed、count",
      "detail": "default=3; type=int",
      "source": "tools/evaluate_end_to_end.py",
      "line": 374,
      "id": 825
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--search-candidates",
      "meaning": "按名称直接表示：搜索、candidates",
      "detail": "default=96; type=int",
      "source": "tools/evaluate_end_to_end.py",
      "line": 375,
      "id": 826
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--max-active-views",
      "meaning": "按名称直接表示：max、主动、views",
      "detail": "default=4; type=int",
      "source": "tools/evaluate_end_to_end.py",
      "line": 376,
      "id": 827
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--max-easy-pushes",
      "meaning": "按名称直接表示：max、easy、pushes",
      "detail": "default=2; type=int",
      "source": "tools/evaluate_end_to_end.py",
      "line": 377,
      "id": 828
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--max-scene-actions",
      "meaning": "按名称直接表示：max、场景、actions",
      "detail": "default=3; type=int",
      "source": "tools/evaluate_end_to_end.py",
      "line": 378,
      "id": 829
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--timeout-seconds",
      "meaning": "按名称直接表示：timeout、seconds",
      "detail": "default=600.0; type=float",
      "source": "tools/evaluate_end_to_end.py",
      "line": 379,
      "id": 830
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--output-dir",
      "meaning": "按名称直接表示：输出、dir",
      "detail": "type=Path",
      "source": "tools/evaluate_end_to_end.py",
      "line": 380,
      "id": 831
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--resume",
      "meaning": "按名称直接表示：resume",
      "detail": "default=True; action=argparse.BooleanOptionalAction",
      "source": "tools/evaluate_end_to_end.py",
      "line": 381,
      "id": 832
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--extra-runner-arg",
      "meaning": "按名称直接表示：extra、runner、arg",
      "detail": "default=[]; action='append'",
      "source": "tools/evaluate_end_to_end.py",
      "line": 382,
      "id": 833
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--min-overall-success-rate",
      "meaning": "按名称直接表示：min、overall、成功、rate",
      "detail": "default=0.75; type=float",
      "source": "tools/evaluate_end_to_end.py",
      "line": 383,
      "id": 834
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--min-case-success-rate",
      "meaning": "按名称直接表示：min、case、成功、rate",
      "detail": "default=0.5; type=float",
      "source": "tools/evaluate_end_to_end.py",
      "line": 384,
      "id": 835
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--max-crashes",
      "meaning": "按名称直接表示：max、crashes",
      "detail": "default=0; type=int",
      "source": "tools/evaluate_end_to_end.py",
      "line": 385,
      "id": 836
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--max-non-target-violations",
      "meaning": "按名称直接表示：max、non、目标、violations",
      "detail": "default=0; type=int",
      "source": "tools/evaluate_end_to_end.py",
      "line": 386,
      "id": 837
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--require-pass",
      "meaning": "Return exit code 1 when acceptance checks fail.",
      "detail": "action='store_true'",
      "source": "tools/evaluate_end_to_end.py",
      "line": 387,
      "id": 838
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--dry-run",
      "meaning": "按名称直接表示：dry、运行",
      "detail": "action='store_true'",
      "source": "tools/evaluate_end_to_end.py",
      "line": 388,
      "id": 839
    },
    {
      "kind": "constant",
      "scope": "工具",
      "name": "ROOT_07",
      "meaning": "按名称直接表示：ROOT、07",
      "detail": "Path(__file__).resolve().parent.parent",
      "source": "tools/evaluate_end_to_end.py",
      "line": 35,
      "id": 840
    },
    {
      "kind": "constant",
      "scope": "工具",
      "name": "DEFAULT_OUTPUT_ROOT",
      "meaning": "按名称直接表示：默认、输出、ROOT",
      "detail": "ROOT_07 / 'results' / 'end_to_end'",
      "source": "tools/evaluate_end_to_end.py",
      "line": 42,
      "id": 841
    },
    {
      "kind": "constant",
      "scope": "工具",
      "name": "FINAL_RESULT_RE",
      "meaning": "按名称直接表示：FINAL、结果、RE",
      "detail": "re.compile('^success=(?P<success>True|False),\\\\s*reason=(?P<reason>[^,]+),\\\\s*contacts=(?P<contacts>[^,]+),\\\\s*non_target_contacts=(?P<non_target_contacts>\\\\d+),\\\\s*non_target_m...",
      "source": "tools/evaluate_end_to_end.py",
      "line": 43,
      "id": 842
    },
    {
      "kind": "constant",
      "scope": "工具",
      "name": "ATTEMPT_RESULT_RE",
      "meaning": "按名称直接表示：ATTEMPT、结果、RE",
      "detail": "re.compile('^\\\\[gui stage\\\\] attempt failed \\\\| .*?non_target_contacts=(?P<non_target_contacts>\\\\d+),\\\\s*non_target_motion=(?P<non_target_motion>\\\\d+)\\\\s*$', re.MULTILINE)",
      "source": "tools/evaluate_end_to_end.py",
      "line": 53,
      "id": 843
    },
    {
      "kind": "class",
      "scope": "工具",
      "name": "RunResult",
      "meaning": "Machine-readable result for one complete case/seed execution.",
      "detail": "class RunResult",
      "source": "tools/evaluate_end_to_end.py",
      "line": 62,
      "id": 844
    },
    {
      "kind": "function",
      "scope": "工具",
      "name": "parse_final_result",
      "meaning": "Parse the final runner status line, returning the last complete match.",
      "detail": "parse_final_result(text: str)",
      "source": "tools/evaluate_end_to_end.py",
      "line": 86,
      "id": 845
    },
    {
      "kind": "function",
      "scope": "工具",
      "name": "parse_attempt_disturbance",
      "meaning": "Return maximum unplanned clutter disturbance from real grasp attempts.",
      "detail": "parse_attempt_disturbance(text: str)",
      "source": "tools/evaluate_end_to_end.py",
      "line": 110,
      "id": 846
    },
    {
      "kind": "function",
      "scope": "工具",
      "name": "build_command",
      "meaning": "Build one hand-tuned, observation-limited end-to-end command.",
      "detail": "build_command(args: argparse.Namespace, case: str, seed: int)",
      "source": "tools/evaluate_end_to_end.py",
      "line": 127,
      "id": 847
    },
    {
      "kind": "function",
      "scope": "工具",
      "name": "result_from_log",
      "meaning": "Convert a runner log and process status into one acceptance record.",
      "detail": "result_from_log(*, case: str, seed: int, log_path: Path, command: list[str], returncode: int | None, runtime_seconds: float, timed_out: bool, reused: bool)",
      "source": "tools/evaluate_end_to_end.py",
      "line": 158,
      "id": 848
    },
    {
      "kind": "function",
      "scope": "工具",
      "name": "run_one",
      "meaning": "Execute or resume one case/seed run.",
      "detail": "run_one(args: argparse.Namespace, case: str, seed: int, log_path: Path)",
      "source": "tools/evaluate_end_to_end.py",
      "line": 210,
      "id": 849
    },
    {
      "kind": "function",
      "scope": "工具",
      "name": "summarize",
      "meaning": "Aggregate task completion, safety, and process reliability metrics.",
      "detail": "summarize(results: Iterable[RunResult], args: argparse.Namespace)",
      "source": "tools/evaluate_end_to_end.py",
      "line": 266,
      "id": 850
    },
    {
      "kind": "function",
      "scope": "工具",
      "name": "summary_markdown",
      "meaning": "Render a concise human-readable acceptance report.",
      "detail": "summary_markdown(summary: dict[str, object])",
      "source": "tools/evaluate_end_to_end.py",
      "line": 333,
      "id": 851
    },
    {
      "kind": "function",
      "scope": "工具",
      "name": "make_parser",
      "meaning": "Create the batch acceptance command-line interface.",
      "detail": "make_parser()",
      "source": "tools/evaluate_end_to_end.py",
      "line": 368,
      "id": 852
    },
    {
      "kind": "function",
      "scope": "工具",
      "name": "main",
      "meaning": "按名称直接表示：main",
      "detail": "main()",
      "source": "tools/evaluate_end_to_end.py",
      "line": 392,
      "id": 853
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--case",
      "meaning": "按名称直接表示：case",
      "detail": "default='partial_occlusion'; choices=sorted(easy.CASES)",
      "source": "tools/trace_push.py",
      "line": 42,
      "id": 854
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--xml",
      "meaning": "Direct MJCF scene path. Overrides --case.",
      "detail": "type=Path",
      "source": "tools/trace_push.py",
      "line": 43,
      "id": 855
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--model-dir",
      "meaning": "按名称直接表示：model、dir",
      "detail": "default=easy.SCENES_DIR / 'model'; type=Path",
      "source": "tools/trace_push.py",
      "line": 44,
      "id": 856
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--out-dir",
      "meaning": "按名称直接表示：out、dir",
      "detail": "default=easy.ROOT_07 / 'results' / 'push_traces'; type=Path",
      "source": "tools/trace_push.py",
      "line": 45,
      "id": 857
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--tag",
      "meaning": "Optional suffix for output files.",
      "detail": "default=''",
      "source": "tools/trace_push.py",
      "line": 46,
      "id": 858
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--sample-every",
      "meaning": "Record one row every N simulation steps.",
      "detail": "default=5; type=int",
      "source": "tools/trace_push.py",
      "line": 47,
      "id": 859
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--record-path",
      "meaning": "Optional .mp4 or .gif push-only recording path.",
      "detail": "type=Path",
      "source": "tools/trace_push.py",
      "line": 48,
      "id": 860
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--record-every",
      "meaning": "Capture one frame every N simulation steps.",
      "detail": "default=8; type=int",
      "source": "tools/trace_push.py",
      "line": 49,
      "id": 861
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--record-width",
      "meaning": "按名称直接表示：记录、width",
      "detail": "default=640; type=int",
      "source": "tools/trace_push.py",
      "line": 50,
      "id": 862
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--record-height",
      "meaning": "按名称直接表示：记录、height",
      "detail": "default=480; type=int",
      "source": "tools/trace_push.py",
      "line": 51,
      "id": 863
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--observe-steps",
      "meaning": "按名称直接表示：observe、steps",
      "detail": "default=easy.cfg.OBSERVE_STEPS; type=int",
      "source": "tools/trace_push.py",
      "line": 52,
      "id": 864
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--observation-mode",
      "meaning": "按名称直接表示：observation、mode",
      "detail": "default=easy.cfg.OBSERVATION_MODE; choices=('active', 'single')",
      "source": "tools/trace_push.py",
      "line": 53,
      "id": 865
    },
    {
      "kind": "cli",
      "scope": "工具",
      "name": "--min-target-points",
      "meaning": "按名称直接表示：min、目标、点",
      "detail": "default=easy.cfg.MIN_TARGET_POINTS; type=int",
      "source": "tools/trace_push.py",
      "line": 54,
      "id": 866
    },
    {
      "kind": "constant",
      "scope": "工具",
      "name": "ROOT_07",
      "meaning": "按名称直接表示：ROOT、07",
      "detail": "Path(__file__).resolve().parent.parent",
      "source": "tools/trace_push.py",
      "line": 24,
      "id": 867
    },
    {
      "kind": "function",
      "scope": "工具",
      "name": "make_parser",
      "meaning": "Create the trace CLI.",
      "detail": "make_parser()",
      "source": "tools/trace_push.py",
      "line": 31,
      "id": 868
    },
    {
      "kind": "function",
      "scope": "工具",
      "name": "body_pos",
      "meaning": "Return one body world position.",
      "detail": "body_pos(model, data, name: str)",
      "source": "tools/trace_push.py",
      "line": 58,
      "id": 869
    },
    {
      "kind": "function",
      "scope": "工具",
      "name": "contact_labels",
      "meaning": "Return compact contact labels for the current MuJoCo state.",
      "detail": "contact_labels(model, data, limit: int=5)",
      "source": "tools/trace_push.py",
      "line": 72,
      "id": 870
    },
    {
      "kind": "function",
      "scope": "工具",
      "name": "trace_row",
      "meaning": "Sample the current push state.",
      "detail": "trace_row(mujoco, model, data, plan, blocker_geom_id: int, blocker_start: np.ndarray, phase: str, step: int)",
      "source": "tools/trace_push.py",
      "line": 92,
      "id": 871
    },
    {
      "kind": "function",
      "scope": "工具",
      "name": "execute_traced_push",
      "meaning": "Execute the production local-clear controller and sample its motion.",
      "detail": "execute_traced_push(mujoco, model, data, plan, blocker_geom_id: int, sample_every: int, viewer=None)",
      "source": "tools/trace_push.py",
      "line": 143,
      "id": 872
    },
    {
      "kind": "function",
      "scope": "工具",
      "name": "main",
      "meaning": "Run the trace and write CSV/JSON outputs.",
      "detail": "main()",
      "source": "tools/trace_push.py",
      "line": 244,
      "id": 873
    },
    {
      "kind": "nested",
      "scope": "工具",
      "name": "execute_traced_push.sample",
      "meaning": "按名称直接表示：sample",
      "detail": "sample(telemetry)",
      "source": "tools/trace_push.py",
      "line": 169,
      "id": 874
    },
    {
      "kind": "constant",
      "scope": "测试",
      "name": "ROOT_07",
      "meaning": "按名称直接表示：ROOT、07",
      "detail": "Path(__file__).resolve().parents[1]",
      "source": "tests/test_easy_task_scenes.py",
      "line": 24,
      "id": 875
    },
    {
      "kind": "constant",
      "scope": "测试",
      "name": "CORE_DIR",
      "meaning": "按名称直接表示：CORE、DIR",
      "detail": "ROOT_07 / 'core'",
      "source": "tests/test_easy_task_scenes.py",
      "line": 25,
      "id": 876
    },
    {
      "kind": "class",
      "scope": "测试",
      "name": "EasyMedianSceneTests",
      "meaning": "按名称直接表示：EasyMedianSceneTests",
      "detail": "class EasyMedianSceneTests",
      "source": "tests/test_easy_task_scenes.py",
      "line": 43,
      "id": 877
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EasyMedianSceneTests.test_partial_occlusion_target_and_blocker_are_scaled_together",
      "meaning": "局部遮挡验证场景放大 1/3，同时保留 2 mm 表面间隙。",
      "detail": "test_partial_occlusion_target_and_blocker_are_scaled_together(self)",
      "source": "tests/test_easy_task_scenes.py",
      "line": 44,
      "id": 878
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EasyMedianSceneTests.test_seeded_partial_occlusion_uses_enlarged_target_size_in_xml",
      "meaning": "按名称直接表示：test、seeded、partial、occlusion、uses、enlarged、目标、size、in、xml",
      "detail": "test_seeded_partial_occlusion_uses_enlarged_target_size_in_xml(self)",
      "source": "tests/test_easy_task_scenes.py",
      "line": 57,
      "id": 879
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EasyMedianSceneTests.test_complete_experiment_suite_is_in_default_training_cases",
      "meaning": "按名称直接表示：test、complete、experiment、suite、is、in、默认、training、cases",
      "detail": "test_complete_experiment_suite_is_in_default_training_cases(self)",
      "source": "tests/test_easy_task_scenes.py",
      "line": 68,
      "id": 880
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EasyMedianSceneTests.test_negative_y_partial_occlusion_is_a_true_workspace_mirror",
      "meaning": "负 Y 用例镜像成功基准的工作区方位，不改变其物理属性。",
      "detail": "test_negative_y_partial_occlusion_is_a_true_workspace_mirror(self)",
      "source": "tests/test_easy_task_scenes.py",
      "line": 81,
      "id": 881
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EasyMedianSceneTests.test_complex_demo_has_three_direct_and_two_far_occluders",
      "meaning": "按名称直接表示：test、complex、demo、has、three、direct、and、two、far、occluders",
      "detail": "test_complex_demo_has_three_direct_and_two_far_occluders(self)",
      "source": "tests/test_easy_task_scenes.py",
      "line": 94,
      "id": 882
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EasyMedianSceneTests.test_seeded_scene_is_reproducible_and_changes_geometry",
      "meaning": "按名称直接表示：test、seeded、场景、is、reproducible、and、changes、几何",
      "detail": "test_seeded_scene_is_reproducible_and_changes_geometry(self)",
      "source": "tests/test_easy_task_scenes.py",
      "line": 111,
      "id": 883
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EasyMedianSceneTests.test_generated_xml_and_sidecar_keep_public_ids",
      "meaning": "按名称直接表示：test、generated、xml、and、sidecar、keep、public、ids",
      "detail": "test_generated_xml_and_sidecar_keep_public_ids(self)",
      "source": "tests/test_easy_task_scenes.py",
      "line": 121,
      "id": 884
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EasyMedianSceneTests.test_target_search_hypothesis_is_behind_observed_blocker",
      "meaning": "按名称直接表示：test、目标、搜索、hypothesis、is、behind、observed、障碍物",
      "detail": "test_target_search_hypothesis_is_behind_observed_blocker(self)",
      "source": "tests/test_easy_task_scenes.py",
      "line": 134,
      "id": 885
    },
    {
      "kind": "class",
      "scope": "测试",
      "name": "EndToEndAcceptanceTests",
      "meaning": "按名称直接表示：EndToEndAcceptanceTests",
      "detail": "class EndToEndAcceptanceTests",
      "source": "tests/test_end_to_end_acceptance.py",
      "line": 21,
      "id": 886
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EndToEndAcceptanceTests.test_parse_final_result_uses_last_status",
      "meaning": "按名称直接表示：test、解析、final、结果、uses、last、status",
      "detail": "test_parse_final_result_uses_last_status(self)",
      "source": "tests/test_end_to_end_acceptance.py",
      "line": 22,
      "id": 887
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EndToEndAcceptanceTests.test_parse_extended_final_result",
      "meaning": "按名称直接表示：test、解析、extended、final、结果",
      "detail": "test_parse_extended_final_result(self)",
      "source": "tests/test_end_to_end_acceptance.py",
      "line": 32,
      "id": 888
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EndToEndAcceptanceTests.test_command_is_end_to_end_observation_limited",
      "meaning": "按名称直接表示：test、command、is、end、to、end、observation、limited",
      "detail": "test_command_is_end_to_end_observation_limited(self)",
      "source": "tests/test_end_to_end_acceptance.py",
      "line": 41,
      "id": 889
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EndToEndAcceptanceTests.test_missing_final_result_is_a_crash",
      "meaning": "按名称直接表示：test、missing、final、结果、is、a、crash",
      "detail": "test_missing_final_result_is_a_crash(self)",
      "source": "tests/test_end_to_end_acceptance.py",
      "line": 54,
      "id": 890
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EndToEndAcceptanceTests.test_attempt_disturbance_survives_clean_final_result",
      "meaning": "按名称直接表示：test、attempt、disturbance、survives、clean、final、结果",
      "detail": "test_attempt_disturbance_survives_clean_final_result(self)",
      "source": "tests/test_end_to_end_acceptance.py",
      "line": 71,
      "id": 891
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EndToEndAcceptanceTests.test_summary_keeps_task_failure_and_safety_separate",
      "meaning": "按名称直接表示：test、summary、keeps、task、失败、and、安全、separate",
      "detail": "test_summary_keeps_task_failure_and_safety_separate(self)",
      "source": "tests/test_end_to_end_acceptance.py",
      "line": 80,
      "id": 892
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EndToEndAcceptanceTests.test_attempt_motion_fails_safety_check",
      "meaning": "按名称直接表示：test、attempt、motion、fails、安全、检查",
      "detail": "test_attempt_motion_fails_safety_check(self)",
      "source": "tests/test_end_to_end_acceptance.py",
      "line": 96,
      "id": 893
    },
    {
      "kind": "constant",
      "scope": "测试",
      "name": "ROOT_07",
      "meaning": "按名称直接表示：ROOT、07",
      "detail": "Path(__file__).resolve().parents[1]",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 21,
      "id": 894
    },
    {
      "kind": "constant",
      "scope": "测试",
      "name": "CORE_DIR",
      "meaning": "按名称直接表示：CORE、DIR",
      "detail": "ROOT_07 / 'core'",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 22,
      "id": 895
    },
    {
      "kind": "class",
      "scope": "测试",
      "name": "ObservedOccupancyTests",
      "meaning": "按名称直接表示：ObservedOccupancyTests",
      "detail": "class ObservedOccupancyTests",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 47,
      "id": 896
    },
    {
      "kind": "class",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_push_runtime_tolerates_only_shallow_root_graze.FakeModel",
      "meaning": "按名称直接表示：FakeModel",
      "detail": "class FakeModel",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 874,
      "id": 897
    },
    {
      "kind": "class",
      "scope": "测试",
      "name": "GraspCenteringTests",
      "meaning": "按名称直接表示：GraspCenteringTests",
      "detail": "class GraspCenteringTests",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1206,
      "id": 898
    },
    {
      "kind": "class",
      "scope": "测试",
      "name": "RelocationPlanningTests",
      "meaning": "按名称直接表示：RelocationPlanningTests",
      "detail": "class RelocationPlanningTests",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1406,
      "id": 899
    },
    {
      "kind": "class",
      "scope": "测试",
      "name": "BlockerActionPolicyTests",
      "meaning": "按名称直接表示：BlockerActionPolicyTests",
      "detail": "class BlockerActionPolicyTests",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1498,
      "id": 900
    },
    {
      "kind": "class",
      "scope": "测试",
      "name": "ObservedPathSafetyTests",
      "meaning": "按名称直接表示：ObservedPathSafetyTests",
      "detail": "class ObservedPathSafetyTests",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1574,
      "id": 901
    },
    {
      "kind": "class",
      "scope": "测试",
      "name": "EpisodeSafetyAuditTests",
      "meaning": "按名称直接表示：EpisodeSafetyAuditTests",
      "detail": "class EpisodeSafetyAuditTests",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1606,
      "id": 902
    },
    {
      "kind": "class",
      "scope": "测试",
      "name": "GraspNetSessionTests",
      "meaning": "按名称直接表示：GraspNetSessionTests",
      "detail": "class GraspNetSessionTests",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1646,
      "id": 903
    },
    {
      "kind": "class",
      "scope": "测试",
      "name": "GraspNetSessionTests.test_session_cache_loads_model_once.DummyGraspNet",
      "meaning": "按名称直接表示：DummyGraspNet",
      "detail": "class DummyGraspNet",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1648,
      "id": 904
    },
    {
      "kind": "function",
      "scope": "测试",
      "name": "box_points",
      "meaning": "按名称直接表示：包围盒、点",
      "detail": "box_points(center, half, count=600, seed=0)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 42,
      "id": 905
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.setUpClass",
      "meaning": "Generate the derived MJCF needed by MuJoCo geometry tests.",
      "detail": "setUpClass(cls)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 49,
      "id": 906
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.tearDownClass",
      "meaning": "按名称直接表示：tearDownClass",
      "detail": "tearDownClass(cls)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 59,
      "id": 907
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_robust_bounds_ignore_single_far_outlier",
      "meaning": "按名称直接表示：test、robust、边界、ignore、single、far、outlier",
      "detail": "test_robust_bounds_ignore_single_far_outlier(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 62,
      "id": 908
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_relocation_requires_both_finger_pads_to_hold_blocker",
      "meaning": "按名称直接表示：test、relocation、requires、both、finger、pads、to、hold、障碍物",
      "detail": "test_relocation_requires_both_finger_pads_to_hold_blocker(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 70,
      "id": 909
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_relocation_root_contacts_do_not_count_as_pad_support",
      "meaning": "按名称直接表示：test、relocation、root、contacts、do、not、count、as、pad、support",
      "detail": "test_relocation_root_contacts_do_not_count_as_pad_support(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 86,
      "id": 910
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_relocation_approach_tolerates_only_shallow_selected_pad_contact",
      "meaning": "搬移预抓取只容许选中障碍与夹垫的数值级浅接触。",
      "detail": "test_relocation_approach_tolerates_only_shallow_selected_pad_contact(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 95,
      "id": 911
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_relocation_force_control_restores_position_servo",
      "meaning": "障碍力控闭合退出后必须恢复夹爪位置伺服参数。",
      "detail": "test_relocation_force_control_restores_position_servo(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 114,
      "id": 912
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_relocation_pick_height_is_support_anchored_for_top_only_cloud",
      "meaning": "顶面薄点云不得把搬移抓取点放在障碍顶部。",
      "detail": "test_relocation_pick_height_is_support_anchored_for_top_only_cloud(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 128,
      "id": 913
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_relocation_reachability_caches_pickup_chain_per_jaw",
      "meaning": "同一 jaw 测试多个放置点时，只重复计算 transit IK。",
      "detail": "test_relocation_reachability_caches_pickup_chain_per_jaw(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 148,
      "id": 914
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_voxel_corridor_distinguishes_near_and_far_objects",
      "meaning": "按名称直接表示：test、体素、corridor、distinguishes、near、and、far、objects",
      "detail": "test_voxel_corridor_distinguishes_near_and_far_objects(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 202,
      "id": 915
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_push_height_uses_support_and_observed_top_not_thin_robust_z",
      "meaning": "按名称直接表示：test、推动、height、uses、support、and、observed、top、not、thin、robust、z",
      "detail": "test_push_height_uses_support_and_observed_top_not_thin_robust_z(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 210,
      "id": 916
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_adjacent_large_group_contacts_the_taller_blocker",
      "meaning": "相邻大型障碍必须由较高者直接接触，并朝较低者传力。",
      "detail": "test_adjacent_large_group_contacts_the_taller_blocker(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 239,
      "id": 917
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_adjacent_group_rejects_distant_or_small_partner",
      "meaning": "按名称直接表示：test、adjacent、group、rejects、distant、or、small、partner",
      "detail": "test_adjacent_group_rejects_distant_or_small_partner(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 286,
      "id": 918
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_reveal_direction_cone_stays_away_from_hidden_shadow",
      "meaning": "揭露推动可扩展可达方向，但不得进入隐藏目标半平面。",
      "detail": "test_reveal_direction_cone_stays_away_from_hidden_shadow(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 320,
      "id": 919
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_reveal_shadow_guard_uses_native_radial_axis",
      "meaning": "斜向候选只有在阴影原生轴上后退足够距离才可通过。",
      "detail": "test_reveal_shadow_guard_uses_native_radial_axis(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 329,
      "id": 920
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_reveal_contact_heights_use_observed_support_extent",
      "meaning": "多高度接触依据支撑面与观测顶面，而非薄 robust Z 层。",
      "detail": "test_reveal_contact_heights_use_observed_support_extent(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 345,
      "id": 921
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_reveal_search_schedule_contains_multiple_robot_only_ik_seeds",
      "meaning": "分层日程在不放宽 IK 门限的前提下覆盖多个确定性初值。",
      "detail": "test_reveal_search_schedule_contains_multiple_robot_only_ik_seeds(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 365,
      "id": 922
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_uncertain_blocker_is_rejected_for_push",
      "meaning": "按名称直接表示：test、uncertain、障碍物、is、rejected、for、推动",
      "detail": "test_uncertain_blocker_is_rejected_for_push(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 378,
      "id": 923
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_environment_qposes_expose_base_and_supplemental_pools",
      "meaning": "环境普查候选经统一机器人接口生成并裁剪到关节限位。",
      "detail": "test_environment_qposes_expose_base_and_supplemental_pools(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 397,
      "id": 924
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_hidden_target_conservative_push_requires_completed_survey",
      "meaning": "保守 raw-bounds 推动不得绕过隐藏目标与环境普查门控。",
      "detail": "test_hidden_target_conservative_push_requires_completed_survey(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 409,
      "id": 925
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_sparse_target_with_unresolved_space_requests_reveal_push",
      "meaning": "少量目标点不得掩盖“安全视角已耗尽且遮挡空间仍未知”。",
      "detail": "test_sparse_target_with_unresolved_space_requests_reveal_push(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 457,
      "id": 926
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_resolved_target_does_not_request_reveal_push",
      "meaning": "点云充足且未知面低时保持现有成功抓取路径。",
      "detail": "test_resolved_target_does_not_request_reveal_push(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 478,
      "id": 927
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_unresolved_space_waits_until_safe_view_search_is_exhausted",
      "meaning": "仍有安全视角可探索时不得提前推动。",
      "detail": "test_unresolved_space_waits_until_safe_view_search_is_exhausted(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 495,
      "id": 928
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_reveal_search_honours_relocation_preference",
      "meaning": "多遮挡搜索不得用强制先推覆盖稳定搬移建议。",
      "detail": "test_reveal_search_honours_relocation_preference(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 509,
      "id": 929
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_conservative_raw_bounds_can_recover_underestimated_obb_support",
      "meaning": "普查后可用 raw bounds 修正 OBB 窄边导致的误拒绝。",
      "detail": "test_conservative_raw_bounds_can_recover_underestimated_obb_support(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 576,
      "id": 930
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_target_workspace_lists_only_observed_intruders",
      "meaning": "按名称直接表示：test、目标、工作区、lists、only、observed、intruders",
      "detail": "test_target_workspace_lists_only_observed_intruders(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 596,
      "id": 931
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_workspace_exit_distance_is_geometry_derived_and_directional",
      "meaning": "按名称直接表示：test、工作区、exit、距离、is、几何、derived、and、directional",
      "detail": "test_workspace_exit_distance_is_geometry_derived_and_directional(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 625,
      "id": 932
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_workspace_exit_distance_changes_with_relative_geometry",
      "meaning": "按名称直接表示：test、工作区、exit、距离、changes、with、relative、几何",
      "detail": "test_workspace_exit_distance_changes_with_relative_geometry(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 667,
      "id": 933
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_group_workspace_exit_allows_guarded_lateral_pass",
      "meaning": "整组可横向经过目标，但不得侵入最小目标间隙。",
      "detail": "test_group_workspace_exit_allows_guarded_lateral_pass(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 697,
      "id": 934
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_adjacent_group_direction_cone_keeps_force_transmissive",
      "meaning": "方向锥要包含两侧方向，且全部仍能将力传给被动障碍。",
      "detail": "test_adjacent_group_direction_cone_keeps_force_transmissive(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 732,
      "id": 935
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_side_dominant_workspace_exit_avoids_tight_target_side",
      "meaning": "侧向为主的斜推可绕开紧贴目标一侧，且障碍仍单调退出工作区。",
      "detail": "test_side_dominant_workspace_exit_avoids_tight_target_side(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 748,
      "id": 936
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_workspace_push_radius_adds_observation_uncertainty_buffer",
      "meaning": "按名称直接表示：test、工作区、推动、radius、adds、observation、不确定性、buffer",
      "detail": "test_workspace_push_radius_adds_observation_uncertainty_buffer(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 782,
      "id": 937
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_visible_face_center_shift_is_scaled_by_object_size",
      "meaning": "按名称直接表示：test、可见、face、中心、shift、is、scaled、by、物体、size",
      "detail": "test_visible_face_center_shift_is_scaled_by_object_size(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 808,
      "id": 938
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_push_ik_uses_fixed_pad_site_and_only_pad_collision_geoms",
      "meaning": "按名称直接表示：test、推动、ik、uses、fixed、pad、site、and、only、pad、collision、geoms",
      "detail": "test_push_ik_uses_fixed_pad_site_and_only_pad_collision_geoms(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 829,
      "id": 939
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_push_runtime_tolerates_only_shallow_root_graze",
      "meaning": "执行期容许数值级根部轻擦，但较深根部接触仍必须中止。",
      "detail": "test_push_runtime_tolerates_only_shallow_root_graze(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 868,
      "id": 940
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_push_runtime_tolerates_only_shallow_root_graze.FakeModel.geom",
      "meaning": "按名称直接表示：geom",
      "detail": "geom(geom_id)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 880,
      "id": 941
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_push_runtime_tolerates_only_shallow_root_graze.FakeModel.body",
      "meaning": "按名称直接表示：body",
      "detail": "body(body_id)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 884,
      "id": 942
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_push_lateral_offsets_scale_with_observed_blocker_width",
      "meaning": "按名称直接表示：test、推动、lateral、offsets、scale、with、observed、障碍物、width",
      "detail": "test_push_lateral_offsets_scale_with_observed_blocker_width(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 910,
      "id": 943
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_incremental_clear_accepts_short_progress_without_relaxing_ik",
      "meaning": "按名称直接表示：test、incremental、clear、accepts、short、progress、without、relaxing、ik",
      "detail": "test_incremental_clear_accepts_short_progress_without_relaxing_ik(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 932,
      "id": 944
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_incremental_clear_rejects_long_or_unproductive_push",
      "meaning": "按名称直接表示：test、incremental、clear、rejects、long、or、unproductive、推动",
      "detail": "test_incremental_clear_rejects_long_or_unproductive_push(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 939,
      "id": 945
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_pad_contact_target_stays_upstream_of_observed_surface",
      "meaning": "按名称直接表示：test、pad、接触、目标、stays、upstream、of、observed、表面",
      "detail": "test_pad_contact_target_stays_upstream_of_observed_surface(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 949,
      "id": 946
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_push_surface_uses_outer_observed_face_without_single_outlier",
      "meaning": "按名称直接表示：test、推动、表面、uses、outer、observed、face、without、single、outlier",
      "detail": "test_push_surface_uses_outer_observed_face_without_single_outlier(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 958,
      "id": 947
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_motor_effort_and_tracking_error_use_robot_state_only",
      "meaning": "按名称直接表示：test、motor、effort、and、tracking、error、use、机器人、state、only",
      "detail": "test_motor_effort_and_tracking_error_use_robot_state_only(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 974,
      "id": 948
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_push_progress_reports_along_motion_and_lateral_error",
      "meaning": "按名称直接表示：test、推动、progress、reports、along、motion、and、lateral、error",
      "detail": "test_push_progress_reports_along_motion_and_lateral_error(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 985,
      "id": 949
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_only_intended_blocker_push_collision_requests_rescan",
      "meaning": "按名称直接表示：test、only、intended、障碍物、推动、collision、requests、rescan",
      "detail": "test_only_intended_blocker_push_collision_requests_rescan(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1000,
      "id": 950
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_group_effort_probe_requests_rescan_without_claiming_success",
      "meaning": "整组电流探测未确认滑动时只触发重扫，单障碍仍失败。",
      "detail": "test_group_effort_probe_requests_rescan_without_claiming_success(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1013,
      "id": 951
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_terminal_push_taper_reduces_advance_and_effort_to_below_friction",
      "meaning": "按名称直接表示：test、terminal、推动、taper、reduces、advance、and、effort、to、below、friction",
      "detail": "test_terminal_push_taper_reduces_advance_and_effort_to_below_friction(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1036,
      "id": 952
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_recorded_status_lines_are_burned_into_rgb_frame",
      "meaning": "按名称直接表示：test、recorded、status、lines、are、burned、into、rgb、帧",
      "detail": "test_recorded_status_lines_are_burned_into_rgb_frame(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1053,
      "id": 953
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_effort_observer_detects_loading_then_sliding",
      "meaning": "按名称直接表示：test、effort、observer、detects、loading、then、sliding",
      "detail": "test_effort_observer_detects_loading_then_sliding(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1063,
      "id": 954
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_effort_observer_marks_low_resistance_progress",
      "meaning": "按名称直接表示：test、effort、observer、marks、low、resistance、progress",
      "detail": "test_effort_observer_marks_low_resistance_progress(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1074,
      "id": 955
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_low_resistance_slide_may_exceed_old_no_load_ceiling",
      "meaning": "未触发静摩擦加载峰值的持续推进仍应被识别为滑动。",
      "detail": "test_low_resistance_slide_may_exceed_old_no_load_ceiling(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1083,
      "id": 956
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_push_geometry_guard_rejects_root_but_not_pad_contact",
      "meaning": "按名称直接表示：test、推动、几何、守卫、rejects、root、but、not、pad、接触",
      "detail": "test_push_geometry_guard_rejects_root_but_not_pad_contact(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1093,
      "id": 957
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_confident_stable_blocker_uses_bounded_lag",
      "meaning": "高置信宽底障碍使用有限滞后，不再假设全程静止。",
      "detail": "test_confident_stable_blocker_uses_bounded_lag(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1138,
      "id": 958
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_uncertain_blocker_keeps_stationary_worst_case_lag",
      "meaning": "不确定占用继续保留静止障碍最坏情况守卫。",
      "detail": "test_uncertain_blocker_keeps_stationary_worst_case_lag(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1162,
      "id": 959
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_bounded_lag_samples_only_recent_blocker_positions",
      "meaning": "包络覆盖最大滞后到理想随动之间，不含过旧的静止位置。",
      "detail": "test_bounded_lag_samples_only_recent_blocker_positions(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1187,
      "id": 960
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_bounded_lag_requires_effort_motion_confirmation",
      "meaning": "执行器越过滞后界限前必须由电机努力量确认物体已滑动。",
      "detail": "test_bounded_lag_requires_effort_motion_confirmation(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1198,
      "id": 961
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "GraspCenteringTests.test_only_pointnet_cpu_backend_error_enables_geometric_fallback",
      "meaning": "按名称直接表示：test、only、pointnet、cpu、backend、error、enables、geometric、fallback",
      "detail": "test_only_pointnet_cpu_backend_error_enables_geometric_fallback(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1207,
      "id": 962
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "GraspCenteringTests.test_empty_graspnet_candidates_use_axis_fallback_without_regular_ranker",
      "meaning": "空模型输出应直接进入观测点云主轴候选，不调用常规排序器。",
      "detail": "test_empty_graspnet_candidates_use_axis_fallback_without_regular_ranker(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1217,
      "id": 963
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "GraspCenteringTests._closure_fixture",
      "meaning": "构造一个能被 SO-101 双侧夹垫夹持的观测表面点云。",
      "detail": "_closure_fixture()",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1275,
      "id": 964
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "GraspCenteringTests.test_side_face_center_has_lower_penalty_than_edge",
      "meaning": "按名称直接表示：test、side、face、中心、has、lower、penalty、than、edge",
      "detail": "test_side_face_center_has_lower_penalty_than_edge(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1322,
      "id": 965
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "GraspCenteringTests.test_candidate_center_is_preserved_on_target_side_plane",
      "meaning": "按名称直接表示：test、候选、中心、is、preserved、on、目标、side、plane",
      "detail": "test_candidate_center_is_preserved_on_target_side_plane(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1334,
      "id": 966
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "GraspCenteringTests.test_candidate_center_outside_cloud_is_clamped",
      "meaning": "按名称直接表示：test、候选、中心、outside、点云、is、clamped",
      "detail": "test_candidate_center_outside_cloud_is_clamped(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1343,
      "id": 967
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "GraspCenteringTests.test_engage_point_retains_candidate_side_and_height",
      "meaning": "按名称直接表示：test、engage、点、retains、候选、side、and、height",
      "detail": "test_engage_point_retains_candidate_side_and_height(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1353,
      "id": 968
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "GraspCenteringTests.test_bilateral_support_precedes_lower_score_unilateral_grasp",
      "meaning": "按名称直接表示：test、bilateral、support、precedes、lower、评分、unilateral、抓取",
      "detail": "test_bilateral_support_precedes_lower_score_unilateral_grasp(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1362,
      "id": 969
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "GraspCenteringTests.test_closure_preflight_accepts_bilateral_observed_support",
      "meaning": "按名称直接表示：test、closure、preflight、accepts、bilateral、observed、support",
      "detail": "test_closure_preflight_accepts_bilateral_observed_support(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1384,
      "id": 970
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "GraspCenteringTests.test_preclose_preflight_rejects_target_inside_open_fixed_pad",
      "meaning": "按名称直接表示：test、preclose、preflight、rejects、目标、inside、open、fixed、pad",
      "detail": "test_preclose_preflight_rejects_target_inside_open_fixed_pad(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1395,
      "id": 971
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "RelocationPlanningTests.test_relocation_verification_uses_xy_and_reports_view_dependent_z",
      "meaning": "重扫视角改变 Z 点云中心时，不得误判 XY 放置失败。",
      "detail": "test_relocation_verification_uses_xy_and_reports_view_dependent_z(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1407,
      "id": 972
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "RelocationPlanningTests.test_signed_jaw_directions_are_kept_for_asymmetric_gripper",
      "meaning": "定夹垫从物体相反侧接近时可达性不同，不得去重。",
      "detail": "test_signed_jaw_directions_are_kept_for_asymmetric_gripper(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1417,
      "id": 973
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "RelocationPlanningTests.test_relocation_placement_center_uses_object_center_height",
      "meaning": "放置验证中心使用物体中心高度，夹爪平移保持在 XY 平面。",
      "detail": "test_relocation_placement_center_uses_object_center_height(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1430,
      "id": 974
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "RelocationPlanningTests.test_plan_keeps_blocker_on_platform_and_away_from_target",
      "meaning": "按名称直接表示：test、规划、keeps、障碍物、on、platform、and、away、from、目标",
      "detail": "test_plan_keeps_blocker_on_platform_and_away_from_target(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1453,
      "id": 975
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "RelocationPlanningTests.test_no_plan_when_platform_has_no_free_placement",
      "meaning": "按名称直接表示：test、no、规划、when、platform、has、no、free、placement",
      "detail": "test_no_plan_when_platform_has_no_free_placement(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1485,
      "id": 976
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "BlockerActionPolicyTests.test_compact_graspable_blocker_prefers_relocation",
      "meaning": "按名称直接表示：test、compact、graspable、障碍物、prefers、relocation",
      "detail": "test_compact_graspable_blocker_prefers_relocation(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1499,
      "id": 977
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "BlockerActionPolicyTests.test_large_stable_blocker_prefers_push",
      "meaning": "按名称直接表示：test、large、stable、障碍物、prefers、推动",
      "detail": "test_large_stable_blocker_prefers_push(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1509,
      "id": 978
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "BlockerActionPolicyTests.test_top_surface_layer_uses_support_anchored_height_and_prefers_push",
      "meaning": "按名称直接表示：test、top、表面、layer、uses、support、anchored、height、and、prefers、推动",
      "detail": "test_top_surface_layer_uses_support_anchored_height_and_prefers_push(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1519,
      "id": 979
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "BlockerActionPolicyTests.test_tall_narrow_blocker_does_not_use_unstable_relocation",
      "meaning": "按名称直接表示：test、tall、narrow、障碍物、does、not、use、unstable、relocation",
      "detail": "test_tall_narrow_blocker_does_not_use_unstable_relocation(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1547,
      "id": 980
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "BlockerActionPolicyTests.test_reveal_sweep_rejects_possible_target_shadow",
      "meaning": "按名称直接表示：test、reveal、sweep、rejects、possible、目标、shadow",
      "detail": "test_reveal_sweep_rejects_possible_target_shadow(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1560,
      "id": 981
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "ObservedPathSafetyTests.test_box_primitive_detects_inside_and_rejects_far_points",
      "meaning": "按名称直接表示：test、包围盒、primitive、detects、inside、and、rejects、far、点",
      "detail": "test_box_primitive_detects_inside_and_rejects_far_points(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1575,
      "id": 982
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EpisodeSafetyAuditTests.test_later_success_does_not_erase_earlier_clutter_motion",
      "meaning": "按名称直接表示：test、later、成功、does、not、erase、earlier、障碍物、motion",
      "detail": "test_later_success_does_not_erase_earlier_clutter_motion(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1607,
      "id": 983
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "EpisodeSafetyAuditTests.test_downward_motion_does_not_report_negative_max_lift",
      "meaning": "按名称直接表示：test、downward、motion、does、not、report、negative、max、lift",
      "detail": "test_downward_motion_does_not_report_negative_max_lift(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1632,
      "id": 984
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "GraspNetSessionTests.test_session_cache_loads_model_once",
      "meaning": "按名称直接表示：test、session、cache、loads、model、once",
      "detail": "test_session_cache_loads_model_once(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1647,
      "id": 985
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "GraspNetSessionTests.test_session_cache_loads_model_once.DummyGraspNet.__init__",
      "meaning": "按名称直接表示：init",
      "detail": "__init__(self)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1651,
      "id": 986
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "GraspNetSessionTests.test_session_cache_loads_model_once.DummyGraspNet.grasp_detection",
      "meaning": "按名称直接表示：抓取、detection",
      "detail": "grasp_detection(self, cloud, targets)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1654,
      "id": 987
    },
    {
      "kind": "nested",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_relocation_reachability_caches_pickup_chain_per_jaw.fake_ik",
      "meaning": "按名称直接表示：fake、ik",
      "detail": "fake_ik(*args, **kwargs)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 165,
      "id": 988
    },
    {
      "kind": "nested",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_adjacent_large_group_contacts_the_taller_blocker.observed_blocker",
      "meaning": "按名称直接表示：observed、障碍物",
      "detail": "observed_blocker(name, center, half, seed)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 242,
      "id": 989
    },
    {
      "kind": "nested",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_adjacent_group_rejects_distant_or_small_partner.observed_blocker",
      "meaning": "按名称直接表示：observed、障碍物",
      "detail": "observed_blocker(name, center, half, seed)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 287,
      "id": 990
    },
    {
      "kind": "nested",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_target_workspace_lists_only_observed_intruders.as_blocker",
      "meaning": "按名称直接表示：as、障碍物",
      "detail": "as_blocker(occupancy)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 607,
      "id": 991
    },
    {
      "kind": "nested",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_workspace_exit_distance_changes_with_relative_geometry.required_for",
      "meaning": "按名称直接表示：required、for",
      "detail": "required_for(blocker_x, seed)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 671,
      "id": 992
    },
    {
      "kind": "nested",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_push_runtime_tolerates_only_shallow_root_graze.contacts_at",
      "meaning": "按名称直接表示：contacts、at",
      "detail": "contacts_at(distance)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 887,
      "id": 993
    },
    {
      "kind": "nested",
      "scope": "测试",
      "name": "ObservedOccupancyTests.test_push_geometry_guard_rejects_root_but_not_pad_contact.blocker_at",
      "meaning": "按名称直接表示：障碍物、at",
      "detail": "blocker_at(name, center)",
      "source": "tests/test_end_to_end_optimization.py",
      "line": 1101,
      "id": 994
    },
    {
      "kind": "constant",
      "scope": "测试",
      "name": "CORE_DIR",
      "meaning": "按名称直接表示：CORE、DIR",
      "detail": "Path(__file__).resolve().parents[1] / 'core'",
      "source": "tests/test_grasp_success.py",
      "line": 20,
      "id": 995
    },
    {
      "kind": "class",
      "scope": "测试",
      "name": "RequiredLiftDistanceTests",
      "meaning": "按名称直接表示：RequiredLiftDistanceTests",
      "detail": "class RequiredLiftDistanceTests",
      "source": "tests/test_grasp_success.py",
      "line": 28,
      "id": 996
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "RequiredLiftDistanceTests.test_missing_cloud_uses_legacy_cap",
      "meaning": "按名称直接表示：test、missing、点云、uses、legacy、cap",
      "detail": "test_missing_cloud_uses_legacy_cap(self)",
      "source": "tests/test_grasp_success.py",
      "line": 29,
      "id": 997
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "RequiredLiftDistanceTests.test_cube_cloud_uses_observed_height_plus_clearance",
      "meaning": "按名称直接表示：test、cube、点云、uses、observed、height、plus、clearance",
      "detail": "test_cube_cloud_uses_observed_height_plus_clearance(self)",
      "source": "tests/test_grasp_success.py",
      "line": 34,
      "id": 998
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "RequiredLiftDistanceTests.test_tall_target_keeps_legacy_cap",
      "meaning": "按名称直接表示：test、tall、目标、keeps、legacy、cap",
      "detail": "test_tall_target_keeps_legacy_cap(self)",
      "source": "tests/test_grasp_success.py",
      "line": 42,
      "id": 999
    },
    {
      "kind": "constant",
      "scope": "测试",
      "name": "ROOT_07",
      "meaning": "按名称直接表示：ROOT、07",
      "detail": "Path(__file__).resolve().parents[1]",
      "source": "tests/test_structure_boundaries.py",
      "line": 18,
      "id": 1000
    },
    {
      "kind": "class",
      "scope": "测试",
      "name": "StructureBoundaryTests",
      "meaning": "按名称直接表示：StructureBoundaryTests",
      "detail": "class StructureBoundaryTests",
      "source": "tests/test_structure_boundaries.py",
      "line": 25,
      "id": 1001
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "StructureBoundaryTests.test_runtime_runner_has_no_learning_dependency",
      "meaning": "按名称直接表示：test、runtime、runner、has、no、learning、dependency",
      "detail": "test_runtime_runner_has_no_learning_dependency(self)",
      "source": "tests/test_structure_boundaries.py",
      "line": 26,
      "id": 1002
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "StructureBoundaryTests.test_historical_modules_are_outside_active_tree",
      "meaning": "按名称直接表示：test、historical、modules、are、outside、主动、tree",
      "detail": "test_historical_modules_are_outside_active_tree(self)",
      "source": "tests/test_structure_boundaries.py",
      "line": 37,
      "id": 1003
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "StructureBoundaryTests.test_single_public_entrypoint_is_obvious",
      "meaning": "按名称直接表示：test、single、public、entrypoint、is、obvious",
      "detail": "test_single_public_entrypoint_is_obvious(self)",
      "source": "tests/test_structure_boundaries.py",
      "line": 51,
      "id": 1004
    },
    {
      "kind": "method",
      "scope": "测试",
      "name": "StructureBoundaryTests.test_default_recording_fits_standard_offscreen_framebuffer",
      "meaning": "默认 MP4/GIF 命令不得超过标准场景的离屏 framebuffer。",
      "detail": "test_default_recording_fits_standard_offscreen_framebuffer(self)",
      "source": "tests/test_structure_boundaries.py",
      "line": 60,
      "id": 1005
    }
  ]
};

