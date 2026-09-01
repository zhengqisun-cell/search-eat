#!/usr/bin/env python3
"""Build a compact canvas-based NBV belief and view-overlap report.

Input / 输入:
    ``--result-json``: workflow result containing
    ``result.environment_survey.view_coverage_audit``.
    ``--output``: destination standalone HTML path.

Output / 输出:
    One dependency-free HTML with the project's dark three-column belief-view
    style. It visualizes the final RGB-D platform belief, all estimated
    obstacle OBBs, optional offline truth, accepted camera poses, the complete
    SO-101 pose at each view, and the cells and platform edges contributed by
    each selected view.

Information boundary / 信息边界:
    Online layers use only the recorded RGB-D survey audit. MuJoCo platform
    and object truth is shown only in explicitly labelled, switchable offline
    reference layers; it never participates in NBV decisions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np


def parse_args() -> argparse.Namespace:
    """Parse source/result paths / 解析结果和输出路径。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--title",
        default="Three-obstacle NBV belief and view overlap",
    )
    parser.add_argument(
        "--language",
        choices=("zh", "en"),
        default="zh",
        help="Report interface language; defaults to the existing Chinese UI.",
    )
    return parser.parse_args()


def _compress_ranges(cell_ids: Iterable[int]) -> list[list[int]]:
    """Compress sorted cell IDs into inclusive ranges / 压缩网格编号。"""

    cells = sorted(set(int(cell) for cell in cell_ids))
    if not cells:
        return []
    ranges: list[list[int]] = []
    start = previous = cells[0]
    for cell in cells[1:]:
        if cell == previous + 1:
            previous = cell
            continue
        ranges.append([start, previous])
        start = previous = cell
    ranges.append([start, previous])
    return ranges


def _grid_centers(audit: Mapping[str, object]) -> np.ndarray:
    """Rebuild fine-grid centers from audit metadata / 重建细网格中心。"""

    resolution = float(audit["grid_resolution"])
    x_range = [float(value) for value in audit["grid_x_range"]]
    y_range = [float(value) for value in audit["grid_y_range"]]
    xs = np.arange(x_range[0] + 0.5 * resolution, x_range[1], resolution)
    ys = np.arange(y_range[0] + 0.5 * resolution, y_range[1], resolution)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
    return np.column_stack([grid_x.ravel(), grid_y.ravel()])


def _obstacle_records(
    result: Mapping[str, object],
    audit: Mapping[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Return RGB-D estimates and switchable offline truth obstacle records."""

    snapshots = result.get("offline_observed_obb_audit", ())
    if not isinstance(snapshots, list) or not snapshots:
        return [], []
    objects = snapshots[-1].get("objects", {})
    centers = _grid_centers(audit)
    confident_cells = set(audit["final_cells"]["obstacle_footprint"])
    estimated: list[dict[str, object]] = []
    truth: list[dict[str, object]] = []
    for name, item in sorted(objects.items()):
        if not str(name).startswith("clutter_"):
            continue
        if bool(item.get("estimate_available", False)):
            center_xy = np.asarray(
                item["estimated_center_xyz"][:2],
                dtype=np.float64,
            )
            size_xy = np.asarray(item["estimated_size_xyz"][:2], dtype=np.float64)
            yaw = float(item.get("observed_yaw_rad", 0.0))
            rotation = np.array(
                [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]],
                dtype=np.float64,
            )
            local = (centers - center_xy) @ rotation
            footprint = set(
                int(cell)
                for cell in np.flatnonzero(
                    np.all(np.abs(local) <= 0.5 * size_xy, axis=1)
                )
            )
            included = len(footprint & confident_cells) >= max(
                1,
                int(0.5 * len(footprint)),
            )
            estimated.append(
                {
                    "name": str(name),
                    "center": item["estimated_center_xyz"],
                    "size": item["estimated_size_xyz"],
                    "yaw": yaw,
                    "quality": "confident" if included else "uncertain",
                }
            )
        if item.get("actual_center_xyz") is not None:
            truth.append(
                {
                    "name": f"{name} truth",
                    "center": item["actual_center_xyz"],
                    "size": item["actual_size_xyz"],
                    "yaw": float(item.get("actual_yaw_rad", 0.0)),
                }
            )
    return estimated, truth


def _robot_geometry_snapshots(
    payload: Mapping[str, object],
    audit: Mapping[str, object],
    source_path: Path,
) -> tuple[list[list[dict[str, object]]], list[dict[str, object]]]:
    """Build per-view SO-101 geometry and actual camera axes with FK.

    Input / 输入:
        The recorded scene XML and each accepted view's six-joint ``qpos``.

    Output / 输出:
        World-frame geometry OBBs and the actual wrist-camera optical axis for
        each accepted view. This data is visualization-only and never feeds
        back into online planning.
    """

    empty = ([[] for _ in audit["views"]], [{} for _ in audit["views"]])
    xml_value = payload.get("xml")
    if not isinstance(xml_value, str) or not xml_value:
        return empty
    xml_path = Path(xml_value).expanduser()
    if not xml_path.is_absolute():
        xml_path = (source_path.parent / xml_path).resolve()
    if not xml_path.is_file():
        return empty

    try:
        import mujoco

        model = mujoco.MjModel.from_xml_path(str(xml_path))
        base_body_id = int(model.body("base").id)
        camera_id = int(model.camera("wrist_cam").id)
    except (ImportError, KeyError, ValueError):
        return empty

    robot_body_ids = {base_body_id}
    changed = True
    while changed:
        changed = False
        for body_id in range(1, model.nbody):
            if body_id in robot_body_ids:
                continue
            if int(model.body_parentid[body_id]) in robot_body_ids:
                robot_body_ids.add(body_id)
                changed = True
    robot_geom_ids = [
        geom_id
        for geom_id in range(model.ngeom)
        if int(model.geom_bodyid[geom_id]) in robot_body_ids
    ]

    snapshots: list[list[dict[str, object]]] = []
    camera_poses: list[dict[str, object]] = []
    plane_z = float(audit.get("platform_plane_z") or 0.05)
    for view in audit["views"]:
        qpos = view.get("qpos")
        if not isinstance(qpos, list) or len(qpos) < 6:
            snapshots.append([])
            camera_poses.append({})
            continue
        data = mujoco.MjData(model)
        data.qpos[:6] = np.asarray(qpos[:6], dtype=np.float64)
        mujoco.mj_forward(model, data)
        records: list[dict[str, object]] = []
        seen: set[tuple[object, ...]] = set()
        for geom_id in robot_geom_ids:
            body_id = int(model.geom_bodyid[geom_id])
            rotation = np.asarray(data.geom_xmat[geom_id], dtype=np.float64).reshape(3, 3)
            local_aabb = np.asarray(model.geom_aabb[geom_id], dtype=np.float64)
            center = np.asarray(data.geom_xpos[geom_id], dtype=np.float64) + (
                rotation @ local_aabb[:3]
            )
            size = 2.0 * local_aabb[3:]
            part = str(model.body(body_id).name or f"body_{body_id}")
            signature = (
                part,
                *np.round(center, 6),
                *np.round(size, 6),
                *np.round(rotation.ravel(), 6),
            )
            if signature in seen:
                continue
            seen.add(signature)
            records.append(
                {
                    "name": str(model.geom(geom_id).name or f"geom_{geom_id}"),
                    "part": part,
                    "center": center.tolist(),
                    "size": size.tolist(),
                    "rotation": rotation.tolist(),
                }
            )
        snapshots.append(records)
        camera_position = np.asarray(data.cam_xpos[camera_id], dtype=np.float64)
        camera_rotation = np.asarray(
            data.cam_xmat[camera_id],
            dtype=np.float64,
        ).reshape(3, 3)
        optical_axis = -camera_rotation[:, 2]
        distance = 0.20
        if optical_axis[2] < -1e-8:
            platform_distance = (plane_z - camera_position[2]) / optical_axis[2]
            if platform_distance > 0.0:
                distance = float(np.clip(platform_distance, 0.12, 0.45))
        camera_poses.append(
            {
                "position": camera_position.tolist(),
                "axis": optical_axis.tolist(),
                "rayEnd": (camera_position + distance * optical_axis).tolist(),
            }
        )
    return snapshots, camera_poses


def _belief_payload(
    payload: Mapping[str, object],
    *,
    title: str,
    source_path: Path,
) -> dict[str, object]:
    """Convert one workflow result into compact browser data / 构建页面数据。"""

    result = payload.get("result", payload)
    survey = result.get("environment_survey", {})
    audit = survey.get("view_coverage_audit")
    if not isinstance(audit, dict) or not audit.get("views"):
        raise SystemExit(
            "result JSON has no environment_survey.view_coverage_audit; "
            "rerun the scan with the current controller"
        )
    estimated, truth = _obstacle_records(result, audit)
    robot_snapshots, camera_poses = _robot_geometry_snapshots(
        payload,
        audit,
        source_path,
    )
    decisions = {
        str(record.get("selected", {}).get("name", "")): record.get("selected", {})
        for record in survey.get("decisions", ())
        if record.get("selected")
    }
    inferred_bounds = survey.get("inferred_platform_bounds_xy")
    observed_bounds = survey.get("observed_platform_bounds_xy")
    if inferred_bounds is None:
        inferred_bounds = observed_bounds
    if observed_bounds is None:
        observed_bounds = inferred_bounds
    platform_audits = result.get("offline_platform_boundary_audit", ())
    platform_audit = (
        platform_audits[-1]
        if isinstance(platform_audits, list) and platform_audits
        else {}
    )
    actual_center = platform_audit.get("actual_center_xy", [0.23, 0.0])
    actual_size = platform_audit.get("actual_size_xy", [0.2, 0.54])
    actual_top = float(platform_audit.get("actual_top_z", 0.05))

    views: list[dict[str, object]] = []
    platform_center = [
        0.5 * (float(inferred_bounds[0][0]) + float(inferred_bounds[0][1])),
        0.5 * (float(inferred_bounds[1][0]) + float(inferred_bounds[1][1])),
        float(audit.get("platform_plane_z") or 0.05),
    ]
    for index, view in enumerate(audit["views"]):
        selected = decisions.get(str(view["name"]), {})
        camera_pose = camera_poses[index]
        planned_look_at = selected.get("look_at")
        axis_error_degrees = None
        if camera_pose and planned_look_at is not None:
            planned_axis = np.asarray(planned_look_at, dtype=np.float64) - np.asarray(
                camera_pose["position"],
                dtype=np.float64,
            )
            planned_norm = float(np.linalg.norm(planned_axis))
            if planned_norm > 1e-9:
                planned_axis /= planned_norm
                axis_error_degrees = float(
                    np.degrees(
                        np.arccos(
                            np.clip(
                                np.dot(planned_axis, camera_pose["axis"]),
                                -1.0,
                                1.0,
                            )
                        )
                    )
                )
        views.append(
            {
                "index": index,
                "name": str(view["name"]),
                "mode": str(view["mode"]),
                "position": camera_pose.get(
                    "position",
                    view.get("camera_position"),
                ),
                "lookAt": camera_pose.get(
                    "rayEnd",
                    selected.get("look_at", platform_center),
                ),
                "opticalAxis": camera_pose.get("axis"),
                "plannedLookAt": planned_look_at,
                "axisErrorDegrees": axis_error_degrees,
                "newRanges": _compress_ranges(view["new_resolved_cells"]),
                "overlapRanges": _compress_ranges(
                    view["repeated_resolved_cells"]
                ),
                "newCount": len(view["new_resolved_cells"]),
                "overlapCount": len(view["repeated_resolved_cells"]),
                "overlapRatio": float(view["resolved_overlap_ratio"]),
                "newEdges": list(view["new_edge_ids"]),
                "repeatedEdges": list(view["repeated_edge_ids"]),
                "objects": list(view["clutter_names"]),
                "qpos": list(view.get("qpos") or ()),
                "robotGeoms": robot_snapshots[index],
            }
        )

    final_cells = audit["final_cells"]
    return {
        "title": title,
        "source": str(source_path),
        "planeZ": float(audit.get("platform_plane_z") or 0.05),
        "resolution": float(audit["grid_resolution"]),
        "grid": {
            "origin": [audit["grid_x_range"][0], audit["grid_y_range"][0]],
            "rows": int(audit["grid_shape"][0]),
            "columns": int(audit["grid_shape"][1]),
        },
        "inferredBounds": {
            "x": inferred_bounds[0],
            "y": inferred_bounds[1],
        },
        "observedBounds": {
            "x": observed_bounds[0],
            "y": observed_bounds[1],
        },
        "cellRanges": {
            "domain": _compress_ranges(final_cells["platform_domain"]),
            "observed": _compress_ranges(final_cells["observed_platform"]),
            "unknown": _compress_ranges(final_cells["unknown"]),
            "occupancy": _compress_ranges(final_cells["obstacle_footprint"]),
            "resolvedShadow": _compress_ranges(final_cells["resolved_shadow"]),
            "unverifiedShadow": _compress_ranges(final_cells["unverified_shadow"]),
            "unattributedTarget": _compress_ranges(
                final_cells["unattributed_target_hypothesis"]
            ),
        },
        "edges": list(audit["edges"]),
        "estimatedObstacles": estimated,
        "truthObstacles": truth,
        "truthPlatform": {
            "name": "actual platform",
            "center": [actual_center[0], actual_center[1], actual_top * 0.5],
            "size": [actual_size[0], actual_size[1], actual_top],
            "yaw": 0.0,
        },
        "robotBase": {
            "origin": [0.0, 0.0, 0.0],
            "footprint": {"x": [-0.07, 0.07], "y": [-0.07, 0.07]},
        },
        "views": views,
        "metrics": {
            "accounted": float(survey.get("coverage_ratio", 0.0)),
            "plane": float(survey.get("plane_coverage_ratio", 0.0)),
            "free": float(survey.get("free_space_coverage_ratio", 0.0)),
            "boundary": bool(survey.get("platform_boundary_complete", False)),
            "dynamicViews": int(survey.get("successful_dynamic_views", 0)),
            "domainCells": len(final_cells["platform_domain"]),
            "observedCells": len(final_cells["observed_platform"]),
            "unknownCells": len(final_cells["unknown"]),
            "occupancyCells": len(final_cells["obstacle_footprint"]),
            "unattributedRegions": int(
                survey.get("unattributed_target_regions", 0)
            ),
            "stopReason": str(survey.get("stop_reason", "unknown")),
            "complete": bool(survey.get("coverage_met", False)),
        },
    }


HTML_TEMPLATE = r'''<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__TITLE__</title>
  <style>
    :root { color-scheme: dark; --bg:#101418; --panel:#181e23; --line:#36424b; --text:#eef2f3; --muted:#9eabb3; --observed:#51b7c8; --domain:#70c18c; --scanned:#4cbea9; --unknown:#7f8990; --shadow:#9d78d1; --obstacle:#df745d; --truth:#f29a58; --platform:#c9a778; --base:#e4d35d; --camera:#efe272; --new:#58d68d; --overlap:#f3b34c; }
    * { box-sizing:border-box; }
    body { margin:0; min-height:100vh; background:var(--bg); color:var(--text); font:14px/1.5 system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; letter-spacing:0; }
    header { min-height:68px; padding:12px 18px; border-bottom:1px solid var(--line); display:flex; align-items:center; justify-content:space-between; gap:18px; background:#151a1f; }
    h1 { margin:0; font-size:18px; font-weight:650; }
    .subtitle { margin-top:2px; color:var(--muted); font-size:12px; }
    .status { flex:0 0 auto; padding:5px 9px; border:1px solid #4f8f65; border-radius:4px; color:#95dfad; background:#19271e; font-size:12px; }
    .status.incomplete { border-color:#9a654e; color:#f2ad8f; background:#2a1d19; }
    main { display:grid; grid-template-columns:minmax(230px,280px) minmax(0,1fr) minmax(270px,330px); min-height:calc(100vh - 68px); }
    aside { padding:16px; background:var(--panel); overflow:auto; }
    aside:first-child { border-right:1px solid var(--line); } aside:last-child { border-left:1px solid var(--line); }
    h2 { margin:18px 0 8px; font-size:13px; font-weight:650; color:#d7dfe3; } h2:first-child { margin-top:0; }
    .metric-grid { display:grid; grid-template-columns:1fr 1fr; gap:1px; border:1px solid var(--line); background:var(--line); }
    .metric { min-height:60px; padding:8px; background:#171d21; } .metric strong { display:block; font-size:17px; font-weight:650; color:#fff; } .metric span { display:block; color:var(--muted); font-size:11px; }
    .layer-list { border-top:1px solid var(--line); } .layer { display:grid; grid-template-columns:18px 13px 1fr; align-items:center; gap:8px; min-height:38px; border-bottom:1px solid var(--line); cursor:pointer; user-select:none; }
    .layer input { margin:0; } .swatch { width:11px; height:11px; border-radius:2px; background:var(--swatch); } .layer small { display:block; color:var(--muted); }
    .viewer { position:relative; min-height:620px; overflow:hidden; background:#0d1114; } canvas { display:block; width:100%; height:100%; cursor:grab; touch-action:none; } canvas.dragging { cursor:grabbing; } canvas.panning { cursor:move; }
    .viewer-help { position:absolute; left:14px; bottom:14px; padding:7px 9px; border:1px solid var(--line); border-radius:4px; color:var(--muted); background:rgba(16,20,24,.9); font-size:11px; pointer-events:none; }
    .viewer-button { position:absolute; top:14px; min-height:34px; border:1px solid #596771; border-radius:4px; color:var(--text); background:#1d252a; cursor:pointer; } .viewer-button:hover { background:#273138; }
    .reset-button { right:14px; min-width:72px; }
    .pan-button { right:94px; width:38px; font-size:18px; line-height:1; } .pan-button.active { border-color:#d5b94f; color:#fff08a; background:#3a3218; }
    .callout { padding:10px; border-left:3px solid var(--new); background:#18231c; color:#e7e0d4; } .callout strong { color:#9ce8b5; }
    select { width:100%; min-height:36px; border:1px solid #596771; border-radius:4px; color:var(--text); background:#11171b; padding:6px 8px; }
    dl { margin:0; border-top:1px solid var(--line); } dt,dd { margin:0; padding:7px 0; border-bottom:1px solid var(--line); } dt { color:var(--muted); font-size:11px; } dd { padding-top:0; color:#e7edef; overflow-wrap:anywhere; }
    code { color:#c8d7de; font:11px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace; } .note { color:var(--muted); font-size:12px; }
    .view-row { padding:8px 0; border-bottom:1px solid var(--line); } .view-row strong { font-size:12px; } .view-row small { display:block; color:var(--muted); }
    @media (max-width:980px) { main { grid-template-columns:230px minmax(0,1fr); } aside:last-child { grid-column:1/-1; border-left:0; border-top:1px solid var(--line); } .viewer { min-height:560px; } }
    @media (max-width:680px) { header { align-items:flex-start; } main { display:block; } aside:first-child { border-right:0; border-bottom:1px solid var(--line); } .viewer { height:62vh; min-height:440px; } .status { display:none; } }
  </style>
</head>
<body>
  <header><div><h1 id="title"></h1><div class="subtitle" id="subtitle"></div></div><div class="status" id="status"></div></header>
  <main>
    <aside>
      <h2>核心状态 / Core State</h2>
      <div class="metric-grid">
        <div class="metric"><strong id="freeMetric"></strong><span>自由工作区覆盖</span></div>
        <div class="metric"><strong id="planeMetric"></strong><span>直接平台观测</span></div>
        <div class="metric"><strong id="boundaryMetric"></strong><span>平台边界状态</span></div>
        <div class="metric"><strong id="viewMetric"></strong><span>HOME + dynamic NBV</span></div>
      </div>
      <h2>显示层 / Layers</h2>
      <div class="layer-list">
        <label class="layer"><input id="showDomain" type="checkbox" checked><span class="swatch" style="--swatch:var(--domain)"></span><span>在线平台域<small>RGB-D closed domain</small></span></label>
        <label class="layer"><input id="showObserved" type="checkbox" checked><span class="swatch" style="--swatch:var(--scanned)"></span><span>已观测平台网格<small>direct RGB-D support</small></span></label>
        <label class="layer"><input id="showUnknown" type="checkbox" checked><span class="swatch" style="--swatch:var(--unknown)"></span><span>剩余未知网格<small>unresolved domain cells</small></span></label>
        <label class="layer"><input id="showOccupancy" type="checkbox" checked><span class="swatch" style="--swatch:var(--obstacle)"></span><span>高置信障碍 footprint<small>counts toward coverage</small></span></label>
        <label class="layer"><input id="showShadow" type="checkbox" checked><span class="swatch" style="--swatch:var(--shadow)"></span><span>阴影信念<small>blocker-attributed unknown</small></span></label>
        <label class="layer"><input id="showEstimated" type="checkbox" checked><span class="swatch" style="--swatch:#f09a83"></span><span>全部 RGB-D 障碍 OBB<small>including uncertain occupancy</small></span></label>
        <label class="layer"><input id="showEdges" type="checkbox" checked><span class="swatch" style="--swatch:#d9e0e3"></span><span>平台边缘 E1...<small>view-attributed edge evidence</small></span></label>
        <label class="layer"><input id="showCameras" type="checkbox" checked><span class="swatch" style="--swatch:var(--camera)"></span><span>有效相机视角<small>accepted HOME + NBV poses</small></span></label>
        <label class="layer"><input id="showRobot" type="checkbox" checked><span class="swatch" style="--swatch:#e6ba4c"></span><span>所选机械臂姿态<small>full SO-101 at selected view</small></span></label>
        <label class="layer"><input id="showNew" type="checkbox" checked><span class="swatch" style="--swatch:var(--new)"></span><span>所选视角新增网格<small>first resolved by this view</small></span></label>
        <label class="layer"><input id="showOverlap" type="checkbox" checked><span class="swatch" style="--swatch:var(--overlap)"></span><span>所选视角重叠网格<small>already resolved earlier</small></span></label>
        <label class="layer"><input id="showTruth" type="checkbox"><span class="swatch" style="--swatch:var(--truth)"></span><span>离线真值参照<small>never used by NBV</small></span></label>
        <label class="layer"><input id="showBase" type="checkbox" checked><span class="swatch" style="--swatch:var(--base)"></span><span>SO-101 底座<small>baseframe reference</small></span></label>
      </div>
      <h2>网格计数 / Cell Counts</h2>
      <dl id="counts"></dl>
    </aside>
    <section class="viewer"><canvas id="scene"></canvas><button id="panMode" class="viewer-button pan-button" type="button" title="平移视图 / Pan view" aria-label="平移视图 / Pan view">✥</button><button id="reset" class="viewer-button reset-button" type="button">Reset</button><div class="viewer-help">左键旋转 · 中键/右键自由拖动 · ✥ 触控平移 · 滚轮缩放</div></section>
    <aside>
      <h2>视角审计 / View Audit</h2>
      <select id="viewSelect"><option value="-1">Final belief · all views</option></select>
      <div class="callout" id="viewSummary">选择一个视角查看它新发现和重复观察的网格。</div>
      <h2>所选视角 / Selected View</h2><dl id="viewDetails"></dl>
      <h2>全部有效视角 / Accepted Views</h2><div id="viewList"></div>
      <h2>数据边界 / Data Boundary</h2>
      <p class="note">平台、网格、阴影、RGB-D OBB、相机与边缘归属来自在线观测审计。橙色真值层仅用于离线比较，默认关闭且不参与任何决策。</p>
      <p class="note">机械臂模型与腕部相机光轴由该视角记录的关节位置离线正运动学生成，只用于复现当时姿态；主图线段表示实际光轴，而不是候选生成时的计划注视点。</p>
      <p class="note">Source:<br><code id="source"></code></p>
    </aside>
  </main>
  <script>
    "use strict";
    const belief = __BELIEF_JSON__;
    const expandRanges = ranges => { const cells=[]; for (const [a,b] of ranges) for (let c=a;c<=b;c+=1) cells.push(c); return cells; };
    const finalCells = Object.fromEntries(Object.entries(belief.cellRanges).map(([key,value]) => [key,expandRanges(value)]));
    belief.views.forEach(item => { item.newCells=expandRanges(item.newRanges); item.overlapCells=expandRanges(item.overlapRanges); });
    const canvas=document.getElementById("scene"), ctx=canvas.getContext("2d");
    const controls=Object.fromEntries(["showDomain","showObserved","showUnknown","showOccupancy","showShadow","showEstimated","showEdges","showCameras","showRobot","showNew","showOverlap","showTruth","showBase"].map(id => [id,document.getElementById(id)]));
    const camera={yaw:-0.72,pitch:0.93,zoom:1,panX:0,panY:0,panMode:false,dragging:false,dragMode:"rotate",x:0,y:0}; let selectedView=-1;
    const center=[0.235,0,0.085];
    function resize(){const ratio=Math.min(2,window.devicePixelRatio||1),r=canvas.getBoundingClientRect();canvas.width=Math.max(1,Math.round(r.width*ratio));canvas.height=Math.max(1,Math.round(r.height*ratio));ctx.setTransform(ratio,0,0,ratio,0,0);draw();}
    function cameraSpace(p){const dx=p[0]-center[0],dy=p[1]-center[1],dz=p[2]-center[2],cy=Math.cos(camera.yaw),sy=Math.sin(camera.yaw),cp=Math.cos(camera.pitch),sp=Math.sin(camera.pitch),x1=cy*dx-sy*dy,y1=sy*dx+cy*dy;return{x:x1,y:cp*y1-sp*dz,z:sp*y1+cp*dz};}
    function project(p){const q=cameraSpace(p),r=canvas.getBoundingClientRect(),scale=Math.min(r.width/.78,r.height/.62)*camera.zoom;return{x:r.width*.51+camera.panX+q.x*scale,y:r.height*.42+camera.panY-q.z*scale,depth:q.y};}
    function polygon(points,fill,stroke,width=1,dash=[]){const p=points.map(project);ctx.save();ctx.beginPath();ctx.moveTo(p[0].x,p[0].y);for(let i=1;i<p.length;i+=1)ctx.lineTo(p[i].x,p[i].y);ctx.closePath();if(fill){ctx.fillStyle=fill;ctx.fill();}if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.stroke();}ctx.restore();}
    function line(a,b,color,width=1,dash=[]){const p=project(a),q=project(b);ctx.save();ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.stroke();ctx.restore();}
    function label(point,text,color,ox=8,oy=-8){const p=project(point);ctx.save();ctx.font="12px system-ui,sans-serif";const w=ctx.measureText(text).width+12;ctx.fillStyle="rgba(12,16,19,.88)";ctx.fillRect(p.x+ox-4,p.y+oy-13,w,20);ctx.fillStyle=color;ctx.fillText(text,p.x+ox+2,p.y+oy+1);ctx.restore();}
    const rectangle=(b,z)=>[[b.x[0],b.y[0],z],[b.x[1],b.y[0],z],[b.x[1],b.y[1],z],[b.x[0],b.y[1],z]];
    function cellRectangle(id,z,inset=.00035){const row=Math.floor(id/belief.grid.columns),column=id%belief.grid.columns,x=belief.grid.origin[0]+(column+.5)*belief.resolution,y=belief.grid.origin[1]+(row+.5)*belief.resolution,h=belief.resolution/2-inset;return[[x-h,y-h,z],[x+h,y-h,z],[x+h,y+h,z],[x-h,y+h,z]];}
    function drawCells(cells,z,fill,stroke=null,width=.6){for(const id of cells)polygon(cellRectangle(id,z),fill,stroke,width);}
    function boxVertices(box){const h=[box.size[0]/2,box.size[1]/2,box.size[2]/2],yaw=box.yaw||0,c=Math.cos(yaw),s=Math.sin(yaw),rotation=box.rotation||[[c,-s,0],[s,c,0],[0,0,1]],v=[];for(const zs of[-1,1])for(const ys of[-1,1])for(const xs of[-1,1]){const local=[xs*h[0],ys*h[1],zs*h[2]];v.push([box.center[0]+rotation[0][0]*local[0]+rotation[0][1]*local[1]+rotation[0][2]*local[2],box.center[1]+rotation[1][0]*local[0]+rotation[1][1]*local[1]+rotation[1][2]*local[2],box.center[2]+rotation[2][0]*local[0]+rotation[2][1]*local[1]+rotation[2][2]*local[2]]);}return v;}
    function drawBox(box,fill,stroke,labelColor,dash=[]){const v=boxVertices(box),faces=[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]];faces.map(indices=>({indices,depth:indices.reduce((sum,i)=>sum+project(v[i]).depth,0)/4})).sort((a,b)=>a.depth-b.depth).forEach(face=>polygon(face.indices.map(i=>v[i]),fill,stroke,1.2,dash));label([box.center[0],box.center[1],box.center[2]+box.size[2]/2],box.name,labelColor);}
    function drawRobotGeometry(box){const palette={base:["rgba(194,151,42,.40)","#e6ba4c"],shoulder:["rgba(217,167,44,.42)","#efc456"],upper_arm:["rgba(229,179,55,.42)","#f5cf67"],lower_arm:["rgba(238,191,65,.42)","#f8d97b"],wrist:["rgba(239,201,89,.44)","#f7df91"],gripper:["rgba(232,209,128,.46)","#f7e9b2"],moving_jaw_so101_v1:["rgba(232,209,128,.46)","#f7e9b2"]},colors=palette[box.part]||["rgba(222,181,72,.42)","#f1cf72"],v=boxVertices(box),faces=[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]];faces.map(indices=>({indices,depth:indices.reduce((sum,i)=>sum+project(v[i]).depth,0)/4})).sort((a,b)=>a.depth-b.depth).forEach(face=>polygon(face.indices.map(i=>v[i]),colors[0],colors[1],.8));}
    function drawCamera(view,index,active){if(!view.position)return;const p=project(view.position);ctx.save();ctx.beginPath();ctx.arc(p.x,p.y,active?7:5,0,Math.PI*2);ctx.fillStyle=active?"#efe272":"#aab6bc";ctx.fill();ctx.strokeStyle="#101418";ctx.lineWidth=2;ctx.stroke();ctx.restore();line(view.position,view.lookAt,active?"#efe272":"rgba(185,196,202,.6)",1.2,[5,4]);label(view.position,`V${index}`,active?"#fff08a":"#c6d0d5",8,-7);}
    function drawEdge(edge){const n=edge.normal_xy,b=belief.inferredBounds,points=[],eps=1e-9,z=belief.planeZ+.004;for(const x of b.x){if(Math.abs(n[1])>eps){const y=(edge.offset-n[0]*x)/n[1];if(y>=b.y[0]-eps&&y<=b.y[1]+eps)points.push([x,y,z]);}}for(const y of b.y){if(Math.abs(n[0])>eps){const x=(edge.offset-n[1]*y)/n[0];if(x>=b.x[0]-eps&&x<=b.x[1]+eps)points.push([x,y,z]);}}const unique=points.filter((p,i)=>points.findIndex(q=>Math.hypot(p[0]-q[0],p[1]-q[1])<1e-6)===i);if(unique.length<2)return;let pair=[unique[0],unique[1]],distance=-1;for(let i=0;i<unique.length;i+=1)for(let j=i+1;j<unique.length;j+=1){const d=Math.hypot(unique[i][0]-unique[j][0],unique[i][1]-unique[j][1]);if(d>distance){distance=d;pair=[unique[i],unique[j]];}}line(pair[0],pair[1],"#d9e0e3",1.6);label([(pair[0][0]+pair[1][0])/2,(pair[0][1]+pair[1][1])/2,z],edge.id,"#eef2f3",5,-5);}
    function drawBase(){const b=belief.robotBase,z=.001;polygon(rectangle(b.footprint,z),"rgba(228,211,93,.14)","rgba(228,211,93,.95)",1.5);line(b.origin,[0,0,.075],"#f2e67c",2,[4,3]);label([0,0,.075],"SO-101 baseframe","#f2e67c");}
    function draw(){const r=canvas.getBoundingClientRect();ctx.clearRect(0,0,r.width,r.height);if(controls.showTruth.checked)drawBox(belief.truthPlatform,"rgba(201,167,120,.05)","rgba(201,167,120,.85)","#e0c398",[8,4]);if(controls.showBase.checked)drawBase();if(controls.showDomain.checked){polygon(rectangle(belief.inferredBounds,belief.planeZ),"rgba(112,193,140,.10)","rgba(112,193,140,.95)",1.7);}
      if(controls.showUnknown.checked)drawCells(finalCells.unknown,belief.planeZ+.001,"rgba(127,137,144,.24)");
      if(controls.showObserved.checked)drawCells(finalCells.observed,belief.planeZ+.0014,"rgba(76,190,169,.42)");
      if(controls.showOccupancy.checked)drawCells(finalCells.occupancy,belief.planeZ+.002,"rgba(223,116,93,.78)","#f49a83",.9);
      if(controls.showShadow.checked){drawCells(finalCells.resolvedShadow,belief.planeZ+.0023,"rgba(157,120,209,.58)");drawCells(finalCells.unverifiedShadow,belief.planeZ+.0026,"rgba(243,179,76,.68)");}
      if(selectedView>=0){const v=belief.views[selectedView];if(controls.showOverlap.checked)drawCells(v.overlapCells,belief.planeZ+.003,"rgba(243,179,76,.52)");if(controls.showNew.checked)drawCells(v.newCells,belief.planeZ+.0035,"rgba(88,214,141,.70)","#9ce8b5",.8);}
      if(controls.showEdges.checked)belief.edges.forEach(drawEdge);
      if(controls.showTruth.checked)belief.truthObstacles.forEach(box=>drawBox(box,"rgba(242,154,88,.04)","rgba(242,154,88,.85)","#ffc28f",[5,3]));
      if(controls.showEstimated.checked)belief.estimatedObstacles.forEach(box=>drawBox(box,box.quality==="confident"?"rgba(223,116,93,.24)":"rgba(243,179,76,.15)",box.quality==="confident"?"#f4977f":"#f3b34c",box.quality==="confident"?"#f4a08c":"#ffd184",box.quality==="confident"?[]:[4,3]));
      if(selectedView>=0&&controls.showRobot.checked)belief.views[selectedView].robotGeoms.forEach(drawRobotGeometry);
      if(controls.showCameras.checked)belief.views.forEach((v,i)=>drawCamera(v,i,selectedView===i));
    }
    function updateSelection(){selectedView=Number(document.getElementById("viewSelect").value);const details=document.getElementById("viewDetails"),summary=document.getElementById("viewSummary");if(selectedView<0){summary.innerHTML=`最终信念包含 <strong>${belief.views.length-1} 个自主 NBV</strong>；请选择视角查看新增与重叠。`;details.innerHTML="<dt>Display</dt><dd>Final fused belief</dd>";}else{const v=belief.views[selectedView],qpos=v.qpos.length?v.qpos.map(value=>Number(value).toFixed(3)).join(", "):"-",axis=v.opticalAxis?v.opticalAxis.map(value=>Number(value).toFixed(3)).join(", "):"-",planned=v.plannedLookAt?v.plannedLookAt.map(value=>Number(value).toFixed(3)).join(", "):"-",axisError=v.axisErrorDegrees===null?"-":`${Number(v.axisErrorDegrees).toFixed(1)} deg`;summary.innerHTML=`V${selectedView} 新解析 <strong>${v.newCount}</strong> 格，与旧视角重叠 <strong>${v.overlapCount}</strong> 格（${(v.overlapRatio*100).toFixed(1)}%）。`;details.innerHTML=`<dt>Name</dt><dd><code>${v.name}</code></dd><dt>Mode</dt><dd>${v.mode}</dd><dt>Robot qpos</dt><dd><code>[${qpos}]</code></dd><dt>Robot geometry</dt><dd>${v.robotGeoms.length} OBBs</dd><dt>Actual camera axis</dt><dd><code>[${axis}]</code></dd><dt>Planned look-at</dt><dd><code>[${planned}]</code></dd><dt>Plan/actual angle</dt><dd>${axisError}</dd><dt>New edges</dt><dd>${v.newEdges.join(", ")||"-"}</dd><dt>Repeated edges</dt><dd>${v.repeatedEdges.join(", ")||"-"}</dd><dt>Objects seen</dt><dd>${v.objects.join(", ")||"-"}</dd>`;}draw();}
    function initialize(){document.getElementById("title").textContent=belief.title;document.getElementById("subtitle").textContent=`${belief.metrics.dynamicViews} dynamic NBV · free-space coverage ${(belief.metrics.free*100).toFixed(2)}% · ${belief.metrics.stopReason}`;const status=document.getElementById("status");status.textContent=belief.metrics.complete?"WORKSPACE NBV COMPLETE":"WORKSPACE NBV INCOMPLETE";status.classList.toggle("incomplete",!belief.metrics.complete);document.getElementById("freeMetric").textContent=`${(belief.metrics.free*100).toFixed(2)}%`;document.getElementById("planeMetric").textContent=`${(belief.metrics.plane*100).toFixed(2)}%`;document.getElementById("boundaryMetric").textContent=belief.metrics.boundary?"DIRECT":"OPEN";document.getElementById("viewMetric").textContent=belief.views.length;document.getElementById("counts").innerHTML=`<dt>Platform domain</dt><dd>${belief.metrics.domainCells}</dd><dt>Observed platform</dt><dd>${belief.metrics.observedCells}</dd><dt>Unknown</dt><dd>${belief.metrics.unknownCells}</dd><dt>Confident obstacle footprint</dt><dd>${belief.metrics.occupancyCells}</dd><dt>Unattributed target regions</dt><dd>${belief.metrics.unattributedRegions}</dd>`;document.getElementById("source").textContent=belief.source;const select=document.getElementById("viewSelect"),list=document.getElementById("viewList");belief.views.forEach((v,i)=>{const option=document.createElement("option");option.value=i;option.textContent=`V${i} · ${v.mode} · +${v.newCount}`;select.appendChild(option);const row=document.createElement("div");row.className="view-row";row.innerHTML=`<strong>V${i} · ${v.mode}</strong><small>+${v.newCount} new · ${v.overlapCount} overlap · edges ${v.newEdges.join(",")||"-"} · ${v.objects.join(",")||"no object"}</small>`;list.appendChild(row);});select.addEventListener("change",updateSelection);updateSelection();}
    const panButton=document.getElementById("panMode");function setPanMode(enabled){camera.panMode=enabled;panButton.classList.toggle("active",enabled);panButton.setAttribute("aria-pressed",String(enabled));canvas.classList.toggle("panning",enabled&&!camera.dragging);}canvas.addEventListener("contextmenu",e=>e.preventDefault());canvas.addEventListener("pointerdown",e=>{e.preventDefault();camera.dragging=true;camera.dragMode=camera.panMode||e.button===1||e.button===2?"pan":"rotate";camera.x=e.clientX;camera.y=e.clientY;canvas.classList.toggle("dragging",camera.dragMode==="rotate");canvas.classList.toggle("panning",camera.dragMode==="pan");canvas.setPointerCapture(e.pointerId);});canvas.addEventListener("pointermove",e=>{if(!camera.dragging)return;const dx=e.clientX-camera.x,dy=e.clientY-camera.y;if(camera.dragMode==="pan"){camera.panX+=dx;camera.panY+=dy;}else{camera.yaw+=dx*.008;camera.pitch=Math.max(.12,Math.min(1.45,camera.pitch-dy*.006));}camera.x=e.clientX;camera.y=e.clientY;draw();});function stop(e){camera.dragging=false;camera.dragMode="rotate";canvas.classList.remove("dragging");canvas.classList.toggle("panning",camera.panMode);if(e.pointerId!==undefined&&canvas.hasPointerCapture(e.pointerId))canvas.releasePointerCapture(e.pointerId);}canvas.addEventListener("pointerup",stop);canvas.addEventListener("pointercancel",stop);canvas.addEventListener("wheel",e=>{e.preventDefault();camera.zoom=Math.max(.55,Math.min(2.4,camera.zoom*Math.exp(-e.deltaY*.001)));draw();},{passive:false});panButton.addEventListener("click",()=>setPanMode(!camera.panMode));document.getElementById("reset").addEventListener("click",()=>{camera.yaw=-.72;camera.pitch=.93;camera.zoom=1;camera.panX=0;camera.panY=0;setPanMode(false);draw();});Object.values(controls).forEach(c=>c.addEventListener("change",draw));window.addEventListener("resize",resize);setPanMode(false);initialize();resize();
  </script>
</body>
</html>'''


ENGLISH_REPLACEMENTS = {
    '<html lang="zh-CN">': '<html lang="en">',
    "核心状态 / Core State": "Core State",
    "自由工作区覆盖": "Free-space coverage",
    "直接平台观测": "Direct platform observation",
    "平台边界状态": "Platform boundary status",
    "显示层 / Layers": "Layers",
    "在线平台域": "Online platform domain",
    "已观测平台网格": "Observed platform cells",
    "剩余未知网格": "Remaining unknown cells",
    "高置信障碍 footprint": "High-confidence obstacle footprint",
    "阴影信念": "Occlusion-shadow belief",
    "全部 RGB-D 障碍 OBB": "All RGB-D obstacle OBBs",
    "平台边缘 E1...": "Platform edges E1...",
    "有效相机视角": "Accepted camera views",
    "所选机械臂姿态": "Selected robot pose",
    "所选视角新增网格": "Cells newly resolved by selected view",
    "所选视角重叠网格": "Cells repeated by selected view",
    "离线真值参照": "Offline truth reference",
    "SO-101 底座": "SO-101 base",
    "网格计数 / Cell Counts": "Cell Counts",
    "平移视图 / Pan view": "Pan view",
    "左键旋转 · 中键/右键自由拖动 · ✥ 触控平移 · 滚轮缩放": (
        "Left-drag to rotate · Middle/right-drag to pan freely · "
        "✥ enables touchpad pan · Scroll to zoom"
    ),
    "视角审计 / View Audit": "View Audit",
    "选择一个视角查看它新发现和重复观察的网格。": (
        "Select a view to inspect newly resolved and repeated cells."
    ),
    "所选视角 / Selected View": "Selected View",
    "全部有效视角 / Accepted Views": "Accepted Views",
    "数据边界 / Data Boundary": "Data Boundary",
    (
        "平台、网格、阴影、RGB-D OBB、相机与边缘归属来自在线观测审计。"
        "橙色真值层仅用于离线比较，默认关闭且不参与任何决策。"
    ): (
        "Platform cells, shadows, RGB-D OBBs, camera poses, and edge attribution "
        "come from the online observation audit. The orange truth layer is an "
        "offline-only reference; it is disabled by default and never affects a decision."
    ),
    (
        "机械臂模型与腕部相机光轴由该视角记录的关节位置离线正运动学生成，"
        "只用于复现当时姿态；主图线段表示实际光轴，而不是候选生成时的计划注视点。"
    ): (
        "The robot model and wrist-camera optical axis are reconstructed offline from "
        "the joint positions recorded at that view. The main-view ray shows the actual "
        "optical axis, not the look-at point proposed during candidate generation."
    ),
    (
        "summary.innerHTML=`最终信念包含 <strong>${belief.views.length-1} 个自主 NBV</strong>"
        "；请选择视角查看新增与重叠。`;"
    ): (
        "summary.innerHTML=`The final belief contains <strong>${belief.views.length-1} "
        "autonomous NBV views</strong>; select a view to inspect new and overlapping cells.`;"
    ),
    (
        "summary.innerHTML=`V${selectedView} 新解析 <strong>${v.newCount}</strong> 格，"
        "与旧视角重叠 <strong>${v.overlapCount}</strong> 格"
        "（${(v.overlapRatio*100).toFixed(1)}%）。`;"
    ): (
        "summary.innerHTML=`V${selectedView} resolved <strong>${v.newCount}</strong> new cells "
        "and repeated <strong>${v.overlapCount}</strong> cells from earlier views "
        "(${(v.overlapRatio*100).toFixed(1)}%).`;"
    ),
}


def _localize_html(html: str, language: str) -> str:
    """Translate report chrome without changing belief data / 仅翻译界面。"""

    if language != "en":
        return html
    for source, replacement in ENGLISH_REPLACEMENTS.items():
        html = html.replace(source, replacement)
    return html


def main() -> int:
    """Read one audit and write one compact standalone HTML / 生成页面。"""

    args = parse_args()
    payload = json.loads(args.result_json.read_text(encoding="utf-8"))
    belief = _belief_payload(
        payload,
        title=args.title,
        source_path=args.result_json,
    )
    html = HTML_TEMPLATE.replace("__TITLE__", args.title).replace(
        "__BELIEF_JSON__",
        json.dumps(belief, ensure_ascii=False, separators=(",", ":")),
    )
    html = _localize_html(html, args.language)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
