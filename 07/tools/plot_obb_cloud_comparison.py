#!/usr/bin/env python3
"""Plot observed blocker point clouds and OBBs against simulator truth.

Inputs / 输入:
    One or more ``.npz`` snapshots containing observed point clouds, observed
    XY OBB fields, and an offline-only MuJoCo truth box.
    一个或多个 ``.npz`` 快照，其中包含观测点云、观测 XY OBB 和只用于
    离线对比的 MuJoCo 真值盒。

Outputs / 输出:
    ``<prefix>.html``: self-contained interactive Plotly 3D comparison.
    ``<prefix>.png``: static side-by-side 3D comparison.
    ``<prefix>_metrics.json``: center, size, and yaw errors per snapshot.
    输出可交互 HTML、静态 PNG 和逐快照误差 JSON。

Truth boundary / 真值边界:
    This is an offline visualization tool. It does not feed truth back into
    perception, NBV, or push planning.
    本工具只用于离线可视化，不会把真值回传给感知、NBV 或推动规划。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def parse_args() -> argparse.Namespace:
    """Parse snapshot paths and the shared output prefix. / 解析输入快照与输出前缀。"""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="+", type=Path)
    parser.add_argument("--output-prefix", required=True, type=Path)
    parser.add_argument("--max-points", type=int, default=5000)
    return parser.parse_args()


def observed_vertices(snapshot: dict[str, np.ndarray]) -> np.ndarray:
    """Build eight 3D corners from the observed XY OBB and robust Z range.

    根据观测 XY OBB 和 robust Z 范围构造 8 个三维角点。
    """

    center_xy = snapshot["observed_center"][:2]
    axes = snapshot["observed_axes_xy"]
    half = snapshot["observed_half_xy"]
    z_low, z_high = snapshot["observed_z_range"]
    corners = []
    for z in (z_low, z_high):
        for first, second in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
            xy = center_xy + axes @ np.array([first * half[0], second * half[1]])
            corners.append([xy[0], xy[1], z])
    return np.asarray(corners, dtype=float)


def truth_vertices(snapshot: dict[str, np.ndarray]) -> np.ndarray:
    """Build eight world-frame corners of the MuJoCo truth box.

    构造 MuJoCo 真值盒在世界坐标系中的 8 个角点。
    """

    center = snapshot["truth_center"]
    rotation = snapshot["truth_rotation"]
    half = snapshot["truth_half"]
    local = np.array(
        [
            [-1, -1, -1], [-1, 1, -1], [1, 1, -1], [1, -1, -1],
            [-1, -1, 1], [-1, 1, 1], [1, 1, 1], [1, -1, 1],
        ],
        dtype=float,
    ) * half
    return center + local @ rotation.T


def aligned_metrics(snapshot: dict[str, np.ndarray]) -> dict[str, object]:
    """Match OBB XY axes to truth axes and calculate readable errors.

    将 OBB 的 XY 主轴与真值轴对齐，然后计算中心、尺寸和航向误差。
    """

    observed_center = snapshot["observed_center"]
    truth_center = snapshot["truth_center"]
    observed_xy = 2.0 * snapshot["observed_half_xy"]
    observed_z = float(np.ptp(snapshot["observed_z_range"]))
    truth_size = 2.0 * snapshot["truth_half"]
    axes = snapshot["observed_axes_xy"]
    truth_rotation = snapshot["truth_rotation"]
    truth_yaw = float(np.arctan2(truth_rotation[1, 0], truth_rotation[0, 0]))

    choices = []
    for axis_index in (0, 1):
        yaw = float(np.arctan2(axes[1, axis_index], axes[0, axis_index]))
        sizes_xy = observed_xy if axis_index == 0 else observed_xy[::-1]
        difference = abs(yaw - truth_yaw) % np.pi
        yaw_error = min(difference, np.pi - difference)
        choices.append((np.linalg.norm(sizes_xy - truth_size[:2]), sizes_xy, yaw, yaw_error))
    _, sizes_xy, observed_yaw, yaw_error = min(choices, key=lambda item: item[0])
    observed_size = np.array([sizes_xy[0], sizes_xy[1], observed_z])
    return {
        "source_views": [str(item) for item in snapshot["source_views"].tolist()],
        "raw_points": int(len(snapshot["raw_points"])),
        "robust_points": int(len(snapshot["robust_points"])),
        "voxel_points": int(len(snapshot["voxel_points"])),
        "observed_center_m": observed_center.tolist(),
        "truth_center_m": truth_center.tolist(),
        "center_error_xyz_mm": ((observed_center - truth_center) * 1000.0).tolist(),
        "center_error_norm_mm": float(np.linalg.norm(observed_center - truth_center) * 1000.0),
        "observed_size_mm": (observed_size * 1000.0).tolist(),
        "truth_size_mm": (truth_size * 1000.0).tolist(),
        "size_error_xyz_mm": ((observed_size - truth_size) * 1000.0).tolist(),
        "size_error_norm_mm": float(np.linalg.norm(observed_size - truth_size) * 1000.0),
        "observed_yaw_deg": float(np.rad2deg(observed_yaw)),
        "truth_yaw_deg": float(np.rad2deg(truth_yaw)),
        "yaw_error_deg": float(np.rad2deg(yaw_error)),
    }


def load_snapshot(path: Path) -> dict[str, np.ndarray]:
    """Load one trusted local NPZ snapshot. / 加载一个本地 NPZ 快照。"""

    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def sampled(points: np.ndarray, limit: int) -> np.ndarray:
    """Deterministically thin a cloud for plotting. / 为绘图确定性稀疏点云。"""

    if len(points) <= limit:
        return points
    indices = np.linspace(0, len(points) - 1, limit, dtype=int)
    return points[indices]


def edge_coordinates(vertices: np.ndarray) -> tuple[list[float], list[float], list[float]]:
    """Convert box edges to line coordinates separated by NaNs. / 将盒边转为线坐标。"""

    x: list[float] = []
    y: list[float] = []
    z: list[float] = []
    for first, second in BOX_EDGES:
        for axis_values, axis in ((x, 0), (y, 1), (z, 2)):
            axis_values.extend([vertices[first, axis], vertices[second, axis], np.nan])
    return x, y, z


def add_plotly_scene(
    figure: go.Figure,
    snapshot: dict[str, np.ndarray],
    subplot_index: int,
    max_points: int,
) -> None:
    """Add point clouds and both boxes to one Plotly 3D subplot. / 添加一个 3D 子图。"""

    raw = sampled(snapshot["raw_points"], max_points)
    robust = sampled(snapshot["robust_points"], max_points)
    observed_box = observed_vertices(snapshot)
    truth_box = truth_vertices(snapshot)
    for points, name, color, opacity, size in (
        (raw, "Raw RGB-D points", "#8a99a8", 0.28, 2),
        (robust, "Robust points", "#d97706", 0.72, 2.5),
    ):
        figure.add_trace(
            go.Scatter3d(
                x=points[:, 0], y=points[:, 1], z=points[:, 2],
                mode="markers", name=name, legendgroup=name,
                showlegend=subplot_index == 1,
                marker={"size": size, "color": color, "opacity": opacity},
            ),
            row=1, col=subplot_index,
        )
    for vertices, name, color in (
        (observed_box, "Observed OBB", "#2563eb"),
        (truth_box, "Truth box", "#16a34a"),
    ):
        x, y, z = edge_coordinates(vertices)
        figure.add_trace(
            go.Scatter3d(
                x=x, y=y, z=z, mode="lines", name=name, legendgroup=name,
                showlegend=subplot_index == 1,
                line={"color": color, "width": 7},
            ),
            row=1, col=subplot_index,
        )
    for center, name, color in (
        (snapshot["observed_center"], "Observed center", "#dc2626"),
        (snapshot["truth_center"], "Truth center", "#15803d"),
    ):
        figure.add_trace(
            go.Scatter3d(
                x=[center[0]], y=[center[1]], z=[center[2]], mode="markers",
                name=name, legendgroup=name, showlegend=subplot_index == 1,
                marker={"size": 7, "symbol": "x", "color": color},
            ),
            row=1, col=subplot_index,
        )


def set_equal_axes(axis, point_sets: list[np.ndarray]) -> None:
    """Apply equal XYZ scale around all plotted data. / 对所有数据使用等比 XYZ 坐标。"""

    all_points = np.vstack(point_sets)
    low = all_points.min(axis=0)
    high = all_points.max(axis=0)
    center = (low + high) * 0.5
    radius = max(float(np.max(high - low)) * 0.55, 0.01)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)
    axis.set_box_aspect((1, 1, 1))


def main() -> int:
    """Generate HTML, PNG, and metrics artifacts. / 生成 HTML、PNG 和误差指标。"""

    args = parse_args()
    snapshots = [load_snapshot(path) for path in args.snapshots]
    labels = ["Before targeted rescan", "After targeted rescan"]
    labels = labels[: len(snapshots)] + [f"Snapshot {i + 1}" for i in range(2, len(snapshots))]
    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)

    interactive = make_subplots(
        rows=1,
        cols=len(snapshots),
        specs=[[{"type": "scene"} for _ in snapshots]],
        subplot_titles=labels,
        horizontal_spacing=0.03,
    )
    for index, snapshot in enumerate(snapshots, start=1):
        add_plotly_scene(interactive, snapshot, index, args.max_points)
    interactive.update_layout(
        title="Observed RGB-D Point Cloud and OBB vs MuJoCo Truth",
        template="plotly_white",
        height=780,
        margin={"l": 10, "r": 10, "t": 80, "b": 10},
        legend={"orientation": "h", "y": -0.04},
    )
    for index in range(1, len(snapshots) + 1):
        scene_name = "scene" if index == 1 else f"scene{index}"
        interactive.layout[scene_name].update(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
            aspectmode="data",
        )
    interactive.write_html(prefix.with_suffix(".html"), include_plotlyjs=True)

    static, axes = plt.subplots(
        1, len(snapshots), figsize=(8 * len(snapshots), 7),
        subplot_kw={"projection": "3d"}, squeeze=False,
    )
    for index, (snapshot, label) in enumerate(zip(snapshots, labels)):
        axis = axes[0, index]
        raw = sampled(snapshot["raw_points"], args.max_points)
        robust = sampled(snapshot["robust_points"], args.max_points)
        observed_box = observed_vertices(snapshot)
        truth_box = truth_vertices(snapshot)
        axis.scatter(*raw.T, s=2, c="#8a99a8", alpha=0.16, label="Raw RGB-D")
        axis.scatter(*robust.T, s=3, c="#d97706", alpha=0.55, label="Robust")
        for vertices, color, name in (
            (observed_box, "#2563eb", "Observed OBB"),
            (truth_box, "#16a34a", "Truth box"),
        ):
            for first, second in BOX_EDGES:
                axis.plot(*vertices[[first, second]].T, color=color, linewidth=2.2, label=name if first == 0 and second == 1 else None)
        axis.scatter(*snapshot["observed_center"], s=70, marker="x", c="#dc2626", label="Observed center")
        axis.scatter(*snapshot["truth_center"], s=70, marker="x", c="#15803d", label="Truth center")
        metrics = aligned_metrics(snapshot)
        axis.set_title(
            f"{label}\ncenter {metrics['center_error_norm_mm']:.1f} mm | "
            f"size {metrics['size_error_norm_mm']:.1f} mm | "
            f"yaw {metrics['yaw_error_deg']:.2f} deg"
        )
        axis.set_xlabel("X (m)")
        axis.set_ylabel("Y (m)")
        axis.set_zlabel("Z (m)")
        axis.view_init(elev=24, azim=-62)
        set_equal_axes(axis, [raw, observed_box, truth_box])
        axis.legend(loc="upper left", fontsize=8)
    static.suptitle("Observed Point Cloud + OBB vs Truth", fontsize=16)
    static.tight_layout()
    static.savefig(prefix.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.close(static)

    metrics = {
        "truth_usage": "offline_visualization_only",
        "snapshots": [
            {"path": str(path), "label": label, **aligned_metrics(snapshot)}
            for path, label, snapshot in zip(args.snapshots, labels, snapshots)
        ],
    }
    prefix.with_name(prefix.name + "_metrics").with_suffix(".json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"interactive={prefix.with_suffix('.html')}")
    print(f"static={prefix.with_suffix('.png')}")
    print(f"metrics={prefix.with_name(prefix.name + '_metrics').with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
