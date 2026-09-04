"""Build a lightweight video panel from accumulated RGB-D point clouds.

中文：把系统已经扫描并融合的目标、障碍和平台点云投影为录像小窗。
本模块不向 MuJoCo 场景添加几何体，也不读取物体位姿真值；只有新扫描
完成时才重建面板，机械臂运动期间直接复用缓存图像。

Inputs / 输入:
    A merged scan dictionary returned by ``clutter_perception.merge_views``.

Outputs / 输出:
    An RGB panel showing XY and XZ projections, plus a compositor that places
    the panel in the lower-right corner of a recorded frame.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import config as cfg


_GEOM_PALETTE = (
    (255, 184, 76),
    (77, 201, 246),
    (116, 224, 170),
    (255, 126, 148),
    (196, 151, 255),
    (255, 220, 102),
    (89, 223, 214),
    (245, 156, 93),
)
_TARGET_COLOR = (255, 70, 184)
_PLATFORM_COLOR = (116, 132, 146)
_PANEL_BACKGROUND = (8, 12, 16)
_PLOT_BACKGROUND = (18, 25, 31)
_BORDER_COLOR = (206, 218, 226)
_TEXT_COLOR = (240, 244, 247)
_MUTED_TEXT_COLOR = (170, 184, 194)


class LatestPointCloudProvider:
    """Hold the latest fused cloud for live overlay callbacks.

    中文：保存最新融合点云，供实时叠加层回调统一读取。

    Inputs / 输入:
        Optional initial point array; ``None`` means no observation yet.
        可选初始点云；``None`` 表示尚未取得观测。

    Outputs / 输出:
        ``get()`` returns the current array by reference. ``update()`` replaces
        that reference without copying planning data.
        ``get()`` 返回当前数组引用，``update()`` 替换引用且不复制规划数据。
    """

    def __init__(self, points: np.ndarray | None = None) -> None:
        """Initialize the live point-cloud reference.

        中文：初始化实时点云引用。
        """

        self._points = points

    def update(self, points: np.ndarray | None) -> None:
        """Replace the cloud exposed to subsequent overlay callbacks.

        中文：替换后续叠加层回调读取的点云。
        """

        self._points = points

    def get(self) -> np.ndarray | None:
        """Return the most recently supplied point cloud.

        中文：返回最近一次提供的点云。
        """

        return self._points


def _font(size: int):
    """Load a compact system font with a dependency-free fallback.

    English contract / 英文契约:
        Purpose: obtain a readable font for the cached point-cloud panel.
        Inputs: requested pixel size.
        Output: Pillow font object.
        Side effects: reads an installed font file when available.

    中文契约：
        用途：为缓存点云面板取得可读字体。
        输入：像素字号。
        输出：Pillow 字体对象。
        副作用：可用时读取系统字体文件。
    """

    try:
        return ImageFont.truetype("DejaVuSans.ttf", max(int(size), 8))
    except OSError:
        return ImageFont.load_default()


def _geom_color(geom_id: int | None, *, is_target: bool = False) -> tuple[int, int, int]:
    """Return a deterministic display color for one observed geometry.

    English contract / 英文契约:
        Purpose: keep the same geom visually stable across all scan updates.
        Inputs: optional MuJoCo geom id and target semantic flag.
        Output: RGB color tuple.
        Side effects: none.

    中文契约：
        用途：让同一 geom 在所有扫描更新中始终使用同一种颜色。
        输入：可选 MuJoCo geom id 和目标语义标记。
        输出：RGB 颜色三元组。
        副作用：无。
    """

    if is_target:
        return _TARGET_COLOR
    stable_id = 0 if geom_id is None else abs(int(geom_id))
    return _GEOM_PALETTE[stable_id % len(_GEOM_PALETTE)]


def _finite_points(points: object, limit: int) -> np.ndarray:
    """Return finite XYZ rows with deterministic bounded downsampling.

    English contract / 英文契约:
        Purpose: bound panel-generation cost without changing planning clouds.
        Inputs: point-like value and maximum rendered sample count.
        Output: finite ``(N, 3)`` float array.
        Side effects: none; the source point cloud is not modified.

    中文契约：
        用途：在不改变规划点云的前提下限制面板生成成本。
        输入：点云对象和最大绘制样本数。
        输出：有限值组成的 ``(N, 3)`` 浮点数组。
        副作用：无，不修改原始点云。
    """

    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        return np.empty((0, 3), dtype=np.float64)
    pts = pts[:, :3]
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) > max(int(limit), 1):
        step = int(np.ceil(len(pts) / max(int(limit), 1)))
        pts = pts[::step]
    return pts


def _cloud_layers(scan: dict[str, object]) -> list[dict[str, object]]:
    """Extract display-only semantic layers from one merged observation.

    English contract / 英文契约:
        Purpose: separate platform, target, and individual blocker observations.
        Inputs: merged RGB-D scan dictionary.
        Output: ordered layer dictionaries containing label, points, and color.
        Side effects: none; no simulator body state is read.

    中文契约：
        用途：从融合观测中分离平台、目标和逐个障碍的显示层。
        输入：融合 RGB-D 扫描字典。
        输出：包含标签、点和颜色的有序显示层。
        副作用：无，不读取仿真物体状态。
    """

    layers: list[dict[str, object]] = []
    raw_plane = np.asarray(
        scan.get("workplane_points", np.empty((0, 3))),
        dtype=np.float64,
    )
    plane = _finite_points(raw_plane, 7000)
    if len(plane):
        platform_geom_id = scan.get("workplane_geom_id")
        layers.append(
            {
                "label": (
                    f"platform [g{int(platform_geom_id)}]"
                    if platform_geom_id is not None
                    else "platform"
                ),
                "geom_id": platform_geom_id,
                "points": plane,
                "count": int(len(raw_plane)),
                "color": _PLATFORM_COLOR,
                "radius": 1,
            }
        )

    for cloud in scan.get("object_clouds", []):
        raw_points = np.asarray(
            getattr(cloud, "points", np.empty((0, 3))),
            dtype=np.float64,
        )
        points = _finite_points(raw_points, 6000)
        if not len(points):
            continue
        is_target = bool(getattr(cloud, "is_target", False))
        geom_id = getattr(cloud, "geom_id", None)
        name = str(getattr(cloud, "name", "object"))
        label = "target" if is_target else name
        if geom_id is not None:
            label = f"{name} [g{int(geom_id)}]"
        layers.append(
            {
                "label": label,
                "geom_id": geom_id,
                "points": points,
                "count": int(len(raw_points)),
                "color": _geom_color(geom_id, is_target=is_target),
                "radius": 2,
            }
        )
    return layers


def _project(
    points: np.ndarray,
    axis_a: int,
    axis_b: int,
    range_a: tuple[float, float],
    range_b: tuple[float, float],
    rect: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Project world points into one bounded image rectangle.

    English contract / 英文契约:
        Purpose: map an XY or XZ metric projection to panel pixels.
        Inputs: XYZ points, selected axes, metric ranges, and pixel rectangle.
        Output: integer pixel coordinates and an in-range validity mask.
        Side effects: none.

    中文契约：
        用途：把世界坐标 XY 或 XZ 投影映射到面板像素。
        输入：XYZ 点、所选坐标轴、米制范围和像素矩形。
        输出：整数像素坐标及范围内有效掩码。
        副作用：无。
    """

    left, top, right, bottom = rect
    span_a = max(float(range_a[1] - range_a[0]), 1e-9)
    span_b = max(float(range_b[1] - range_b[0]), 1e-9)
    u = (points[:, axis_a] - float(range_a[0])) / span_a
    v = (points[:, axis_b] - float(range_b[0])) / span_b
    valid = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= 1.0)
    x = np.rint(left + u * max(right - left - 1, 1)).astype(np.int32)
    y = np.rint(bottom - 1 - v * max(bottom - top - 1, 1)).astype(np.int32)
    return np.column_stack((x, y)), valid


def _draw_points(
    pixels: np.ndarray,
    coordinates: np.ndarray,
    valid: np.ndarray,
    color: tuple[int, int, int],
    radius: int,
) -> None:
    """Rasterize projected points directly into the cached RGB panel.

    English contract / 英文契约:
        Purpose: draw dense observations without creating MuJoCo point geoms.
        Inputs: RGB panel, projected coordinates, mask, color, and dot radius.
        Output: ``None``.
        Side effects: modifies the supplied panel pixels in place.

    中文契约：
        用途：直接绘制密集观测点，避免创建 MuJoCo 点几何体。
        输入：RGB 面板、投影坐标、掩码、颜色和点半径。
        输出：``None``。
        副作用：原地修改传入的面板像素。
    """

    coords = coordinates[valid]
    if not len(coords):
        return
    height, width = pixels.shape[:2]
    for offset_y in range(-int(radius) + 1, int(radius)):
        for offset_x in range(-int(radius) + 1, int(radius)):
            xs = np.clip(coords[:, 0] + offset_x, 0, width - 1)
            ys = np.clip(coords[:, 1] + offset_y, 0, height - 1)
            pixels[ys, xs] = color


def build_observed_cloud_panel(
    scan: dict[str, object],
    *,
    width: int = 270,
    height: int = 200,
    view_name: str = "",
    view_count: int = 0,
) -> np.ndarray:
    """Build one cached XY/XZ view of the accumulated observed point cloud.

    English contract / 英文契约:
        Purpose: visualize how robot-observable environment understanding grows.
        Inputs: merged scan plus latest view label/count and panel dimensions.
        Output: owned uint8 RGB panel.
        Side effects: none; rendering does not affect planning or simulation.

    中文契约：
        用途：显示机器人可观测的环境理解如何随补扫逐步增长。
        输入：融合扫描、最新视角名称/数量和面板尺寸。
        输出：独立拥有内存的 uint8 RGB 面板。
        副作用：无；该显示不会影响规划或仿真。
    """

    width = max(int(width), 190)
    height = max(int(height), 145)
    image = Image.new("RGB", (width, height), _PANEL_BACKGROUND)
    draw = ImageDraw.Draw(image)
    title_font = _font(11)
    small_font = _font(9)
    draw.text((8, 5), "OBSERVED RGB-D CLOUD", fill=_TEXT_COLOR, font=title_font)
    suffix = f"views={int(view_count)}"
    if view_name:
        suffix += f"  last={str(view_name)[:18]}"
    draw.text((8, 20), suffix, fill=_MUTED_TEXT_COLOR, font=small_font)

    top = 38
    bottom = height - 10
    plot_left = 10
    xy_right = min(max(int(width * 0.42), 82), width - 100)
    xy_rect = (plot_left, top, xy_right, bottom)
    side_left = xy_right + 10
    side_right = width - 8
    side_bottom = min(top + max(int((bottom - top) * 0.48), 46), bottom)
    xz_rect = (side_left, top, side_right, side_bottom)
    draw.rectangle(xy_rect, fill=_PLOT_BACKGROUND, outline=_BORDER_COLOR, width=1)
    draw.rectangle(xz_rect, fill=_PLOT_BACKGROUND, outline=_BORDER_COLOR, width=1)
    draw.text((plot_left + 3, top + 2), "XY top", fill=_MUTED_TEXT_COLOR, font=small_font)
    draw.text((side_left + 3, top + 2), "XZ side", fill=_MUTED_TEXT_COLOR, font=small_font)

    pixels = np.asarray(image, dtype=np.uint8).copy()
    x_range = tuple(float(v) for v in cfg.PLATFORM_X_RANGE)
    y_range = tuple(float(v) for v in cfg.PLATFORM_Y_RANGE)
    z_range = (float(cfg.PLAT_TOP - 0.01), float(cfg.PLAT_TOP + 0.24))
    layers = _cloud_layers(scan)
    for layer in layers:
        points = np.asarray(layer["points"], dtype=np.float64)
        xy, xy_valid = _project(points, 0, 1, x_range, y_range, xy_rect)
        xz, xz_valid = _project(points, 0, 2, x_range, z_range, xz_rect)
        _draw_points(pixels, xy, xy_valid, layer["color"], int(layer["radius"]))
        _draw_points(pixels, xz, xz_valid, layer["color"], int(layer["radius"]))

    image = Image.fromarray(pixels, mode="RGB")
    draw = ImageDraw.Draw(image)
    legend_top = side_bottom + 5
    platform_layers = [
        layer for layer in layers if str(layer["label"]).startswith("platform")
    ]
    visible_layers = [
        layer for layer in layers if not str(layer["label"]).startswith("platform")
    ]
    legend_layers: Iterable[dict[str, object]] = platform_layers[:1] + visible_layers[:5]
    y = legend_top
    for layer in legend_layers:
        if y + 12 > height - 3:
            break
        color = tuple(int(value) for value in layer["color"])
        draw.rectangle((side_left, y + 2, side_left + 7, y + 9), fill=color)
        label = str(layer["label"])
        count = int(layer["count"])
        draw.text(
            (side_left + 11, y),
            f"{label[:17]} {count}",
            fill=_TEXT_COLOR,
            font=small_font,
        )
        y += 13
    return np.asarray(image, dtype=np.uint8).copy()


def composite_observed_cloud_panel(
    frame: np.ndarray,
    panel: np.ndarray | None,
    *,
    margin: int = 10,
) -> np.ndarray:
    """Place the latest cached cloud panel at the frame's lower-right corner.

    English contract / 英文契约:
        Purpose: add the event-driven perception view to a recorded RGB frame.
        Inputs: source RGB frame, optional cached panel, and edge margin.
        Output: owned RGB frame with the panel composited when it fits.
        Side effects: none; neither input array is modified.

    中文契约：
        用途：把事件驱动的感知视图加入录像帧右下角。
        输入：源 RGB 帧、可选缓存面板和边距。
        输出：可容纳时叠加面板的独立 RGB 帧。
        副作用：无，不修改任何输入数组。
    """

    output = np.asarray(frame, dtype=np.uint8).copy()
    if panel is None:
        return output
    inset = np.asarray(panel, dtype=np.uint8)
    frame_h, frame_w = output.shape[:2]
    panel_h, panel_w = inset.shape[:2]
    if panel_h + 2 * margin > frame_h or panel_w + 2 * margin > frame_w:
        return output
    x0 = frame_w - panel_w - int(margin)
    y0 = frame_h - panel_h - int(margin)
    output[y0 : y0 + panel_h, x0 : x0 + panel_w] = inset
    return output
