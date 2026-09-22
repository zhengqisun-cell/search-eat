"""RGB-D and segmentation perception for cluttered 07 scenes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import config as cfg
from geometry_cloud import point_cloud
import observed_platform
from observed_occupancy import ObservedOccupancy, build_observed_occupancy, voxel_downsample, point_sets_distance_xy
from rgbd_perception import camera_points, magenta_target_mask


PLAT_TOP = cfg.PLAT_TOP
WRIST_CAMERA_NAME = "wrist_cam"


@dataclass
class ClutterAABB:
    name: str
    geom_id: int
    points: np.ndarray
    mins: np.ndarray
    maxs: np.ndarray
    occupancy: ObservedOccupancy | None = None
    raw_mins: np.ndarray | None = None
    raw_maxs: np.ndarray | None = None
    # Explicitly distinguishes a survey-authorized raw-bounds planning proxy
    # from an object whose occupancy is simply missing. Safety gates must never
    # infer that distinction from ``occupancy is None`` alone.
    # 明确区分“普查后获准使用的 raw-bounds 规划代理”和“占用数据意外缺失”。
    planning_geometry: str = "observed_occupancy"

    @property
    def center(self) -> np.ndarray:
        """Implement the module's center operation.

        实现本模块的`center`功能。

        English contract / 英文契约:
            Purpose: ``ClutterAABB.center`` implements the center step.
            Inputs: ``self``.
            Output: Returns ``np.ndarray``.
            Flow: directly calls no direct calls; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``ClutterAABB.center`` 实现`center`步骤。
            输入：``self``。
            输出：返回 ``np.ndarray``。
            流程：直接调用 无直接调用；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return (self.mins + self.maxs) / 2.0

    @property
    def half(self) -> np.ndarray:
        """Implement the module's half operation.

        实现本模块的`half`功能。

        English contract / 英文契约:
            Purpose: ``ClutterAABB.half`` implements the half step.
            Inputs: ``self``.
            Output: Returns ``np.ndarray``.
            Flow: directly calls ``np.maximum``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``ClutterAABB.half`` 实现`half`步骤。
            输入：``self``。
            输出：返回 ``np.ndarray``。
            流程：直接调用 ``np.maximum``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return np.maximum((self.maxs - self.mins) / 2.0, 0.004)


@dataclass
class ObjectCloud:
    """Visible point cloud for one object observed by wrist RGB-D scans.

    Inputs:
        name: stable object id, such as target_body or clutter_03.
        points/colors: fused visible surface samples in world coordinates.
        source_views: observation view names that contributed points.

    Output:
        Consumers use mins/maxs/point_count for planning and debug summaries.
    """

    name: str
    geom_id: int | None
    points: np.ndarray
    colors: np.ndarray | None
    mins: np.ndarray
    maxs: np.ndarray
    source_views: tuple[str, ...]
    is_target: bool = False
    view_centers: np.ndarray | None = None
    occupancy: ObservedOccupancy | None = None

    @property
    def point_count(self) -> int:
        """Implement the module's point count operation.

        实现本模块的点`count`功能。

        English contract / 英文契约:
            Purpose: ``ObjectCloud.point_count`` implements the point count step.
            Inputs: ``self``.
            Output: Returns ``int``.
            Flow: directly calls ``int``, ``len``; contains 0 decision/iteration nodes.
            Side effects: no direct external-state write was detected.

        中文契约：
            用途：``ObjectCloud.point_count`` 实现点`count`步骤。
            输入：``self``。
            输出：返回 ``int``。
            流程：直接调用 ``int``、``len``；包含 0 个判断或循环节点。
            副作用：未检测到直接外部状态写入。
        """
        return int(len(self.points))


def blocker_name_from_geom(name: str) -> str:
    """Implement the module's blocker name from geom operation.

    实现本模块的障碍`name``from``geom`功能。

    English contract / 英文契约:
        Purpose: ``blocker_name_from_geom`` implements the blocker name from geom step.
        Inputs: ``name``.
        Output: Returns ``str``.
        Flow: directly calls ``name.startswith``, ``name.split``, ``len``, ``parts[1].isdigit``, ``'_'.join``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``blocker_name_from_geom`` 实现障碍`name``from``geom`步骤。
        输入：``name``。
        输出：返回 ``str``。
        流程：直接调用 ``name.startswith``、``name.split``、``len``、``parts[1].isdigit``、``'_'.join``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    if not name.startswith("clutter_"):
        return name
    parts = name.split("_")
    if len(parts) >= 2 and parts[1].isdigit():
        return "_".join(parts[:2])
    return name


def _clutter_geom_ids(model) -> dict[int, str]:
    """Implement the module's clutter geom ids operation.

    实现本模块的`clutter``geom``ids`功能。

    English contract / 英文契约:
        Purpose: ``_clutter_geom_ids`` implements the clutter geom ids step.
        Inputs: ``model``.
        Output: Returns ``dict[int, str]``.
        Flow: directly calls ``range``, ``model.geom``, ``name.startswith``, ``int``, ``blocker_name_from_geom``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``_clutter_geom_ids`` 实现`clutter``geom``ids`步骤。
        输入：``model``。
        输出：返回 ``dict[int, str]``。
        流程：直接调用 ``range``、``model.geom``、``name.startswith``、``int``、``blocker_name_from_geom``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    ids: dict[int, str] = {}
    for geom_id in range(model.ngeom):
        name = model.geom(geom_id).name
        if name.startswith("clutter_"):
            ids[int(geom_id)] = blocker_name_from_geom(name)
    return ids


def _object_cloud(
    name: str,
    geom_id: int | None,
    points: np.ndarray,
    colors: np.ndarray | None = None,
    source_views: tuple[str, ...] = (),
    is_target: bool = False,
    view_centers: np.ndarray | None = None,
) -> ObjectCloud | None:
    """Implement the module's object cloud operation.

    实现本模块的`object``cloud`功能。

    English contract / 英文契约:
        Purpose: ``_object_cloud`` implements the object cloud step.
        Inputs: ``name``, ``geom_id``, ``points``, ``colors``, ``source_views``, ``is_target``, ``view_centers``.
        Output: Returns ``ObjectCloud | None``.
        Flow: directly calls ``np.asarray``, ``len``, ``ObjectCloud``, ``pts.min``, ``pts.max``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_object_cloud`` 实现`object``cloud`步骤。
        输入：``name``、``geom_id``、``points``、``colors``、``source_views``、``is_target``、``view_centers``。
        输出：返回 ``ObjectCloud | None``。
        流程：直接调用 ``np.asarray``、``len``、``ObjectCloud``、``pts.min``、``pts.max``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return None
    cols = None if colors is None else np.asarray(colors, dtype=np.float64)
    return ObjectCloud(
        name=name,
        geom_id=geom_id,
        points=pts,
        colors=cols,
        mins=pts.min(axis=0),
        maxs=pts.max(axis=0),
        source_views=source_views,
        is_target=is_target,
        view_centers=view_centers,
    )


def workspace_grid(
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    resolution: float = cfg.WORKSPACE_SCAN_GRID_RESOLUTION,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Return XY cell centers covering the platform scan area.

    English contract / 英文契约:
        Purpose: ``workspace_grid`` implements the workspace grid step.
        Inputs: ``x_range``, ``y_range``, ``resolution``.
        Output: Returns ``tuple[np.ndarray, tuple[int, int]]``.
        Flow: directly calls ``np.arange``, ``np.meshgrid``, ``np.column_stack``, ``grid_x.ravel``, ``grid_y.ravel``, ``len``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``workspace_grid`` 实现工作区`grid`步骤。
        输入：``x_range``、``y_range``、``resolution``。
        输出：返回 ``tuple[np.ndarray, tuple[int, int]]``。
        流程：直接调用 ``np.arange``、``np.meshgrid``、``np.column_stack``、``grid_x.ravel``、``grid_y.ravel``、``len``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    # The fixed lattice is only a calibrated robot-reachable exploration
    # envelope. Platform support inside it is discovered online from RGB-D.
    # 固定网格只是机械臂可达的探索包络；其中哪些网格真属于
    # 平台，必须由 RGB-D 在线发现。
    x_range = cfg.WORKPLANE_DISCOVERY_X_RANGE if x_range is None else x_range
    y_range = cfg.WORKPLANE_DISCOVERY_Y_RANGE if y_range is None else y_range
    xs = np.arange(x_range[0] + resolution * 0.5, x_range[1], resolution, dtype=np.float64)
    ys = np.arange(y_range[0] + resolution * 0.5, y_range[1], resolution, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
    return np.column_stack([grid_x.ravel(), grid_y.ravel()]), (len(ys), len(xs))


def workplane_grid() -> tuple[np.ndarray, tuple[int, int]]:
    """Return the fine grid used for measured RGB-D workplane coverage.

    输出 / Output:
        XY cell centers and ``(rows, columns)``. This grid is independent from
        the legacy coarse theoretical-frustum grid.
        返回真实台面覆盖使用的中心点和网格尺寸，不与旧理论视锥网格混用。

    English contract / 英文契约:
        Purpose: ``workplane_grid`` implements the workplane grid step.
        Inputs: none.
        Output: Returns ``tuple[np.ndarray, tuple[int, int]]``.
        Flow: directly calls ``workspace_grid``, ``float``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``workplane_grid`` 实现`workplane``grid`步骤。
        输入：无。
        输出：返回 ``tuple[np.ndarray, tuple[int, int]]``。
        流程：直接调用 ``workspace_grid``、``float``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    return workspace_grid(resolution=float(cfg.WORKPLANE_GRID_RESOLUTION))


def workplane_cells_from_points(
    points: np.ndarray,
    *,
    min_points: int = cfg.WORKPLANE_CELL_MIN_POINTS,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
) -> set[int]:
    """Convert measured platform-plane samples into supported fine-grid cells.

    输入 / Input:
        World-space RGB-D points already filtered to the platform height band.
        Optional X/Y ranges select the cell lattice; omitted ranges preserve
        the historical manipulation-grid contract.
        世界坐标 RGB-D 点，以及可选的 XY 网格范围；省略范围时保留历史
        操作网格语义。

    输出 / Output:
        Cell ids supported by at least ``min_points`` independent pixels.

    English contract / 英文契约:
        Purpose: ``workplane_cells_from_points`` implements the workplane cells from points step.
        Inputs: ``points``, ``min_points``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``np.asarray(points, dtype=np.float64).reshape``, ``np.asarray``, ``workplane_grid``, ``len``, ``set``, ``float``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``workplane_cells_from_points`` 实现`workplane``cells``from`点云步骤。
        输入：``points``、``min_points``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``np.asarray(points, dtype=np.float64).reshape``、``np.asarray``、``workplane_grid``、``len``、``set``、``float``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    quantize_x = cfg.PLATFORM_X_RANGE if x_range is None else x_range
    quantize_y = cfg.PLATFORM_Y_RANGE if y_range is None else y_range
    _, (rows, cols) = workspace_grid(
        x_range=quantize_x,
        y_range=quantize_y,
        resolution=float(cfg.WORKPLANE_GRID_RESOLUTION),
    )
    if len(pts) == 0 or rows == 0 or cols == 0:
        return set()
    resolution = float(cfg.WORKPLANE_GRID_RESOLUTION)
    # Legacy helper callers interpret cell 0 relative to the currently
    # published manipulation bounds. Production platform discovery quantizes
    # through ``observed_platform`` against the fixed exploration lattice.
    # 旧调用者以当前已发布操作边界为网格原点；生产平台探索
    # 由 ``observed_platform`` 直接在固定探索网格上量化。
    ix = np.floor((pts[:, 0] - float(quantize_x[0])) / resolution).astype(np.int64)
    iy = np.floor((pts[:, 1] - float(quantize_y[0])) / resolution).astype(np.int64)
    inside = (ix >= 0) & (ix < cols) & (iy >= 0) & (iy < rows)
    if not np.any(inside):
        return set()
    ids, counts = np.unique(iy[inside] * cols + ix[inside], return_counts=True)
    return {
        int(cell_id)
        for cell_id, count in zip(ids, counts, strict=True)
        if int(count) >= max(1, int(min_points))
    }


def _dilate_pixel_mask(mask: np.ndarray, iterations: int) -> np.ndarray:
    """Dilate a binary segmentation mask without an image-processing dependency.

    English contract / 英文契约:
        Purpose: ``_dilate_pixel_mask`` implements the dilate pixel mask step.
        Inputs: ``mask``, ``iterations``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.asarray(mask, dtype=bool).copy``, ``np.asarray``, ``range``, ``max``, ``int``, ``np.pad``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_dilate_pixel_mask`` 实现`dilate``pixel``mask`步骤。
        输入：``mask``、``iterations``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.asarray(mask, dtype=bool).copy``、``np.asarray``、``range``、``max``、``int``、``np.pad``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    result = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(0, int(iterations))):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        result = np.logical_or.reduce(
            [
                padded[1 + dy : 1 + dy + result.shape[0], 1 + dx : 1 + dx + result.shape[1]]
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
            ]
        )
    return result


def _erode_pixel_mask(mask: np.ndarray, iterations: int) -> np.ndarray:
    """Keep pixels whose complete local neighborhood belongs to the mask.

    English contract:
        Input is one binary image and a non-negative erosion radius in pixels.
        Output is a new binary image. A retained pixel and every pixel in its
        3x3 neighborhood must be true for each iteration. Image borders are
        treated as outside the mask. The input array is never modified.

    中文契约：
        输入为二值图像和非负腐蚀像素数。每轮只保留自身及 3x3 邻域
        全部为真的像素；图像边界外按假处理。返回新数组，不修改输入。
    """

    result = np.asarray(mask, dtype=bool).copy()
    for _ in range(max(0, int(iterations))):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        result = np.logical_and.reduce(
            [
                padded[1 + dy : 1 + dy + result.shape[0], 1 + dx : 1 + dx + result.shape[1]]
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
            ]
        )
    return result


def segmentation_interior_mask(
    segmentation_geom_ids: np.ndarray,
    geom_id: int,
    erosion_pixels: int = cfg.RGBD_GEOM_INTERIOR_EROSION_PIXELS,
) -> np.ndarray:
    """Return depth-safe interior pixels for one segmentation geom ID.

    English contract:
        Inputs are MuJoCo's per-pixel geom-ID image, one desired geom ID, and
        an erosion radius. The output excludes silhouette pixels where a
        neighboring surface can supply a mismatched depth sample. No object
        pose, dimensions, or simulator contact truth is consulted.

    中文契约：
        输入为 MuJoCo 的逐像素 geom ID、目标 geom ID 和腐蚀半径。
        输出剔除容易混入相邻表面深度的轮廓像素；不读取物体位姿、
        尺寸或接触真值。
    """

    geom_ids = np.asarray(segmentation_geom_ids, dtype=np.int64)
    if geom_ids.ndim != 2:
        raise ValueError("segmentation geom IDs must be a two-dimensional image")
    return _erode_pixel_mask(geom_ids == int(geom_id), int(erosion_pixels))


def extract_workplane_points(
    world: np.ndarray,
    valid_depth: np.ndarray,
    object_mask: np.ndarray,
) -> np.ndarray:
    """Extract genuinely observed bare-platform points from one RGB-D frame.

    输入 / Input:
        ``world`` world-coordinate image, valid-depth mask, and segmented
        target/clutter mask.

    输出 / Output:
        Bare workplane samples. Object-mask edges are dilated before filtering
        so depth discontinuities cannot create false free-space evidence.
        返回真实裸露台面点；物体边界先膨胀，避免深度边缘被误当作自由空间。

    English contract / 英文契约:
        Purpose: ``extract_workplane_points`` implements the extract workplane points step.
        Inputs: ``world``, ``valid_depth``, ``object_mask``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``np.asarray``, ``_dilate_pixel_mask``, ``int``, ``float``, ``np.abs``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``extract_workplane_points`` 实现`extract``workplane`点云步骤。
        输入：``world``、``valid_depth``、``object_mask``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``np.asarray``、``_dilate_pixel_mask``、``int``、``float``、``np.abs``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    points = np.asarray(world, dtype=np.float64)
    valid = np.asarray(valid_depth, dtype=bool)
    objects = _dilate_pixel_mask(object_mask, int(cfg.WORKPLANE_OBJECT_MASK_DILATION))
    inside_xy = (
        (points[..., 0] >= float(cfg.PLATFORM_X_RANGE[0]))
        & (points[..., 0] < float(cfg.PLATFORM_X_RANGE[1]))
        & (points[..., 1] >= float(cfg.PLATFORM_Y_RANGE[0]))
        & (points[..., 1] < float(cfg.PLATFORM_Y_RANGE[1]))
    )
    near_plane = np.abs(points[..., 2] - float(PLAT_TOP)) <= float(cfg.WORKPLANE_Z_TOLERANCE)
    return points[valid & inside_xy & near_plane & ~objects]


def _points_in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Implement the module's points in polygon operation.

    实现本模块的点云`in``polygon`功能。

    English contract / 英文契约:
        Purpose: ``_points_in_polygon`` implements the points in polygon step.
        Inputs: ``points``, ``polygon``.
        Output: Returns ``np.ndarray``.
        Flow: directly calls ``len``, ``np.zeros``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``_points_in_polygon`` 实现点云`in``polygon`步骤。
        输入：``points``、``polygon``。
        输出：返回 ``np.ndarray``。
        流程：直接调用 ``len``、``np.zeros``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    if len(polygon) < 3 or len(points) == 0:
        return np.zeros(len(points), dtype=bool)
    inside = np.zeros(len(points), dtype=bool)
    x = points[:, 0]
    y = points[:, 1]
    xj, yj = polygon[-1]
    for xi, yi in polygon:
        crosses = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi)
        inside ^= crosses
        xj, yj = xi, yi
    return inside


def observed_obstacle_footprint_cells(
    occupancies: dict[str, ObservedOccupancy],
) -> set[int]:
    """Return fine-grid cells explained by confident non-target occupancies.

    不确定 occupancy 不能替代真实台面观测；目标 footprint 也不计入已解释
    区域，避免目标本身让探索提前结束。

    English contract / 英文契约:
        Purpose: ``observed_obstacle_footprint_cells`` implements the observed obstacle footprint cells step.
        Inputs: ``occupancies``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``workplane_grid``, ``set``, ``occupancies.items``, ``_points_in_polygon``, ``footprint.update``, ``int``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``observed_obstacle_footprint_cells`` 实现`observed``obstacle``footprint``cells`步骤。
        输入：``occupancies``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``workplane_grid``、``set``、``occupancies.items``、``_points_in_polygon``、``footprint.update``、``int``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    centers, _ = workplane_grid()
    footprint: set[int] = set()
    for name, occupancy in occupancies.items():
        if name == "target_body" or occupancy.uncertain or occupancy.confidence < 0.5:
            continue
        inside = _points_in_polygon(centers, occupancy.obb_corners_xy)
        footprint.update(int(index) for index in np.flatnonzero(inside))
    return footprint


def camera_workspace_cells(
    mujoco,
    model,
    data,
    camera_name: str = "wrist_cam",
    width: int = cfg.RGBD_WIDTH,
    height: int = cfg.RGBD_HEIGHT,
    plane_z: float = PLAT_TOP,
    far: float = 1.0,
) -> set[int]:
    """Return platform grid cell ids inside the wrist-camera frustum footprint.

    English contract / 英文契约:
        Purpose: ``camera_workspace_cells`` implements the camera workspace cells step.
        Inputs: ``mujoco``, ``model``, ``data``, ``camera_name``, ``width``, ``height``, ``plane_z``, ``far``.
        Output: Returns ``set[int]``.
        Flow: directly calls ``mujoco.mj_name2id``, ``SystemExit``, ``np.deg2rad``, ``float``, ``np.tan``, ``data.cam_xpos[cam_id].copy``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``camera_workspace_cells`` 实现相机工作区`cells`步骤。
        输入：``mujoco``、``model``、``data``、``camera_name``、``width``、``height``、``plane_z``、``far``。
        输出：返回 ``set[int]``。
        流程：直接调用 ``mujoco.mj_name2id``、``SystemExit``、``np.deg2rad``、``float``、``np.tan``、``data.cam_xpos[cam_id].copy``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise SystemExit(f"Camera not found in scene: {camera_name}")
    fovy = np.deg2rad(float(model.cam_fovy[cam_id]))
    focal = 0.5 * height / np.tan(fovy / 2.0)
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3).copy()
    centers, _ = workspace_grid()
    world = np.column_stack([centers, np.full(len(centers), plane_z, dtype=np.float64)])
    local = (world - cam_pos) @ cam_mat
    depth = -local[:, 2]
    x_px = (local[:, 0] / np.maximum(depth, 1e-9)) * focal + width / 2.0
    y_px = -(local[:, 1] / np.maximum(depth, 1e-9)) * focal + height / 2.0
    mask = (depth > 0.0) & (depth <= far) & (x_px >= 0.0) & (x_px < width) & (y_px >= 0.0) & (y_px < height)
    return {int(idx) for idx in np.flatnonzero(mask)}


def camera_workplane_cells(
    mujoco,
    model,
    data,
    camera_name: str = "wrist_cam",
    width: int = cfg.RGBD_WIDTH,
    height: int = cfg.RGBD_HEIGHT,
    plane_z: float = PLAT_TOP,
    far: float = 1.0,
) -> set[int]:
    """Return fine workplane-grid cells inside the current camera frustum.

    English contract / 英文契约:
        Purpose: Preserve per-view frustum evidence at the same 8 mm grid
            resolution used by measured workplane coverage and target
            hypotheses.
        Inputs: MuJoCo kinematics state, wrist-camera name/image size, plane
            height, and far range.
        Output: Fine ``workplane_grid()`` cell ids inside the camera frustum.
        Side effects: none.

    中文契约：
        用途：以实测台面覆盖和目标假设相同的 8 mm 网格，保存每个视角的
            理论视锥证据。
        输入：MuJoCo 机器人运动学状态、相机名称与图像尺寸、台面高度和
            最远距离。
        输出：落在视锥内的细粒度 ``workplane_grid()`` 网格编号。
        副作用：无。
    """

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
    if cam_id < 0:
        raise SystemExit(f"Camera not found in scene: {camera_name}")
    fovy = np.deg2rad(float(model.cam_fovy[cam_id]))
    focal = 0.5 * height / np.tan(fovy / 2.0)
    cam_pos = data.cam_xpos[cam_id].copy()
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3).copy()
    centers, _ = workplane_grid()
    world = np.column_stack(
        [centers, np.full(len(centers), plane_z, dtype=np.float64)]
    )
    local = (world - cam_pos) @ cam_mat
    depth = -local[:, 2]
    x_px = (local[:, 0] / np.maximum(depth, 1e-9)) * focal + width / 2.0
    y_px = -(local[:, 1] / np.maximum(depth, 1e-9)) * focal + height / 2.0
    mask = (
        (depth > 0.0)
        & (depth <= far)
        & (x_px >= 0.0)
        & (x_px < width)
        & (y_px >= 0.0)
        & (y_px < height)
    )
    return {int(idx) for idx in np.flatnonzero(mask)}


def render_wrist_rgbd_segmentation(
    mujoco,
    model,
    data,
    camera_name: str = "wrist_cam",
    width: int = cfg.RGBD_WIDTH,
    height: int = cfg.RGBD_HEIGHT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Implement the module's render wrist rgbd segmentation operation.

    实现本模块的渲染`wrist``rgbd``segmentation`功能。

    English contract / 英文契约:
        Purpose: ``render_wrist_rgbd_segmentation`` implements the render wrist rgbd segmentation step.
        Inputs: ``mujoco``, ``model``, ``data``, ``camera_name``, ``width``, ``height``.
        Output: Returns ``tuple[np.ndarray, np.ndarray, np.ndarray]``.
        Flow: directly calls ``mujoco.MjvOption``, ``mujoco.Renderer``, ``depth_renderer.enable_depth_rendering``, ``seg_renderer.enable_segmentation_rendering``, ``rgb_renderer.update_scene``, ``rgb_renderer.render().copy``; contains 1 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``render_wrist_rgbd_segmentation`` 实现渲染`wrist``rgbd``segmentation`步骤。
        输入：``mujoco``、``model``、``data``、``camera_name``、``width``、``height``。
        输出：返回 ``tuple[np.ndarray, np.ndarray, np.ndarray]``。
        流程：直接调用 ``mujoco.MjvOption``、``mujoco.Renderer``、``depth_renderer.enable_depth_rendering``、``seg_renderer.enable_segmentation_rendering``、``rgb_renderer.update_scene``、``rgb_renderer.render().copy``；包含 1 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 0, 0, 0, 0, 0]
    rgb_renderer = mujoco.Renderer(model, height, width)
    depth_renderer = mujoco.Renderer(model, height, width)
    seg_renderer = mujoco.Renderer(model, height, width)
    depth_renderer.enable_depth_rendering()
    seg_renderer.enable_segmentation_rendering()
    try:
        rgb_renderer.update_scene(data, camera=camera_name, scene_option=opt)
        rgb = rgb_renderer.render().copy()
        depth_renderer.update_scene(data, camera=camera_name, scene_option=opt)
        depth = depth_renderer.render().copy()
        seg_renderer.update_scene(data, camera=camera_name, scene_option=opt)
        seg = seg_renderer.render().copy()
    finally:
        rgb_renderer.close()
        depth_renderer.close()
        seg_renderer.close()
    return rgb, depth, seg


def perceive_current_view(
    mujoco,
    model,
    data,
    camera_name: str = "wrist_cam",
    width: int = cfg.RGBD_WIDTH,
    height: int = cfg.RGBD_HEIGHT,
    min_z: float = -0.10,
) -> dict[str, object]:
    """Implement the module's perceive current view operation.

    实现本模块的`perceive``current`视角功能。

    English contract / 英文契约:
        Purpose: ``perceive_current_view`` implements the perceive current view step.
        Inputs: ``mujoco``, ``model``, ``data``, ``camera_name``, ``width``, ``height``, ``min_z``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``render_wrist_rgbd_segmentation``, ``camera_points``, ``magenta_target_mask``, ``rgb[target_mask].astype``, ``_object_cloud``, ``object_clouds.append``; contains 5 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``perceive_current_view`` 实现`perceive``current`视角步骤。
        输入：``mujoco``、``model``、``data``、``camera_name``、``width``、``height``、``min_z``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``render_wrist_rgbd_segmentation``、``camera_points``、``magenta_target_mask``、``rgb[target_mask].astype``、``_object_cloud``、``object_clouds.append``；包含 5 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    rgb, depth, seg = render_wrist_rgbd_segmentation(mujoco, model, data, camera_name, width, height)
    world = camera_points(mujoco, model, data, rgb, depth, camera_name)
    depth_valid = (depth > 0.04) & (depth < 1.0)
    valid = depth_valid & (world[:, :, 2] > min_z)

    segmentation_geom_ids = np.asarray(seg[..., 0], dtype=np.int64)
    clutter_geom_names = _clutter_geom_ids(model)
    try:
        workplane_geom_id = int(model.geom("platform").id)
    except KeyError:
        workplane_geom_id = None
    environment_ids = list(clutter_geom_names)
    if workplane_geom_id is not None:
        environment_ids.append(workplane_geom_id)
    environment_mask = np.isin(segmentation_geom_ids, environment_ids)
    target_color_mask = magenta_target_mask(rgb) & valid
    # Reuse visible semantic labels: one pixel cannot be both obstacle and
    # target. This reads no object bounds or hidden target identity/pose.
    # 复用可见分割标签，禁止同一像素同时属于障碍和目标；
    # 不读取物体边界或隐藏目标的身份、位置真值。
    target_eligible_mask = (
        target_color_mask & ~environment_mask & (segmentation_geom_ids >= 0)
    )
    target_geom_pixels = segmentation_geom_ids[target_eligible_mask]
    target_geom_id = (
        int(np.bincount(target_geom_pixels).argmax())
        if len(target_geom_pixels)
        else None
    )
    target_mask = target_eligible_mask.copy()
    if target_geom_id is not None:
        target_mask &= segmentation_interior_mask(
            segmentation_geom_ids,
            target_geom_id,
        )
    target_points = world[target_mask]
    target_colors = rgb[target_mask].astype(np.float64) / 255.0
    object_clouds = []
    target_cloud = _object_cloud(
        "target_body",
        target_geom_id,
        target_points,
        target_colors,
        is_target=True,
    )
    if target_cloud is not None:
        object_clouds.append(target_cloud)

    by_blocker: dict[str, list[np.ndarray]] = {}
    blocker_geom_id: dict[str, int] = {}
    blocker_filter_counts: dict[str, dict[str, int]] = {}
    object_pixel_mask = target_mask.copy()
    for geom_id, blocker_name in clutter_geom_names.items():
        raw_geom_mask = valid & (segmentation_geom_ids == geom_id)
        mask = valid & segmentation_interior_mask(
            segmentation_geom_ids,
            geom_id,
        )
        object_pixel_mask |= mask
        counts = blocker_filter_counts.setdefault(
            blocker_name,
            {"raw_pixels": 0, "interior_pixels": 0},
        )
        counts["raw_pixels"] += int(raw_geom_mask.sum())
        counts["interior_pixels"] += int(mask.sum())
        if int(mask.sum()) < cfg.CLUTTER_MIN_BLOCKER_POINTS:
            continue
        by_blocker.setdefault(blocker_name, []).append(world[mask])
        blocker_geom_id.setdefault(blocker_name, geom_id)

    clutter = []
    for blocker_name, chunks in by_blocker.items():
        pts = np.vstack(chunks)
        clutter.append(
            ClutterAABB(
                name=blocker_name,
                geom_id=blocker_geom_id[blocker_name],
                points=pts,
                mins=pts.min(axis=0),
                maxs=pts.max(axis=0),
            )
        )
        cloud = _object_cloud(blocker_name, blocker_geom_id[blocker_name], pts, None)
        if cloud is not None:
            object_clouds.append(cloud)

    platform_evidence = None
    if bool(cfg.PLATFORM_BOUNDARY_DISCOVERY_ENABLED) and workplane_geom_id is not None:
        cam_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name
        )
        if cam_id >= 0:
            fine_centers, fine_shape = workplane_grid()
            platform_evidence = observed_platform.observe_platform_view(
                world=world,
                valid_depth=depth_valid,
                segmentation_geom_ids=np.asarray(seg[..., 0], dtype=np.int64),
                platform_geom_id=workplane_geom_id,
                camera_position=np.asarray(data.cam_xpos[cam_id], dtype=np.float64),
                camera_matrix=np.asarray(data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3),
                fovy_degrees=float(model.cam_fovy[cam_id]),
                grid_centers_xy=fine_centers,
                grid_shape=fine_shape,
                grid_resolution=float(cfg.WORKPLANE_GRID_RESOLUTION),
                grid_origin_xy=(
                    float(cfg.WORKPLANE_DISCOVERY_X_RANGE[0]),
                    float(cfg.WORKPLANE_DISCOVERY_Y_RANGE[0]),
                ),
                plane_bin_size=float(cfg.PLATFORM_PLANE_BIN_SIZE),
                plane_tolerance=float(cfg.WORKPLANE_Z_TOLERANCE),
                projection_depth_tolerance=float(
                    cfg.PLATFORM_PROJECTION_DEPTH_TOLERANCE
                ),
                edge_band_pixels=int(cfg.WORKPLANE_EDGE_BAND_PIXELS),
                minimum_edge_rays=int(
                    cfg.WORKPLANE_EDGE_MIN_CONTINUOUS_RAYS
                ),
                minimum_platform_points=int(cfg.PLATFORM_BOUNDARY_MIN_POINTS),
            )
    workplane_points = (
        np.asarray(platform_evidence.platform_points, dtype=np.float64)
        if platform_evidence is not None
        else np.empty((0, 3), dtype=np.float64)
    )
    observed_cells = (
        set(platform_evidence.observed_cells)
        if platform_evidence is not None
        else set()
    )
    open_cells = (
        set(platform_evidence.open_cells)
        if platform_evidence is not None
        else set()
    )
    plane_z = (
        float(platform_evidence.plane_z)
        if platform_evidence is not None
        else float(cfg.PLAT_TOP)
    )
    if platform_evidence is not None:
        # Publish only the measured support-plane height. This replaces the
        # bootstrap placeholder before any online NBV candidate is generated.
        # 只发布实测支撑平面高度；在生成任何 NBV 候选前，
        # 它会取代启动阶段的占位值。
        cfg.PLAT_TOP = plane_z
    return {
        "target_points": target_points,
        "target_colors": target_colors,
        "target_geom_id": target_geom_id,
        "target_mask": target_mask,
        "segmentation_interior_filter": {
            "erosion_pixels": int(cfg.RGBD_GEOM_INTERIOR_EROSION_PIXELS),
            "target_raw_pixels": int(target_color_mask.sum()),
            "target_rejected_environment_pixels": int(
                (target_color_mask & environment_mask).sum()
            ),
            "target_interior_pixels": int(target_mask.sum()),
            "blockers": blocker_filter_counts,
        },
        "rgb": rgb,
        "depth": depth,
        "segmentation": seg,
        "clutter": clutter,
        "object_clouds": object_clouds,
        "workplane_points": workplane_points,
        "workplane_geom_id": workplane_geom_id,
        "platform_view_evidence": platform_evidence,
        "platform_plane_z": (
            None if platform_evidence is None else float(platform_evidence.plane_z)
        ),
        "observed_plane_cells": observed_cells,
        "outside_platform_cells": (
            set(platform_evidence.outside_cells)
            if platform_evidence is not None
            else set()
        ),
        "resolved_workplane_cells": (
            set(platform_evidence.resolved_cells)
            if platform_evidence is not None
            else set()
        ),
        "open_workplane_boundary_cells": open_cells,
        "workspace_cells": camera_workspace_cells(
            mujoco, model, data, camera_name, width, height, plane_z=plane_z
        ),
        "visible_workplane_cells": camera_workplane_cells(
            mujoco,
            model,
            data,
            camera_name,
            width,
            height,
            plane_z=plane_z,
        ),
    }


def merge_views(view_outputs: list[dict[str, object]]) -> dict[str, object]:
    """Implement the module's merge views operation.

    实现本模块的融合`views`功能。

    English contract / 英文契约:
        Purpose: ``merge_views`` implements the merge views step.
        Inputs: ``view_outputs``.
        Output: Returns ``dict[str, object]``.
        Flow: directly calls ``np.asarray``, ``any``, ``len``, ``np.vstack``, ``np.empty``, ``set``; contains 11 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``merge_views`` 实现融合`views`步骤。
        输入：``view_outputs``。
        输出：返回 ``dict[str, object]``。
        流程：直接调用 ``np.asarray``、``any``、``len``、``np.vstack``、``np.empty``、``set``；包含 11 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    # A revisit may deliberately capture the same camera direction again to
    # verify state after a push.  Count that frame as replacement evidence,
    # not as a second independent target surface observation.  Distinct source
    # views are still fused normally.
    # 清障后可能重新拍摄同一相机方向以验证状态；这种重拍只替换
    # 该视角的旧证据，不得把相同像素再计一遍来虚增目标点数。
    target_views: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for index, view in enumerate(view_outputs):
        source_name = str(
            view.get(
                "source_view_name",
                view.get("name", f"view_{index}"),
            )
        )
        target_views[source_name] = (
            np.asarray(view["target_points"], dtype=np.float64),
            np.asarray(view["target_colors"], dtype=np.float64),
        )
    target_chunks = [points for points, _ in target_views.values()]
    color_chunks = [colors for _, colors in target_views.values()]
    target_points = np.vstack([pts for pts in target_chunks if len(pts)]) if any(len(pts) for pts in target_chunks) else np.empty((0, 3), dtype=np.float64)
    target_colors = np.vstack([cols for cols in color_chunks if len(cols)]) if any(len(cols) for cols in color_chunks) else np.empty((0, 3), dtype=np.float64)

    clutter_points: dict[str, list[np.ndarray]] = {}
    clutter_geom_ids: dict[str, int] = {}
    object_points: dict[str, list[np.ndarray]] = {}
    object_colors: dict[str, list[np.ndarray]] = {}
    object_geom_ids: dict[str, int | None] = {}
    object_is_target: dict[str, bool] = {}
    object_source_views: dict[str, set[str]] = {}
    object_view_centers: dict[str, list[np.ndarray]] = {}
    workspace_cells: set[int] = set()
    observed_plane_cells: set[int] = set()
    open_workplane_boundary_cells: set[int] = set()
    workplane_chunks: list[np.ndarray] = []
    workplane_geom_ids: list[int] = []
    coverage_source_views: dict[int, set[str]] = {}
    platform_view_records: list[
        tuple[str, observed_platform.PlatformViewEvidence]
    ] = []
    platform_evidence_declared = any(
        "platform_view_evidence" in view for view in view_outputs
    )
    for view in view_outputs:
        view_name = str(view.get("name", "unknown"))
        platform_evidence = view.get("platform_view_evidence")
        if isinstance(platform_evidence, observed_platform.PlatformViewEvidence):
            platform_view_records.append((view_name, platform_evidence))
        workspace_cells.update(int(cell) for cell in view.get("workspace_cells", set()))
        view_plane_cells = {int(cell) for cell in view.get("observed_plane_cells", set())}
        observed_plane_cells.update(view_plane_cells)
        open_workplane_boundary_cells.update(
            int(cell) for cell in view.get("open_workplane_boundary_cells", set())
        )
        plane_points = np.asarray(view.get("workplane_points", np.empty((0, 3))), dtype=np.float64)
        if len(plane_points):
            workplane_chunks.append(plane_points)
            if view.get("workplane_geom_id") is not None:
                workplane_geom_ids.append(int(view["workplane_geom_id"]))
        for cell in view_plane_cells:
            coverage_source_views.setdefault(cell, set()).add(view_name)
        target_view_points = np.asarray(view["target_points"], dtype=np.float64)
        if len(target_view_points):
            object_points.setdefault("target_body", []).append(target_view_points)
            object_colors.setdefault("target_body", []).append(np.asarray(view["target_colors"], dtype=np.float64))
            object_geom_ids.setdefault("target_body", view.get("target_geom_id"))
            object_is_target["target_body"] = True
            object_source_views.setdefault("target_body", set()).add(view_name)
            object_view_centers.setdefault("target_body", []).append(np.median(target_view_points, axis=0))
        for item in view["clutter"]:
            assert isinstance(item, ClutterAABB)
            clutter_points.setdefault(item.name, []).append(item.points)
            clutter_geom_ids.setdefault(item.name, item.geom_id)
            object_points.setdefault(item.name, []).append(item.points)
            object_geom_ids.setdefault(item.name, item.geom_id)
            object_is_target[item.name] = False
            object_source_views.setdefault(item.name, set()).add(view_name)
            object_view_centers.setdefault(item.name, []).append(np.median(item.points, axis=0))

    object_clouds = []
    for name, chunks in object_points.items():
        pts = np.vstack(chunks)
        colors = None
        if name in object_colors:
            colors = np.vstack(object_colors[name])
        cloud = _object_cloud(
            name,
            object_geom_ids.get(name),
            pts,
            colors,
            tuple(sorted(object_source_views.get(name, set()))),
            object_is_target.get(name, False),
            np.asarray(object_view_centers.get(name, []), dtype=np.float64),
        )
        if cloud is not None:
            object_clouds.append(cloud)

    observed_plane_z = (
        float(np.median([item.plane_z for _, item in platform_view_records]))
        if platform_view_records
        else float(cfg.PLAT_TOP)
    )
    occupancies = build_observed_occupancy(
        object_clouds,
        voxel_size=cfg.OCCUPANCY_VOXEL_SIZE,
        center_spread_limit=cfg.OCCUPANCY_CENTER_SPREAD_LIMIT,
        center_spread_relative_limit=cfg.OCCUPANCY_CENTER_SPREAD_RELATIVE_LIMIT,
        robust_low_percentile=cfg.OCCUPANCY_VOXEL_LOW_PERCENTILE,
        robust_high_percentile=cfg.OCCUPANCY_VOXEL_HIGH_PERCENTILE,
        support_plane_z=observed_plane_z,
        support_anchor_voxels=cfg.OCCUPANCY_SUPPORT_ANCHOR_VOXELS,
    )
    for object_cloud in object_clouds:
        object_cloud.occupancy = occupancies.get(object_cloud.name)

    obstacle_footprint_cells = observed_obstacle_footprint_cells(occupancies)
    fine_centers, _ = workplane_grid()
    platform_map = observed_platform.merge_platform_views(
        platform_view_records,
        grid_centers_xy=fine_centers,
        support_cells=obstacle_footprint_cells,
        minimum_views=int(cfg.PLATFORM_BOUNDARY_MIN_VIEWS),
        inference_enabled=bool(cfg.PLATFORM_BOUNDARY_INFERENCE_ENABLED),
        inference_minimum_views=int(
            cfg.PLATFORM_BOUNDARY_INFERENCE_MIN_VIEWS
        ),
        inference_minimum_edge_cells=int(
            cfg.PLATFORM_BOUNDARY_INFERENCE_MIN_EDGE_CELLS
        ),
        inference_minimum_confidence=float(
            cfg.PLATFORM_BOUNDARY_INFERENCE_MIN_CONFIDENCE
        ),
        inference_near_complete_minimum_views=int(
            cfg.PLATFORM_BOUNDARY_INFERENCE_NEAR_COMPLETE_MIN_VIEWS
        ),
        inference_near_complete_max_open_ratio=float(
            cfg.PLATFORM_BOUNDARY_INFERENCE_NEAR_COMPLETE_MAX_OPEN_RATIO
        ),
    )
    if platform_view_records:
        observed_plane_cells = set(platform_map.observed_cells)
        open_workplane_boundary_cells = set(platform_map.pending_open_cells)
        platform_domain_cells = set(platform_map.domain_cells)
        platform_boundary_complete = bool(platform_map.boundary_complete)
        platform_boundary_inferred = bool(platform_map.boundary_inferred)
        platform_boundary_inference_confidence = float(
            platform_map.boundary_inference_confidence
        )
        outside_platform_cells = set(platform_map.outside_cells)
        observed_platform_bounds_xy = platform_map.bounds_xy
        inferred_platform_bounds_xy = platform_map.inferred_bounds_xy
        observed_platform_edge_sides = platform_map.observed_edge_sides
        inferred_platform_polygon_xy = platform_map.inferred_polygon_xy
        observed_platform_edge_lines = tuple(
            line.to_json() for line in platform_map.observed_edge_lines
        )
        platform_boundary_missing_ratio = float(
            platform_map.boundary_missing_ratio
        )
        platform_boundary_inference_reason = str(
            platform_map.boundary_inference_reason
        )
        platform_plane_z = platform_map.plane_z
    elif not platform_evidence_declared:
        # Compatibility for synthetic/unit callers predating per-view platform
        # evidence. Production camera frames always include the key, even when
        # its value is ``None``.
        # 兼容旧的合成单测试输入；真实相机帧总会显式携带
        # ``platform_view_evidence`` 字段。
        observed_plane_cells = {
            int(cell)
            for view in view_outputs
            for cell in view.get("observed_plane_cells", set())
        }
        open_workplane_boundary_cells = {
            int(cell)
            for view in view_outputs
            for cell in view.get("open_workplane_boundary_cells", set())
        }
        platform_domain_cells = set(range(len(fine_centers)))
        platform_boundary_complete = True
        platform_boundary_inferred = False
        platform_boundary_inference_confidence = 0.0
        outside_platform_cells = set()
        observed_platform_bounds_xy = None
        inferred_platform_bounds_xy = None
        observed_platform_edge_sides = ()
        inferred_platform_polygon_xy = None
        observed_platform_edge_lines = ()
        platform_boundary_missing_ratio = 0.0
        platform_boundary_inference_reason = "legacy_compatibility"
        platform_plane_z = observed_plane_z
    else:
        observed_plane_cells = set()
        open_workplane_boundary_cells = set()
        platform_domain_cells = set()
        platform_boundary_complete = False
        platform_boundary_inferred = False
        platform_boundary_inference_confidence = 0.0
        outside_platform_cells = set()
        observed_platform_bounds_xy = None
        inferred_platform_bounds_xy = None
        observed_platform_edge_sides = ()
        inferred_platform_polygon_xy = None
        observed_platform_edge_lines = ()
        platform_boundary_missing_ratio = 1.0
        platform_boundary_inference_reason = "platform_evidence_unavailable"
        platform_plane_z = None
    obstacle_footprint_cells.intersection_update(platform_domain_cells)
    total_workplane_cells = max(1, len(platform_domain_cells))
    free_workplane_cells = platform_domain_cells - obstacle_footprint_cells
    observed_free_cells = observed_plane_cells & free_workplane_cells
    accounted_workspace_cells = (
        observed_plane_cells | obstacle_footprint_cells
    ) & platform_domain_cells
    unknown_workspace_cells = platform_domain_cells - accounted_workspace_cells
    workplane_points = (
        np.vstack(workplane_chunks)
        if workplane_chunks
        else np.empty((0, 3), dtype=np.float64)
    )

    clutter = []
    for name, chunks in clutter_points.items():
        pts = np.vstack(chunks)
        occupancy = occupancies.get(name)
        raw_mins = pts.min(axis=0)
        raw_maxs = pts.max(axis=0)
        use_robust = bool(cfg.ROBUST_OBJECT_OCCUPANCY and occupancy is not None)
        clutter.append(
            ClutterAABB(
                name=name,
                geom_id=clutter_geom_ids[name],
                points=occupancy.voxel_points if use_robust else pts,
                mins=occupancy.robust_mins if use_robust else raw_mins,
                maxs=occupancy.robust_maxs if use_robust else raw_maxs,
                occupancy=occupancy,
                raw_mins=raw_mins,
                raw_maxs=raw_maxs,
            )
        )

    cloud = point_cloud(target_points, target_colors)
    target_pose = np.eye(4, dtype=np.float64)
    if len(target_points):
        target_pose[:3, 3] = np.median(target_points, axis=0)

    return {
        "cloud": cloud,
        "target_pose": target_pose,
        "target_points": target_points,
        "visible_point_count": int(len(target_points)),
        "clutter": sorted(clutter, key=lambda item: item.name),
        "object_clouds": sorted(object_clouds, key=lambda item: (not item.is_target, item.name)),
        "occupancies": occupancies,
        "occupancy_uncertain": sorted(name for name, item in occupancies.items() if item.uncertain),
        "workspace_cells": workspace_cells,
        "workplane_points": workplane_points,
        "workplane_geom_id": (
            workplane_geom_ids[0]
            if workplane_geom_ids
            else None
        ),
        "observed_plane_cells": observed_plane_cells,
        "open_workplane_boundary_cells": open_workplane_boundary_cells,
        "outside_platform_cells": outside_platform_cells,
        "platform_domain_cells": platform_domain_cells,
        "platform_boundary_complete": platform_boundary_complete,
        "platform_boundary_inferred": platform_boundary_inferred,
        "platform_boundary_inference_confidence": (
            platform_boundary_inference_confidence
        ),
        "observed_platform_bounds_xy": observed_platform_bounds_xy,
        "inferred_platform_bounds_xy": inferred_platform_bounds_xy,
        "observed_platform_edge_sides": observed_platform_edge_sides,
        "inferred_platform_polygon_xy": inferred_platform_polygon_xy,
        "observed_platform_edge_lines": observed_platform_edge_lines,
        "platform_boundary_missing_ratio": platform_boundary_missing_ratio,
        "platform_boundary_inference_reason": (
            platform_boundary_inference_reason
        ),
        "platform_plane_z": platform_plane_z,
        "platform_map": platform_map,
        "confident_obstacle_footprint_cells": obstacle_footprint_cells,
        "accounted_workspace_cells": accounted_workspace_cells,
        "unknown_workspace_cells": unknown_workspace_cells,
        "plane_coverage_ratio": float(len(observed_plane_cells) / total_workplane_cells),
        "accounted_coverage_ratio": float(len(accounted_workspace_cells) / total_workplane_cells),
        "free_space_coverage_ratio": (
            1.0
            if not free_workplane_cells
            else float(len(observed_free_cells) / len(free_workplane_cells))
        ),
        "coverage_source_views": {
            str(cell): tuple(sorted(names))
            for cell, names in sorted(coverage_source_views.items())
        },
        # Keep per-view target observations available to the workflow so a
        # post-clear verification scan can compare the same camera directions.
        # 保留逐视角目标点云，供清障后用相同相机方向进行公平复核。
        "view_target_points": {
            str(view.get("source_view_name", view.get("name", f"view_{idx}"))): np.asarray(
                view["target_points"],
                dtype=np.float64,
            )
            for idx, view in enumerate(view_outputs)
        },
        "views": [
            {
                "name": view.get("name", f"view_{idx}"),
                "source_view_name": view.get(
                    "source_view_name",
                    view.get("name", f"view_{idx}"),
                ),
                "visible_point_count": int(len(np.asarray(view["target_points"]))),
                "clutter_count": len(view["clutter"]),
                # Preserve only segmentation-derived public object names. The
                # workflow uses them to revisit a camera direction after a
                # coupled push; absence in one new frame must not be mistaken
                # for proof that a passive blocker left the workspace.
                # 仅保留分割得到的公开物体名称。整体推动后，工作流据此重访
                # 能同时看到组成员的旧视角；新帧暂时漏检不能代表障碍已离开。
                "clutter_names": sorted(str(item.name) for item in view["clutter"]),
                "qpos": (
                    np.asarray(view["qpos"], dtype=np.float64).tolist()
                    if view.get("qpos") is not None
                    else None
                ),
                "camera_fovy": (
                    float(view["camera_fovy"])
                    if view.get("camera_fovy") is not None
                    else None
                ),
                "camera_position": (
                    np.asarray(view["camera_position"], dtype=np.float64).tolist()
                    if view.get("camera_position") is not None
                    else None
                ),
                # Theoretical frustum membership is retained per view only to
                # ask whether an unexplained cell lay behind an observed
                # blocker from that camera. It never counts as measured plane
                # coverage by itself.
                # 逐视角保留理论视锥单元，仅用于判断未知区域是否位于已观测
                # 障碍后方；它本身绝不计作真实台面覆盖。
                "workspace_cells": sorted(
                    int(cell) for cell in view.get("workspace_cells", set())
                ),
                "visible_workplane_cells": sorted(
                    int(cell) for cell in view.get("visible_workplane_cells", set())
                ),
                "open_workplane_boundary_cells": sorted(
                    int(cell)
                    for cell in view.get("open_workplane_boundary_cells", set())
                ),
                "mode": str(view.get("mode", "unknown")),
                "view_reason": str(view.get("view_reason", "")),
            }
            for idx, view in enumerate(view_outputs)
        ],
    }


@dataclass
class ViewFusionCache:
    """Cache one append-only sequence of fused RGB-D view records.

    English contract:
        ``view_outputs`` is owned by one observation session and may only grow
        through ``append``. ``merged`` recomputes target, obstacle, occupancy,
        and platform evidence only after a new view arrives. Every return value
        is a fresh top-level dictionary so callers may attach phase-local fields
        without modifying the cached snapshot.

    中文契约：
        ``view_outputs`` 由一次观测会话独占，只能通过 ``append`` 追加。
        ``merged`` 仅在新增视角后重新计算目标、障碍、占用和平台证据；每次
        返回新的顶层字典，调用方可添加阶段字段而不会污染缓存快照。

    Inputs / 输入:
        Initial immutable-after-capture view dictionaries / 已采集后不再修改的视角字典。

    Outputs / 输出:
        A current merged scan with the same schema as ``merge_views``.
        与 ``merge_views`` 结构相同的当前融合扫描。
    """

    view_outputs: list[dict[str, object]]
    _cached_view_count: int = -1
    _cached_last_view_id: int = 0
    _cached_scan: dict[str, object] | None = None
    recomputations: int = 0
    cache_hits: int = 0

    def append(self, view: dict[str, object]) -> None:
        """Append one completed camera observation and invalidate the cache.

        中文：追加一个已经完整采集的相机观测，并使旧融合缓存失效。

        Input / 输入:
            One immutable-after-capture RGB-D view record / 一份采集后不再修改的视角记录。
        Output / 输出:
            None / 无返回值。
        """

        self.view_outputs.append(view)
        self._cached_scan = None

    def merged(self) -> dict[str, object]:
        """Return the current fusion, recomputing only after views change.

        中文：返回当前融合结果；只有视角数量或最后一项发生变化时才重新计算。

        Input / 输入:
            The append-only records owned by this cache / 本缓存拥有的追加式视角记录。
        Output / 输出:
            A fresh top-level merged-scan dictionary / 新的顶层融合扫描字典。
        """

        view_count = len(self.view_outputs)
        last_view_id = id(self.view_outputs[-1]) if self.view_outputs else 0
        if (
            self._cached_scan is None
            or self._cached_view_count != view_count
            or self._cached_last_view_id != last_view_id
        ):
            self._cached_scan = merge_views(self.view_outputs)
            self._cached_view_count = view_count
            self._cached_last_view_id = last_view_id
            self.recomputations += 1
        else:
            self.cache_hits += 1
        return dict(self._cached_scan)


def complete_target_cloud_symmetric(
    points: np.ndarray,
    min_extent: tuple[float, float, float] | np.ndarray = cfg.TARGET_SYMMETRIC_COMPLETION_MIN_EXTENT,
    grid: tuple[int, int, int] = cfg.TARGET_SYMMETRIC_COMPLETION_GRID,
    z_anchor: float = cfg.TARGET_SYMMETRIC_COMPLETION_Z_ANCHOR,
) -> tuple[np.ndarray, dict[str, object]]:
    """Estimate a full symmetric target cloud from visible target points.

    Inputs:
        points: visible target point cloud from wrist RGB-D scans.
        min_extent: conservative minimum object size in XYZ. The deterministic
            easy-task target is a cube, so this defaults to the known benchmark
            cube size rather than any simulator pose.
        grid: sample counts for the synthetic completed cuboid.
        z_anchor: support plane used for bottom anchoring.

    Output:
        `(planning_points, metadata)`. `planning_points` contains the visible
        points plus a symmetric cuboid sample. Metadata records the estimated
        center/AABB so logs and downstream tools can explain the assumption.

    Notes:
        This is an observation-limited approximation, not ground truth. It is
        intended for conservative avoidance and pushing decisions when only
        part of the target is visible. GraspNet should still consume the raw
        visible target cloud.

    English contract / 英文契约:
        Purpose: ``complete_target_cloud_symmetric`` implements the complete target cloud symmetric step.
        Inputs: ``points``, ``min_extent``, ``grid``, ``z_anchor``.
        Output: Returns ``tuple[np.ndarray, dict[str, object]]``.
        Flow: directly calls ``np.asarray``, ``len``, ``np.array``, ``np.percentile``, ``np.maximum``, ``np.median``; contains 2 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``complete_target_cloud_symmetric`` 实现`complete`目标`cloud``symmetric`步骤。
        输入：``points``、``min_extent``、``grid``、``z_anchor``。
        输出：返回 ``tuple[np.ndarray, dict[str, object]]``。
        流程：直接调用 ``np.asarray``、``len``、``np.array``、``np.percentile``、``np.maximum``、``np.median``；包含 2 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """

    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return pts, {"enabled": False, "reason": "target_cloud_too_small"}

    min_extent_arr = np.asarray(min_extent, dtype=np.float64)
    if min_extent_arr.shape != (3,):
        min_extent_arr = np.array(cfg.TARGET_SYMMETRIC_COMPLETION_MIN_EXTENT, dtype=np.float64)
    lo = np.percentile(pts, 5.0, axis=0)
    hi = np.percentile(pts, 95.0, axis=0)
    visible_extent = np.maximum(hi - lo, 1e-6)
    extent = np.maximum(visible_extent, min_extent_arr)

    center = np.median(pts, axis=0)
    center[:2] = (lo[:2] + hi[:2]) / 2.0
    bottom = min(float(z_anchor), float(lo[2]))
    center[2] = bottom + extent[2] / 2.0

    mins = center - extent / 2.0
    maxs = center + extent / 2.0
    mins[2] = bottom
    maxs[2] = bottom + extent[2]

    nx, ny, nz = (max(2, int(v)) for v in grid)
    xs = np.linspace(mins[0], maxs[0], nx)
    ys = np.linspace(mins[1], maxs[1], ny)
    zs = np.linspace(mins[2], maxs[2], nz)
    mesh = np.array(np.meshgrid(xs, ys, zs, indexing="xy"))
    completed = mesh.reshape(3, -1).T
    planning_points = np.vstack([pts, completed])
    metadata = {
        "enabled": True,
        "visible_points": int(len(pts)),
        "completed_points": int(len(completed)),
        "planning_points": int(len(planning_points)),
        "visible_mins": lo.tolist(),
        "visible_maxs": hi.tolist(),
        "estimated_mins": mins.tolist(),
        "estimated_maxs": maxs.tolist(),
        "estimated_extent": (maxs - mins).tolist(),
        "symmetry": "axis_aligned_box",
    }
    return planning_points, metadata


def target_aabb(points: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Implement the module's target aabb operation.

    实现本模块的目标`aabb`功能。

    English contract / 英文契约:
        Purpose: ``target_aabb`` implements the target aabb step.
        Inputs: ``points``.
        Output: Returns ``tuple[np.ndarray, np.ndarray] | None``.
        Flow: directly calls ``len``, ``np.asarray``, ``pts.min``, ``pts.max``; contains 1 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``target_aabb`` 实现目标`aabb`步骤。
        输入：``points``。
        输出：返回 ``tuple[np.ndarray, np.ndarray] | None``。
        流程：直接调用 ``len``、``np.asarray``、``pts.min``、``pts.max``；包含 1 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    if len(points) < 3:
        return None
    pts = np.asarray(points, dtype=np.float64)
    return pts.min(axis=0), pts.max(axis=0)


def xy_aabb_gap(
    a_mins: np.ndarray,
    a_maxs: np.ndarray,
    b_mins: np.ndarray,
    b_maxs: np.ndarray,
) -> float:
    """Implement the module's xy aabb gap operation.

    实现本模块的`xy``aabb``gap`功能。

    English contract / 英文契约:
        Purpose: ``xy_aabb_gap`` implements the xy aabb gap step.
        Inputs: ``a_mins``, ``a_maxs``, ``b_mins``, ``b_maxs``.
        Output: Returns ``float``.
        Flow: directly calls ``max``, ``float``, ``np.hypot``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``xy_aabb_gap`` 实现`xy``aabb``gap`步骤。
        输入：``a_mins``、``a_maxs``、``b_mins``、``b_maxs``。
        输出：返回 ``float``。
        流程：直接调用 ``max``、``float``、``np.hypot``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """
    dx = max(float(a_mins[0] - b_maxs[0]), float(b_mins[0] - a_maxs[0]), 0.0)
    dy = max(float(a_mins[1] - b_maxs[1]), float(b_mins[1] - a_maxs[1]), 0.0)
    return float(np.hypot(dx, dy))


def blockers_for_grasp(
    target_points: np.ndarray,
    clutter: list[ClutterAABB],
    clearance: float = cfg.CLUTTER_GRASP_CLEARANCE,
) -> list[ClutterAABB]:
    """Implement the module's blockers for grasp operation.

    实现本模块的`blockers``for`抓取功能。

    English contract / 英文契约:
        Purpose: ``blockers_for_grasp`` implements the blockers for grasp step.
        Inputs: ``target_points``, ``clutter``, ``clearance``.
        Output: Returns ``list[ClutterAABB]``.
        Flow: directly calls ``target_aabb``, ``voxel_downsample``, ``np.asarray``, ``bool``, ``point_sets_distance_xy``, ``xy_aabb_gap``; contains 5 decision/iteration nodes.
        Side effects: may update mutable inputs or runtime objects.

    中文契约：
        用途：``blockers_for_grasp`` 实现`blockers``for`抓取步骤。
        输入：``target_points``、``clutter``、``clearance``。
        输出：返回 ``list[ClutterAABB]``。
        流程：直接调用 ``target_aabb``、``voxel_downsample``、``np.asarray``、``bool``、``point_sets_distance_xy``、``xy_aabb_gap``；包含 5 个判断或循环节点。
        副作用：可能更新可变输入或运行时对象。
    """
    box = target_aabb(target_points)
    if box is None:
        return []
    target_min, target_max = box
    target_voxels, _ = voxel_downsample(np.asarray(target_points, dtype=np.float64), cfg.OCCUPANCY_VOXEL_SIZE)
    close_blockers: list[ClutterAABB] = []
    for item in clutter:
        z_relevant = bool(item.maxs[2] >= target_min[2] - 0.005 and item.mins[2] <= target_max[2] + 0.06)
        if not z_relevant:
            continue
        if cfg.ROBUST_OBJECT_OCCUPANCY and item.occupancy is not None:
            distance = point_sets_distance_xy(
                target_voxels,
                item.occupancy.voxel_points,
                stop_below=clearance,
            )
        else:
            distance = xy_aabb_gap(item.mins, item.maxs, target_min, target_max)
        if distance <= clearance:
            close_blockers.append(item)
    return sorted(
        close_blockers,
        key=lambda item: point_sets_distance_xy(target_voxels, item.occupancy.voxel_points)
        if cfg.ROBUST_OBJECT_OCCUPANCY and item.occupancy is not None
        else xy_aabb_gap(item.mins, item.maxs, target_min, target_max),
    )
