"""平台扫描的点云观察；不访问模拟模型或平台真值。"""

from dataclasses import dataclass, replace
import hashlib
import os

import numpy as np
from scipy.ndimage import label as connected_components


TARGET_RGB = (0.95, 0.05, 0.05)  # 18毫米目标专用红色；场景生成与识别共用。


@dataclass(frozen=True)
class ScanConfig:
    plane_tolerance: float = 0.002
    edge_tolerance: float = 0.0015
    join_tolerance: float = 0.008
    min_plane_points: int = 80
    min_edge_points: int = 18
    min_edge_length: float = 0.025
    step: float = 0.025
    inset: float = 0.05
    camera_height: float = 0.12
    look_ahead: float = 0.04
    capture_interval: float = 0.1
    max_frames: int = 400
    max_stalled: int = 8
    platform_rgb: tuple[float, float, float] = (0.60, 0.55, 0.43)
    color_tolerance: float = 0.2
    obstacle_margin: float = 0.018
    surface_extra_seconds: float | None = 10.0  # None 关闭90%后的限时出口。
    surface_no_gain_seconds: float = 20.0

    def __post_init__(self):
        distances = (self.plane_tolerance, self.edge_tolerance, self.join_tolerance,
                     self.min_edge_length, self.step, self.inset, self.camera_height, self.look_ahead)
        counts = (self.min_plane_points, self.min_edge_points, self.max_frames, self.max_stalled)
        if not np.all(np.isfinite(distances)) or min(distances) <= 0:
            raise ValueError("扫描距离参数必须是有限正数")
        if not np.isfinite(self.capture_interval) or self.capture_interval <= 0:
            raise ValueError("采集间隔必须是有限正数")
        seconds = ((self.surface_no_gain_seconds,) if self.surface_extra_seconds is None else
                   (self.surface_extra_seconds, self.surface_no_gain_seconds))
        if not np.all(np.isfinite(seconds)) or min(seconds) <= 0:
            raise ValueError("台面继续观察和无新增证据的时间必须是有限正数")
        color = np.asarray(self.platform_rgb, dtype=float)
        if color.shape != (3,) or not np.all(np.isfinite(color)) or np.any(color < 0) or np.any(color > 1) or color.max() == 0:
            raise ValueError("平台 RGB 必须包含三个 0 至 1 的通道值，且不能全黑")
        if not np.all(np.isfinite([self.color_tolerance, self.obstacle_margin])) or min(self.color_tolerance, self.obstacle_margin) <= 0:
            raise ValueError("颜色容差和障碍余量必须是有限正数")
        if any(not isinstance(count, int) or count < 1 for count in counts) or min(counts[:2]) < 3:
            raise ValueError("扫描额度必须为正整数，拟合至少需要三个支持点")


@dataclass(frozen=True)
class CameraFrame:
    points: np.ndarray  # H×W×3，世界坐标；无有效表面时为 NaN。
    background: np.ndarray  # 已测得无表面；缺测、自身遮挡不能标为背景。
    camera_position: np.ndarray
    timestamp: float = 0.0
    rgb: np.ndarray | None = None
    camera_rotation: np.ndarray | None = None
    fovy: float = 58.0
    entity_rgb: np.ndarray | None = None  # 可见表面的固定RGB；背景、缺测与自身像素为零，不含实体编号。

    @property
    def perception_rgb(self):
        """颜色判断的统一输入；旧离线合成帧可将固定颜色直接放在rgb中。"""
        return self.rgb if self.entity_rgb is None else self.entity_rgb


@dataclass(frozen=True)
class Plane:
    origin: np.ndarray
    normal: np.ndarray


@dataclass(frozen=True)
class EdgeObservation:
    anchor: np.ndarray
    direction: np.ndarray
    inward: np.ndarray
    support_low: float
    support_high: float
    error: float = 0.0


@dataclass(frozen=True)
class PlatformObservation:
    plane: Plane | None
    edges: tuple[EdgeObservation, ...]
    camera_position: np.ndarray
    timestamp: float = 0.0
    plane_center: np.ndarray | None = None
    obstacles: tuple = ()
    cells: np.ndarray | None = None  # -1 未知，0 整格空闲，1+i 为当前 obstacles[i] 的实测占用。
    camera_rotation: np.ndarray | None = None
    fovy: float = 58.0
    image_shape: tuple[int, int] | None = None
    target_cells: np.ndarray | None = None  # -1 未观测，0 无目标，1 有目标；已确认格永不改写。


@dataclass(frozen=True)
class ObstacleObservation:
    minimum: np.ndarray
    maximum: np.ndarray
    possible_minimum: np.ndarray
    possible_maximum: np.ndarray
    color: np.ndarray
    height_known: bool
    relocated_id: int | None = None  # 可靠确认已移动的是哪个已知物体；颜色相同不构成确认。
    seam_range: tuple[float | None, float | None] = (None, None)  # 相机确认的上下接缝；缺测高度不是接缝。


@dataclass(frozen=True)
class RouteEvidence:
    status: str  # clear / blocked / unknown，针对已建立的障碍及遮挡信念。
    reason: str = ""
    obstacle_id: int | None = None
    robot_minimum: np.ndarray | None = None
    robot_maximum: np.ndarray | None = None


def _platform_mask(rgb, config):
    # 使用通道比例减少光照强弱影响；识别不依赖模拟器物体编号。
    image = np.asarray(rgb, dtype=float)
    peak = image.max(axis=-1)
    color = np.asarray(config.platform_rgb)
    return ((peak >= 8) & (np.linalg.norm(image / np.maximum(peak[..., None], 1)
                                         - color / color.max(), axis=-1) <= config.color_tolerance))


def _obstacle_colors(rgb):
    """用色调比较实体，去除亮度缩放及白色高光的共同分量。"""
    colors = np.asarray(rgb, dtype=float)
    colors = colors - colors.min(axis=-1, keepdims=True)
    return colors / np.maximum(colors.max(axis=-1, keepdims=True), 1.)


def is_target_entity(item, plane, config):
    """共享已有颜色与18mm实测尺寸判据；可能外包范围不构成身份证据。"""
    side, tolerance = .018, .0015
    target_color = np.asarray(TARGET_RGB) - min(TARGET_RGB)
    target_color /= target_color.max()
    return bool(np.linalg.norm(item.color - target_color) < config.color_tolerance
                and np.all(item.maximum - item.minimum <= side + 2 * tolerance)
                and (plane is None or (item.maximum - plane.origin) @ plane.normal <= side + tolerance))


def obstacle_fragments_match(a, b, config, margin):
    """实测接缝或明显色差可否决关联；同色遮挡片段继续按几何关联。"""
    if np.linalg.norm(a.color - b.color) >= config.color_tolerance:
        return False
    low = max(-np.inf if item.seam_range[0] is None else item.seam_range[0] for item in (a, b))
    high = min(np.inf if item.seam_range[1] is None else item.seam_range[1] for item in (a, b))
    if low >= high - config.plane_tolerance:
        return False
    if any(item.maximum[2] < low - config.plane_tolerance
           or item.minimum[2] > high + config.plane_tolerance for item in (a, b)):
        return False
    overlap = np.minimum(a.maximum[:2], b.maximum[:2]) - np.maximum(a.minimum[:2], b.minimum[:2])
    if np.all(overlap >= -config.plane_tolerance):
        return True
    # 同色上下可见面可能错开，缺测本身不构成实体分界。
    separated_height = (a.maximum[2] <= b.minimum[2] + config.plane_tolerance
                        or b.maximum[2] <= a.minimum[2] + config.plane_tolerance)
    if separated_height and np.any(overlap >= -config.plane_tolerance) and np.all(overlap >= -margin):
        return True
    return bool(np.all(overlap >= -margin))


def _visible_seams(cloud, mask, plane, config):
    """只接受实测水平连接台阶：同一范围内必须同时看到其上下表面。"""
    center = cloud[1:-1, 1:-1]
    dx = cloud[1:-1, 2:] - cloud[1:-1, :-2]
    dy = cloud[2:, 1:-1] - cloud[:-2, 1:-1]
    normals = np.cross(dx, dy)
    lengths = np.linalg.norm(normals, axis=-1)
    continuous = mask[1:-1, 1:-1].copy()
    for neighbor, valid in ((cloud[1:-1, 2:], mask[1:-1, 2:]),
                            (cloud[1:-1, :-2], mask[1:-1, :-2]),
                            (cloud[2:, 1:-1], mask[2:, 1:-1]),
                            (cloud[:-2, 1:-1], mask[:-2, 1:-1])):
        continuous &= valid & (np.linalg.norm(neighbor - center, axis=-1) <= 0.015)
    horizontal = (continuous & (lengths > 1e-12)
                  & (np.abs(normals @ plane.normal) >= lengths * np.cos(np.deg2rad(10))))
    points = center[horizontal]
    support = cloud[mask]
    seams = []
    if len(points) < config.min_plane_points:
        return seams
    bins = np.zeros(horizontal.shape, dtype=np.int64)
    bins[horizontal] = np.round(points[:, 2] / config.plane_tolerance).astype(np.int64)
    for key in np.unique(bins[horizontal]):
        labels, count = connected_components(horizontal & (bins == key))
        for index in range(1, count + 1):
            patch = center[labels == index]
            if len(patch) < config.min_plane_points:
                continue
            low, high = patch.min(axis=0), patch.max(axis=0)
            if np.max(high[:2] - low[:2]) < config.min_edge_length or np.min(high[:2] - low[:2]) < 0.003:
                continue
            height = float(np.median(patch[:, 2]))
            nearby = support[np.all((support[:, :2] >= low[:2] - config.plane_tolerance)
                                    & (support[:, :2] <= high[:2] + config.plane_tolerance), axis=1)]
            if (np.count_nonzero(nearby[:, 2] < height - 4 * config.plane_tolerance) >= config.min_edge_points
                    and np.count_nonzero(nearby[:, 2] > height + 4 * config.plane_tolerance) >= config.min_edge_points):
                seams.append((height, low[:2].copy(), high[:2].copy()))
    return seams


def _obstacles(cloud, rgb, mask, plane, eye, config, obstacle_beliefs=()):
    # 复用既有空间分组；纯色大块保持原支持范围，只在组内按原图色调细分。
    stride = 4
    labels, count = connected_components(mask[::stride, ::stride])
    full = np.repeat(np.repeat(labels, stride, axis=0), stride, axis=1)[:mask.shape[0], :mask.shape[1]]
    # 完全落在抽样间隙里的独立小块也使用原图，不因零个抽样点而丢失。
    raw, raw_count = connected_components(mask)
    missing = np.ones(raw_count + 1, dtype=bool)
    missing[0] = False
    missing[np.unique(raw[mask & (full > 0)])] = False
    full[missing[raw]] = count + raw[missing[raw]]
    color_groups = []
    for group in np.unique(full[mask & (full > 0)]):
        support_mask = mask & (full == group)
        rows, columns = np.nonzero(support_mask)
        if len(rows) < 8:
            continue
        colors = _obstacle_colors(np.asarray(rgb)[rows, columns])
        if np.all(np.linalg.norm(colors - colors[0], axis=-1) < config.color_tolerance):
            color_groups.append(support_mask)
            continue
        assigned = np.zeros(len(rows), dtype=bool)
        for index in range(len(rows)):
            if assigned[index]:
                continue
            similar = ~assigned & (np.linalg.norm(colors - colors[index], axis=-1) < config.color_tolerance)
            color_mask = np.zeros(mask.shape, dtype=bool)
            color_mask[rows[similar], columns[similar]] = True
            parts, _ = connected_components(color_mask)
            sizes = np.bincount(parts.ravel())
            color_groups.extend(parts == part for part in np.flatnonzero(sizes[1:] >= 8) + 1)
            assigned |= similar
    seams = _visible_seams(cloud, mask, plane, config)
    # 已经看清的接缝可以跨帧保留；这里只接收小型几何信念，不接收点云或模拟真值。
    for item in obstacle_beliefs:
        for height in item.seam_range:
            if height is not None:
                seams.append((height, item.minimum[:2], item.maximum[:2]))
    parts = []
    for support_mask in color_groups:
        support = cloud[support_mask]
        low, high = support.min(axis=0), support.max(axis=0)
        cuts = []
        for height, seam_low, seam_high in sorted(seams, key=lambda item: item[0]):
            if (np.all(np.minimum(high[:2], seam_high) >= np.maximum(low[:2], seam_low) - config.plane_tolerance)
                    and (not cuts or height - cuts[-1] > 4 * config.plane_tolerance)):
                cuts.append(height)
        # 在接缝不可见的后续帧中，也沿用该范围已确认的分界。
        bounds = [-np.inf, *cuts, np.inf]
        for bottom, top in zip(bounds, bounds[1:]):
            # 接缝台阶是下层的顶面；深度噪声不能把整片台阶划进上层包围盒。
            part = support_mask & (cloud[..., 2] > bottom + config.plane_tolerance) & (cloud[..., 2] <= top + config.plane_tolerance)
            if np.count_nonzero(part) >= 8:
                parts.append((part, (None if not np.isfinite(bottom) else bottom,
                                     None if not np.isfinite(top) else top)))
    observations = []
    for support_mask, seam_range in parts:
        support = cloud[support_mask]
        low, high = support.min(axis=0), support.max(axis=0)
        top = support[np.abs((support - high) @ plane.normal) <= config.plane_tolerance]
        height_known = False
        if len(top) >= 30 and np.count_nonzero(np.ptp(top, axis=0) > 0.008) >= 2:
            centered = top - top.mean(axis=0)
            _, vectors = np.linalg.eigh(centered.T @ centered)
            height_known = abs(vectors[:, 0] @ plane.normal) > np.cos(np.deg2rad(10))
        rays = support - eye
        denominator = rays @ plane.normal
        valid = denominator < -0.005
        possible_low, possible_high = low.copy(), high.copy()
        if np.any(valid):
            parameter = float((plane.origin - eye) @ plane.normal) / denominator[valid]
            shadow = eye + parameter[:, None] * rays[valid]
            possible_low = np.minimum(low, shadow.min(axis=0))
            possible_high = np.maximum(high, shadow.max(axis=0))
        # 未知高度由 height_known 表示，不用相机高度臆造一个障碍顶部。
        color = _obstacle_colors(np.asarray(rgb, dtype=float)[support_mask].mean(axis=0))
        if seam_range[0] is not None:
            possible_low[2] = max(possible_low[2], seam_range[0])
        if seam_range[1] is not None:
            possible_high[2] = max(high[2], min(possible_high[2], seam_range[1]))
        seen = ObstacleObservation(low, high, possible_low, possible_high, color, bool(height_known),
                                   seam_range=seam_range)
        # 顶面、侧面和遮挡后的上下片段共用同一关联判定。
        matched = next((i for i, old in enumerate(observations)
                        if obstacle_fragments_match(old, seen, config, config.obstacle_margin)), None)
        if matched is None:
            observations.append(seen)
        else:
            old = observations[matched]
            maximum = np.maximum(old.maximum, high)
            known = ((old.height_known and old.maximum[2] >= maximum[2] - config.plane_tolerance)
                     or (height_known and high[2] >= maximum[2] - config.plane_tolerance))
            possible_maximum = np.maximum(old.possible_maximum, possible_high)
            if known:
                possible_maximum[2] = maximum[2]
            observations[matched] = ObstacleObservation(np.minimum(old.minimum, low), maximum,
                                                        np.minimum(old.possible_minimum, possible_low),
                                                        possible_maximum, old.color, bool(known),
                                                        seam_range=seam_range if seam_range != (None, None) else old.seam_range)
    return tuple(observations)


def depth_to_points(depth, camera_position, camera_rotation, fovy):
    """沿用原版的像素中心约定：OpenGL 相机朝向局部 -z。"""
    depth = np.asarray(depth, dtype=float)
    if depth.ndim != 2 or min(depth.shape) < 2 or not 0 < fovy < 180:
        raise ValueError("深度必须为二维数组，相机视场角必须在 0 至 180 度之间")
    height, width = depth.shape
    focal = 0.5 * height / np.tan(0.5 * np.deg2rad(fovy))
    ys, xs = np.mgrid[:height, :width]
    local = np.stack(((xs - 0.5 * (width - 1)) * depth / focal,
                      -(ys - 0.5 * (height - 1)) * depth / focal, -depth), axis=-1)
    return np.asarray(camera_position) + local @ np.asarray(camera_rotation).T


def _plane(points, config, rng):
    sample = points[::max(1, len(points) // 4000)]
    best = np.zeros(len(sample), dtype=bool)
    for _ in range(64):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        normal /= length
        # 工作台面是近水平支撑面；高度、边向、尺寸均未知。
        if abs(normal[2]) < 0.85:
            continue
        mask = np.abs((sample - a) @ normal) <= config.plane_tolerance
        if mask.sum() > best.sum():
            best = mask
    if best.sum() < config.min_plane_points:
        return None
    origin = sample[best].mean(axis=0)
    _, vectors = np.linalg.eigh((sample[best] - origin).T @ (sample[best] - origin))
    normal = vectors[:, 0]
    normal *= 1 if normal[2] >= 0 else -1
    return Plane(origin, normal)


def observe_platform(frame: CameraFrame, config: ScanConfig = ScanConfig(), reference_plane: Plane | None = None,
                     obstacle_beliefs=()):
    """点云只在本次观察中使用；返回几何参数，边向统一为台面在左侧。"""
    cloud = np.asarray(frame.points, dtype=float)
    background = np.asarray(frame.background, dtype=bool)
    position = np.asarray(frame.camera_position, dtype=float).copy()
    if (cloud.ndim != 3 or cloud.shape[-1] != 3 or min(cloud.shape[:2]) < 3
            or background.shape != cloud.shape[:2] or position.shape != (3,)
            or not np.all(np.isfinite(position))):
        raise ValueError("点云和背景掩码尺寸不匹配")
    colors = frame.perception_rgb
    if colors is None or np.shape(colors) != cloud.shape:
        raise ValueError("观察需要与点云对齐的 RGB 彩色图")
    finite = np.all(np.isfinite(cloud), axis=-1) & ~background
    platform = finite & _platform_mask(colors, config)
    metadata = dict(camera_rotation=None if frame.camera_rotation is None else
                    np.array(frame.camera_rotation, dtype=float, copy=True),
                    fovy=float(frame.fovy), image_shape=tuple(cloud.shape[:2]))
    empty = PlatformObservation(None, (), position, frame.timestamp, **metadata)
    rng = np.random.default_rng(0)
    # 同色侧壁不是支撑面证据；仅把局部法向近水平的内点送入原平面拟合。
    # 法向门槛沿用_plane的0.85，真实台面倾斜/高度变化仍由原一致性守卫拒绝。
    support = np.zeros_like(platform)
    neighbors = (platform[1:-1, 1:-1] & platform[:-2, 1:-1] & platform[2:, 1:-1]
                 & platform[1:-1, :-2] & platform[1:-1, 2:])
    with np.errstate(invalid="ignore"):
        normals = np.cross(cloud[1:-1, 2:] - cloud[1:-1, :-2],
                           cloud[2:, 1:-1] - cloud[:-2, 1:-1])
        lengths = np.linalg.norm(normals, axis=-1)
        support[1:-1, 1:-1] = (neighbors & np.isfinite(lengths) & (lengths > 1e-12)
                               & (abs(normals[..., 2]) >= .85 * lengths))
    plane = (_plane(cloud[support], config, rng) if support.sum() >= config.min_plane_points else None)
    if plane is None:
        if reference_plane is None:
            return empty
        plane = reference_plane
    signed = np.einsum("...i,i->...", cloud - plane.origin, plane.normal)
    on_plane = platform & (np.abs(signed) <= config.plane_tolerance)
    obstacles = _obstacles(cloud, colors, finite & ~platform & (signed > config.plane_tolerance),
                           plane, position, config, obstacle_beliefs)
    # 邻接背景或可见的较低表面才产生外边证据；NaN、机器人和图像裁剪不产生。
    outside = background | (finite & (signed < -config.plane_tolerance))
    boundary = np.zeros_like(on_plane)
    hints = np.zeros_like(cloud)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        neighbor_outside = np.roll(outside, (-dy, -dx), axis=(0, 1))
        boundary |= on_plane & neighbor_outside
        neighbor_plane = np.roll(on_plane, (-dy, -dx), axis=(0, 1))
        delta = np.roll(cloud, (-dy, -dx), axis=(0, 1)) - cloud
        hints += np.where((on_plane & neighbor_plane)[..., None], np.nan_to_num(delta), 0)
    boundary[[0, -1], :] = False
    boundary[:, [0, -1]] = False
    points = cloud[boundary]
    inward_hints = hints[boundary]
    edges = []
    while len(points) >= config.min_edge_points:
        best = np.zeros(len(points), dtype=bool)
        for _ in range(80):
            a, b = points[rng.choice(len(points), 2, replace=False)]
            direction = b - a
            length = np.linalg.norm(direction)
            if length < config.min_edge_length:
                continue
            direction /= length
            perpendicular = np.cross(plane.normal, direction)
            mask = np.abs((points - a) @ perpendicular) <= config.edge_tolerance
            if mask.sum() > best.sum():
                best = mask
        if best.sum() < config.min_edge_points:
            break
        support = points[best]
        anchor = support.mean(axis=0)
        _, vectors = np.linalg.eigh((support - anchor).T @ (support - anchor))
        direction = vectors[:, -1]
        direction -= plane.normal * (direction @ plane.normal)
        direction /= np.linalg.norm(direction)
        inward = np.cross(plane.normal, direction)
        if inward @ inward_hints[best].sum(axis=0) < 0:
            direction = -direction
            inward = -inward
        parameters = (support - anchor) @ direction
        low, high = float(parameters.min()), float(parameters.max())
        length = high - low
        error = float(np.sqrt(np.mean(((support - anchor) @ inward) ** 2)))
        if length >= config.min_edge_length:
            edges.append(EdgeObservation(anchor, direction, inward, low, high, error))
        points, inward_hints = points[~best], inward_hints[~best]
    return PlatformObservation(plane, tuple(edges), position, frame.timestamp,
                               cloud[on_plane].mean(axis=0) if np.any(on_plane) else None,
                               obstacles, **metadata)


class Observation:
    """拥有临时帧、有界预扫缓存及单调目标搜索图；规划拥有实体几何信念。"""

    def __init__(self, config=ScanConfig()):
        self.config = config
        self.frame = None
        self._prescan_frames = {}
        self.prescan_peak_keyframes = 0
        self._target_cells = None
        self._target_grid_signature = None
        self._gpu_grid_enabled = os.environ.get("SEARCH_EAT_GPU_GRID") == "1"
        self._gpu_grid = None
        self._gpu_grid_signature = None
        self.gpu_grid_stats = {"calls": 0, "cpu_fallbacks": 0}

    def update(self, frame, reference_plane=None, grid=None, obstacle_beliefs=()):
        """返回当前帧小型证据；关键帧只在观察层临时拥有。"""
        self.frame = frame
        observation = observe_platform(frame, self.config, reference_plane, obstacle_beliefs)
        if grid is None:
            return replace(observation, target_cells=self.target_cells)
        cells = self.grid_evidence(grid, observation.obstacles)
        targets = self.fill_target_grid(grid, observation.obstacles, cells)
        return replace(observation, cells=cells, target_cells=targets)

    @property
    def target_cells(self):
        """返回独立只读快照；调用者不能修改观察层拥有的搜索信念。"""
        if self._target_cells is None:
            return None
        snapshot = self._target_cells.copy()
        snapshot.setflags(write=False)
        return snapshot

    def fill_target_grid(self, grid, obstacles, cells=None):
        """复用本帧格证据；确认非目标占用也排除目标，已确认状态不改写。

        cells 若提供，必须是与 obstacles 对应的本帧 grid_evidence，不能传历史 grid.states。
        """
        centers = np.asarray(grid.centers, dtype=float)
        corners = np.asarray(grid.corners, dtype=float)
        areas = np.asarray(grid.areas, dtype=float)
        normal = np.asarray(grid.normal, dtype=float)
        if (centers.ndim != 2 or centers.shape[1:] != (3,)
                or corners.ndim != 3 or corners.shape[0] != len(centers)
                or corners.shape[1] < 3 or corners.shape[2] != 3
                or areas.shape != (len(centers),) or normal.shape != (3,)
                or not all(np.all(np.isfinite(a)) for a in (centers, corners, areas, normal))
                or np.any(areas <= 0) or np.linalg.norm(normal) <= 1e-9):
            raise ValueError("目标搜索图需要有效的原平台栅格几何")
        # 保存指纹，不复制格几何；同格数、不同坐标或编号也不能静默覆盖历史信念。
        signature = hashlib.sha256()
        for name in ("centers", "corners", "areas", "normal", "origin", "axes", "_lookup"):
            value = getattr(grid, name, None)
            if value is not None:
                array = np.asarray(value, dtype=np.int64 if name == "_lookup" else np.float64)
                signature.update(str((name, array.shape)).encode())
                signature.update(array.tobytes())
        signature.update(str((getattr(grid, "shape", None), getattr(grid, "resolution", None))).encode())
        fingerprint = signature.digest()
        if self._target_grid_signature is not None and fingerprint != self._target_grid_signature:
            raise ValueError("目标搜索图的栅格几何或格号已改变，不能丢弃已确认信念")
        evidence = self.grid_evidence(grid, obstacles) if cells is None else np.asarray(cells)
        if (evidence.shape != (len(centers),) or not np.issubdtype(evidence.dtype, np.integer)
                or np.any(evidence < -1) or np.any(evidence > len(obstacles))):
            raise ValueError("目标搜索图需要对应当前实体数组的原始整格证据")
        plane = Plane(centers[0], normal / np.linalg.norm(normal)) if len(centers) else None
        labels = [index + 1 for index, item in enumerate(obstacles)
                  if is_target_entity(item, plane, self.config)]
        target_color = np.asarray(TARGET_RGB) - min(TARGET_RGB)
        target_color /= target_color.max()
        non_targets = [index + 1 for index, item in enumerate(obstacles)
                       if np.linalg.norm(item.color - target_color) >= self.config.color_tolerance]
        if self._target_cells is None:
            self._target_cells = np.full(len(centers), -1, dtype=np.int8)
            self._target_grid_signature = fingerprint
        unknown = self._target_cells < 0
        self._target_cells[unknown & ((evidence == 0) | np.isin(evidence, non_targets))] = 0
        self._target_cells[unknown & np.isin(evidence, labels)] = 1
        return self.target_cells

    def remember_prescan(self, key, obstacles, identifiers):
        """最多21个实际到达视点；拥有原始像素证据，不合并加密点云。"""
        if self.frame is None:
            return
        ids = np.asarray(identifiers, dtype=np.int32)
        if ids.shape != (len(obstacles),) or np.any(ids <= 0):
            raise ValueError("预扫关键帧需要对应的稳定实体编号")
        frame = self.frame
        owned = replace(frame, points=frame.points.astype(np.float32, copy=True),
                        background=frame.background.copy(), rgb=frame.rgb.copy(),
                        entity_rgb=None if frame.entity_rgb is None else frame.entity_rgb.copy(),
                        camera_position=frame.camera_position.copy(),
                        camera_rotation=None if frame.camera_rotation is None else frame.camera_rotation.copy())
        self._prescan_frames.pop(key, None)
        if len(self._prescan_frames) >= 21:
            self._prescan_frames.pop(next(iter(self._prescan_frames)))
        owned_obstacles = tuple(replace(item, minimum=item.minimum.copy(), maximum=item.maximum.copy(),
                                        possible_minimum=item.possible_minimum.copy(),
                                        possible_maximum=item.possible_maximum.copy(), color=item.color.copy())
                                for item in obstacles)
        self._prescan_frames[key] = (owned, owned_obstacles, ids.copy())
        self.prescan_peak_keyframes = max(self.prescan_peak_keyframes, len(self._prescan_frames))

    def prescan_evidence(self, grid):
        """边界闭合后逐帧复用整格证明；只把格状态和实体编号交给规划。"""
        current = self.frame
        try:
            while self._prescan_frames:
                frame, obstacles, ids = self._prescan_frames.pop(next(iter(self._prescan_frames)))
                self.frame = frame
                cells = self.grid_evidence(grid, obstacles)
                self.fill_target_grid(grid, obstacles, cells)
                yield cells, ids
        finally:
            self.frame = current
            self.clear_prescan()

    def clear_prescan(self):
        self._prescan_frames.clear()

    def grid_evidence(self, grid, obstacles):
        """整格平台像素证明空闲；仅实际表面点给占用，冲突和缺测保持未知。"""
        centers = np.asarray(grid.centers, dtype=float)
        corners = np.asarray(grid.corners, dtype=float)
        areas = np.asarray(grid.areas, dtype=float)
        normal = np.asarray(grid.normal, dtype=float)
        if (centers.ndim != 2 or centers.shape[1:] != (3,)
                or corners.ndim != 3 or corners.shape[0] != len(centers)
                or corners.shape[1] < 3 or corners.shape[2] != 3
                or areas.shape != (len(centers),) or normal.shape != (3,)
                or not np.all(np.isfinite(normal)) or np.linalg.norm(normal) <= 1e-9):
            raise ValueError("闭合平台网格的中心、裁剪顶点、面积或法向无效")
        cells = np.full(len(centers), -1, dtype=np.int32)
        frame = self.frame
        if not len(cells) or frame is None or frame.camera_rotation is None:
            return cells
        cloud = np.asarray(frame.points, dtype=float)
        background = np.asarray(frame.background, dtype=bool)
        eye = np.asarray(frame.camera_position, dtype=float)
        rotation = np.asarray(frame.camera_rotation, dtype=float)
        if (cloud.ndim != 3 or cloud.shape[-1] != 3 or min(cloud.shape[:2]) < 3
                or background.shape != cloud.shape[:2] or np.shape(frame.perception_rgb) != cloud.shape
                or eye.shape != (3,) or rotation.shape != (3, 3)
                or not np.all(np.isfinite(eye)) or not np.all(np.isfinite(rotation))
                or not np.isfinite(frame.fovy) or not 0 < frame.fovy < 180
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7, rtol=0)
                or np.linalg.det(rotation) <= 0 or not np.all(np.isfinite(centers))):
            return cells
        normal = normal / np.linalg.norm(normal)
        if self._gpu_grid_enabled:
            from planning import PlaneGrid
            obstacles = tuple(obstacles)
            # 通用测试网格和自定义locate保持原CPU语义；实体索引不重新编号。
            supported = (isinstance(grid, PlaneGrid)
                         and type(grid).locate is PlaneGrid.locate
                         and all(np.shape(getattr(item, "minimum", None)) == np.shape(getattr(item, "maximum", None))
                                 == np.shape(getattr(item, "color", None)) == (3,)
                                 and np.all(np.isfinite([item.minimum, item.maximum, item.color]))
                                 and np.all(np.asarray(item.minimum) <= item.maximum) for item in obstacles))
            if supported:
                from gpu_grid import GridGPU
                signature = hashlib.blake2b(digest_size=16)
                # 检测同一网格对象内的几何修改；格状态不属于投影缓存。
                for value in (centers, corners, areas, normal, grid.origin, grid.axes, grid._upper,
                              grid._polygon, grid._edge_vectors, grid._lookup,
                              np.asarray([grid.resolution, self.config.plane_tolerance,
                                          self.config.color_tolerance, *self.config.platform_rgb])):
                    array = np.asarray(value)
                    signature.update(str((array.shape, array.dtype.str)).encode())
                    signature.update(array.tobytes())
                key = signature.digest()
                if self._gpu_grid is None or self._gpu_grid_signature != key:
                    self._gpu_grid = GridGPU(grid, self.config)
                    self._gpu_grid_signature = key
                result, ambiguous = self._gpu_grid.calculate(frame, obstacles)
                self.gpu_grid_stats["calls"] += 1
                if not ambiguous:
                    return result
            self.gpu_grid_stats["cpu_fallbacks"] += 1
        height, width = cloud.shape[:2]
        focal = 0.5 * height / np.tan(0.5 * np.deg2rad(frame.fovy))
        finite = np.all(np.isfinite(cloud), axis=-1) & ~background
        surface_depth = -((cloud - eye) @ rotation)[..., 2]
        finite &= np.isfinite(surface_depth) & (surface_depth > 0)
        signed = (cloud - centers[0]) @ normal
        platform = _platform_mask(frame.perception_rgb, self.config)
        support = finite & platform & (np.abs(signed) <= self.config.plane_tolerance)
        invalid = np.pad((~support).astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        local = (corners - eye) @ rotation
        depth = -local[..., 2]
        valid = (np.all(np.isfinite(local), axis=(1, 2)) & np.all(depth > 0, axis=1)
                 & np.isfinite(areas) & (areas > 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            pixels = np.stack((0.5 * (width - 1) + focal * local[..., 0] / depth,
                               0.5 * (height - 1) - focal * local[..., 1] / depth), axis=-1)
        valid &= (np.all(np.isfinite(pixels), axis=(1, 2))
                  & np.all(pixels[..., 0] >= 0, axis=1) & np.all(pixels[..., 0] <= width - 1, axis=1)
                  & np.all(pixels[..., 1] >= 0, axis=1) & np.all(pixels[..., 1] <= height - 1, axis=1))
        indices = np.flatnonzero(valid)
        if len(indices):
            low = np.floor(pixels[indices].min(axis=1)).astype(int)
            high = np.ceil(pixels[indices].max(axis=1)).astype(int) + 1
            left, top = low.T
            right, bottom = high.T
            bad = invalid[bottom, right] - invalid[top, right] - invalid[bottom, left] + invalid[top, left]
            cells[indices[bad == 0]] = 0

        # 正占用只由当前实体表面点投影，不把拟合包围盒填成占用区域。
        mask = finite & ~platform & (signed > self.config.plane_tolerance)
        points = cloud[mask]
        if not len(points):
            return cells
        image = np.asarray(frame.perception_rgb, dtype=float)[mask]
        image -= image.min(axis=1, keepdims=True)
        image /= np.maximum(image.max(axis=1, keepdims=True), 1)
        labels = np.full(len(points), -1, dtype=np.int32)
        for index, obstacle in enumerate(obstacles):
            low, high = np.asarray(obstacle.minimum), np.asarray(obstacle.maximum)
            color = np.asarray(obstacle.color)
            if (low.shape != (3,) or high.shape != (3,) or color.shape != (3,)
                    or not np.all(np.isfinite([low, high, color])) or np.any(low > high)):
                continue
            matched = (np.all(points >= low - 1e-9, axis=1) & np.all(points <= high + 1e-9, axis=1)
                       & (np.linalg.norm(image - color, axis=1) <= self.config.color_tolerance))
            conflict = matched & (labels != -1)
            labels[matched & ~conflict] = index + 1
            labels[conflict] = -2
        projected = np.asarray(grid.locate(points - signed[mask][:, None] * normal))
        if projected.shape != (len(points),) or not np.issubdtype(projected.dtype, np.integer):
            raise ValueError("网格 locate 必须返回每个表面点的整数格号")
        valid = (projected >= 0) & (projected < len(cells))
        occupied = np.zeros(len(cells), dtype=np.int32)
        for label in np.unique(labels[valid & (labels > 0)]):
            indices = np.unique(projected[valid & (labels == label)])
            conflict = (occupied[indices] != 0) & (occupied[indices] != label)
            occupied[indices[~conflict]] = label
            occupied[indices[conflict]] = -1
        occupied[np.unique(projected[valid & (labels < 0)])] = -1
        cells[occupied > 0] = occupied[occupied > 0]
        cells[occupied < 0] = -1
        return cells

    def release(self):
        self.frame = None
        self.clear_prescan()
        self._gpu_grid = self._gpu_grid_signature = None

    def _visible_empty(self, minimum, maximum):
        frame = self.frame
        if frame is None or frame.camera_rotation is None:
            return False
        corners = np.array([[x, y, z] for x in (minimum[0], maximum[0])
                            for y in (minimum[1], maximum[1]) for z in (minimum[2], maximum[2])])
        local = (corners - frame.camera_position) @ frame.camera_rotation
        depth = -local[:, 2]
        if depth.min() <= 0:
            return False
        height, width = frame.background.shape
        focal = 0.5 * height / np.tan(0.5 * np.deg2rad(frame.fovy))
        pixels = np.c_[0.5 * (width - 1) + focal * local[:, 0] / depth,
                       0.5 * (height - 1) - focal * local[:, 1] / depth]
        low = np.floor(pixels.min(axis=0)).astype(int)
        high = np.ceil(pixels.max(axis=0)).astype(int)
        if np.any(low < 0) or high[0] >= width or high[1] >= height:
            return False
        cloud = frame.points[low[1]:high[1] + 1, low[0]:high[0] + 1]
        background = frame.background[low[1]:high[1] + 1, low[0]:high[0] + 1]
        surface_depth = -((cloud - frame.camera_position) @ frame.camera_rotation)[..., 2]
        return bool(np.all(background | (np.isfinite(surface_depth)
                                        & (surface_depth > depth.max() + self.config.obstacle_margin))))

    def check_route(self, minimum, maximum, obstacles, *, retracing=False, intersects=None):
        """核对整段机器人几何与已见障碍、可能被其遮挡的空间。"""
        low, high = np.asarray(minimum), np.asarray(maximum)
        margin = self.config.obstacle_margin
        for obstacle in obstacles:
            occupied = np.all(high >= obstacle.minimum - margin, axis=-1) & np.all(low <= obstacle.maximum + margin, axis=-1)
            for index in np.argwhere(occupied):
                if intersects is None or intersects(tuple(index), obstacle.minimum, obstacle.maximum):
                    key = tuple(index)
                    return RouteEvidence("blocked", "完整机械臂路线与已见障碍范围相交", getattr(obstacle, "identifier", None), low[key].copy(), high[key].copy())
        if retracing:
            # 仅执行层原路重走实际记录的关节轨迹时使用；已见实体仍有否决权。
            return RouteEvidence("clear", "已走过的静态路线，已见障碍核对通过")
        for obstacle in obstacles:
            possible_high = obstacle.possible_maximum.copy()
            if not obstacle.height_known:
                possible_high[2] = max(float(high[..., 2].max()) + margin, possible_high[2])
            uncertain = np.all(high >= obstacle.possible_minimum - margin, axis=-1) & np.all(low <= possible_high + margin, axis=-1)
            for index in np.argwhere(uncertain):
                key = tuple(index)
                if intersects is not None and not intersects(key, obstacle.possible_minimum, possible_high):
                    continue
                # 只需证明路线安全间距内的未知区域；机械臂其余部分可以在视野外。
                overlap_low = np.maximum(low[key] - margin, obstacle.possible_minimum)
                overlap_high = np.minimum(high[key] + margin, possible_high)
                if not self._visible_empty(overlap_low, overlap_high):
                    return RouteEvidence("unknown", "完整机械臂路线进入障碍后的未确认空间", getattr(obstacle, "identifier", None), low[key].copy(), high[key].copy())
        return RouteEvidence("clear", "完整机械臂路线未与当前障碍或遮挡信念冲突")
