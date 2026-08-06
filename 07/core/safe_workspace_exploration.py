"""Receding-horizon route adaptation for SO-101 wrist-camera exploration.

This module implements one deliberately small part of safe exploration: when
an otherwise collision-free camera route would finally enter unobserved
workplane space, it returns a shorter route ending at the last strictly known
safe configuration. The workflow captures RGB-D there, rebuilds occupancy and
frontiers, and plans again. It never commands MuJoCo and never reads object
pose truth.

本模块只负责安全探索中的一个环节：当一条本来可行的相机路线在末段将进入
未观测工作区时，把它截短到最后一个严格安全的机器人姿态。工作流随后在该
位置采集 RGB-D、重建占用和前沿，再重新规划。本模块不执行 MuJoCo 动作，
也不读取物体位姿真值。

Inputs / 输入:
    A complete joint-space route and the first strict known-free rejection.
    完整关节路线，以及严格已知自由空间检查返回的首个拒绝记录。

Outputs / 输出:
    ``SafeRoutePrefix`` or ``None`` when no meaningful safe observation step
    exists. The result preserves all earlier transit waypoints.
    返回 ``SafeRoutePrefix``；若没有有意义的安全短步则返回 ``None``。
    输出会保留原路线中此前的高位或 HOME 中转点。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Sequence

import numpy as np

import config as cfg
from observed_path_safety import ObservedPathCheck


@dataclass(frozen=True)
class SafeRoutePrefix:
    """A strict route prefix that should be observed before moving farther.

    Inputs / 输入:
        Prefix waypoints, normalized progress in the original route, and the
        rejection that caused the route to be shortened.
    Outputs / 输出:
        Immutable route evidence suitable for planning and JSON audit.
    """

    qposes: tuple[np.ndarray, ...]
    route_progress: float
    blocked_reason: str
    blocked_object: str | None
    blocked_robot_geom: str | None
    blocked_sample_index: int
    original_sample_count: int

    def to_log(self) -> dict[str, object]:
        """Return JSON-safe evidence without changing planner state.

        输入：当前安全前缀。输出：可写入候选日志的字典。
        """

        return {
            "reason": "receding_horizon_safe_prefix",
            "route_progress": round(float(self.route_progress), 3),
            "blocked_reason": self.blocked_reason,
            "blocked_object": self.blocked_object or "-",
            "blocked_robot_geom": self.blocked_robot_geom or "-",
            "blocked_sample": (
                f"{self.blocked_sample_index + 1}/{self.original_sample_count}"
            ),
            "rescan_required": True,
        }


@dataclass(frozen=True)
class _RouteSample:
    """One interpolated route sample and its source segment.

    输入：插值后的 qpose、原路线段编号和段内比例。输出：内部不可变记录。
    """

    qpose: np.ndarray
    segment_index: int
    segment_fraction: float


def _sample_qpose_chain(
    qposes: Sequence[np.ndarray],
    sample_step: float,
) -> tuple[_RouteSample, ...]:
    """Interpolate a route exactly like the strict path checker.

    Inputs / 输入:
        At least two joint waypoints and the maximum per-joint sample step.
    Outputs / 输出:
        Ordered samples with duplicate segment boundaries removed.
    """

    chain = [np.asarray(q, dtype=np.float64).reshape(-1)[:6] for q in qposes]
    if len(chain) < 2:
        return ()
    samples: list[_RouteSample] = []
    for segment_index, (start, goal) in enumerate(zip(chain, chain[1:])):
        count = max(
            int(
                np.ceil(
                    float(np.max(np.abs(goal - start)))
                    / max(float(sample_step), 1e-4)
                )
            ),
            1,
        ) + 1
        for local_index, fraction in enumerate(np.linspace(0.0, 1.0, count)):
            if segment_index and local_index == 0:
                continue
            samples.append(
                _RouteSample(
                    qpose=start + (goal - start) * float(fraction),
                    segment_index=segment_index,
                    segment_fraction=float(fraction),
                )
            )
    return tuple(samples)


def build_safe_route_prefix(
    qposes: Sequence[np.ndarray],
    rejection: ObservedPathCheck,
    *,
    sample_step: float = cfg.ACTIVE_VIEW_PATH_SAMPLE_STEP,
    backoff_samples: int = cfg.SAFE_NBV_PREFIX_BACKOFF_SAMPLES,
    max_route_fraction: float = cfg.SAFE_NBV_PREFIX_MAX_ROUTE_FRACTION,
    min_route_fraction: float = cfg.SAFE_NBV_PREFIX_MIN_ROUTE_FRACTION,
    min_joint_distance: float = cfg.SAFE_NBV_PREFIX_MIN_JOINT_DISTANCE,
    accepted_reasons: Collection[str] = ("unknown_workplane_path",),
) -> SafeRoutePrefix | None:
    """Cut a blocked route at a conservative, useful observation pose.

    Program flow / 程序流程:
        1. Recreate the strict checker's interpolated samples.
        2. Step back from the first rejected sample.
        3. Also cap progress so the camera observes before grazing the boundary.
        4. Reject a very short prefix that provides little parallax while
           ending close to the first known collision boundary.
        5. Preserve completed HOME/high-transit waypoints and append the new
           intermediate endpoint.

    The function refuses tiny motions because repeatedly scanning from nearly
    the same pose cannot expand the safe set.
    若截短后的动作太小，本函数会拒绝它，避免在几乎相同的位置反复拍照。
    """

    allowed = {str(reason) for reason in accepted_reasons}
    if rejection.safe or rejection.reason not in allowed or rejection.sample_index is None:
        return None
    chain = [np.asarray(q, dtype=np.float64).reshape(-1)[:6] for q in qposes]
    samples = _sample_qpose_chain(chain, float(sample_step))
    if len(samples) < 2:
        return None
    failure_index = min(max(int(rejection.sample_index), 0), len(samples) - 1)
    fraction_cap_index = int(
        np.floor(
            np.clip(float(max_route_fraction), 0.0, 1.0)
            * float(len(samples) - 1)
        )
    )
    prefix_index = min(
        failure_index - max(1, int(backoff_samples)),
        fraction_cap_index,
    )
    if prefix_index <= 0:
        return None
    progress = float(prefix_index) / float(max(len(samples) - 1, 1))
    if progress < float(np.clip(min_route_fraction, 0.0, 1.0)):
        return None
    endpoint_sample = samples[prefix_index]
    start = chain[0]
    if float(np.max(np.abs(endpoint_sample.qpose - start))) < float(min_joint_distance):
        return None

    # Preserve every original waypoint that was fully completed before the
    # endpoint's source segment, then append the interpolated endpoint.
    # 保留截断点之前已经完整经过的中转位姿，再追加插值得到的观测位姿。
    prefix_waypoints = [
        np.asarray(chain[index], dtype=np.float64).copy()
        for index in range(1, endpoint_sample.segment_index + 1)
    ]
    if not prefix_waypoints or not np.allclose(
        prefix_waypoints[-1], endpoint_sample.qpose, atol=1e-9
    ):
        prefix_waypoints.append(endpoint_sample.qpose.copy())
    return SafeRoutePrefix(
        qposes=tuple(prefix_waypoints),
        route_progress=progress,
        blocked_reason=rejection.reason,
        blocked_object=rejection.blocker,
        blocked_robot_geom=rejection.robot_geom,
        blocked_sample_index=failure_index,
        original_sample_count=len(samples),
    )


def gaze_aligned_prefix_variants(
    prefix: SafeRoutePrefix,
    target_qpose: np.ndarray,
    *,
    joint_indices: Sequence[int] = cfg.SAFE_NBV_GAZE_JOINT_INDICES,
    blend_factors: Sequence[float] = cfg.SAFE_NBV_GAZE_BLEND_FACTORS,
) -> tuple[tuple[str, tuple[np.ndarray, ...]], ...]:
    """Orient the wrist camera early without changing the proximal route.

    Inputs / 输入:
        A safe route prefix, the full candidate qpose, distal camera-orienting
        joint indices, and deterministic blend factors.
    Outputs / 输出:
        Named route variants. Callers must run every variant through the same
        full-arm occupancy and known-free checks; this helper grants no safety.

    SO-101 lacks enough freedom to choose camera position and orientation
    independently. This bounded gaze family borrows the whole-body gaze idea:
    shoulder/elbow follow the safe prefix while wrist joints begin looking at
    the frontier before the arm descends farther.

    SO-101 不能完全独立地指定相机位置和方向。这里借鉴全身凝视思想：肩肘
    保持安全短步，腕关节提前转向前沿；本函数本身不授予安全性，调用者必须
    对每条变体重新执行完整碰撞和已知自由空间检查。
    """

    if not prefix.qposes:
        return ()
    target = np.asarray(target_qpose, dtype=np.float64).reshape(-1)[:6]
    base_endpoint = np.asarray(prefix.qposes[-1], dtype=np.float64).copy()
    variants: list[tuple[str, tuple[np.ndarray, ...]]] = []
    seen: list[np.ndarray] = []
    for factor in blend_factors:
        blend = float(np.clip(factor, 0.0, 1.0))
        endpoint = base_endpoint.copy()
        for index in joint_indices:
            joint_index = int(index)
            if 0 <= joint_index < len(endpoint):
                endpoint[joint_index] = (
                    (1.0 - blend) * base_endpoint[joint_index]
                    + blend * target[joint_index]
                )
        if any(np.allclose(endpoint, old, atol=1e-9) for old in seen):
            continue
        seen.append(endpoint)
        route = tuple(np.asarray(q, dtype=np.float64).copy() for q in prefix.qposes)
        route = route[:-1] + (endpoint,)
        variants.append((f"gaze_{int(round(100.0 * blend)):03d}", route))
    return tuple(variants)
