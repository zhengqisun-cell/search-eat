"""Deterministic collision-aware joint-route planning.

Inputs / 输入:
    Robot joint limits, one start qpose, one or more acceptable goal qposes,
    and a caller-supplied edge safety predicate.

Outputs / 输出:
    ``JointRouteResult`` containing a shortcut waypoint chain from the start to
    one acceptable goal, or ``None`` when the bounded search cannot find one.

Information boundary / 信息边界:
    This module knows only joint vectors and the Boolean edge predicate. It
    never reads scene names, object poses, RGB-D data, or simulator contacts.
    本模块只处理关节向量和调用方提供的边安全函数，不读取场景名、
    物体位姿、RGB-D 或仿真接触真值。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class JointRouteResult:
    """One bounded-search result with JSON-friendly scalar diagnostics.

    ``qposes`` includes both the start and selected goal. ``direct`` is true
    only when the original start-to-goal edge was already safe.
    ``qposes`` 同时包含起点和选中终点；仅当起终点可直达时
    ``direct`` 才为真。
    """

    qposes: tuple[np.ndarray, ...]
    goal_index: int
    explored_nodes: int
    route_cost: float
    direct: bool


def _normalized_qpose(value: np.ndarray) -> np.ndarray:
    """Return a private six-joint float copy. / 返回六关节浮点副本。"""

    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.size < 6:
        raise ValueError("joint qpose must contain at least six values")
    return vector[:6].copy()


def _joint_path_cost(qposes: Sequence[np.ndarray]) -> float:
    """Return five-arm-joint path length. / 返回前五个手臂关节的路径长度。"""

    return float(
        sum(
            np.linalg.norm(np.asarray(goal)[:5] - np.asarray(start)[:5])
            for start, goal in zip(qposes, qposes[1:])
        )
    )


def _shortcut_path(
    path: Sequence[np.ndarray],
    edge_is_safe: Callable[[np.ndarray, np.ndarray], bool],
) -> tuple[np.ndarray, ...]:
    """Greedily remove vertices while rechecking every replacement edge.

    贪心删除中间节点，但每条新边仍必须通过同一安全检查。
    """

    shortcut = [np.asarray(path[0], dtype=np.float64).copy()]
    source = 0
    while source < len(path) - 1:
        destination = len(path) - 1
        while (
            destination > source + 1
            and not edge_is_safe(path[source], path[destination])
        ):
            destination -= 1
        shortcut.append(np.asarray(path[destination], dtype=np.float64).copy())
        source = destination
    return tuple(shortcut)


def plan_bounded_joint_route(
    model,
    start_qpose: np.ndarray,
    goal_qposes: Sequence[np.ndarray],
    edge_is_safe: Callable[[np.ndarray, np.ndarray], bool],
    *,
    max_nodes: int = 180,
    max_step: float = 0.22,
    direct_only: bool = False,
) -> JointRouteResult | None:
    """Plan a deterministic goal-biased joint route to a goal region.

    Inputs / 输入:
        ``model`` supplies the first five arm-joint limits. ``start_qpose`` is
        the measured/current robot state. ``goal_qposes`` discretizes an
        acceptable task-space goal region. ``edge_is_safe`` must validate the
        complete interpolated robot motion for one joint-space edge.

    Output / 输出:
        The shortest direct solution when one exists; otherwise a deterministic
        goal-biased RRT result, shortened under the same safety predicate.
        ``direct_only`` stops after the fair one-edge sweep over every goal so a
        caller can prevent early goals from consuming the detour budget before
        later goals receive their inexpensive direct-path check. Returns
        ``None`` after the selected bounded search is exhausted.
        如有直达路线则返回其中最短的一条；否则返回确定性目标偏置
        RRT 路线，超出节点预算则返回 ``None``。``direct_only``
        会在每个目标都获得一次低成本直达边检查后立即停止，
        避免前面的目标在后续目标尚未检查时耗尽绕行预算。

    Side effects / 副作用:
        None in this module. Any simulator probing belongs inside the supplied
        predicate and must restore its own state.
        本模块无副作用；若边检查使用仿真探针，由调用方自行恢复状态。
    """

    start = _normalized_qpose(start_qpose)
    goals = tuple(_normalized_qpose(goal) for goal in goal_qposes)
    if not goals:
        return None

    direct_results: list[JointRouteResult] = []
    for goal_index, goal in enumerate(goals):
        if edge_is_safe(start, goal):
            path = (start.copy(), goal.copy())
            direct_results.append(
                JointRouteResult(
                    qposes=path,
                    goal_index=int(goal_index),
                    explored_nodes=1,
                    route_cost=_joint_path_cost(path),
                    direct=True,
                )
            )
    if direct_results:
        return min(
            direct_results,
            key=lambda result: (result.route_cost, result.goal_index),
        )
    if direct_only:
        return None

    lower = np.asarray(model.jnt_range[:5, 0], dtype=np.float64)
    upper = np.asarray(model.jnt_range[:5, 1], dtype=np.float64)
    seed_vector = np.concatenate((start[:5], *[goal[:5] for goal in goals]))
    seed_values = np.rint(seed_vector * 1000.0).astype(np.int64)
    seed = int(np.bitwise_xor.reduce(seed_values.astype(np.uint64))) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    nodes: list[np.ndarray] = [start]
    parents: list[int] = [-1]

    # RRT-Connect grows from both the measured state and the acceptable goal
    # region. This is materially better than a one-way tree for the narrow
    # approach passages created by a wrist camera, tabletop and nearby
    # blockers. / RRT-Connect 同时从实测起点和可接受目标区域
    # 生长。对由腕部相机、平台和邻近障碍形成的狭窄通道，
    # 它比单向树更容易在有界预算内找到路线。
    start_nodes: list[np.ndarray] = [start]
    start_parents: list[int] = [-1]
    goal_nodes: list[np.ndarray] = [goal.copy() for goal in goals]
    goal_parents: list[int] = [-1 for _ in goals]
    goal_roots: list[int] = list(range(len(goals)))
    node_budget = max(2, int(max_nodes))
    step = max(float(max_step), 1e-6)

    def extend_once(
        tree_nodes: list[np.ndarray],
        tree_parents: list[int],
        tree_goal_roots: list[int] | None,
        target: np.ndarray,
    ) -> tuple[str, int | None]:
        """Extend one tree by at most ``step``. / 单步扩展一棵树。"""

        distances = np.asarray(
            [np.linalg.norm(node[:5] - target[:5]) for node in tree_nodes],
            dtype=np.float64,
        )
        parent_index = int(np.argmin(distances))
        parent = tree_nodes[parent_index]
        delta = target - parent
        length = float(np.linalg.norm(delta[:5]))
        candidate = target.copy()
        reached = length <= step
        if not reached:
            candidate = parent + delta * (step / length)
        candidate[:5] = np.clip(candidate[:5], lower, upper)
        candidate[5] = start[5]
        if not edge_is_safe(parent, candidate):
            return "trapped", None
        tree_nodes.append(candidate)
        tree_parents.append(parent_index)
        if tree_goal_roots is not None:
            tree_goal_roots.append(tree_goal_roots[parent_index])
        return ("reached" if reached else "advanced"), len(tree_nodes) - 1

    def connect(
        tree_nodes: list[np.ndarray],
        tree_parents: list[int],
        tree_goal_roots: list[int] | None,
        target: np.ndarray,
    ) -> tuple[bool, int | None]:
        """Greedily connect a tree to ``target``. / 贪心连接至目标。"""

        last_index: int | None = None
        while len(start_nodes) + len(goal_nodes) < node_budget:
            status, last_index = extend_once(
                tree_nodes,
                tree_parents,
                tree_goal_roots,
                target,
            )
            if status == "trapped":
                return False, last_index
            if status == "reached":
                return True, last_index
        return False, last_index

    def chain_to_root(
        tree_nodes: Sequence[np.ndarray],
        tree_parents: Sequence[int],
        index: int,
    ) -> list[np.ndarray]:
        """Return node-to-root chain. / 返回从节点到根的链。"""

        chain: list[np.ndarray] = []
        cursor = int(index)
        while cursor >= 0:
            chain.append(tree_nodes[cursor])
            cursor = int(tree_parents[cursor])
        return chain

    for iteration in range(node_budget):
        sample = start.copy()
        if iteration % 5:
            sample[:5] = rng.uniform(lower, upper)
        elif iteration % 10 == 0:
            sample = goals[(iteration // 10) % len(goals)].copy()

        grow_from_start = iteration % 2 == 0
        if grow_from_start:
            status, grown_index = extend_once(
                start_nodes,
                start_parents,
                None,
                sample,
            )
            if status == "trapped" or grown_index is None:
                continue
            reached, connected_index = connect(
                goal_nodes,
                goal_parents,
                goal_roots,
                start_nodes[grown_index],
            )
            start_index = grown_index
            goal_index = connected_index
        else:
            status, grown_index = extend_once(
                goal_nodes,
                goal_parents,
                goal_roots,
                sample,
            )
            if status == "trapped" or grown_index is None:
                continue
            reached, connected_index = connect(
                start_nodes,
                start_parents,
                None,
                goal_nodes[grown_index],
            )
            start_index = connected_index
            goal_index = grown_index
        if not reached or start_index is None or goal_index is None:
            continue

        start_chain = list(
            reversed(chain_to_root(start_nodes, start_parents, start_index))
        )
        goal_chain = chain_to_root(goal_nodes, goal_parents, goal_index)
        if np.allclose(start_chain[-1], goal_chain[0], atol=1e-10):
            goal_chain = goal_chain[1:]
        path = start_chain + goal_chain
        # Revalidate in execution direction because a caller may use an
        # asymmetric transition guard near planned contact. / 以实际执行
        # 方向复核，因为调用方可能在计划接触附近使用非对称守卫。
        if any(
            not edge_is_safe(edge_start, edge_goal)
            for edge_start, edge_goal in zip(path, path[1:])
        ):
            continue
        shortcut = _shortcut_path(path, edge_is_safe)
        reached_goal_index = goal_roots[goal_index]
        return JointRouteResult(
            qposes=shortcut,
            goal_index=int(reached_goal_index),
            explored_nodes=len(start_nodes) + len(goal_nodes),
            route_cost=_joint_path_cost(shortcut),
            direct=False,
        )
    return None
