"""Stable entry point for observation-driven obstacle pushing.

This module is the compatibility seam used by ``workflow.py``, diagnostic
tools, and existing tests. Planning, guarded path following, and task-level
execution orchestration live in separate deep modules so callers only need one
import path.

本文件是 ``workflow.py``、诊断工具和既有测试共用的稳定入口。推动规划、
带守卫的路径跟随和任务级阶段编排分别放在职责明确的深模块中，调用方仍只
需要导入一个路径。

Public inputs / 公开输入:
    RGB-D-derived occupancies and target points, robot kinematics/state, and
    optional viewer or diagnostics callbacks.

Public outputs / 公开输出:
    ``PushPlan`` or ``None`` from planning, and an execution result dictionary
    from ``execute_push_plan``.

Information boundary / 信息边界:
    Runtime planning uses robot-observable information only. Simulator object
    truth is restricted to execution safety and offline telemetry.
"""

from __future__ import annotations

import push_execution as _execution_support
import push_path_controller as _path_controller
import push_plan_executor as _plan_executor
import push_planning as _planning
from push_plan_executor import execute_push_plan
from push_planning import (
    AdjacentPushGroup,
    PushPlan,
    blocker_push_readiness,
    plan_local_clear_push,
    plan_target_reveal_push,
    select_adjacent_large_push_group,
    target_workspace_blockers,
    target_workspace_center,
)


__all__ = [
    "AdjacentPushGroup",
    "PushPlan",
    "blocker_push_readiness",
    "execute_push_plan",
    "plan_local_clear_push",
    "plan_target_reveal_push",
    "select_adjacent_large_push_group",
    "target_workspace_blockers",
    "target_workspace_center",
]


def __getattr__(name: str):
    """Resolve legacy internal names without making them part of the interface.

    旧测试仍可访问历史内部名称，但新代码应只使用 ``__all__`` 中的公开接口。

    English contract / 英文契约:
        Purpose: ``__getattr__`` implements the getattr step.
        Inputs: ``name``.
        Output: Returns explicit-path values shaped as: called-function result.
        Flow: directly calls ``hasattr``, ``getattr``, ``AttributeError``; contains 2 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``__getattr__`` 实现`getattr`步骤。
        输入：``name``。
        输出：返回显式路径产生的值，形式为：函数调用结果。
        流程：直接调用 ``hasattr``、``getattr``、``AttributeError``；包含 2 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    for module in (
        _planning,
        _plan_executor,
        _path_controller,
        _execution_support,
    ):
        if hasattr(module, name):
            return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Expose public names plus legacy names for interactive inspection.

    English contract / 英文契约:
        Purpose: ``__dir__`` implements the dir step.
        Inputs: none.
        Output: Returns ``list[str]``.
        Flow: directly calls ``set``, ``vars``, ``sorted``, ``globals``; contains 0 decision/iteration nodes.
        Side effects: no direct external-state write was detected.

    中文契约：
        用途：``__dir__`` 实现`dir`步骤。
        输入：无。
        输出：返回 ``list[str]``。
        流程：直接调用 ``set``、``vars``、``sorted``、``globals``；包含 0 个判断或循环节点。
        副作用：未检测到直接外部状态写入。
    """

    legacy = (
        set(vars(_planning))
        | set(vars(_plan_executor))
        | set(vars(_path_controller))
        | set(vars(_execution_support))
    )
    return sorted(set(globals()) | legacy)
