"""Deferred MuJoCo video recording that cannot perturb live task control.

English overview
----------------
``OffscreenRecorder.capture`` stores owned MuJoCo state snapshots only.  No
renderer is created while the robot, NBV planner, clearing controller, or grasp
executor is running.  ``close`` creates independent replay ``MjData``, renders
the saved states, and writes MP4/GIF media.  Existing callers only need the
same model, output path, and optional display flags.

中文说明
--------
``OffscreenRecorder.capture`` 只保存 MuJoCo 状态快照。机器人、NBV、
清障和抓取执行时不创建渲染器。``close`` 使用独立回放
``MjData`` 渲染快照并写入 MP4/GIF。现有调用方无需改变接口。

Inputs / 输入
    MuJoCo module/model, output path, frame size, sampling interval, and
    optional collision/point-cloud display flags.

Outputs / 输出
    MP4 (requires ``ffmpeg``) or GIF. Recording data never feeds back into task
    decisions. / MP4（需 ``ffmpeg``）或 GIF；录制数据不反馈给任务决策。
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
import numpy as np

import config as cfg
import point_cloud_overlay


# MuJoCo's EGL renderer can accumulate native resources during very long
# replays. Recreating it at a bounded interval keeps the encoder stream
# continuous while preventing one context from owning thousands of frames.
# MuJoCo EGL 在长回放中可能累积原生资源。定期重建渲染器
# 不会中断 ffmpeg 视频流，却能避免单一上下文处理数千帧。
RENDERER_BATCH_FRAMES = 240


def recording_frame_interval_seconds(
    model_timestep: float,
    every: int,
    synchronize_sim_time: bool,
) -> float:
    """Return encoded seconds represented by one frame.

    中文：返回一帧视频所代表的仿真时间。
    """

    if not synchronize_sim_time:
        return 0.060
    return max(float(model_timestep), 1e-9) * max(int(every), 1)


@dataclass(frozen=True)
class RecordedFrameSnapshot:
    """Own one display-only state captured during task execution.

    中文：保存一份只用于离线显示的仿真状态。
    """

    time: float
    qpos: np.ndarray
    qvel: np.ndarray
    ctrl: np.ndarray
    act: np.ndarray
    mocap_pos: np.ndarray
    mocap_quat: np.ndarray
    overlay: dict[str, object]
    point_cloud_panel: np.ndarray | None


def _owned_value(value):
    """Recursively copy mutable overlay values. / 递归复制可变标注值。"""

    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: _owned_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_owned_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_owned_value(item) for item in value)
    if isinstance(value, set):
        return set(value)
    return value


def _video_value(value: object, limit: int = 56) -> str:
    """Format one bounded status value. / 生成长度受限的状态文本。"""

    if isinstance(value, float):
        text = f"{value:.4f}"
    elif isinstance(value, np.ndarray):
        text = np.array2string(value, precision=3, separator=",", suppress_small=True)
    else:
        text = str(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: max(limit - 3, 0)] + "..."


def _overlay_dict(overlay) -> dict[str, object]:
    """Normalize historical dict or ``(pose, jaw)`` overlays.

    中文：兼容现有字典标注和旧的 ``(pose, jaw)`` 二元组。
    """

    if isinstance(overlay, dict):
        return dict(overlay)
    if isinstance(overlay, (tuple, list)) and len(overlay) >= 2:
        return {
            "pose": overlay[0],
            "jaw": overlay[1],
            "stage": "pregrasp",
            "status_lines": [],
        }
    return {}


def burn_status_lines(frame: np.ndarray, overlay) -> np.ndarray:
    """Burn compact recorder status text into one RGB frame.

    English contract:
        Inputs: RGB uint8 frame and a recorder overlay containing optional
        ``status_lines``.
        Output: owned RGB uint8 frame with a bounded corner panel.
        Side effects: none; live viewer rendering is unchanged.

    中文契约：
        输入：RGB uint8 图像和可选包含 ``status_lines`` 的录像标注。
        输出：左上角带有有界信息面板的独立 RGB uint8 图像。
        副作用：无；不改变实时 viewer 显示。
    """

    if overlay is None:
        return frame
    lines = [
        str(line)[:58]
        for line in _overlay_dict(overlay).get("status_lines", [])
        if str(line)
    ][:18]
    if not lines:
        return frame

    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(np.asarray(frame, dtype=np.uint8), mode="RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    try:
        font = ImageFont.truetype("DejaVuSansMono.ttf", 10)
    except OSError:
        font = ImageFont.load_default()

    margin = 6
    padding = 5
    line_gap = 2
    boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    line_heights = [box[3] - box[1] for box in boxes]
    panel_width = min(
        image.width - 2 * margin,
        max((box[2] - box[0] for box in boxes), default=0) + 2 * padding,
    )
    panel_height = sum(line_heights) + line_gap * max(len(lines) - 1, 0) + 2 * padding
    draw.rectangle(
        (margin, margin, margin + panel_width, margin + panel_height),
        fill=(8, 12, 16, 170),
        outline=(220, 230, 235, 185),
        width=1,
    )
    y = margin + padding
    for index, (line, line_height) in enumerate(zip(lines, line_heights)):
        upper = line.upper()
        if "SIM COLLISION: NONE" in upper:
            color = (116, 224, 170, 255)
        elif "SIM COLLISION:" in upper:
            color = (255, 132, 112, 255)
        elif index == 0:
            color = (116, 196, 255, 255)
        else:
            color = (245, 247, 248, 255)
        draw.text((margin + padding, y), line, fill=color, font=font)
        y += line_height + line_gap
    return np.asarray(image, dtype=np.uint8).copy()


def _robot_body_ids(model) -> set[int]:
    """Infer the actuated robot body tree. / 从执行器推导机器人 body 树。"""

    body_ids: set[int] = set()
    actuator_trnid = np.asarray(model.actuator_trnid)
    for joint_id in actuator_trnid[:, 0] if actuator_trnid.ndim == 2 else ():
        if int(joint_id) < 0:
            continue
        body_id = int(model.jnt_bodyid[int(joint_id)])
        while body_id > 0:
            body_ids.add(body_id)
            body_id = int(model.body_parentid[body_id])
    changed = True
    while changed:
        changed = False
        for body_id in range(1, int(model.nbody)):
            if body_id not in body_ids and int(model.body_parentid[body_id]) in body_ids:
                body_ids.add(body_id)
                changed = True
    return body_ids


def _geom_name(model, geom_id: int) -> str:
    """Return a stable geom label. / 返回稳定的几何体标签。"""

    try:
        name = str(model.geom(int(geom_id)).name or "")
    except Exception:
        name = ""
    return name or f"geom_{int(geom_id)}"


def video_collision_status_lines(model, data, robot_body_ids: set[int]) -> list[str]:
    """Describe penetrating robot contacts for display only.

    中文：仅为视频显示汇总机器人穿透接触，不反馈给控制。
    """

    contacts: list[str] = []
    for index in range(int(getattr(data, "ncon", 0))):
        contact = data.contact[index]
        if float(contact.dist) > 0.0:
            continue
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        body1 = int(model.geom_bodyid[geom1])
        body2 = int(model.geom_bodyid[geom2])
        if body1 not in robot_body_ids and body2 not in robot_body_ids:
            continue
        penetration_mm = max(-1000.0 * float(contact.dist), 0.0)
        contacts.append(
            f"{_geom_name(model, geom1)}<->{_geom_name(model, geom2)}"
            f" ({penetration_mm:.2f} mm)"
        )
    if not contacts:
        return ["SIM COLLISION: NONE"]
    summary = "; ".join(contacts[:2])
    if len(contacts) > 2:
        summary += f"; +{len(contacts) - 2} more"
    return [f"SIM COLLISION: {len(contacts)} | {summary}"]


class OffscreenRecorder:
    """Capture snapshots during control and render them after task completion.

    Deferred replay intentionally burns only the 2-D status board and
    point-cloud panel. The
    live GUI may still draw 3-D helper geometry, but replaying that transient
    ``user_scn`` state has caused native MuJoCo renderer crashes and is not
    required to reproduce robot/object motion.

    中文：控制时采样快照，任务结束后渲染。离线回放只保留
    二维状态板与点云面板；实时 GUI
    仍可绘制 3D 辅助几何。这些瞬态 ``user_scn`` 几何不影响真实动作，
    且在离线回放中会导致 MuJoCo 原生渲染器崩溃，因此不重放。
    """

    def __init__(
        self,
        mujoco,
        model,
        path: Path,
        width: int = 480,
        height: int = 360,
        every: int = 40,
        show_collision: bool = False,
        show_point_cloud: bool = False,
        synchronize_sim_time: bool = False,
    ):
        """Configure snapshot sampling; this does not create a renderer.

        中文：配置快照采样；此时不创建渲染器。
        """

        self.mujoco = mujoco
        self.model = model
        self.path = Path(path)
        self.every = max(int(every), 1)
        self.step = 0
        self.snapshots: list[RecordedFrameSnapshot] = []
        self.width = int(width)
        self.height = int(height)
        self.synchronize_sim_time = bool(synchronize_sim_time)
        self.frame_interval_seconds = recording_frame_interval_seconds(
            float(model.opt.timestep), self.every, self.synchronize_sim_time
        )
        self.frame_duration_ms = 1000.0 * self.frame_interval_seconds
        self.simulation_time_origin: float | None = None
        self.started_at = time.perf_counter()
        self.latest_stage = "initializing"
        self.latest_stage_fields: dict[str, object] = {}
        self.sticky_fields: dict[str, object] = {}
        self.last_data = None
        self.stage_snapshot_repeats = 0 if self.synchronize_sim_time else 4
        self.show_point_cloud = bool(show_point_cloud)
        self.point_cloud_panel: np.ndarray | None = None
        self.point_cloud_panel_width = max(190, min(280, int(self.width * 0.44)))
        self.point_cloud_panel_height = max(145, min(210, int(self.height * 0.44)))
        self.robot_body_ids = _robot_body_ids(model)
        self.renderer = None
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = cfg.GUI_VIEWER_LOOKAT
        self.camera.distance = cfg.GUI_VIEWER_DISTANCE
        self.camera.azimuth = cfg.GUI_VIEWER_AZIMUTH
        self.camera.elevation = cfg.GUI_VIEWER_ELEVATION
        self.opt = mujoco.MjvOption()
        if show_collision:
            self.opt.geomgroup[3] = 1
    def update_stage(self, stage: str, fields: dict[str, object] | None = None) -> None:
        """Save the latest workflow event. / 保存最新工作流事件。"""

        self.latest_stage = str(stage)
        self.latest_stage_fields = dict(fields or {})
        for key in ("case", "cycle", "attempt", "candidate", "blocker"):
            if key in self.latest_stage_fields:
                self.sticky_fields[key] = self.latest_stage_fields[key]
        if self.last_data is not None and self.stage_snapshot_repeats > 0:
            self._append_frame(self.last_data, None, repeat=self.stage_snapshot_repeats)

    def update_point_cloud(
        self,
        scan: dict[str, object],
        *,
        view_name: str = "",
        view_count: int = 0,
    ) -> None:
        """Replace the point-cloud panel after perception changes.

        中文：感知变化后替换点云面板，不修改规划状态。
        """

        if not self.show_point_cloud:
            return
        self.point_cloud_panel = point_cloud_overlay.build_observed_cloud_panel(
            scan,
            width=self.point_cloud_panel_width,
            height=self.point_cloud_panel_height,
            view_name=view_name,
            view_count=view_count,
        )
        self.point_cloud_panel.setflags(write=False)
        if self.last_data is not None and self.stage_snapshot_repeats > 0:
            self._append_frame(self.last_data, None, repeat=self.stage_snapshot_repeats)

    def _status_overlay(self, data, overlay=None) -> dict[str, object]:
        """Merge workflow, timing, contact, and existing overlay information.

        中文：合并工作流、时间、接触与现有叠加信息。
        """

        info = _overlay_dict(overlay)
        active_stage = str(info.get("stage") or self.latest_stage)
        lines = [f"STAGE | {active_stage.upper()}"]
        if self.sticky_fields:
            lines.append(
                "  ".join(
                    f"{key}={_video_value(value, 24)}"
                    for key, value in self.sticky_fields.items()
                )
            )
        frame_count = len(getattr(self, "snapshots", ()))
        if bool(getattr(self, "synchronize_sim_time", False)):
            frame_interval = float(getattr(self, "frame_interval_seconds", 0.060))
            video_time = (frame_count + 1) * frame_interval
            origin = getattr(self, "simulation_time_origin", None)
            sim_elapsed = video_time if origin is None else max(float(data.time) - origin, 0.0)
            lines.append(
                f"time: sim={sim_elapsed:.2f}s  video={video_time:.2f}s"
                f"  frame={frame_count + 1}"
            )
        else:
            lines.append(
                f"time: wall={time.perf_counter() - self.started_at:.1f}s"
                f"  sim={float(data.time):.2f}s  frame={frame_count + 1}"
            )
        lines.extend(video_collision_status_lines(self.model, data, self.robot_body_ids))
        if self.latest_stage != active_stage:
            lines.append(f"event: {self.latest_stage}")
        for key, value in list(self.latest_stage_fields.items())[:6]:
            if key in self.sticky_fields and self.sticky_fields[key] == value:
                continue
            lines.append(f"{key}: {_video_value(value)}")
        for line in [str(item) for item in info.get("status_lines", []) if str(item)]:
            if line not in lines:
                lines.append(line)
        info["stage"] = active_stage
        info["status_lines"] = lines[:18]
        return info

    def _append_frame(self, data, overlay=None, repeat: int = 1) -> None:
        """Copy one live state without rendering. / 不渲染地复制一份实时状态。"""

        snapshot = RecordedFrameSnapshot(
            time=float(data.time),
            qpos=np.asarray(data.qpos, dtype=np.float64).copy(),
            qvel=np.asarray(data.qvel, dtype=np.float64).copy(),
            ctrl=np.asarray(data.ctrl, dtype=np.float64).copy(),
            act=np.asarray(data.act, dtype=np.float64).copy(),
            mocap_pos=np.asarray(data.mocap_pos, dtype=np.float64).copy(),
            mocap_quat=np.asarray(data.mocap_quat, dtype=np.float64).copy(),
            overlay=_owned_value(self._status_overlay(data, overlay)),
            point_cloud_panel=(
                self.point_cloud_panel
                if self.show_point_cloud and self.point_cloud_panel is not None
                else None
            ),
        )
        self.snapshots.extend([snapshot] * max(int(repeat), 1))

    @property
    def user_scn(self):
        """Expose the replay scene only while close renders.

        中文：仅在 ``close`` 离线渲染时暴露回放 scene。
        """

        if self.renderer is None:
            raise RuntimeError("recording scene is available only during deferred rendering")
        return self.renderer.scene

    def is_running(self) -> bool:
        """Keep the viewer-compatible interface active. / 保持兼容 viewer 的接口。"""

        return True

    def capture(self, data, overlay=None) -> bool:
        """Decimate callbacks and own one state snapshot. / 抽帧并保存状态快照。"""

        self.last_data = data
        self.step += 1
        if self.step % self.every:
            return True
        if self.synchronize_sim_time and self.simulation_time_origin is None:
            self.simulation_time_origin = float(data.time) - self.frame_interval_seconds
        self._append_frame(data, overlay)
        return True

    def _restore_snapshot(self, replay_data, snapshot: RecordedFrameSnapshot) -> None:
        """Restore one snapshot into independent replay data.

        中文：把快照恢复到独立回放 data，不触碰实时 data。
        """

        replay_data.time = float(snapshot.time)
        replay_data.qpos[:] = snapshot.qpos
        replay_data.qvel[:] = snapshot.qvel
        replay_data.ctrl[:] = snapshot.ctrl
        if self.model.na:
            replay_data.act[:] = snapshot.act
        if self.model.nmocap:
            replay_data.mocap_pos[:] = snapshot.mocap_pos
            replay_data.mocap_quat[:] = snapshot.mocap_quat
        self.mujoco.mj_forward(self.model, replay_data)

    def _render_snapshot(self, replay_data, snapshot: RecordedFrameSnapshot) -> np.ndarray:
        """Render one restored snapshot. / 渲染一张已恢复的快照。"""

        self._restore_snapshot(replay_data, snapshot)
        self.renderer.update_scene(replay_data, camera=self.camera, scene_option=self.opt)
        frame = self.renderer.render().copy()
        frame = point_cloud_overlay.composite_observed_cloud_panel(
            frame, snapshot.point_cloud_panel
        )
        return burn_status_lines(frame, snapshot.overlay)

    def _reset_renderer(self) -> None:
        """Create a fresh bounded-lifetime replay renderer.

        中文：释放旧回放渲染器，并创建一个寿命受限的新实例。
        """

        if self.renderer is not None:
            self.renderer.close()
        self.renderer = self.mujoco.Renderer(
            self.model, height=self.height, width=self.width
        )

    def _render_frames(self, replay_data):
        """Yield frames while periodically renewing native EGL resources.

        中文：逐帧产生图像，并定期更新 EGL 原生资源。
        """

        total = len(self.snapshots)
        for index, snapshot in enumerate(self.snapshots):
            if index % RENDERER_BATCH_FRAMES == 0:
                self._reset_renderer()
                print(f"record replay | frame={index}/{total}", flush=True)
            yield self._render_snapshot(replay_data, snapshot)
        print(f"record replay | frame={total}/{total}", flush=True)

    def close(self) -> None:
        """Render captured states after control and write MP4 or GIF.

        中文：控制已结束后才渲染快照并写入 MP4 或 GIF。
        """

        if not self.snapshots:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        replay_data = self.mujoco.MjData(self.model)
        try:
            if self.path.suffix.lower() == ".mp4":
                command = [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s:v", f"{self.width}x{self.height}",
                    "-r", f"{1.0 / self.frame_interval_seconds:.6f}",
                    "-i", "-", "-an", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(self.path),
                ]
                process = subprocess.Popen(command, stdin=subprocess.PIPE)
                assert process.stdin is not None
                for frame in self._render_frames(replay_data):
                    process.stdin.write(frame.tobytes())
                process.stdin.close()
                if process.wait() != 0:
                    raise RuntimeError(f"ffmpeg failed to write {self.path}")
                return

            from PIL import Image

            images = [
                Image.fromarray(frame)
                for frame in self._render_frames(replay_data)
            ]
            images[0].save(
                self.path,
                save_all=True,
                append_images=images[1:],
                duration=self.frame_duration_ms,
                loop=0,
                optimize=True,
            )
        finally:
            if self.renderer is not None:
                self.renderer.close()
                self.renderer = None
