"""平台扫描接口与障碍场景动态验证；运行 --integration 包含模拟测试。"""

from dataclasses import asdict, replace
import gc
import json
from pathlib import Path
import sys
import unittest
import weakref

import numpy as np

from observation import CameraFrame, EdgeObservation, Observation, ObstacleObservation, Plane, PlatformObservation, ScanConfig, depth_to_points, observe_platform
from planning import MotionResult, ObstacleBelief, PlaneGrid, PlatformScan, PushStartPose, ViewCandidate


INTEGRATION = "--integration" in sys.argv
if INTEGRATION:
    sys.argv.remove("--integration")


def finger_fixture_gap(robot, pose, selected):
    """仅含一个固定爪指的测试替身；没有其他可提前接触的部件。"""
    face = np.where(pose.direction > 0., selected.possible_minimum, selected.possible_maximum)
    return float((face - pose.position - robot.push_contact_offset(pose.rotation, pose.direction)) @ pose.direction)


def boundary_scan(config=ScanConfig()):
    """旧边缘/栅格单元测试直接设置相应阶段；真实运行始终从预扫开始。"""
    scan = PlatformScan(config)
    scan.phase = "boundary"
    return scan


def edge(a, b):
    a, b = np.array(a, dtype=float), np.array(b, dtype=float)
    direction = (b - a) / np.linalg.norm(b - a)
    extent = 0.49 * np.linalg.norm(b - a)
    return EdgeObservation((a + b) / 2, direction, np.cross([0., 0., 1.], direction), -extent, extent)


def observation(edges=(), camera=(0., 0., 0.3)):
    return PlatformObservation(Plane(np.zeros(3), np.array([0., 0., 1.])),
                               tuple(edges), np.array(camera, dtype=float))


def view_candidate(key, position, look_at, *, kind="boundary"):
    """单元夹具发布真实旋转约定；规划不得用请求朝向替代它。"""
    position, look_at = np.asarray(position, dtype=float), np.asarray(look_at, dtype=float)
    back = position - look_at
    back /= np.linalg.norm(back)
    up = np.array([0., 1., 0.]) if abs(back[1]) < 0.9 else np.array([1., 0., 0.])
    right = np.cross(up, back)
    right /= np.linalg.norm(right)
    rotation = np.column_stack([right, np.cross(back, right), back])
    return ViewCandidate(key, kind, np.zeros(6), position, rotation)


def camera_frame(points, background, camera, *, rgb=None, **kwargs):
    if rgb is None:
        rgb = np.empty_like(points, dtype=np.uint8)
        rgb[:] = np.round(np.array(ScanConfig().platform_rgb) * 255).astype(np.uint8)
    return CameraFrame(points, background, np.array(camera, dtype=float), rgb=rgb, **kwargs)


def obstacle(low, high, *, color=(0.1, 0.7, 1.), possible_low=None, possible_high=None):
    low, high = np.array(low, dtype=float), np.array(high, dtype=float)
    return ObstacleObservation(low, high, low.copy() if possible_low is None else np.array(possible_low, dtype=float),
                               high.copy() if possible_high is None else np.array(possible_high, dtype=float),
                               np.array(color), True)


OBSTACLE_CASES = {
    "interior": [((0.235, 0., 0.085), (0.03, 0.04, 0.035), (0.08, 0.45, 0.85))],
    "edge": [((0.342, -0.08, 0.085), (0.023, 0.045, 0.035), (0.08, 0.45, 0.85))],
    "corner": [((0.34, -0.24, 0.085), (0.03, 0.026, 0.035), (0.08, 0.45, 0.85))],
    "tall": [((0.335, -0.085, 0.12), (0.025, 0.04, 0.07), (0.08, 0.45, 0.85))],
    "multiple": [((0.342, -0.08, 0.085), (0.023, 0.04, 0.035), (0.08, 0.45, 0.85)),
                 ((0.22, 0.07, 0.077), (0.023, 0.03, 0.027), (0.85, 0.32, 0.06)),
                 ((0.15, 0.19, 0.077), (0.022, 0.025, 0.027), (0.12, 0.75, 0.15))],
    "multiple_visible": [((0.342, -0.08, 0.085), (0.023, 0.04, 0.035), (0.08, 0.45, 0.85)),
                         ((0.345, 0.08, 0.077), (0.02, 0.03, 0.027), (0.85, 0.32, 0.06)),
                         ((0.345, 0.18, 0.077), (0.02, 0.025, 0.027), (0.12, 0.75, 0.15))],
}


def scene_with_obstacles(case, *, height_multiplier=1):
    import mujoco
    scene = mujoco.MjSpec.from_file(str(Path(__file__).with_name("scene.xml")))
    for i, (position, size, color) in enumerate(OBSTACLE_CASES[case]):
        if height_multiplier != 1:
            position, size = list(position), list(size)
            bottom = position[2] - size[2]
            size[2] *= height_multiplier
            position[2] = bottom + size[2]
        scene.worldbody.add_geom(name=f"test_obstacle_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                 pos=position, size=size, rgba=(*color, 1.))
    return scene


class ObservationTests(unittest.TestCase):
    def test_privileged_colors_prevent_lighting_from_creating_another_entity(self):
        frame = self.stacked_frame(visible_seam=False)
        frame = replace(frame, entity_rgb=frame.rgb.copy())
        plane = Plane(np.zeros(3), np.array([0., 0., 1.]))
        scan = boundary_scan()
        scan._update_obstacles(observe_platform(frame, reference_plane=plane))
        first_id = scan.frame_obstacle_ids.copy()
        # 实拍图的色调发生足以越过旧阈值的变化，固定颜色仍来自同一实体。
        frame.rgb[:] = [20, 157, 217]
        seen = observe_platform(frame, reference_plane=plane, obstacle_beliefs=scan.obstacles)
        scan._update_obstacles(seen)
        self.assertEqual(len(scan.obstacles), 1)
        np.testing.assert_array_equal(scan.frame_obstacle_ids, first_id)
        np.testing.assert_array_equal(frame.rgb[0, 0], [20, 157, 217])

    def test_privileged_colors_preserve_distinct_entities_without_a_seam(self):
        frame = self.stacked_frame(visible_seam=False, color_break=True)
        frame = replace(frame, entity_rgb=frame.rgb.copy(), rgb=np.zeros_like(frame.rgb))
        seen = observe_platform(frame, reference_plane=Plane(np.zeros(3), np.array([0., 0., 1.])))
        self.assertEqual(len(seen.obstacles), 2)
        self.assertTrue(all(item.seam_range == (None, None) for item in seen.obstacles))

    def test_bad_privileged_color_shape_cannot_fall_back_to_real_image(self):
        frame = self.stacked_frame(visible_seam=False)
        with self.assertRaises(ValueError):
            observe_platform(replace(frame, entity_rgb=np.zeros((2, 2, 3), np.uint8)))

    @staticmethod
    def stacked_frame(*, visible_seam=True, color_break=False):
        """上下侧面和中间实测连接台阶；隐藏台阶时只能得到两片缺测点云。"""
        points = np.full((72, 80, 3), np.nan)
        x = np.linspace(.1, .16, 80)
        for start, end, ys, zs in ((0, 24, 0., np.linspace(.01, .09, 24)[:, None]),
                                   (24, 40, np.linspace(0., .014, 16)[:, None], .1),
                                   (40, 64, .014, np.linspace(.11, .19, 24)[:, None]),
                                   (64, 72, np.linspace(.014, .03, 8)[:, None], .2)):
            points[start:end, :, 0] = x
            points[start:end, :, 1] = ys
            points[start:end, :, 2] = zs
        if not visible_seam:
            points[24:40] = np.nan
        rgb = np.full_like(points, [20, 115, 217], dtype=np.uint8)
        if color_break:
            rgb[40:] = [217, 80, 20]
        return camera_frame(points, np.zeros(points.shape[:2], bool), [.05, -.1, .4], rgb=rgb)

    def test_only_visible_join_splits_stacked_surfaces(self):
        plane = Plane(np.zeros(3), np.array([0., 0., 1.]))
        seen = observe_platform(self.stacked_frame(), reference_plane=plane)
        self.assertEqual(len(seen.obstacles), 2)
        self.assertEqual([item.seam_range for item in seen.obstacles], [(None, .1), (.1, None)])
        self.assertTrue(all(item.height_known for item in seen.obstacles))
        hidden = observe_platform(self.stacked_frame(visible_seam=False), reference_plane=plane)
        self.assertEqual(len(hidden.obstacles), 1)
        self.assertEqual(hidden.obstacles[0].seam_range, (None, None))

    def test_different_colors_split_entities_without_visible_join(self):
        frame = self.stacked_frame(visible_seam=False, color_break=True)
        # 接缝被遮住时，实测色差仍可区分上下实体。
        seen = observe_platform(frame, reference_plane=Plane(np.zeros(3), np.array([0., 0., 1.])))
        self.assertEqual(len(seen.obstacles), 2)
        self.assertTrue(all(item.seam_range == (None, None) for item in seen.obstacles))
        self.assertGreater(np.linalg.norm(seen.obstacles[0].color - seen.obstacles[1].color),
                           ScanConfig().color_tolerance)

    def test_small_color_patch_uses_full_resolution_support(self):
        rows, columns = np.mgrid[:24, :32]
        points = np.stack((.1 + columns * .001, np.zeros_like(rows), .03 + rows * .002), axis=-1)
        plane = Plane(np.zeros(3), np.array([0., 0., 1.]))
        for support in (7, 8):
            with self.subTest(support=support):
                rgb = np.full(points.shape, [20, 115, 217], dtype=np.uint8)
                rgb[5:7, 9:13] = [20, 230, 20]
                if support == 7:
                    rgb[5, 9] = [20, 115, 217]
                self.assertEqual(np.count_nonzero(rgb[::4, ::4, 1] == 230), 0)
                seen = observe_platform(camera_frame(points, np.zeros(rows.shape, bool), [.05, -.1, .4], rgb=rgb),
                                        reference_plane=plane)
                self.assertEqual(len(seen.obstacles), 1 if support == 7 else 2)
                if support == 8:
                    green = next(item for item in seen.obstacles if item.color[1] > .9)
                    np.testing.assert_allclose(green.minimum, [.109, 0., .04])
                    np.testing.assert_allclose(green.maximum, [.112, 0., .042])

    def test_isolated_small_color_patch_between_sample_points_is_kept(self):
        points = np.full((24, 32, 3), np.nan)
        rows, columns = np.mgrid[5:7, 9:13]
        points[5:7, 9:13] = np.stack((.1 + columns * .001, np.zeros_like(rows), .03 + rows * .002), axis=-1)
        self.assertFalse(np.any(np.isfinite(points[::4, ::4])))
        frame = camera_frame(points, np.zeros(points.shape[:2], bool), [.05, -.1, .4],
                             rgb=np.full(points.shape, [20, 230, 20], dtype=np.uint8))
        seen = observe_platform(frame, reference_plane=Plane(np.zeros(3), np.array([0., 0., 1.])))
        self.assertEqual(len(seen.obstacles), 1)
        np.testing.assert_allclose(seen.obstacles[0].minimum, [.109, 0., .04])
        np.testing.assert_allclose(seen.obstacles[0].maximum, [.112, 0., .042])

    def test_uniform_large_patch_preserves_existing_spatial_support(self):
        rows, columns = np.mgrid[:24, :32]
        points = np.stack((.1 + columns * .001, np.zeros_like(rows), .03 + rows * .002), axis=-1)
        points[:, :3] = np.nan
        points[:, 27:] = np.nan
        frame = camera_frame(points, np.zeros(rows.shape, bool), [.05, -.1, .4],
                             rgb=np.full(points.shape, [20, 115, 217], dtype=np.uint8))
        seen = observe_platform(frame, reference_plane=Plane(np.zeros(3), np.array([0., 0., 1.])))
        self.assertEqual(len(seen.obstacles), 1)
        # 颜色功能沿用原来的空间支持，不能顺带扩张纯色障碍的几何范围。
        np.testing.assert_allclose(seen.obstacles[0].minimum, [.104, 0., .03])
        np.testing.assert_allclose(seen.obstacles[0].maximum, [.126, 0., .076])

    def test_brightness_and_white_highlights_do_not_split_same_color(self):
        frame = self.stacked_frame(visible_seam=False)
        frame.rgb[40:] = np.round(frame.rgb[40:].astype(float) * .4 + 30).astype(np.uint8)
        plane = Plane(np.zeros(3), np.array([0., 0., 1.]))
        seen = observe_platform(frame, reference_plane=plane)
        self.assertEqual(len(seen.obstacles), 1)
        scan = boundary_scan()
        scan._update_obstacles(observe_platform(self.stacked_frame(visible_seam=False), reference_plane=plane))
        identifier = scan.obstacles[0].identifier
        scan._update_obstacles(seen)
        self.assertEqual(len(scan.obstacles), 1)
        self.assertEqual(scan.frame_obstacle_ids.tolist(), [identifier])

    def test_color_ids_survive_occlusion_and_lighting_change(self):
        plane = Plane(np.zeros(3), np.array([0., 0., 1.]))
        frame = self.stacked_frame(visible_seam=False, color_break=True)
        scan = boundary_scan()
        scan._update_obstacles(observe_platform(frame, reference_plane=plane))
        original_ids = scan.frame_obstacle_ids.copy()
        hidden = replace(frame, points=frame.points.copy())
        hidden.points[40:] = np.nan
        scan._update_obstacles(observe_platform(hidden, reference_plane=plane, obstacle_beliefs=scan.obstacles))
        self.assertEqual(len(scan.obstacles), 2)
        frame.rgb[:] = np.round(frame.rgb.astype(float) * .5 + 25).astype(np.uint8)
        scan._update_obstacles(observe_platform(frame, reference_plane=plane, obstacle_beliefs=scan.obstacles))
        self.assertEqual(len(scan.obstacles), 2)
        np.testing.assert_array_equal(scan.frame_obstacle_ids, original_ids)

    def test_visible_join_remains_valid_when_later_occluded(self):
        observer, scan = Observation(), boundary_scan()
        plane = Plane(np.zeros(3), np.array([0., 0., 1.]))
        initial = observer.update(self.stacked_frame(), reference_plane=plane)
        scan._update_obstacles(initial)
        original_ids = scan.frame_obstacle_ids
        later = observer.update(self.stacked_frame(visible_seam=False), reference_plane=plane,
                                obstacle_beliefs=scan.obstacles)
        scan._update_obstacles(later)
        self.assertEqual(len(scan.obstacles), 2)
        np.testing.assert_array_equal(scan.frame_obstacle_ids, original_ids)

    def test_unconnected_roofs_cannot_prove_another_objects_join(self):
        points = np.full((72, 100, 3), np.nan)
        x = .1 + np.arange(100) * .002
        for columns in (slice(0, 30), slice(70, 100)):
            points[:20, columns, 0] = x[columns]
            points[:20, columns, 1] = 0.
            points[:20, columns, 2] = np.linspace(.01, .09, 20)[:, None]
            points[20:40, columns, 0] = x[columns]
            points[20:40, columns, 1] = np.linspace(0., .014, 20)[:, None]
            points[20:40, columns, 2] = .1
        points[40:, 45:55, 0] = x[45:55]
        points[40:, 45:55, 1] = .007
        points[40:, 45:55, 2] = np.linspace(.11, .2, 32)[:, None]
        frame = camera_frame(points, np.zeros(points.shape[:2], bool), [.05, -.1, .4],
                             rgb=np.full_like(points, [20, 115, 217], dtype=np.uint8))
        seen = observe_platform(frame, reference_plane=Plane(np.zeros(3), np.array([0., 0., 1.])))
        self.assertEqual(len(seen.obstacles), 3)
        self.assertTrue(all(item.seam_range == (None, None) for item in seen.obstacles))

    def test_join_depth_noise_does_not_put_lower_roof_inside_upper_box(self):
        frame = self.stacked_frame()
        frame.points[24:40, :, 2] += np.where(np.arange(80) % 2, .00001, -.00001)
        seen = observe_platform(frame, reference_plane=Plane(np.zeros(3), np.array([0., 0., 1.])))
        self.assertEqual(len(seen.obstacles), 2)
        lower, upper = seen.obstacles
        self.assertLess(lower.minimum[1], .001)
        self.assertGreaterEqual(upper.minimum[1], .014 - 1e-9)
        self.assertGreater(upper.minimum[2], .1 + ScanConfig().plane_tolerance)
        self.assertTrue(np.all(lower.possible_maximum >= lower.maximum))

    def test_pixel_center_backprojection(self):
        points = depth_to_points(np.ones((3, 3)), np.zeros(3), np.eye(3), 90)
        np.testing.assert_allclose(points[1, 1], [0., 0., -1.])
        self.assertGreater(points[0, 0, 1], 0)

    def test_rectangle_edges_from_point_cloud(self):
        ys, xs = np.mgrid[:100, :100]
        points = np.stack((xs * 0.004, ys * 0.004, np.zeros_like(xs)), axis=-1)
        inside = (xs >= 12) & (xs <= 85) & (ys >= 18) & (ys <= 78)
        points[~inside] = np.nan
        observed = observe_platform(camera_frame(points, ~inside, [0.2, 0.2, 0.3]))
        self.assertIsNotNone(observed.plane)
        self.assertEqual(len(observed.edges), 4)
        for seen in observed.edges:
            self.assertGreater(seen.inward @ (np.array([0.194, 0.192, 0.]) - seen.anchor), 0)

    def test_image_border_and_missing_depth_are_not_edges(self):
        ys, xs = np.mgrid[:80, :80]
        points = np.stack((xs * 0.003, ys * 0.003, np.zeros_like(xs)), axis=-1)
        points[25:55, 25:55] = np.nan
        observed = observe_platform(camera_frame(points, np.zeros((80, 80), dtype=bool), [0.1, 0.1, 0.3]))
        self.assertEqual(len(observed.edges), 0)

    def test_invalid_frame_shape(self):
        with self.assertRaises(ValueError):
            observe_platform(camera_frame(np.zeros((5, 3)), np.zeros((5,), dtype=bool), np.zeros(3)))

    def test_higher_occluder_does_not_become_platform_edge(self):
        ys, xs = np.mgrid[:80, :80]
        points = np.stack((xs * 0.003, ys * 0.003, np.zeros_like(xs)), axis=-1)
        points[25:55, 25:55, 2] = 0.05
        rgb = np.empty_like(points, dtype=np.uint8)
        rgb[:] = np.array(ScanConfig().platform_rgb) * 255
        rgb[25:55, 25:55] = [40, 180, 90]
        observed = observe_platform(camera_frame(points, np.zeros((80, 80), dtype=bool), [0.1, 0.1, 0.3], rgb=rgb))
        self.assertEqual(len(observed.edges), 0)

    def test_invalid_config(self):
        for change in ({"step": 0}, {"camera_height": float("nan")}, {"max_frames": -1},
                       {"capture_interval": 0}, {"capture_interval": float("inf")},
                       {"platform_rgb": (0., 0., 0.)}, {"color_tolerance": -1}, {"obstacle_margin": 0},
                       {"surface_extra_seconds": 0}, {"surface_extra_seconds": float("nan")},
                       {"surface_no_gain_seconds": -1}, {"surface_no_gain_seconds": float("inf")}):
            with self.assertRaises(ValueError):
                replace(ScanConfig(), **change)

    def test_point_cloud_is_released_and_only_geometry_crosses_interface(self):
        ys, xs = np.mgrid[:100, :100]
        points = np.stack((xs * 0.004, ys * 0.004, np.zeros_like(xs)), axis=-1)
        inside = (xs >= 12) & (xs <= 85) & (ys >= 18) & (ys <= 78)
        points[~inside] = np.nan
        reference = weakref.ref(points)
        frame = camera_frame(points, ~inside, [0.2, 0.2, 0.3])
        observed = observe_platform(frame)
        scan = boundary_scan()
        scan.update(observed)
        del frame, points
        gc.collect()
        self.assertIsNone(reference(), "观察或规划仍持有完整点云")
        self.assertFalse(hasattr(observed, "plane_points"))
        for seen, belief in ((observed.edges[0], scan.edges[0]),):
            self.assertFalse(hasattr(seen, "points"))
            self.assertFalse(hasattr(belief, "points"))
        # 接口中的数组均为单个三维向量；规划拥有其几何数据的独立副本。
        for record in (observed, observed.plane, *observed.edges, scan.plane, *scan.edges):
            for value in vars(record).values():
                if isinstance(value, np.ndarray):
                    self.assertEqual(value.shape, (3,))
        self.assertFalse(np.shares_memory(scan.plane.origin, observed.plane.origin))
        self.assertFalse(np.shares_memory(scan.edges[0].anchor, observed.edges[0].anchor))

    def test_platform_color_wins_over_larger_obstacle_top(self):
        ys, xs = np.mgrid[:120, :120]
        points = np.stack((xs * 0.003, ys * 0.003, np.zeros_like(xs)), axis=-1)
        points[8:112, 8:112, 2] = 0.08
        frame = camera_frame(points, np.zeros((120, 120), dtype=bool), [0.18, 0.18, 0.3])
        frame.rgb[8:112, 8:112] = [25, 110, 230]
        observed = observe_platform(frame)
        self.assertIsNotNone(observed.plane)
        self.assertAlmostEqual(observed.plane.origin[2], 0., places=8)
        self.assertEqual(len(observed.obstacles), 1)
        self.assertAlmostEqual(observed.obstacles[0].maximum[2], 0.08)
        self.assertTrue(observed.obstacles[0].height_known)
        self.assertEqual(observed.edges, ())

    def test_wrong_color_does_not_fall_back_to_largest_plane(self):
        points = depth_to_points(np.ones((40, 40)), [0., 0., 1.], np.eye(3), 90)
        rgb = np.full((40, 40, 3), 120, dtype=np.uint8)
        observed = observe_platform(camera_frame(points, np.zeros((40, 40), dtype=bool), [0., 0., 1.], rgb=rgb))
        self.assertIsNone(observed.plane)

    def test_color_recognition_tolerates_brightness_change(self):
        points = depth_to_points(np.ones((40, 40)), [0., 0., 1.], np.eye(3), 90)
        frame = camera_frame(points, np.zeros((40, 40), dtype=bool), [0., 0., 1.])
        frame.rgb[:] = frame.rgb * 0.4
        self.assertIsNotNone(observe_platform(frame).plane)

    def test_reference_plane_survives_complete_color_occlusion(self):
        points = depth_to_points(np.ones((40, 40)) * 0.9, [0., 0., 1.], np.eye(3), 90)
        rgb = np.empty_like(points, dtype=np.uint8)
        rgb[:] = [20, 100, 220]
        reference = Plane(np.zeros(3), np.array([0., 0., 1.]))
        observed = observe_platform(camera_frame(points, np.zeros((40, 40), dtype=bool), [0., 0., 1.], rgb=rgb), reference_plane=reference)
        np.testing.assert_allclose(observed.plane.origin, reference.origin)
        self.assertEqual(observed.edges, ())
        self.assertIsNone(observed.plane_center)
        self.assertEqual(len(observed.obstacles), 1)

    def test_observer_retains_one_temporary_frame_then_releases_it(self):
        observer = Observation()
        points = depth_to_points(np.ones((40, 40)), [0., 0., 1.], np.eye(3), 90)
        first = camera_frame(points, np.zeros((40, 40), dtype=bool), [0., 0., 1.])
        old = weakref.ref(first.points)
        old_rgb = weakref.ref(first.rgb)
        observer.update(first)
        del first, points
        self.assertIsNotNone(old())
        second = camera_frame(depth_to_points(np.ones((40, 40)), [0., 0., 1.], np.eye(3), 90),
                              np.zeros((40, 40), dtype=bool), [0., 0., 1.])
        current = weakref.ref(second.points)
        observer.update(second)
        del second
        gc.collect()
        self.assertIsNone(old())
        self.assertIsNone(old_rgb())
        observer.release()
        self.assertIsNone(current())

    def test_rotated_vertical_face_does_not_confirm_object_height(self):
        ys, xs = np.mgrid[:120, :120]
        points = np.stack((xs * 0.002, ys * 0.002, np.zeros_like(xs)), axis=-1)
        frame = camera_frame(points, np.zeros((120, 120), dtype=bool), [0.1, 0.1, 0.3])
        face = (xs >= 20) & (xs < 100) & (ys >= 20) & (ys < 100)
        points[face, 0] = (xs[face] - 20) * 0.001 + 0.1
        points[face, 1] = (xs[face] - 20) * 0.001 + 0.1
        points[face, 2] = (ys[face] - 20) * 0.001 + 0.003
        frame.rgb[face] = [20, 100, 220]
        observed = observe_platform(frame)
        self.assertEqual(len(observed.obstacles), 1)
        self.assertFalse(observed.obstacles[0].height_known)



class TargetSearchMapTests(unittest.TestCase):
    def grid(self):
        return PlaneGrid(np.array([[-.012, -.012, 0.], [.012, -.012, 0.],
                                   [.012, .012, 0.], [-.012, .012, 0.]]), [0., 0., 1.])

    def actors(self):
        low, high = np.array([-.006, -.006, .002]), np.array([.006, .006, .018])
        target = ObstacleObservation(low, high, low.copy(), high.copy(), np.array([1., 0., 0.]), True)
        blue = replace(target, color=np.array([0., .45, 1.]))
        return target, blue

    def scan(self, grid):
        scan = PlatformScan()
        scan.grid = grid
        scan.plane = Plane(grid.origin, grid.normal)
        scan.vertices = [grid.origin + point @ grid.axes for point in grid._polygon]
        return scan

    def test_auto_initialization_and_visible_floor_do_not_modify_collision_grid(self):
        observer, grid = Observation(), self.grid()
        eye = np.array([0., 0., .1])
        frame = camera_frame(depth_to_points(np.full((101, 101), .1), eye, np.eye(3), 90),
                             np.zeros((101, 101), bool), eye, camera_rotation=np.eye(3), fovy=90)
        self.assertIsNone(observer.update(frame).target_cells)
        seen = observer.update(frame, Plane(grid.origin, grid.normal), grid)
        self.assertTrue(np.all(seen.cells == 0))
        self.assertTrue(np.all(seen.target_cells == 0))
        self.assertTrue(np.all(grid.states == -1))
        unseen = replace(frame, points=np.full_like(frame.points, np.nan))
        self.assertTrue(np.all(observer.update(unseen, grid=grid).target_cells == 0))

    def test_three_states_use_target_and_exclude_confirmed_non_target_occupancy(self):
        observer, grid = Observation(), self.grid()
        cells = np.full(len(grid.states), -1, dtype=np.int32)
        cells[:4], cells[4:8], cells[8:12] = 0, 1, 2
        result = observer.fill_target_grid(grid, self.actors(), cells)
        np.testing.assert_array_equal(result[:12], [0] * 4 + [1] * 4 + [0] * 4)
        self.assertEqual(set(np.unique(result)), {-1, 0, 1})
        enlarged = replace(self.actors()[0], maximum=np.array([.03, .03, .09]))
        other = Observation().fill_target_grid(grid, (enlarged,), np.ones(len(cells), dtype=np.int32))
        self.assertTrue(np.all(other == -1))

    def test_non_target_occupancy_does_not_fill_uncertain_footprint_or_change_collision_grid(self):
        observer, grid = Observation(), self.grid()
        target, blue = self.actors()
        blue = replace(blue, possible_minimum=np.array([-.1, -.1, 0.]),
                       possible_maximum=np.array([.1, .1, np.inf]))
        cells = np.full(len(grid.states), -1, dtype=np.int32)
        cells[0], cells[2] = 2, 1
        occupancy = grid.states.copy()
        result = observer.fill_target_grid(grid, (target, blue), cells)
        np.testing.assert_array_equal(result[:3], [0, -1, 1])
        np.testing.assert_array_equal(grid.states, occupancy)
        scan = self.scan(grid)
        scan.apply_target_grid(result)
        np.testing.assert_array_equal(scan.target_cells, result)
        np.testing.assert_array_equal(grid.states, occupancy)

    def test_terminal_states_survive_conflicting_frames_release_and_old_grid_invalidation(self):
        observer, grid = Observation(), self.grid()
        cells = np.full(len(grid.states), -1, dtype=np.int32)
        cells[:4], cells[4:8], cells[8:12] = 0, 1, 2
        before = observer.fill_target_grid(grid, self.actors(), cells)
        cells[:] = 0
        cells[:4], cells[4:8], cells[8:12] = 1, 2, 1
        after = observer.fill_target_grid(grid, self.actors(), cells)
        np.testing.assert_array_equal(after[:12], before[:12])
        scan = self.scan(grid)
        scan.apply_target_grid(after)
        grid.states[:] = 0
        self.assertGreater(scan._invalidate_motion_grid(np.array([-.02, -.02, 0.]),
                           np.array([.02, .02, .1]), ()), 0)
        self.assertTrue(np.all(grid.states == -1))
        np.testing.assert_array_equal(scan.target_cells, after)
        observer.release()
        np.testing.assert_array_equal(observer.target_cells, after)

    def test_public_snapshots_are_owned_readonly_and_receiver_rejects_rewrites(self):
        observer, grid = Observation(), self.grid()
        source = observer.fill_target_grid(grid, self.actors(), np.zeros(len(grid.states), dtype=np.int32))
        self.assertFalse(source.flags.writeable)
        with self.assertRaises(ValueError):
            source[0] = 1
        source.setflags(write=True)
        source[0] = 1
        self.assertEqual(observer.target_cells[0], 0)
        scan = self.scan(grid)
        scan.apply_target_grid(observer.target_cells)
        received = scan.target_cells
        self.assertFalse(received.flags.writeable)
        received.setflags(write=True)
        received[0] = 1
        self.assertEqual(scan.target_cells[0], 0)
        for value in (-1, 1, 2):
            invalid = observer.target_cells.copy()
            invalid[0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                scan.apply_target_grid(invalid)
        self.assertEqual(scan.target_cells[0], 0)

    def test_equal_size_grid_at_different_world_coordinates_cannot_relabel_history(self):
        observer, grid = Observation(), self.grid()
        cells = np.zeros(len(grid.states), dtype=np.int32)
        observer.fill_target_grid(grid, (), cells)
        shifted = PlaneGrid(np.array([[-.012, -.012, 0.], [.012, -.012, 0.],
                                      [.012, .012, 0.], [-.012, .012, 0.]]) + [.1, 0., 0.], grid.normal)
        self.assertEqual(len(shifted.states), len(cells))
        with self.assertRaises(ValueError):
            observer.fill_target_grid(shifted, (), cells)
        scan = self.scan(grid)
        scan.apply_target_grid(observer.target_cells)
        scan.grid = shifted
        with self.assertRaises(ValueError):
            scan.apply_target_grid(cells)

    def test_cached_target_uses_original_frame_label_order_at_boundary_closure(self):
        from observation import TARGET_RGB
        observer, grid = Observation(), self.grid()
        eye = np.array([0., 0., .1])
        depth = np.full((101, 101), .1)
        depth[45:56, 45:56] = .082
        rgb = np.tile(np.rint(255 * np.asarray(observer.config.platform_rgb)).astype(np.uint8), (101, 101, 1))
        rgb[45:56, 45:56] = np.rint(255 * np.asarray(TARGET_RGB)).astype(np.uint8)
        frame = CameraFrame(depth_to_points(depth, eye, np.eye(3), 90), np.zeros(depth.shape, bool),
                            eye, 0., rgb, np.eye(3), 90)
        seen = observer.update(frame, Plane(grid.origin, grid.normal))
        self.assertTrue(seen.obstacles)
        target = next(item for item in seen.obstacles if item.color[0] > .9)
        blue = replace(target, minimum=target.minimum + [.04, 0., 0.], maximum=target.maximum + [.04, 0., 0.],
                       color=np.array([0., .45, 1.]))
        observer.remember_prescan('cached', (blue, target), np.array([7, 19], dtype=np.int32))
        self.assertIsNone(observer.target_cells)
        observer.frame = replace(frame, points=np.full_like(frame.points, np.nan))
        cached = list(observer.prescan_evidence(grid))
        self.assertEqual(len(cached), 1)
        np.testing.assert_array_equal(cached[0][1], [7, 19])
        self.assertGreater(np.count_nonzero(cached[0][0] == 2), 0)
        self.assertGreater(np.count_nonzero(observer.target_cells == 1), 0)
        self.assertFalse(observer._prescan_frames)

    def test_view_targets_and_gains_use_new_map_even_when_old_grid_is_fully_known(self):
        grid = self.grid()
        scan = self.scan(grid)
        grid.states[:] = 0
        cells = np.zeros(len(grid.states), dtype=np.int8)
        cells[:12] = -1
        scan.apply_target_grid(cells)
        eye = np.array([0., 0., .1])
        seen = PlatformObservation(scan.plane, (), eye, camera_rotation=np.eye(3), image_shape=(101, 101), fovy=90)
        candidate = ViewCandidate('view', 'surface', np.zeros(6), eye, np.eye(3))
        self.assertTrue(scan.local_view_targets())
        self.assertAlmostEqual(scan._predicted_area(candidate, seen), float(grid.areas[:12].sum()))
        self.assertEqual(scan.coverage, 1.)
        self.assertLess(scan.search_coverage, scan.coverage)
        scan.apply_target_grid(np.zeros_like(cells))
        grid.states[:] = -1
        self.assertEqual(scan.local_view_targets(), ())
        self.assertEqual(scan._predicted_area(candidate, seen), 0.)

    def test_push_risk_still_uses_collision_grid_when_target_map_excludes_target(self):
        grid = self.grid()
        scan = self.scan(grid)
        scan.apply_target_grid(np.zeros(len(grid.states), dtype=np.int8))
        low, high = np.array([-.006, -.004, 0.]), np.array([0., .004, .05])
        selected = ObstacleBelief(1, low, high, low.copy(), high.copy(), np.zeros(3), True, 0.)
        direction = np.array([1., 0., 0.])
        self.assertGreater(scan.push_unknown_area(selected, direction, .008), 0.)
        grid.states[:] = 0
        self.assertEqual(scan.push_unknown_area(selected, direction, .008), 0.)

    def test_push_visibility_gain_uses_target_unknown_instead_of_old_occupancy_unknown(self):
        grid = self.grid()
        scan = self.scan(grid)
        low, high = np.array([-.004, -.004, .002]), np.array([.004, .004, .08])
        selected = ObstacleBelief(1, low, high, low.copy(), high.copy(), np.zeros(3), True, 0.)
        scan.obstacles = [selected]
        eye = np.array([.02, .02, .1])
        seen = PlatformObservation(scan.plane, (), eye, camera_rotation=np.eye(3), image_shape=(101, 101), fovy=90)
        view = ViewCandidate('history', 'observed_history', np.zeros(6), eye, np.eye(3))
        scan.apply_target_grid(np.full(len(grid.states), -1, dtype=np.int8))
        grid.states[:] = 0
        gain, indices = scan.predict_push_gain(selected, np.array([0., 1., 0.]), .008, [view], seen)
        self.assertGreater(gain, 0.)
        self.assertGreater(len(indices), 0)
        scan.apply_target_grid(np.zeros(len(grid.states), dtype=np.int8))
        grid.states[:] = -1
        gain, indices = scan.predict_push_gain(selected, np.array([0., 1., 0.]), .008, [view], seen)
        self.assertEqual(gain, 0.)
        self.assertEqual(len(indices), 0)

    def test_regaining_old_occupancy_cells_does_not_reset_target_information_clock(self):
        scan = self.scan(self.grid())
        search = np.zeros(len(scan.grid.states), dtype=np.int8)
        search[:4] = -1
        scan._advance_surface_time(1.)
        scan.apply_target_grid(search)
        gain_at = scan.last_grid_gain_at
        cells = np.zeros(len(search), dtype=np.int32)
        scan.apply_grid(cells, timestamp=5.)
        self.assertEqual(scan.last_grid_gain_at, gain_at)
        search[:4] = 0
        seen = PlatformObservation(scan.plane, (), np.array([0., 0., .1]), 10., cells=cells,
                                   target_cells=search)
        scan.apply_grid(seen)
        self.assertEqual(scan.last_grid_gain_at, 10.)

    def test_partial_target_retains_identity_and_requests_observation_before_ik(self):
        scan = self.scan(self.grid())
        low, high = np.array([.008, -.009, .0175]), np.array([.009, .009, .018])
        target = ObstacleBelief(3, low, high, low.copy(), high.copy(),
                               np.array([1., 0., 0.]), False, 0.)
        scan.obstacles = [target]
        seen = PlatformObservation(scan.plane, (), np.array([0., 0., .1]))
        scan.observe_target(seen)
        before = scan.grid.states.copy()
        self.assertEqual(scan.target_candidates, {3})
        self.assertIsNotNone(scan.target)
        belief = scan.target
        # 空执行器没有IK入口：这个局部表面不能发起抓取求解。
        self.assertIsNone(scan.plan_grasp(object()))
        self.assertIs(scan.target, belief)
        self.assertEqual(scan.grasp_evaluations[0]['status'], 'needs_observation')
        self.assertTrue(scan.target_view_targets())
        np.testing.assert_array_equal(scan.grid.states, before)

    def test_accumulated_target_bounds_allow_grasp_without_current_full_view(self):
        from planning import GraspPose
        scan = self.scan(self.grid())
        low, high = np.array([-.009, -.009, .002]), np.array([.009, .009, .018])
        scan.obstacles = [ObstacleBelief(3, low, high, low.copy(), high.copy(),
                                        np.array([1., 0., 0.]), True, 0.)]
        # 本帧没有目标点；累计XY范围与已确认顶面仍能定位18mm立方体。
        scan.observe_target(PlatformObservation(scan.plane, (), np.array([0., 0., .1])))
        np.testing.assert_allclose(scan.target.center, [0., 0., .009], atol=1e-12)
        np.testing.assert_allclose(scan.target.error_xyz, [.0003] * 3, atol=1e-12)
        class Robot:
            def grasp_pose_candidates(self, received):
                return (GraspPose(received.center, received.rotation),)
            def preview_grasp(self, pose, end, received, *, clearance):
                return MotionResult('clear', None)
        self.assertIsNotNone(scan.plan_grasp(Robot()))

    def test_grasp_uses_current_target_belief_even_when_search_history_is_absent(self):
        from planning import GraspPose, TargetBelief
        grid = self.grid()
        scan = self.scan(grid)
        scan.apply_target_grid(np.zeros(len(grid.states), dtype=np.int8))
        target = TargetBelief(3, np.array([0., 0., .009]), np.eye(3), .018, .0003, 0.)
        scan.target = target
        scan.obstacles = [ObstacleBelief(3, target.minimum, target.maximum, target.minimum, target.maximum,
                                          np.array([1., 0., 0.]), True, 0.)]
        class Robot:
            def grasp_pose_candidates(self, received):
                self.received = received
                return (GraspPose(received.center, received.rotation),)
            def preview_grasp(self, pose, end, received, *, clearance):
                return MotionResult('clear', None)
        robot = Robot()
        command = scan.plan_grasp(robot)
        self.assertIsNotNone(command)
        self.assertIs(robot.received, target)
        self.assertIs(command[2], target)


class PlanningNeedTests(unittest.TestCase):
    def test_unknown_search_can_continue_past_used_largest_blocks_without_changing_maps(self):
        scan = PlatformScan()
        scan.vertices = np.array([[-.1, -.1, 0.], [.1, -.1, 0.], [.1, .1, 0.], [-.1, .1, 0.]])
        scan.plane = Plane(np.zeros(3), np.array([0., 0., 1.]))
        scan.grid = PlaneGrid(scan.vertices, scan.plane.normal)
        before = scan.grid.states.copy()
        largest = scan.local_view_targets()
        self.assertEqual(len(largest), 6)
        scan._used_view_keys.update(item['key'] for item in largest)
        self.assertEqual(scan.local_view_targets(), ())
        remaining = scan.local_view_targets(limit=None)
        self.assertGreater(len(remaining), 6)
        self.assertFalse(set(item['key'] for item in largest) & set(item['key'] for item in remaining))
        np.testing.assert_array_equal(scan.grid.states, before)
        self.assertIsNone(scan.target_cells)

    def fixture(self, errors=(.007, .0003, .0003)):
        from planning import TargetBelief
        scan = TargetSearchMapTests().scan(TargetSearchMapTests().grid())
        scan.target = TargetBelief(3, np.array([0., 0., .009]), np.eye(3), .018, max(errors), 0., np.array(errors))
        low, high = np.array([-.009, -.009, .002]), np.array([.009, .009, .018])
        for axis, error in enumerate(errors):
            if error > .001:
                low[axis], high[axis] = scan.target.center[axis] - .002, scan.target.center[axis] + .002
        scan.obstacles = [ObstacleBelief(3, low, high, low.copy(), high.copy(), np.array([1., 0., 0.]), True, 0.)]
        scan.target_candidates = {3}
        scan.grid.states[:] = 0
        scan.apply_target_grid(np.zeros(len(scan.grid.states), dtype=np.int8))
        metadata = replace(observation(), image_shape=(101, 101), fovy=90.)
        return scan, metadata

    def test_precision_failure_exposes_a_localization_need_before_robot_ik(self):
        scan, _ = self.fixture()
        self.assertIsNone(scan.plan_grasp(object()))
        need = scan.current_need
        self.assertEqual(need.purpose, 'localize_target')
        self.assertEqual(need.target_id, 3)
        self.assertEqual(need.missing_axes, (0,))
        self.assertEqual(need.required_error_m, .001)
        scan._grasp_clearance_routes = [dict(boxes=(np.zeros((1, 3)), np.ones((1, 3))))]
        self.assertEqual(scan.current_need.purpose, 'localize_target')

    def test_known_search_grid_does_not_suppress_target_geometry_requests(self):
        scan, metadata = self.fixture()
        top = view_candidate('top', [0., 0., .1], scan.target.center, kind='target')
        occupancy, search = scan.grid.states.copy(), scan.target_cells.copy()
        self.assertEqual(scan._predicted_area(top, metadata), 0.)
        self.assertGreater(scan.view_score(top, metadata), 0.)
        self.assertTrue(scan.local_view_targets())
        self.assertTrue(all(request['need'] == scan.current_need for request in scan.local_view_targets()))
        np.testing.assert_array_equal(scan.grid.states, occupancy)
        np.testing.assert_array_equal(scan.target_cells, search)

    def test_missing_axis_changes_view_ranking_and_back_faces_do_not_count(self):
        scan, metadata = self.fixture()
        xview = view_candidate('x', [-.06, 0., .009], scan.target.center, kind='target')
        yview = view_candidate('y', [0., -.06, .009], scan.target.center, kind='target')
        self.assertGreater(scan.view_score(yview, metadata), scan.view_score(xview, metadata))
        scan, metadata = self.fixture((.0003, .007, .0003))
        self.assertGreater(scan.view_score(xview, metadata), scan.view_score(yview, metadata))

    def test_localization_push_scores_only_the_entity_hiding_missing_target_geometry(self):
        scan, metadata = self.fixture()
        low, high = np.array([-.012, -.034, 0.]), np.array([.012, -.022, .05])
        blocker = ObstacleBelief(1, low, high, low.copy(), high.copy(), np.array([0., 0., 1.]), True, 0.)
        scan.obstacles.append(blocker)
        view = view_candidate('y', [0., -.06, .009], scan.target.center, kind='target')
        need, occupancy, search = scan.current_need, scan.grid.states.copy(), scan.target_cells.copy()
        self.assertEqual(scan.view_score(view, metadata), 0.)
        gain = scan.predict_localization_push_gain(blocker, [1., 0., 0.], .05, [view], metadata, need)
        self.assertGreater(gain, 0.)
        self.assertEqual(gain, scan.predict_localization_push_gain(blocker, [1., 0., 0.], .05, [view, view], metadata, need))
        irrelevant = replace(blocker, identifier=2, minimum=low + [.1, 0., 0.], maximum=high + [.1, 0., 0.],
                             possible_minimum=low + [.1, 0., 0.], possible_maximum=high + [.1, 0., 0.])
        scan.obstacles.append(irrelevant)
        self.assertEqual(scan.predict_localization_push_gain(irrelevant, [1., 0., 0.], .05, [view], metadata, scan.current_need), 0.)
        np.testing.assert_array_equal(scan.grid.states, occupancy)
        np.testing.assert_array_equal(scan.target_cells, search)
        np.testing.assert_array_equal(blocker.possible_minimum, low)

    def test_real_localization_progress_resets_idle_clock_without_grid_rewrites(self):
        scan, _ = self.fixture()
        scan.phase = 'surface'
        scan.last_grid_gain_at = 1.
        updated = obstacle([-.004, -.009, .002], [.004, .009, .018], color=(1., 0., 0.))
        states = scan.target_cells.copy()
        scan._surface_update(replace(observation(), obstacles=(updated,), timestamp=10.), None)
        self.assertEqual(scan.last_grid_gain_at, 10.)
        np.testing.assert_array_equal(scan.target_cells, states)

    def test_needs_change_with_relevant_geometry_not_timestamp(self):
        scan, _ = self.fixture()
        need = scan.current_need
        scan.target = replace(scan.target, timestamp=10.)
        self.assertEqual(scan.current_need, need)
        scan.target = replace(scan.target, position_error_xyz=np.array([.004, .0003, .0003]))
        self.assertNotEqual(scan.current_need.revision, need.revision)
        progress = scan.need_progress(need)
        self.assertAlmostEqual(progress['improvement_m'], .003)
        self.assertFalse(progress['met'])
        scan.target = replace(scan.target, position_error_xyz=np.full(3, .0003))
        self.assertTrue(scan.need_progress(need)['met'])

    def test_progress_cannot_hide_a_larger_regression_on_another_axis(self):
        scan, _ = self.fixture((.004, .004, .0003))
        need = scan.current_need
        scan.target = replace(scan.target, position_error_xyz=np.array([.003, .008, .0003]))
        self.assertLess(scan.need_progress(need)['improvement_m'], 0.)
        scan.target = replace(scan.target, identifier=4)
        self.assertFalse(scan.need_progress(need)['met'])

    def test_grasp_blockage_exposes_a_separate_workspace_need(self):
        scan, _ = self.fixture((.0003, .0003, .0003))
        scan._grasp_clearance_routes = [dict(boxes=(np.array([[-.04, -.03, .01]]), np.array([[.04, .03, .08]])))]
        self.assertEqual(scan.current_need.purpose, 'clear_grasp_route')
        self.assertEqual(scan.current_need.missing_axes, ())
        self.assertEqual(scan.current_need.region, ((-.04, -.03, .01), (.04, .03, .08)))

    def test_localized_target_with_failed_grasp_cannot_request_search_or_push(self):
        scan, metadata = self.fixture((.0003, .0003, .0003))
        scan.grasp_evaluations = [dict(status='blocked', obstacle_free_status='blocked', reason='闭合路线受阻')]
        occupancy, search = scan.grid.states.copy(), scan.target_cells.copy()
        need = scan.current_need
        self.assertEqual(need.purpose, 'plan_grasp')
        self.assertEqual(need.target_id, 3)
        self.assertEqual(need.missing_axes, ())
        self.assertEqual(scan.target_view_targets(need), ())
        self.assertIsNone(scan.plan_push(None, object(), gap=.003, views=[object()], observation=metadata, need=need))
        self.assertEqual(scan.push_search_report['status'], 'grasp_pending')
        np.testing.assert_array_equal(scan.grid.states, occupancy)
        np.testing.assert_array_equal(scan.target_cells, search)

    def test_task_returns_grasp_failure_without_unrelated_observation_or_push(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from simulation import run_task
        scan, _ = self.fixture((.0003, .0003, .0003))
        scan.grasp_evaluations = [dict(status='blocked', obstacle_free_status='blocked', reason='闭合路线受阻')]
        scan.plan_grasp = Mock(return_value=None)
        scan.plan_push = Mock(side_effect=AssertionError('已定位目标不能退回观察推动'))
        scan.target_view_targets = Mock(side_effect=AssertionError('抓取失败不能退回目标补观测'))
        robot = Mock(data=SimpleNamespace(time=0.), joints=np.zeros(6), safety_stops=0)
        initial = SimpleNamespace(status='complete', reason='', coverage=scan.coverage,
                                  simulation_time=0., obstacles=[], safety_stops=0,
                                  prescan_views=[], boundary_views=[], surface_views=[])
        events = []
        with patch('simulation.PlatformScan', return_value=scan), patch('simulation.Simulation', return_value=robot), \
             patch('simulation.Observation'), patch('simulation.continue_scan', return_value=initial):
            report = run_task(on_event=lambda stage, payload: events.append(stage))
        self.assertEqual(report['status'], 'grasp_planning_failed')
        self.assertEqual(report['current_need']['purpose'], 'plan_grasp')
        self.assertEqual(report['target']['identifier'], 3)
        self.assertEqual(report['pushes'], 0)
        self.assertEqual(events, ['scan', 'assess', 'grasp_planning_failed', 'finished'])
        scan.plan_grasp.assert_called_once_with(robot)
        robot.close.assert_called_once()

    def test_localization_push_does_not_fall_back_to_global_area(self):
        from planning import TargetBelief
        scan, selected, robot = PushGainTests().search_fixture()
        scan.target = TargetBelief(3, np.array([.02, .05, .009]), np.eye(3), .018, .007, 0., np.array([.007, .0003, .0003]))
        scan.target_candidates = {3}
        scan.apply_target_grid(np.zeros(len(scan.grid.states), dtype=np.int8))
        def global_gain(*args):
            self.fail('定位需求不能计算全局未知面积收益')
        scan.predict_push_gain = global_gain
        scan.predict_localization_push_gain = lambda item, direction, distance, views, seen, need: min(distance, .006) if direction[0] > 0. else 0.
        command = scan.plan_push(1, robot, gap=.003, views=[object()], observation=object(), need=scan.current_need)
        self.assertIsNotNone(command)
        self.assertEqual(len(command), 3)
        self.assertEqual(scan.push_search_report['best']['objective'], 'localize_target')
        self.assertEqual(scan.push_search_report['need']['missing_axes'], (0,))
        scan.push_unknown_area = lambda *args: .001501
        self.assertIsNone(scan.plan_push(1, robot, gap=.003, views=[object()], observation=object()))

    def test_stale_need_cannot_start_search(self):
        scan, selected, robot = PushGainTests().search_fixture()
        need = scan.current_need
        selected.possible_maximum += .002
        self.assertIsNone(scan.plan_push(1, robot, gap=.003, need=need, views=[object()], observation=object()))
        self.assertEqual(scan.push_search_report['status'], 'stale')
        self.assertFalse(robot.pool_calls)

    def test_successful_view_history_is_owned_and_deduplicated(self):
        from types import SimpleNamespace
        from simulation import record_observed_view
        class Robot:
            camera_id = 0
            joints = np.zeros(6)
            scratch = SimpleNamespace(cam_xpos=np.zeros((1, 3)), cam_xmat=np.eye(3).reshape(1, 9))
            def _set_scratch(self, q):
                self.scratch.cam_xpos[0] = q[:3]
        robot, views = Robot(), []
        record_observed_view(views, robot, 'initial')
        record_observed_view(views, robot, 'duplicate')
        robot.joints = np.ones(6)
        record_observed_view(views, robot, 'supplement')
        robot.joints = np.full(6, 2.)
        record_observed_view(views, robot, 'rescan')
        self.assertEqual(len(views), 3)
        robot.scratch.cam_xpos[:] = -1.
        robot.joints[:] = -1.
        np.testing.assert_array_equal(views[1].joints, np.ones(6))
        np.testing.assert_array_equal(views[1].camera_position, np.ones(3))


class GridTests(unittest.TestCase):
    def test_privileged_platform_color_requires_visible_depth_for_free_cells(self):
        grid, observer, frame = self.grid(), Observation(), self.frame()
        frame = replace(frame, entity_rgb=frame.rgb.copy(), rgb=np.zeros_like(frame.rgb))
        evidence = observer.update(frame, grid=grid)
        self.assertTrue(np.all(evidence.cells == 0))
        frame.points[:] = np.nan
        evidence = observer.update(frame, reference_plane=Plane(np.zeros(3), np.array([0., 0., 1.])), grid=grid)
        self.assertTrue(np.all(evidence.cells == -1))
        self.assertTrue(np.all(grid.states == -1))

    def grid(self, width=0.024, height=0.024):
        vertices = np.array([[-width/2, -height/2, 0.], [width/2, -height/2, 0.],
                             [width/2, height/2, 0.], [-width/2, height/2, 0.]])
        return PlaneGrid(vertices, [0., 0., 1.])

    def frame(self):
        camera = np.array([0., 0., 0.1])
        points = depth_to_points(np.full((101, 101), 0.1), camera, np.eye(3), 90)
        return camera_frame(points, np.zeros((101, 101), bool), camera,
                            camera_rotation=np.eye(3), fovy=90)

    def test_clipped_rotated_cells_preserve_platform_area(self):
        vertices = np.array([[0., 0., 0.], [0.0235, 0., 0.],
                             [0.0235, 0.0273, 0.], [0., 0.0273, 0.]])
        yaw, tilt = 0.37, 0.08
        rz = np.array([[np.cos(yaw), -np.sin(yaw), 0.],
                       [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
        rx = np.array([[1., 0., 0.], [0., np.cos(tilt), -np.sin(tilt)],
                       [0., np.sin(tilt), np.cos(tilt)]])
        rotation = rz @ rx
        grid = PlaneGrid(vertices @ rotation.T + [0.2, -0.1, 0.05], rotation[:, 2])
        self.assertEqual(grid.resolution, 0.002)
        self.assertAlmostEqual(float(grid.areas.sum()), 0.0235 * 0.0273, places=12)
        self.assertTrue(np.all(grid.areas > 0))
        self.assertTrue(np.all(grid.areas <= 0.002**2 + 1e-14))
        vertices_on_plane = vertices @ rotation.T + [0.2, -0.1, 0.05]
        self.assertTrue(np.all(grid.locate(vertices_on_plane) >= 0))
        self.assertEqual(len(grid.states), len(grid.centers))
        self.assertTrue(np.all(grid.states == -1))
        np.testing.assert_array_equal(grid.locate(grid.centers), np.arange(len(grid.states)))
        self.assertEqual(int(grid.locate(np.array([[10., 10., 10.]]))[0]), -1)

    def test_coverage_uses_area_of_partial_cells(self):
        grid = self.grid(0.0235, 0.0273)
        grid.states[:] = -1
        smallest = int(np.argmin(grid.areas))
        grid.states[smallest] = 0
        expected = float(grid.areas[smallest] / grid.areas.sum())
        self.assertAlmostEqual(grid.coverage, expected, places=14)
        self.assertNotAlmostEqual(grid.coverage, 1 / len(grid.states), places=8)

    def test_visible_platform_confirms_full_cells(self):
        grid, observer = self.grid(), Observation()
        observer.update(self.frame(), grid=grid)
        states = observer.grid_evidence(grid, ())
        self.assertTrue(np.all(states == 0), np.unique(states, return_counts=True))
        self.assertTrue(np.all(grid.states == -1), '观察层不能直接改变规划信念')
        observer.release()

    def test_single_visible_point_cannot_confirm_an_entire_cell(self):
        grid, observer, frame = self.grid(), Observation(), self.frame()
        frame.points[:] = np.nan
        frame.points[50, 50] = [0., 0., 0.]
        observer.update(frame, grid=grid)
        self.assertTrue(np.all(observer.grid_evidence(grid, ()) == -1))
        observer.release()

    def test_missing_depth_and_wrong_platform_color_leave_unknown(self):
        grid, observer = self.grid(), Observation()
        for missing in ('depth', 'color', 'height'):
            with self.subTest(missing=missing):
                frame = self.frame()
                if missing == 'depth':
                    frame.points[49:53, 49:53] = np.nan
                elif missing == 'color':
                    frame.rgb[49:53, 49:53] = [20, 110, 220]
                else:
                    frame.points[49:53, 49:53, 2] = 0.01
                observer.update(frame, grid=grid)
                evidence = observer.grid_evidence(grid, ())
                self.assertGreater(np.count_nonzero(evidence == -1), 0)
                self.assertGreater(np.count_nonzero(evidence == 0), 0)
        observer.release()

    def test_ambiguous_or_unassociated_visible_entity_stays_unknown(self):
        grid, observer, frame = self.grid(), Observation(), self.frame()
        frame.points[50, 50] = [0., 0., 0.03]
        frame.rgb[50, 50] = [20, 110, 220]
        seen = obstacle([-0.001, -0.001, 0.029], [0.001, 0.001, 0.031], color=(0., 0.45, 1.))
        observer.update(frame)
        index = int(grid.locate(np.array([[0., 0., 0.]]))[0])
        self.assertGreaterEqual(index, 0)
        self.assertEqual(observer.grid_evidence(grid, (seen,))[index], 1)
        self.assertEqual(observer.grid_evidence(grid, (seen, seen))[index], -1)
        self.assertEqual(observer.grid_evidence(grid, ())[index], -1)
        observer.release()
        self.assertTrue(np.all(observer.grid_evidence(grid, (seen,)) == -1))

    def test_missing_extrinsics_and_backward_camera_cannot_confirm_grid(self):
        grid, observer = self.grid(), Observation()
        for rotation in (None, np.diag([1., -1., -1.])):
            frame = self.frame()
            frame = replace(frame, camera_rotation=rotation)
            observer.update(frame)
            self.assertTrue(np.all(observer.grid_evidence(grid, ()) == -1))
        observer.release()

    def test_occupied_cells_use_visible_points_instead_of_filling_bounding_box(self):
        grid, observer, frame = self.grid(), Observation(), self.frame()
        depth = np.full((101, 101), 0.1)
        depth[47:54, 47:54] = 0.07
        frame = replace(frame, points=depth_to_points(depth, frame.camera_position, np.eye(3), 90))
        frame.rgb[47:54, 47:54] = [20, 110, 220]
        seen = obstacle([-0.02, -0.02, 0.], [0.02, 0.02, 0.04], color=(20/220, 110/220, 1.))
        observer.update(frame)
        states = observer.grid_evidence(grid, (seen,))
        occupied = states > 0
        self.assertGreater(np.count_nonzero(occupied), 0)
        self.assertGreater(np.count_nonzero(states == 0), 0)
        self.assertLess(np.count_nonzero(occupied), len(states) // 2)
        projected = frame.points[47:54, 47:54].reshape(-1, 3).copy()
        projected[:, 2] = 0.
        observed_indices = grid.locate(projected)
        self.assertTrue(set(np.flatnonzero(occupied)).issubset(set(observed_indices)))
        observer.release()


class SurfaceBeliefTests(unittest.TestCase):
    def closed_scan(self, config=ScanConfig(), *, timestamp=0.):
        vertices = np.array([[0., 0., 0.], [0.06, 0., 0.],
                             [0.06, 0.08, 0.], [0., 0.08, 0.]])
        edges = [edge(a, b) for a, b in zip(vertices, np.roll(vertices, -1, axis=0))]
        scan = boundary_scan(config)
        for i, seen in enumerate(edges):
            scan.update(replace(observation([seen], vertices[i] + seen.inward * 0.02 + [0., 0., 0.1]),
                                timestamp=timestamp))
        decision = scan.update(replace(observation([edges[0]], vertices[0] + edges[0].inward * 0.02 + [0., 0., 0.1]),
                                       timestamp=timestamp))
        self.assertEqual(decision.status, 'survey')
        return scan

    def surface_observation(self, cells=None, obstacles=(), *, timestamp=0.):
        return replace(observation(camera=(0.03, 0.04, 0.1)), cells=cells, obstacles=obstacles,
                       camera_rotation=np.eye(3), fovy=90, image_shape=(101, 101), timestamp=timestamp)

    def test_boundary_closure_starts_unknown_grid_without_completing_task(self):
        scan = self.closed_scan()
        self.assertTrue(scan.boundary_complete)
        self.assertFalse(scan.complete)
        self.assertEqual(scan.phase, 'surface')
        self.assertTrue(np.all(scan.grid.states == -1))
        self.assertEqual(scan.grid.coverage, 0.)
        self.assertEqual(scan.surface_started_at, 0.)
        self.assertEqual(scan.last_grid_gain_at, 0.)
        self.assertIsNone(scan.coverage_90_at)
        self.assertEqual(scan.surface_exit_reason, '')

    def test_closed_edges_with_depth_noise_use_the_observed_support_plane(self):
        vertices = np.array([[0., 0., 0.], [0.06, 0., 0.],
                             [0.06, 0.08, 0.], [0., 0.08, 0.]])
        edges = [replace(edge(a, b), anchor=(a+b)/2 + [0., 0., noise])
                 for a, b, noise in zip(vertices, np.roll(vertices, -1, axis=0),
                                         (0.0003, -0.0002, 0.0001, -0.0003))]
        scan = boundary_scan()
        for i, seen in enumerate(edges):
            scan.update(observation([seen], vertices[i] + seen.inward*0.02 + [0., 0., 0.1]))
        decision = scan.update(observation([edges[0]], vertices[0] + edges[0].inward*0.02 + [0., 0., 0.1]))
        self.assertEqual(decision.status, 'survey')
        self.assertTrue(scan.boundary_complete)
        self.assertTrue(np.all(scan.grid.states == -1))
        self.assertAlmostEqual(float(scan.grid.areas.sum()), 0.06*0.08, places=12)
        np.testing.assert_allclose((scan.grid.centers-scan.plane.origin) @ scan.plane.normal, 0., atol=1e-12)

    def test_surface_no_information_views_use_seconds_instead_of_stall_limit(self):
        scan = self.closed_scan(replace(ScanConfig(), max_stalled=2))
        for index in range(3):
            candidate = ViewCandidate(f'view-{index}', 'local', np.zeros(6),
                                      np.array([0.03, 0.04, 0.1]), np.eye(3))
            frame = self.surface_observation(timestamp=float(index))
            self.assertEqual(scan.select_view([candidate], frame, MotionResult('clear', frame.camera_position)).status, 'move')
            for offset in (0.1, 0.2):
                scan.update(replace(frame, timestamp=index + offset), MotionResult('moving', candidate.camera_position))
                self.assertEqual(scan.stalled, index)
            decision = scan.update(replace(frame, timestamp=index + 0.3), MotionResult('reached', candidate.camera_position))
        self.assertEqual(decision.status, 'survey')
        self.assertFalse(scan.complete)
        self.assertEqual(scan.stalled, 3)
        self.assertEqual(scan.surface_exit_reason, '')
        self.assertEqual(scan.grid.coverage, 0.)

    def test_surface_frame_count_is_audit_only_and_total_count_is_accurate(self):
        scan = self.closed_scan(replace(ScanConfig(), max_frames=8))
        boundary = scan.boundary_frames
        surface = scan.surface_frames
        cells = np.full(len(scan.grid.states), -1, np.int32)
        for index in range(9):
            cells[index] = 0
            frame = self.surface_observation(cells.copy(), timestamp=(index + 1) * 0.1)
            decision = scan.update(frame, MotionResult('moving', frame.camera_position))
            self.assertEqual(decision.status, 'survey')
        self.assertEqual(scan.boundary_frames, boundary)
        self.assertEqual(scan.surface_frames, surface + 9)
        self.assertEqual(scan.frames, boundary + surface + 9)
        self.assertFalse(scan.complete)
        self.assertGreater(scan.grid.coverage, 0.)
        self.assertEqual(scan.last_grid_gain_at, 0.9)

    def test_grid_evidence_accumulates_without_keeping_frames_or_counting_twice(self):
        scan = self.closed_scan()
        evidence = np.full(len(scan.grid.states), -1, np.int32)
        evidence[:len(evidence)//3] = 0
        scan._used_view_keys.add('folded_already_observed')
        before = scan.frames
        gain = scan.apply_grid(evidence, timestamp=2.)
        self.assertGreater(gain, 0)
        coverage = scan.grid.coverage
        self.assertEqual(scan.frames, before)
        self.assertEqual(scan.last_grid_gain_at, 2.)
        self.assertIn('folded_already_observed', scan._used_view_keys, '新增格不能重新开放已观察视角')
        self.assertEqual(scan.apply_grid(evidence, timestamp=5.), 0)
        scan.apply_grid(np.full_like(evidence, -1), timestamp=7.)
        self.assertEqual(scan.grid.coverage, coverage)
        self.assertEqual(scan.last_grid_gain_at, 2.)

    def test_reordered_object_observations_keep_stable_occupied_labels(self):
        scan = self.closed_scan()
        blue = obstacle([0.005, 0.005, 0.], [0.015, 0.015, 0.02])
        orange = obstacle([0.035, 0.045, 0.], [0.045, 0.055, 0.02], color=(1., 0.3, 0.))
        cells = np.full(len(scan.grid.states), -1, np.int32)
        cells[0], cells[1] = 1, 2
        scan.update(self.surface_observation(cells, (blue, orange), timestamp=2.))
        first_ids = scan.grid.states[:2].copy()
        self.assertEqual(len(set(first_ids)), 2)
        cells[0], cells[1] = 2, 1
        scan.update(self.surface_observation(cells, (orange, blue), timestamp=7.))
        np.testing.assert_array_equal(scan.grid.states[:2], first_ids)
        self.assertEqual(scan.last_grid_gain_at, 2., '已知占用标签重排不能重启无新增计时')
        cells[0] = 0
        scan.update(self.surface_observation(cells, (orange, blue), timestamp=8.))
        self.assertEqual(scan.grid.states[0], 0, '新完整台面证据应替换旧占用')
        self.assertEqual(scan.last_grid_gain_at, 2., '已知占用改为空闲不增加已知面积')
        cells[2] = 1
        scan.update(self.surface_observation(cells, (orange, blue), timestamp=9.))
        self.assertEqual(scan.last_grid_gain_at, 9., '未知格成为实测占用同样增加已知面积')

    def test_actual_90_percent_opens_ten_second_window_before_safe_completion(self):
        scan = self.closed_scan()
        cells = np.full(len(scan.grid.states), -1, np.int32)
        cells[:int(len(cells)*0.89)] = 0
        decision = scan.update(self.surface_observation(cells))
        self.assertNotEqual(decision.status, 'complete')
        self.assertFalse(scan.complete)
        self.assertIsNone(scan.coverage_90_at)
        self.assertEqual(scan.select_view((), self.surface_observation(cells),
                                        MotionResult('clear', np.array([0.03, 0.04, 0.1]))).status, 'observe')
        cells[:int(np.ceil(len(cells)*0.9))] = 0
        frame = self.surface_observation(cells, timestamp=1.)
        decision = scan.update(frame)
        self.assertEqual(decision.status, 'survey')
        self.assertFalse(scan.complete)
        self.assertEqual(scan.coverage_90_at, 1.)
        self.assertGreaterEqual(scan.grid.coverage + 1e-12, 0.9)
        self.assertIn('coverage_reached', scan.events)
        self.assertEqual(scan.surface_exit_reason, '')
        early = replace(frame, timestamp=10.9)
        scan.update(early)
        self.assertEqual(scan.select_view((), early, MotionResult('clear', early.camera_position)).status, 'observe')
        self.assertFalse(scan.complete)
        due = replace(frame, timestamp=11.)
        self.assertEqual(scan.update(due).status, 'survey')
        self.assertFalse(scan.complete, '时间条件满足后仍需要当前位置安全确认')
        self.assertEqual(scan.surface_exit_reason, 'surface_extra_time_elapsed')
        decision = scan.select_view((), due, MotionResult('clear', due.camera_position))
        self.assertEqual(decision.status, 'complete')
        self.assertEqual(scan.phase, 'next')
        self.assertIsNone(decision.joint_goal)
        self.assertEqual(scan.events.count('coverage_reached'), 1)
        self.assertIn('surface_extra_time_elapsed', scan.events)
        self.assertNotIn('observation_views_exhausted', scan.events)

    def test_disabled_extra_window_observes_past_ten_seconds_and_requires_safe_idle_handoff(self):
        config = replace(ScanConfig(), surface_extra_seconds=None, surface_no_gain_seconds=15.)
        for fraction in (0.89, 0.91, 0.98):
            with self.subTest(fraction=fraction):
                scan = self.closed_scan(config)
                cells = np.full(len(scan.grid.states), -1, np.int32)
                cells[:int(np.ceil(len(cells) * fraction))] = 0
                frame = self.surface_observation(cells, timestamp=1.)
                scan.update(frame)
                before = scan.grid.states.copy()
                for stamp in (11., 15.9):
                    early = replace(frame, timestamp=stamp)
                    scan.update(early, MotionResult('observing', early.camera_position))
                    decision = scan.select_view((), early, MotionResult('clear', early.camera_position))
                    self.assertEqual(decision.status, 'observe')
                    self.assertEqual(scan.surface_exit_reason, '')
                    self.assertFalse(scan.complete)
                due = replace(frame, timestamp=16.)
                scan.update(due, MotionResult('observing', due.camera_position))
                self.assertEqual(scan.surface_exit_reason, 'surface_idle_timeout')
                self.assertFalse(scan.complete)
                for status in (None, 'unknown', 'blocked'):
                    receipt = None if status is None else MotionResult(status, due.camera_position)
                    self.assertNotEqual(scan.select_view((), due, receipt).status, 'complete')
                self.assertEqual(scan.select_view((), due, MotionResult('clear', due.camera_position)).status,
                                 'complete')
                np.testing.assert_array_equal(scan.grid.states, before)
                self.assertNotIn('surface_extra_time_elapsed', scan.events)

    def test_disabled_extra_window_new_cell_resets_fifteen_second_timer_and_retains_99_exit(self):
        config = replace(ScanConfig(), surface_extra_seconds=None, surface_no_gain_seconds=15.)
        scan, frame = self.partial_scan(config)
        cells = frame.cells.copy()
        cells[-1] = 0
        gained = replace(frame, cells=cells, timestamp=14.)
        scan.update(gained)
        self.assertEqual(scan.last_grid_gain_at, 14.)
        early = replace(gained, timestamp=28.9)
        scan.update(early)
        self.assertEqual(scan.select_view((), early, MotionResult('clear', early.camera_position)).status,
                         'observe')
        due = replace(gained, timestamp=29.)
        scan.update(due)
        self.assertEqual(scan.surface_exit_reason, 'surface_idle_timeout')
        before = scan.grid.states.copy()
        self.assertEqual(scan.select_view((), due, MotionResult('clear', due.camera_position)).status,
                         'complete')
        np.testing.assert_array_equal(scan.grid.states, before)
        high = self.closed_scan(config)
        known = np.full(len(high.grid.states), -1, np.int32)
        known[:int(np.ceil(len(known) * 0.99))] = 0
        reached = self.surface_observation(known, timestamp=2.)
        high.update(reached, MotionResult('moving', reached.camera_position))
        self.assertEqual(high.surface_exit_reason, 'coverage_99_reached')
        self.assertFalse(high.complete)
        self.assertEqual(high.select_view((), reached, MotionResult('clear', reached.camera_position)).status,
                         'complete')
        self.assertNotIn('surface_extra_time_elapsed', high.events)

    def partial_scan(self, config=ScanConfig(), *, timestamp=0.):
        scan = self.closed_scan(config, timestamp=timestamp)
        actor = obstacle([0.005, 0.005, 0.], [0.015, 0.015, 0.02])
        cells = np.full(len(scan.grid.states), -1, np.int32)
        cells[:len(cells)//3] = 0
        cells[0] = 1
        frame = self.surface_observation(cells, (actor,), timestamp=timestamp)
        scan.update(frame)
        return scan, frame

    def test_empty_candidate_pool_observes_until_idle_timeout_without_inventing_coverage(self):
        scan, frame = self.partial_scan()
        before = scan.grid.states.copy()
        coverage = scan.coverage
        decision = scan.select_view((), frame, MotionResult('clear', frame.camera_position))
        self.assertEqual(decision.status, 'observe')
        self.assertFalse(scan.complete)
        early = replace(frame, timestamp=19.9)
        self.assertEqual(scan.update(early, MotionResult('observing', early.camera_position)).status, 'observe')
        self.assertEqual(scan.select_view((), early, MotionResult('clear', early.camera_position)).status, 'observe')
        self.assertEqual(scan.surface_exit_reason, '')
        due = replace(frame, timestamp=20.)
        self.assertEqual(scan.update(due, MotionResult('observing', due.camera_position)).status, 'survey')
        self.assertFalse(scan.complete)
        self.assertEqual(scan.surface_exit_reason, 'surface_idle_timeout')
        frames = scan.frames
        decision = scan.select_view((), due, MotionResult('clear', due.camera_position))
        self.assertEqual(decision.status, 'complete')
        self.assertTrue(scan.boundary_complete)
        self.assertTrue(scan.complete)
        self.assertEqual(scan.phase, 'next')
        self.assertIsNone(decision.joint_goal)
        np.testing.assert_array_equal(scan.grid.states, before)
        self.assertGreater(np.count_nonzero(scan.grid.states == -1), 0)
        self.assertEqual(scan.coverage, coverage)
        self.assertLess(scan.coverage, 0.9)
        self.assertEqual(scan.frames, frames)
        self.assertIn('surface_idle_timeout', scan.events)
        self.assertNotIn('observation_views_exhausted', scan.events)
        self.assertNotIn('coverage_reached', scan.events)
        scan.select_view((), due, MotionResult('clear', due.camera_position))
        self.assertEqual(scan.events.count('surface_idle_timeout'), 1)

    def test_each_surface_exit_requires_fresh_current_pose_safety(self):
        for exit_reason in ('coverage_99_reached', 'surface_extra_time_elapsed', 'surface_idle_timeout'):
            for status in (None, 'unknown', 'blocked', 'collision', 'unreachable'):
                with self.subTest(exit_reason=exit_reason, status=status):
                    scan, frame = self.partial_scan()
                    if exit_reason != 'surface_idle_timeout':
                        cells = frame.cells.copy()
                        fraction = 0.99 if exit_reason == 'coverage_99_reached' else 0.9
                        cells[:int(np.ceil(len(cells) * fraction))] = 0
                        frame = replace(frame, cells=cells)
                        scan.update(frame)
                    due = replace(frame, timestamp=10. if exit_reason == 'surface_extra_time_elapsed' else
                                  20. if exit_reason == 'surface_idle_timeout' else 0.)
                    scan.update(due)
                    self.assertEqual(scan.surface_exit_reason, exit_reason)
                    before = scan.grid.states.copy()
                    receipt = None if status is None else MotionResult(status, due.camera_position)
                    decision = scan.select_view((), due, receipt)
                    self.assertNotEqual(decision.status, 'complete')
                    self.assertFalse(scan.complete)
                    self.assertEqual(scan.phase, 'surface')
                    np.testing.assert_array_equal(scan.grid.states, before)
                    self.assertNotIn(exit_reason, scan.events, '计时就绪不是安全交接成功')
                    self.assertNotIn('observation_views_exhausted', scan.events)

    def test_pending_exit_during_motion_requests_stop_and_unknown_start_requires_retreat(self):
        for status in ('moving', 'unknown'):
            with self.subTest(status=status):
                scan, frame = self.partial_scan()
                view = view_candidate('active', [0.03, 0.04, 0.1], [0.03, 0.04, 0.], kind='local')
                scan.select_view((view,), frame, MotionResult('clear', frame.camera_position))
                self.assertIsNotNone(scan.active_view)
                due = replace(frame, timestamp=20.)
                motion = MotionResult(status, due.camera_position, start_conflict=status == 'unknown')
                decision = scan.update(due, motion)
                self.assertEqual(decision.status, 'retreat' if status == 'unknown' else 'survey')
                self.assertIsNone(decision.joint_goal)
                self.assertIsNone(scan.active_view)
                self.assertFalse(scan.complete)
                self.assertNotIn('surface_idle_timeout', scan.events)

    def test_99_percent_ends_window_early_only_after_safe_confirmation(self):
        scan = self.closed_scan()
        cells = np.full(len(scan.grid.states), -1, np.int32)
        cells[:int(np.ceil(len(cells) * 0.99))] = 0
        frame = self.surface_observation(cells, timestamp=2.)
        decision = scan.update(frame, MotionResult('moving', frame.camera_position))
        self.assertEqual(decision.status, 'survey')
        self.assertFalse(scan.complete)
        self.assertEqual(scan.coverage_90_at, 2.)
        self.assertEqual(scan.surface_exit_reason, 'coverage_99_reached')
        self.assertNotIn('coverage_99_reached', scan.events)
        decision = scan.select_view((), frame, MotionResult('clear', frame.camera_position))
        self.assertEqual(decision.status, 'complete')
        self.assertIsNone(decision.joint_goal)
        self.assertGreaterEqual(scan.coverage + 1e-12, 0.99)
        self.assertIn('coverage_99_reached', scan.events)
        self.assertNotIn('surface_extra_time_elapsed', scan.events)

    def test_idle_timeout_can_handoff_unknown_grid_without_fabricating_evidence(self):
        for confirmed in (False, True):
            with self.subTest(confirmed=confirmed):
                scan = self.closed_scan()
                cells = np.full(len(scan.grid.states), -1, np.int32)
                if confirmed:
                    cells[0] = 0
                frame = self.surface_observation(cells)
                scan.update(frame)
                early = replace(frame, timestamp=19.9)
                scan.update(early)
                self.assertEqual(scan.select_view((), early, MotionResult('clear', early.camera_position)).status, 'observe')
                due = replace(frame, timestamp=20.)
                scan.update(due)
                before = scan.grid.states.copy()
                decision = scan.select_view((), due, MotionResult('clear', due.camera_position))
                self.assertEqual(decision.status, 'complete')
                self.assertEqual(scan.surface_exit_reason, 'surface_idle_timeout')
                np.testing.assert_array_equal(scan.grid.states, before)
                self.assertGreater(np.count_nonzero(scan.grid.states < 0), 0)
                self.assertEqual(bool(scan.obstacles), False)

    def test_new_grid_cell_restarts_idle_timer_and_cached_evidence_uses_closure_time(self):
        scan, frame = self.partial_scan()
        fresh = frame.cells.copy()
        fresh[-1] = 0
        gained = replace(frame, cells=fresh, timestamp=19.)
        self.assertEqual(scan.update(gained, MotionResult('observing', gained.camera_position)).status, 'survey')
        self.assertEqual(scan.last_grid_gain_at, 19.)
        self.assertEqual(scan.surface_exit_reason, '')
        early = replace(gained, timestamp=38.9)
        self.assertEqual(scan.update(early, MotionResult('observing', early.camera_position)).status, 'observe')
        self.assertEqual(scan.select_view((), early, MotionResult('clear', early.camera_position)).status, 'observe')
        self.assertEqual(scan.last_grid_gain_at, 19.)
        due = replace(gained, timestamp=39.)
        scan.update(due)
        self.assertEqual(scan.surface_exit_reason, 'surface_idle_timeout')
        cached = self.closed_scan(timestamp=40.)
        cells = np.full(len(cached.grid.states), -1, np.int32)
        cells[:int(np.ceil(len(cells) * 0.9))] = 0
        cached.apply_grid(cells)
        self.assertEqual(cached.surface_started_at, 40.)
        self.assertEqual(cached.coverage_90_at, 40.)
        self.assertEqual(cached.last_grid_gain_at, 40.)
        self.assertEqual(cached.surface_exit_reason, '')
        self.assertFalse(cached.complete)
        cached.apply_grid(cells, timestamp=5.)
        self.assertEqual(cached.coverage_90_at, 40., '旧缓存时间不能回拨继续观察窗口')
        self.assertEqual(cached.last_grid_gain_at, 40.)

    def test_prediction_never_confirms_cells_and_uses_actual_camera_orientation(self):
        scan = self.closed_scan()
        good = ViewCandidate('down', 'local', np.zeros(6), np.array([0.03, 0.04, 0.1]), np.eye(3))
        away = ViewCandidate('away', 'local', np.zeros(6), good.camera_position.copy(), np.diag([1., -1., -1.]))
        frame = self.surface_observation()
        decision = scan.select_view([away, good], frame, MotionResult('clear', frame.camera_position))
        self.assertEqual(decision.view_key, 'down')
        self.assertTrue(np.all(scan.grid.states == -1))
        self.assertFalse(scan.complete)

    def test_first_safe_useful_folded_view_has_priority(self):
        scan = self.closed_scan()
        local = ViewCandidate('local', 'local', np.zeros(6), np.array([0.03, 0.04, 0.1]), np.eye(3))
        folded = ViewCandidate('folded', 'folded', np.ones(6)*0.1, np.array([0.03, -0.06, 0.1]), np.eye(3))
        frame = self.surface_observation()
        decision = scan.select_view([local, folded], frame, MotionResult('clear', frame.camera_position))
        self.assertEqual(decision.view_key, 'folded')
        np.testing.assert_array_equal(decision.joint_goal, folded.joints)

    def test_in_motion_frames_hold_selected_pose_without_spending_stall_budget(self):
        scan = self.closed_scan()
        candidate = ViewCandidate('folded', 'folded', np.zeros(6), np.array([0.03, 0.04, 0.1]), np.eye(3))
        frame = self.surface_observation()
        scan.select_view([candidate], frame, MotionResult('clear', frame.camera_position))
        for _ in range(12):
            decision = scan.update(self.surface_observation(), MotionResult('moving', np.array([0.03, 0.04, 0.1])))
            self.assertEqual(decision.view_key, candidate.key)
            np.testing.assert_array_equal(decision.joint_goal, candidate.joints)
        self.assertEqual(scan.stalled, 0)


class FailedViewRetryTests(unittest.TestCase):
    """失败只在相关执行证据变化后重试；选择不能代替新鲜路线预检。"""

    def attempted_view(self, *, phase='surface', status='blocked', missing_start=False, missing_stop=False):
        first = replace(obstacle([0.005, 0.005, 0.], [0.015, 0.015, 0.02],
                                 possible_low=[-0.01, 0.002, 0.], possible_high=[0.03, 0.02, 0.05]),
                        height_known=False)
        other = obstacle([0.035, 0.045, 0.], [0.045, 0.055, 0.02], color=(1., 0.3, 0.))
        if phase == 'surface':
            fixture = SurfaceBeliefTests()
            scan = fixture.closed_scan()
            cells = np.full(len(scan.grid.states), -1, np.int32)
            cells[0], cells[1] = 1, 2
            frame = fixture.surface_observation(cells, (first, other))
            scan.update(frame)
            view = view_candidate('retry-view', [0.03, 0.04, 0.1], [0.03, 0.04, 0.], kind='local')
        else:
            scan, frame = BoundaryViewTests().setup_scan(max_stalled=8, obstacles=(first, other))
            view = view_candidate('retry-view', [0.28, 0.04, 0.18], [0.32, 0., 0.])
        goal, start, stop = np.zeros(6), np.zeros(6), np.zeros(6)
        goal[0], stop[0] = 0.4, 0.1
        view = replace(view, joints=goal)
        if status == 'reached':
            stop = goal.copy()
        receipt = MotionResult('clear', frame.camera_position, joints=None if missing_start else start)
        selected = scan.select_view((view,), frame, receipt)
        self.assertEqual(selected.status, 'move', selected.reason)
        identifier = int(scan.frame_obstacle_ids[0])
        finished = replace(frame, timestamp=frame.timestamp + 0.1)
        scan.update(finished, MotionResult(status, finished.camera_position, obstacle_id=identifier,
                                          joints=None if missing_stop else stop))
        self.assertIsNone(scan.active_view)
        return scan, finished, view, start, stop

    def choose_again(self, scan, frame, view, joints, *, status='clear', start_conflict=False, candidates=None):
        receipt = MotionResult(status, frame.camera_position, start_conflict=start_conflict, joints=joints)
        return scan.select_view((view,) if candidates is None else candidates, frame, receipt)

    def test_failed_view_requires_pose_far_from_both_attempt_start_and_stopped_endpoint(self):
        positions = ((0., False), (0.025, False), (0.1, False), (0.125, False),
                     (0.125001, True), (0.06, True), (-0.03, True))
        for status in ('blocked', 'unknown', 'unreachable', 'interrupted'):
            for pan, eligible in positions:
                with self.subTest(status=status, pan=pan):
                    scan, frame, view, _, _ = self.attempted_view(status=status)
                    current = np.zeros(6)
                    current[0] = pan
                    retries = scan.retry_views(MotionResult('clear', frame.camera_position, joints=current))
                    self.assertEqual(bool(retries), eligible, '仅合格失败记录应返回原关节目标用于预检')
                    if eligible:
                        self.assertEqual(len(retries), 1)
                        self.assertEqual(retries[0].key, view.key)
                        self.assertEqual(retries[0].kind, view.kind)
                        np.testing.assert_array_equal(retries[0].joints, view.joints)
                    decision = self.choose_again(scan, frame, view, current)
                    self.assertEqual(decision.status == 'move', eligible, decision.reason)
                    if eligible:
                        np.testing.assert_array_equal(decision.joint_goal, view.joints)
                    else:
                        self.assertIsNone(scan.active_view, '失败路段起点/终点间往返不能重开同视角')
        scan, frame, view, _, _ = self.attempted_view(phase='boundary')
        current = np.zeros(6)
        current[0] = 0.2
        self.assertEqual(scan.retry_views(MotionResult('clear', frame.camera_position, joints=current)), ())
        self.assertNotEqual(self.choose_again(scan, frame, view, current).status, 'move',
                            '边缘阶段失败处理保持原行为，本次不增加重试')

    def test_only_related_obstacle_geometry_or_height_change_reopens_failure(self):
        for field in ('minimum', 'maximum', 'possible_minimum', 'possible_maximum', 'height_known'):
            with self.subTest(field=field):
                scan, frame, view, _, stop = self.attempted_view()
                actor = frame.obstacles[0]
                if field == 'height_known':
                    actor = replace(actor, height_known=True)
                else:
                    value = getattr(actor, field).copy()
                    value[0] += (0.004 if field == 'possible_minimum' else
                                 -0.004 if field == 'possible_maximum' else
                                 -0.004 if field == 'minimum' else 0.004)
                    actor = replace(actor, **{field: value})
                updated = replace(frame, timestamp=1., obstacles=(actor, frame.obstacles[1]))
                identifier = int(scan.frame_obstacle_ids[0])
                scan.update(updated, MotionResult('observing', updated.camera_position, joints=stop.copy()))
                self.assertEqual(int(scan.frame_obstacle_ids[0]), identifier)
                retries = scan.retry_views(MotionResult('clear', updated.camera_position, joints=stop.copy()))
                self.assertEqual(len(retries), 1)
                np.testing.assert_array_equal(retries[0].joints, view.joints)
                decision = self.choose_again(scan, updated, view, stop.copy())
                self.assertEqual(decision.status, 'move', decision.reason)
        for amount in (0.002, 0.003):
            with self.subTest(subthreshold_geometry=amount):
                scan, frame, view, _, stop = self.attempted_view()
                actor = frame.obstacles[0]
                high = actor.possible_maximum.copy()
                high[0] -= amount
                self.assertLessEqual(float(actor.possible_maximum[0] - high[0]), 0.003)
                updated = replace(frame, timestamp=1., obstacles=(replace(actor, possible_maximum=high), frame.obstacles[1]))
                scan.update(updated, MotionResult('observing', updated.camera_position, joints=stop.copy()))
                self.assertNotEqual(self.choose_again(scan, updated, view, stop.copy()).status, 'move')
                self.assertEqual(scan.retry_views(MotionResult('clear', updated.camera_position, joints=stop.copy())), ())
        scan, frame, view, _, stop = self.attempted_view()
        actor = frame.obstacles[0]
        for amount, eligible in ((0.002, False), (0.004, True)):
            low = actor.minimum.copy()
            low[0] -= amount
            updated = replace(frame, timestamp=2. if eligible else 1., obstacles=(replace(actor, minimum=low), frame.obstacles[1]))
            ready = scan.update(updated, MotionResult('observing', updated.camera_position, joints=stop.copy()))
            self.assertEqual(ready.status, 'survey' if eligible else 'observe',
                             '每帧仅2mm，但累计相对失败快照4mm时必须请求重新预检')
            decision = self.choose_again(scan, updated, view, stop.copy())
            self.assertEqual(decision.status == 'move', eligible, '累计变化必须相对失败快照比较')
        scan, frame, view, _, stop = self.attempted_view()
        actor = frame.obstacles[0]
        for timestamp, amount, expected in ((1., 0.004, 'survey'), (2., 0.006, 'observe'),
                                            (3., 0.008, 'survey')):
            low = actor.minimum.copy()
            low[0] -= amount
            updated = replace(frame, timestamp=timestamp,
                              obstacles=(replace(actor, minimum=low), frame.obstacles[1]))
            self.assertEqual(scan.update(updated, MotionResult('observing', updated.camera_position,
                                                               joints=stop.copy())).status, expected,
                             '预检消费后，小变化应累计相对最近预检快照比较')
            if timestamp == 1.:
                self.assertEqual(self.choose_again(scan, updated, view, stop.copy(), candidates=()).status, 'observe')
            elif timestamp == 2.:
                self.assertNotEqual(self.choose_again(scan, updated, view, stop.copy()).status, 'move')
            else:
                self.assertEqual(self.choose_again(scan, updated, view, stop.copy()).status, 'move')

    def test_new_grid_cells_last_seen_and_other_obstacle_changes_do_not_reopen_failure(self):
        for change in ('new_grid_cell', 'last_seen', 'unrelated_obstacle'):
            with self.subTest(change=change):
                scan, frame, view, _, stop = self.attempted_view()
                updated = replace(frame, timestamp=1.)
                if change == 'new_grid_cell':
                    cells = frame.cells.copy()
                    cells[-1] = 0
                    updated = replace(updated, cells=cells)
                elif change == 'unrelated_obstacle':
                    other = frame.obstacles[1]
                    high = other.maximum.copy()
                    high[0] += 0.005
                    updated = replace(updated, obstacles=(frame.obstacles[0], replace(other, maximum=high)))
                scan.update(updated, MotionResult('observing', updated.camera_position, joints=stop.copy()))
                self.assertNotEqual(self.choose_again(scan, updated, view, stop.copy()).status, 'move')
                self.assertIsNone(scan.active_view)
                self.assertEqual(scan.obstacles[0].last_seen, 1.)
                if change == 'new_grid_cell':
                    self.assertEqual(scan.last_grid_gain_at, 1., '真实新增格重启idle计时但不能重开失败路线')

    def test_successfully_reached_views_remain_retired_after_pose_and_evidence_changes(self):
        for phase in ('boundary', 'surface'):
            with self.subTest(phase=phase):
                scan, frame, view, _, _ = self.attempted_view(phase=phase, status='reached')
                actor = frame.obstacles[0]
                high = actor.maximum.copy()
                high[0] += 0.004
                updated = replace(frame, timestamp=1.5, obstacles=(replace(actor, maximum=high, height_known=True),
                                                                  frame.obstacles[1]))
                if phase == 'surface':
                    cells = frame.cells.copy()
                    cells[-1] = 0
                    updated = replace(updated, cells=cells)
                else:
                    updated = replace(frame, timestamp=1.5)  # 边缘证据重开规则属于既有行为，本次不改。
                current = np.zeros(6)
                current[0] = 0.8
                scan.update(updated, MotionResult('observing', updated.camera_position, joints=current.copy()))
                self.assertEqual(scan.retry_views(MotionResult('clear', updated.camera_position, joints=current.copy())), (),
                                 '成功视角不得进入失败原目标预检池')
                self.assertNotEqual(self.choose_again(scan, updated, view, current).status, 'move')
                self.assertIsNone(scan.active_view)

    def test_failure_joint_snapshots_are_owned_and_missing_receipts_do_not_enable_pose_retry(self):
        for missing_start, missing_stop in ((True, False), (False, True), (True, True)):
            with self.subTest(missing_start=missing_start, missing_stop=missing_stop):
                scan, frame, view, _, _ = self.attempted_view(missing_start=missing_start, missing_stop=missing_stop)
                far = np.zeros(6)
                far[0] = 0.2
                self.assertEqual(scan.retry_views(MotionResult('clear', frame.camera_position, joints=far)), ())
                self.assertNotEqual(self.choose_again(scan, frame, view, far).status, 'move')
        for invalid in (np.full(6, np.nan), np.zeros((1, 6)), np.empty(0)):
            with self.subTest(invalid_shape=invalid.shape, finite=np.all(np.isfinite(invalid))):
                scan, frame, view, _, stop = self.attempted_view()
                frame = replace(frame, timestamp=1.,
                                obstacles=(replace(frame.obstacles[0], height_known=True), frame.obstacles[1]))
                scan.update(frame, MotionResult('observing', frame.camera_position, joints=stop))
                with self.assertRaises(ValueError):
                    scan.retry_views(MotionResult('clear', frame.camera_position, joints=invalid))
                with self.assertRaises(ValueError):
                    self.choose_again(scan, frame, view, invalid)
                self.assertIsNone(scan.active_view, '非法读数不能激活失败视角')
                far = np.zeros(6)
                far[0] = 0.2
                self.assertEqual(self.choose_again(scan, frame, view, far).status, 'move',
                                 '拒绝非法收据不能消费下一次合法预检资格')
        for size in (5, 7):
            with self.subTest(mismatched_joint_count=size):
                scan, frame, view, _, _ = self.attempted_view()
                current = np.zeros(size)
                current[0] = 0.2
                self.assertEqual(scan.retry_views(MotionResult('clear', frame.camera_position, joints=current)), ())
                self.assertNotEqual(self.choose_again(scan, frame, view, current).status, 'move')
                self.assertIsNone(scan.active_view)
        scan, frame, view, start, stop = self.attempted_view()
        original_start = start.copy()
        start[0], stop[0] = 0.3, 0.4
        self.assertNotEqual(self.choose_again(scan, frame, view, original_start).status, 'move',
                            '输入收据数组修改不能改变已保存的失败起点/终点')
        far = np.zeros(6)
        far[0] = 0.2
        self.assertNotEqual(self.choose_again(scan, frame, view, None).status, 'move')
        self.assertEqual(self.choose_again(scan, frame, view, far).status, 'move')
        scan, frame, view, _, _ = self.attempted_view()
        originals = tuple(value.copy() for value in (view.joints, view.camera_position, view.camera_rotation))
        before = (scan.frames, tuple(scan.events), scan.surface_started_at, scan.coverage_90_at, scan.last_grid_gain_at)
        receipt = MotionResult('clear', frame.camera_position, joints=far.copy())
        first = scan.retry_views(receipt)
        self.assertEqual(len(first), 1)
        for returned, original in zip((first[0].joints, first[0].camera_position, first[0].camera_rotation),
                                      (view.joints, view.camera_position, view.camera_rotation)):
            self.assertFalse(np.shares_memory(returned, original))
            returned[:] = 99.
            original[:] = -99.
        second = scan.retry_views(receipt)
        self.assertEqual(len(second), 1)
        self.assertIsNot(first[0], second[0])
        for returned, expected in zip((second[0].joints, second[0].camera_position, second[0].camera_rotation), originals):
            np.testing.assert_array_equal(returned, expected)
        self.assertEqual((scan.frames, tuple(scan.events), scan.surface_started_at, scan.coverage_90_at, scan.last_grid_gain_at), before,
                         '读取重试候选不能消费资格、追加事件或重启计时')

    def test_retry_still_requires_fresh_clear_receipt_and_checked_candidate(self):
        for status in (None, 'unknown', 'blocked', 'collision'):
            with self.subTest(status=status):
                scan, frame, view, _, _ = self.attempted_view()
                current = np.zeros(6)
                current[0] = 0.2
                receipt = None if status is None else MotionResult(status, frame.camera_position, joints=current)
                self.assertEqual(scan.retry_views(receipt), (), '缺失或非clear收据不能发布重试预检目标')
                decision = scan.select_view((view,), frame, receipt)
                self.assertNotEqual(decision.status, 'move')
                self.assertIsNone(scan.active_view)
                self.assertEqual(self.choose_again(scan, frame, view, current).status, 'move',
                                 '缺少fresh clear的调用不能消费合法重试资格')
        scan, frame, view, _, stopped = self.attempted_view()
        current = np.zeros(6)
        current[0] = 0.2
        self.assertEqual(scan.retry_views(MotionResult('clear', frame.camera_position, start_conflict=True, joints=current)), ())
        self.assertEqual(scan.retry_views(MotionResult('clear', frame.camera_position, joints=None)), ())
        before = (scan.frames, scan.surface_started_at, scan.coverage_90_at, scan.last_grid_gain_at)
        self.assertEqual(len(scan.retry_views(MotionResult('clear', frame.camera_position, joints=current))), 1)
        self.assertEqual(self.choose_again(scan, frame, view, current, candidates=()).status, 'observe')
        self.assertEqual(scan.retry_views(MotionResult('clear', frame.camera_position, joints=current)), (),
                         '无候选预检消费后不能重复发布同上下文的原目标')
        self.assertNotEqual(self.choose_again(scan, frame, view, current).status, 'move',
                            '同起点完整预检无可行候选后不能每帧重复尝试')
        self.assertNotEqual(self.choose_again(scan, frame, view, stopped.copy()).status, 'move',
                            '消费C处预检不能覆盖原实际失败端点B，避免A/B失败路段往返')
        self.assertNotEqual(self.choose_again(scan, frame, view, current).status, 'move',
                            '回到已消费预检起点C仍不能重复预检')
        self.assertEqual((scan.frames, scan.surface_started_at, scan.coverage_90_at, scan.last_grid_gain_at), before)
        stationary = replace(frame, timestamp=frame.timestamp + 0.1)
        self.assertEqual(scan.update(stationary, MotionResult('observing', stationary.camera_position,
                                                            joints=current.copy())).status, 'observe')
        current[0] = 0.3
        moved = replace(frame, timestamp=frame.timestamp + 0.2)
        self.assertEqual(scan.update(moved, MotionResult('observing', moved.camera_position,
                                                       joints=current.copy())).status, 'survey')
        self.assertEqual(len(scan.retry_views(MotionResult('clear', moved.camera_position, joints=current.copy()))), 1)
        decision = self.choose_again(scan, moved, view, current)
        self.assertEqual(decision.status, 'move')
        np.testing.assert_array_equal(decision.joint_goal, view.joints)
        self.assertEqual(scan.frames, before[0] + 2)
        self.assertEqual((scan.surface_started_at, scan.coverage_90_at, scan.last_grid_gain_at), before[1:],
                         '重新预检和选择本身不能重启10/20秒或消耗观察帧')


class PrescanTests(unittest.TestCase):
    def test_prescan_owns_fixed_colors_separately_from_real_image(self):
        fixture = GridTests()
        observer, frame = Observation(), fixture.frame()
        frame = replace(frame, entity_rgb=frame.rgb.copy(), rgb=np.zeros_like(frame.rgb))
        observer.update(frame)
        observer.remember_prescan('fixed-color', (), np.empty(0, np.int32))
        frame.entity_rgb[:] = 0
        evidence = list(observer.prescan_evidence(fixture.grid()))
        self.assertTrue(np.all(evidence[0][0] == 0))
        self.assertTrue(np.all(frame.rgb == 0))
        self.assertTrue(np.all(frame.entity_rgb == 0))
        observer.release()

    def select(self, scan):
        view = ViewCandidate(f'prescan_{scan.prescan_index:02d}', 'folded_prescan', np.zeros(6),
                             np.array([0.06, 0., 0.2]), np.eye(3))
        return scan.select_prescan_view(view)

    def test_prescan_fuses_obstacles_and_edges_without_starting_grid(self):
        scan = PlatformScan()
        seen = edge([0., 0., 0.], [0.1, 0., 0.])
        obs = replace(observation([seen]), obstacles=(obstacle([0.1, 0.1, 0.], [0.13, 0.13, 0.1]),))
        decision = scan.update(obs, MotionResult('initial', obs.camera_position))
        self.assertEqual(scan.phase, 'prescan')
        self.assertEqual(decision.scan_angles, (0., -45.))
        self.assertEqual(len(scan.obstacles), 1)
        self.assertIsNotNone(scan.plane)
        self.assertEqual(len(scan.edges), 1)
        self.assertIsNone(scan.grid)
        self.assertEqual(scan.boundary_frames, 0)
        self.assertEqual(scan.prescan_frames, 1)

    def test_only_arrived_views_advance_and_handoff_retains_partial_edges(self):
        scan = PlatformScan()
        seen = edge([0., 0., 0.], [0.1, 0., 0.])
        obs = observation([seen])
        scan.update(obs)
        for index, angles in enumerate(scan.prescan_angles):
            self.assertEqual(scan.prescan_index, index)
            decision = self.select(scan)
            np.testing.assert_array_equal(decision.joint_goal, np.zeros(6))
            for _ in range(3):
                scan.update(obs, MotionResult('moving', obs.camera_position))
                self.assertEqual(scan.prescan_index, index)
                self.assertEqual(scan.stalled, 0)
            decision = scan.update(obs, MotionResult('reached', obs.camera_position))
        self.assertEqual(decision.status, 'bootstrap')
        self.assertEqual(scan.phase, 'boundary')
        self.assertEqual(len(scan.edges), 1)
        self.assertIsNone(scan.grid)
        self.assertEqual(scan.boundary_frames, 0)
        prescan_frames = scan.prescan_frames
        scan.update(obs, MotionResult('initial', obs.camera_position))
        self.assertEqual(len(scan.edges), 1)
        scan.update(obs, MotionResult('moving', obs.camera_position))
        self.assertEqual(len(scan.edges), 1)
        scan.update(obs, MotionResult('reached', obs.camera_position))
        self.assertEqual(len(scan.edges), 1)
        self.assertEqual(scan.frames, prescan_frames + 3)
        self.assertLess(scan.events.index('first_line'), scan.events.index('prescan_completed'))
        for pitch in (-45., 0.):
            self.assertEqual({pan for pan, elevation in scan.prescan_angles if elevation == pitch},
                             set(range(-90, 91, 30)))
        self.assertEqual(scan.prescan_angles[-1], (0., -45.))
        self.assertEqual(len(scan.prescan_angles), 15)
        self.assertTrue(all(pitch <= 0 for _, pitch in scan.prescan_angles))

    def test_prescan_edges_close_only_after_all_views_and_survive_hidden_handoff(self):
        scan = PlatformScan()
        vertices = np.array([[0., 0., 0.], [.3, 0., 0.], [.3, .4, 0.], [0., .4, 0.]])
        seen = [edge(a, b) for a, b in zip(vertices, np.roll(vertices, -1, axis=0))]
        scan.update(observation([seen[0]]), MotionResult('initial', np.array([0., 0., .3])))
        self.select(scan)
        for index, item in enumerate(seen[1:], 1):
            obs = replace(observation([item]), timestamp=index * .1)
            decision = scan.update(obs, MotionResult('moving', obs.camera_position))
            self.assertEqual(decision.view_key, 'prescan_00')
            self.assertEqual(scan.prescan_index, 0)
        self.assertTrue(scan._valid_closure())
        for index in range(len(scan.prescan_angles)):
            self.assertEqual(scan.phase, 'prescan')
            self.assertIsNone(scan.grid)
            self.assertIsNone(scan.surface_started_at)
            self.select(scan)
            # 交接时边缘已不在视野内，仍须复用此前真实看到的四条边。
            obs = replace(observation(), timestamp=20. + index)
            decision = scan.update(obs, MotionResult('reached', obs.camera_position))
        self.assertEqual(decision.status, 'survey')
        self.assertEqual(scan.phase, 'surface')
        self.assertTrue(scan.boundary_complete)
        self.assertFalse(scan.boundary_bootstrap)
        np.testing.assert_allclose(scan.vertices, vertices, atol=1e-8)
        self.assertEqual([item.kind for item in scan.edges], ['segment'] * 4)
        self.assertTrue(np.all(scan.grid.states == -1), '边缘交接不能伪造台面占用证据')
        self.assertEqual(scan.surface_started_at, obs.timestamp)
        self.assertEqual(scan.last_grid_gain_at, obs.timestamp)
        self.assertEqual(scan.boundary_frames, 0)
        self.assertEqual(scan.surface_frames, 0)
        self.assertEqual(scan.frames, scan.prescan_frames)
        self.assertLess(scan.events.index('prescan_completed'), scan.events.index('surface_scan_started'))

    def test_boundary_bootstrap_keeps_seen_edges_and_rejects_blocked_motion(self):
        scan = PlatformScan()
        vertices = np.array([[0., 0., 0.], [.3, 0., 0.], [.3, .4, 0.], [0., .4, 0.]])
        seen = [edge(a, b) for a, b in zip(vertices, np.roll(vertices, -1, axis=0))]
        obs = observation([seen[0]])
        scan.update(obs)
        for _ in scan.prescan_angles:
            self.select(scan)
            scan.update(obs, MotionResult('reached', obs.camera_position))
        obs = observation([seen[1]])
        decision = scan.update(obs, MotionResult('moving', obs.camera_position))
        self.assertEqual(decision.status, 'bootstrap')
        self.assertEqual(len(scan.edges), 2)
        self.assertIsNone(scan.grid)
        decision = scan.update(observation([seen[2]]), MotionResult('blocked', obs.camera_position, '路线受阻'))
        self.assertEqual(decision.status, 'incomplete')
        self.assertEqual(len(scan.edges), 3)
        self.assertIsNone(scan.grid)

    def test_rejected_view_cannot_count_as_scanned_and_requests_safe_retreat(self):
        scan = PlatformScan(replace(ScanConfig(), max_stalled=2))
        obs = observation()
        scan.update(obs)
        self.select(scan)
        result = scan.update(obs, MotionResult('unknown', obs.camera_position, '未知空间', start_conflict=True))
        self.assertEqual(result.status, 'retreat')
        self.assertEqual(scan.prescan_index, 0)
        self.assertEqual(scan.edges, [])
        result = scan.update(obs, MotionResult('blocked', obs.camera_position, '已见障碍'))
        self.assertEqual(result.status, 'prescan')
        self.assertEqual(scan.prescan_index, 1)
        self.assertNotIn(0, scan._prescan_reached)

    def test_blocked_direction_is_deferred_then_rechecked_from_new_pose(self):
        scan, obs = PlatformScan(), observation()
        scan.prescan_angles = scan.prescan_angles[:3]
        scan.update(obs)
        q = np.zeros(6)
        decision = scan.update(obs, MotionResult('blocked', obs.camera_position, joints=q))
        self.assertEqual(decision.view_key, 'prescan_01')
        for index in (1, 2):
            self.select(scan)
            q[0] += .1
            decision = scan.update(obs, MotionResult('reached', obs.camera_position, joints=q.copy()))
        self.assertEqual(decision.view_key, 'prescan_00')
        self.assertEqual(scan.phase, 'prescan')
        self.select(scan)
        decision = scan.update(obs, MotionResult('reached', obs.camera_position, joints=q))
        self.assertEqual(decision.status, 'bootstrap')
        self.assertEqual(scan.phase, 'boundary')
        self.assertNotIn('prescan_partial', scan.events)

    def test_unreachable_directions_handoff_without_fabricating_evidence(self):
        scan, obs = PlatformScan(), observation()
        scan.update(obs)
        q = np.zeros(6)
        keys = []
        for _ in range(2 * len(scan.prescan_angles)):
            keys.append(scan.prescan_index)
            decision = scan.update(obs, MotionResult('unknown', obs.camera_position, joints=q))
        self.assertEqual(keys, list(range(15)) * 2)
        self.assertEqual(decision.status, 'bootstrap')
        self.assertEqual(scan.phase, 'boundary')
        self.assertIn('prescan_partial', scan.events)
        self.assertFalse(scan._prescan_reached)
        self.assertIsNone(scan.grid)
        self.assertEqual(scan.edges, [])

    def test_target_view_history_requires_actual_visibility_and_owns_arrays(self):
        from planning import TargetBelief
        scan, obs = PlatformScan(), replace(observation(), camera_rotation=np.eye(3))
        scan.target = TargetBelief(7, np.array([.2, 0., .034]), np.eye(3), .018, .004, 0.)
        q = np.zeros(6)
        scan.remember_target_view(obs, q)
        self.assertFalse(scan.target_views)
        scan._frame_obstacle_ids = np.array([7])
        scan.remember_target_view(obs, q)
        q[:] = 1.
        obs.camera_position[:] = -1.
        obs.camera_rotation[:] = 0.
        np.testing.assert_array_equal(scan.target_views[0].joints, np.zeros(6))
        np.testing.assert_array_equal(scan.target_views[0].camera_rotation, np.eye(3))
        self.assertEqual(len(scan.target_views), 1)

    def test_fold_entry_retracts_without_claiming_a_completed_scan_direction(self):
        scan = PlatformScan()
        obs = observation()
        scan.update(obs)
        entry = ViewCandidate('prescan_00', 'folded_entry', np.array([0., -1.25, 0., 0., 0., 0.]),
                              np.array([0., 0., 0.4]), np.eye(3))
        scan.select_prescan_view(entry)
        scan.update(obs, MotionResult('reached', entry.camera_position))
        self.assertEqual(scan.prescan_index, 0)
        self.assertEqual(scan.phase, 'prescan')
        self.assertIsNone(scan.active_view)

    def test_prescan_quota_and_missing_plane_cannot_silently_enter_boundary(self):
        scan = PlatformScan(replace(ScanConfig(), max_frames=1))
        self.assertEqual(scan.update(observation()).status, 'incomplete')
        scan = PlatformScan(replace(ScanConfig(), max_frames=2))
        obs = observation()
        scan.update(obs)
        self.select(scan)
        result = scan.update(obs, MotionResult('unknown', obs.camera_position, start_conflict=True))
        self.assertEqual(result.status, 'incomplete', '达到帧数上限后，反复撤退不能无限延长预扫')
        scan = PlatformScan()
        obs = PlatformObservation(None, (), np.array([0., 0., 0.2]))
        scan.update(obs)
        for _ in scan.prescan_angles:
            self.select(scan)
            result = scan.update(obs, MotionResult('reached', obs.camera_position))
        self.assertEqual(result.status, 'incomplete')
        self.assertEqual(scan.phase, 'prescan')
        self.assertNotIn('prescan_completed', scan.events)

    def test_keyframe_cache_is_owned_bounded_and_restores_current_camera(self):
        fixture = GridTests()
        observer, grid, frame = Observation(), fixture.grid(), fixture.frame()
        observer.update(frame)
        for i in range(30):
            observer.remember_prescan(str(i), (), np.empty(0, np.int32))
        self.assertEqual(observer.prescan_peak_keyframes, 21)
        self.assertEqual(len(observer._prescan_frames), 21)
        frame.points[:] = np.nan
        frame.rgb[:] = 0
        evidence = list(observer.prescan_evidence(grid))
        self.assertEqual(len(evidence), 21)
        self.assertTrue(all(np.all(cells == 0) for cells, _ in evidence))
        self.assertIs(observer.frame, frame)
        self.assertTrue(np.all(np.isnan(observer.frame.points)))
        self.assertEqual(len(observer._prescan_frames), 0)
        observer.release()
        self.assertIsNone(observer.frame)

    def test_sparse_cached_points_do_not_prove_whole_cells(self):
        fixture = GridTests()
        observer, frame = Observation(), fixture.frame()
        point = frame.points[50, 50].copy()
        frame.points[:] = np.nan
        frame.points[50, 50] = point
        observer.update(frame)
        observer.remember_prescan('sparse', (), np.empty(0, np.int32))
        evidence = list(observer.prescan_evidence(fixture.grid()))
        self.assertTrue(np.all(evidence[0][0] == -1))

    def test_cached_occupied_labels_do_not_depend_on_current_frame_order(self):
        fixture = SurfaceBeliefTests()
        scan = fixture.closed_scan()
        first = obstacle([0.005, 0.005, 0.], [0.015, 0.015, 0.02])
        second = obstacle([0.035, 0.045, 0.], [0.045, 0.055, 0.02], color=(1., 0.3, 0.))
        scan.update(fixture.surface_observation(obstacles=(first, second)))
        cells = np.full(len(scan.grid.states), -1, np.int32)
        cells[:2] = [1, 2]
        scan.apply_grid(cells, obstacle_ids=np.array([2, 1], np.int32))
        np.testing.assert_array_equal(scan.grid.states[:2], [2, 1])
        with self.assertRaises(ValueError):
            scan.apply_grid(cells, obstacle_ids=np.array([99, 1], np.int32))

    def test_abandoned_cache_replay_releases_frames_and_restores_latest_frame(self):
        fixture = GridTests()
        observer, frame = Observation(), fixture.frame()
        observer.update(frame)
        for i in range(3):
            observer.remember_prescan(str(i), (), np.empty(0, np.int32))
        replay = observer.prescan_evidence(fixture.grid())
        next(replay)
        replay.close()
        self.assertIs(observer.frame, frame)
        self.assertEqual(observer._prescan_frames, {})


class BeliefTests(unittest.TestCase):
    def setUp(self):
        self.vertices = np.array([[0., 0., 0.], [0.3, 0., 0.], [0.3, 0.4, 0.], [0., 0.4, 0.]])
        self.edges = [edge(a, b) for a, b in zip(self.vertices, np.roll(self.vertices, -1, axis=0))]

    def test_line_ray_segment_and_polygon(self):
        scan = boundary_scan(replace(ScanConfig(), max_frames=5))
        scan.update(observation([self.edges[0]], (0.1, 0.1, 0.3)))
        self.assertEqual([e.kind for e in scan.edges], ["line"])
        scan.update(observation([self.edges[1]], (0.25, 0.1, 0.3)))
        self.assertEqual([e.kind for e in scan.edges], ["ray", "ray"])
        scan.update(observation([self.edges[2]], (0.25, 0.35, 0.3)))
        self.assertEqual([e.kind for e in scan.edges], ["ray", "segment", "ray"])
        scan.update(observation([self.edges[3]], (0.05, 0.35, 0.3)))
        decision = scan.update(observation([self.edges[0]], (0.05, 0.05, 0.3)))
        self.assertEqual(decision.status, "survey")
        self.assertTrue(scan.boundary_complete)
        self.assertFalse(scan.complete)
        self.assertEqual([e.kind for e in scan.edges], ["segment"] * 4)
        np.testing.assert_allclose(scan.vertices, self.vertices, atol=1e-8)

    def test_edge_out_of_view_keeps_progress_direction(self):
        scan = boundary_scan()
        scan.update(observation([self.edges[0]], (0.1, 0.1, 0.3)))
        hidden = PlatformObservation(None, (), np.array([0.125, 0.1, 0.3]))
        decision = scan.update(hidden)
        self.assertEqual(decision.status, "survey")
        targets = scan.local_view_targets()
        self.assertTrue(targets)
        self.assertTrue(any(target['camera_position'][0] > self.edges[0].anchor[0]
                            + self.edges[0].support_high for target in targets))
        self.assertEqual(scan.edges[0].kind, "line")

    def test_repeated_and_parallel_edges_do_not_make_corner(self):
        scan = boundary_scan()
        scan.update(observation([self.edges[0]], (0.1, 0.1, 0.3)))
        scan.update(observation([self.edges[0], self.edges[2]], (0.125, 0.1, 0.3)))
        self.assertEqual(len(scan.edges), 1)
        self.assertFalse(scan.complete)
        self.assertFalse(scan.boundary_complete)

    def test_remote_intersection_uses_unlimited_edge_lines(self):
        scan = boundary_scan()
        scan.update(observation([self.edges[0]], (0.1, 0.1, 0.3)))
        remote = edge([1., 0., 0.], [1., 0.4, 0.])
        scan.update(observation([remote], (0.125, 0.1, 0.3)))
        self.assertEqual(len(scan.edges), 2)
        self.assertEqual(scan.edges[0].kind, 'ray')
        self.assertAlmostEqual(scan.edges[0].high, 0.85)
        self.assertAlmostEqual(scan.edges[0].support_high, self.edges[0].support_high)
        self.assertGreater(scan.edges[0].high - scan.edges[0].support_high, 0.09)

    def test_four_short_observed_edges_close_without_revisiting_first(self):
        scan = boundary_scan(replace(ScanConfig(), max_frames=4))
        for seen in self.edges:
            short = replace(seen, support_low=-0.015, support_high=0.015)
            decision = scan.update(observation([short]))
        self.assertEqual(decision.status, 'survey')
        self.assertTrue(scan.boundary_complete)
        self.assertEqual(scan.phase, 'surface')
        self.assertEqual(scan.frames, 4)
        self.assertEqual([e.kind for e in scan.edges], ['segment'] * 4)
        np.testing.assert_allclose(scan.vertices, self.vertices, atol=1e-8)
        self.assertTrue(np.all(scan.grid.states == -1), '延长线闭合不能伪造空闲或占用证据')
        self.assertAlmostEqual(float(scan.grid.areas.sum()), .3 * .4)
        for belief in scan.edges:
            self.assertAlmostEqual(belief.support_low, -0.015)
            self.assertAlmostEqual(belief.support_high, 0.015)

    def test_concave_polygon_is_rejected_by_rectangle_assumption(self):
        vertices = np.array([[0., 0., 0.], [0.4, 0., 0.], [0.4, 0.2, 0.],
                             [0.2, 0.2, 0.], [0.2, 0.4, 0.], [0., 0.4, 0.]])
        edges = [edge(a, b) for a, b in zip(vertices, np.roll(vertices, -1, axis=0))]
        scan = boundary_scan()
        for i, seen in enumerate(edges):
            corner = vertices[i]
            scan.update(observation([seen], corner + [0.01, 0.01, 0.3]))
        decision = scan.update(observation([edges[0]], [0.01, 0.01, 0.3]))
        self.assertNotEqual(decision.status, "complete")
        self.assertFalse(scan.complete)
        self.assertFalse(scan.boundary_complete)

    def test_collision_reports_incomplete(self):
        scan = boundary_scan()
        frame = observation([self.edges[0]], (0.1, 0.1, 0.3))
        self.assertEqual(scan.update(frame, MotionResult("collision", frame.camera_position, "测试碰撞")).status, "incomplete")

    def test_self_intersection_cannot_complete(self):
        vertices = np.array([[0., 0., 0.], [0.3, 0.3, 0.], [0., 0.3, 0.], [0.3, 0., 0.]])
        edges = [edge(a, b) for a, b in zip(vertices, np.roll(vertices, -1, axis=0))]
        scan = boundary_scan()
        for i, seen in enumerate(edges):
            scan.update(observation([seen], vertices[i] + [0.01, 0.01, 0.3]))
        scan.update(observation([edges[0]], [0.01, 0.01, 0.3]))
        self.assertFalse(scan.complete)
        self.assertFalse(scan.boundary_complete)

    def test_pentagon_is_rejected_by_rectangle_assumption(self):
        angles = np.linspace(0, 2 * np.pi, 5, endpoint=False) + 0.2
        vertices = np.c_[0.25 * np.cos(angles), 0.25 * np.sin(angles), np.zeros(5)]
        edges = [edge(a, b) for a, b in zip(vertices, np.roll(vertices, -1, axis=0))]
        scan = boundary_scan()
        for i, seen in enumerate(edges):
            scan.update(observation([seen], vertices[i] + [0.01, 0.01, 0.3]))
        scan.update(observation([edges[0]], vertices[0] + [0.01, 0.01, 0.3]))
        self.assertFalse(scan.complete)
        self.assertFalse(scan.boundary_complete)

    def test_frame_limit_retains_partial_belief(self):
        scan = boundary_scan(replace(ScanConfig(), max_frames=1))
        decision = scan.update(observation([self.edges[0]], [0.1, 0.1, 0.3]))
        self.assertEqual(decision.status, "incomplete")
        self.assertEqual(scan.frames, 1)
        self.assertEqual(scan.edges[0].kind, "line")
        np.testing.assert_allclose(scan.edges[0].anchor, self.edges[0].anchor)

    def test_dense_repeated_frames_keep_measured_support_storage_constant(self):
        scan = boundary_scan(replace(ScanConfig(), max_stalled=2))
        frame = observation([self.edges[0]], (0.1, 0.1, 0.3))
        scan.update(frame)
        initial_size = sum(value.nbytes for value in vars(scan.edges[0]).values() if isinstance(value, np.ndarray))
        for _ in range(200):
            decision = scan.update(frame, MotionResult("moving", frame.camera_position))
            self.assertEqual(decision.status, "survey")
        self.assertEqual(scan.stalled, 0)
        self.assertEqual(len(scan.edges), 1)
        self.assertEqual(initial_size, sum(value.nbytes for value in vars(scan.edges[0]).values() if isinstance(value, np.ndarray)))
        self.assertAlmostEqual(scan.edges[0].support_low, self.edges[0].support_low)
        self.assertAlmostEqual(scan.edges[0].support_high, self.edges[0].support_high)

    def test_measured_support_extends_without_turning_line_into_segment(self):
        scan = boundary_scan()
        scan.update(observation([self.edges[0]], (0.1, 0.1, 0.3)))
        larger = edge([-0.1, 0., 0.], [0.4, 0., 0.])
        scan.update(observation([larger], (0.125, 0.1, 0.3)))
        self.assertEqual(scan.edges[0].kind, "line")
        self.assertAlmostEqual(scan.edges[0].support_low, -0.245)
        self.assertAlmostEqual(scan.edges[0].support_high, 0.245)

    def test_rectangle_position_and_orientation_are_observed(self):
        angle = 0.35
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.], [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
        vertices = self.vertices @ rotation.T + [0.12, -0.15, 0.]
        edges = [edge(a, b) for a, b in zip(vertices, np.roll(vertices, -1, axis=0))]
        scan = boundary_scan()
        for i, seen in enumerate(edges):
            scan.update(observation([seen], vertices[i] + seen.inward * 0.02 + [0., 0., 0.3]))
        scan.update(observation([edges[0]], vertices[0] + edges[0].inward * 0.02 + [0., 0., 0.3]))
        self.assertTrue(scan.boundary_complete)
        self.assertFalse(scan.complete)
        np.testing.assert_allclose(scan.vertices, vertices, atol=1e-8)

    def test_obstacle_missing_from_frame_is_not_deleted(self):
        scan = boundary_scan()
        seen = obstacle([0.1, 0.1, 0.], [0.15, 0.15, 0.08])
        frame = replace(observation([self.edges[0]]), obstacles=(seen,), timestamp=1.)
        scan.update(frame)
        scan.update(replace(frame, obstacles=(), timestamp=2.))
        self.assertEqual(len(scan.obstacles), 1)
        self.assertEqual(scan.obstacles[0].last_seen, 1.)

    def test_confirmed_object_relocation_replaces_old_occupied_position(self):
        scan = boundary_scan()
        old = obstacle([0.1, 0.1, 0.], [0.15, 0.15, 0.08])
        new = replace(obstacle([0.2, 0.2, 0.], [0.25, 0.25, 0.08]), relocated_id=1)
        scan.update(replace(observation([self.edges[0]]), obstacles=(old,), timestamp=1.))
        scan.update(replace(observation([self.edges[0]]), obstacles=(new,), timestamp=2.))
        self.assertEqual(len(scan.obstacles), 1)
        self.assertEqual(scan.obstacles[0].identifier, 1)
        np.testing.assert_allclose(scan.obstacles[0].minimum, new.minimum)
        self.assertTrue(scan.obstacles[0].relocated)

    def test_same_color_new_location_does_not_clear_unconfirmed_old_object(self):
        scan = boundary_scan()
        old = obstacle([0.1, 0.1, 0.], [0.15, 0.15, 0.08])
        new = obstacle([0.2, 0.2, 0.], [0.25, 0.25, 0.08])
        frame = replace(observation([self.edges[0]]), obstacles=(old,))
        scan.update(frame)
        scan.update(replace(frame, obstacles=(new,)))
        self.assertEqual(len(scan.obstacles), 2)
        np.testing.assert_allclose(scan.obstacles[0].minimum, old.minimum)
        self.assertFalse(any(item.relocated for item in scan.obstacles))

    def test_unknown_relocated_object_identifier_is_rejected(self):
        scan = boundary_scan()
        seen = replace(obstacle([0.1, 0.1, 0.], [0.15, 0.15, 0.08]), relocated_id=99)
        with self.assertRaisesRegex(ValueError, "编号不存在"):
            scan.update(replace(observation([self.edges[0]]), obstacles=(seen,)))
        self.assertEqual(scan.obstacles, [])

    def test_same_color_objects_are_not_implicitly_relocated(self):
        scan = boundary_scan()
        first = obstacle([0.1, 0.1, 0.], [0.13, 0.13, 0.08])
        second = obstacle([0.2, 0.2, 0.], [0.23, 0.23, 0.08])
        third = obstacle([0.3, 0.3, 0.], [0.33, 0.33, 0.08])
        scan.update(replace(observation([self.edges[0]]), obstacles=(first, second)))
        scan.update(replace(observation([self.edges[0]]), obstacles=(third,)))
        self.assertEqual(len(scan.obstacles), 3)
        self.assertFalse(any(item.relocated for item in scan.obstacles))

    def test_repeated_obstacle_updates_keep_geometry_storage_constant(self):
        scan = boundary_scan()
        seen = obstacle([0.1, 0.1, 0.], [0.15, 0.15, 0.08])
        frame = replace(observation([self.edges[0]]), obstacles=(seen,))
        scan.update(frame)
        for _ in range(100):
            scan.update(frame, MotionResult("moving", frame.camera_position))
        self.assertEqual(len(scan.obstacles), 1)
        for value in vars(scan.obstacles[0]).values():
            if isinstance(value, np.ndarray):
                self.assertEqual(value.shape, (3,))

    def test_self_occluded_fragments_update_one_obstacle(self):
        scan = boundary_scan()
        lower = replace(obstacle([0.31, -0.05, 0.05], [0.36, -0.04, 0.14]), height_known=False)
        upper = replace(obstacle([0.35, -0.05, 0.162], [0.36, -0.04, 0.178]), height_known=False)
        frame = replace(observation([self.edges[0]]), obstacles=(lower,))
        scan.update(frame)
        scan.update(replace(frame, obstacles=(lower, upper)))
        self.assertEqual(len(scan.obstacles), 1)
        np.testing.assert_allclose(scan.obstacles[0].maximum, [0.36, -0.04, 0.178])
        # 首次出现就被分成两片时，同样不重复登记。
        fresh = boundary_scan()
        fresh.update(replace(frame, obstacles=(lower, upper)))
        self.assertEqual(len(fresh.obstacles), 1)

    def test_large_vertical_missing_band_never_creates_new_identity(self):
        lower = replace(obstacle([.19999890, -.15999922, .05199878],
                                 [.25999947, -.07999875, .16801920]), height_known=False)
        for bottom in (.20611426, .3, .8):
            with self.subTest(bottom=bottom):
                upper = replace(obstacle([.25600665, -.08000022, bottom],
                                         [.25999422, -.07999988, bottom + .05]), height_known=False)
                scan = boundary_scan()
                scan._update_obstacles(replace(observation(), obstacles=(lower,)))
                scan._update_obstacles(replace(observation(), obstacles=(upper,)))
                self.assertEqual(len(scan.obstacles), 1)
                self.assertEqual(scan.frame_obstacle_ids.tolist(), [1])
                self.assertAlmostEqual(scan.obstacles[0].maximum[2], bottom + .05)

    def test_stacked_different_colors_are_separate_before_joint_evidence(self):
        lower = obstacle([.1, .1, .01], [.16, .16, .1])
        upper = obstacle([.11, .11, .1], [.15, .15, .2], color=(1., .3, 0.))
        scan = boundary_scan()
        scan._update_obstacles(replace(observation(), obstacles=(lower, upper)))
        self.assertEqual(len(scan.obstacles), 2)
        self.assertEqual(scan.frame_obstacle_ids.tolist(), [1, 2])
        proven = (replace(lower, seam_range=(None, .1)), replace(upper, seam_range=(.1, None)))
        scan._update_obstacles(replace(observation(), obstacles=proven))
        self.assertEqual(len(scan.obstacles), 2)
        self.assertNotEqual(*scan.frame_obstacle_ids)
        self.assertEqual([item.seam_range for item in scan.obstacles], [(None, .1), (.1, None)])

    def test_duplicate_merge_remaps_existing_and_cached_grid_labels_without_id_reuse(self):
        scan = SurfaceBeliefTests().closed_scan()
        lower = obstacle([.005, .005, .01], [.015, .015, .05])
        upper = obstacle([.005, .005, .15], [.015, .015, .2], possible_high=[4., 3., .2])
        scan.obstacles = [ObstacleBelief(i, item.minimum.copy(), item.maximum.copy(), item.possible_minimum.copy(),
                                        item.possible_maximum.copy(), item.color.copy(), item.height_known, 1.)
                          for i, item in enumerate((lower, upper), 1)]
        scan.grid.states[:2] = [1, 2]
        scan._update_obstacles(replace(observation(), obstacles=(lower,)))
        self.assertEqual(len(scan.obstacles), 1)
        np.testing.assert_array_equal(scan.grid.states[:2], [1, 1])
        np.testing.assert_allclose(scan.obstacles[0].possible_maximum, upper.maximum)
        cells = np.full(len(scan.grid.states), -1, np.int32)
        cells[:2] = [1, 2]
        scan.apply_grid(cells, obstacle_ids=np.array([2, 1], np.int32))
        np.testing.assert_array_equal(scan.grid.states[:2], [1, 1])
        unrelated = obstacle([.12, .12, .01], [.15, .15, .05])
        scan._update_obstacles(replace(observation(), obstacles=(unrelated,)))
        self.assertEqual(scan.frame_obstacle_ids.tolist(), [3])

    def test_new_joint_evidence_invalidates_old_group_grid_labels(self):
        scan = SurfaceBeliefTests().closed_scan()
        lower = obstacle([.005, .005, .01], [.015, .015, .1])
        upper = obstacle([.005, .005, .1], [.015, .015, .2])
        scan._update_obstacles(replace(observation(), obstacles=(lower, upper)))
        scan.grid.states[:2] = 1
        scan._update_obstacles(replace(observation(), obstacles=(replace(lower, seam_range=(None, .1)),
                                                                replace(upper, seam_range=(.1, None)))))
        np.testing.assert_array_equal(scan.grid.states[:2], [-1, -1])
        cells = np.full(len(scan.grid.states), -1, np.int32)
        cells[:2] = [1, 2]
        scan.apply_grid(cells)
        np.testing.assert_array_equal(scan.grid.states[:2], scan.frame_obstacle_ids)

    def test_joint_measurement_noise_keeps_both_ids_and_grid_labels(self):
        scan = SurfaceBeliefTests().closed_scan()
        lower = obstacle([.005, .005, .01], [.015, .015, .1])
        upper = obstacle([.005, .005, .1], [.015, .015, .2])
        scan._update_obstacles(replace(observation(), obstacles=(replace(lower, seam_range=(None, .1)),
                                                                replace(upper, seam_range=(.1, None)))))
        scan.grid.states[:2] = [1, 2]
        for height in (.099999, .100001, .0985, .1015):
            lower_seen = replace(lower, maximum=np.array([.015, .015, height]), seam_range=(None, height))
            upper_seen = replace(upper, minimum=np.array([.005, .005, height]), seam_range=(height, None))
            # 实际画面通常先出现上半部分；关联不能依赖先处理下半部分。
            scan._update_obstacles(replace(observation(), obstacles=(upper_seen, lower_seen)))
            self.assertEqual(len(scan.obstacles), 2)
            np.testing.assert_array_equal(scan.frame_obstacle_ids, [2, 1])
            np.testing.assert_array_equal(scan.grid.states[:2], [1, 2])
            self.assertEqual([item.seam_range for item in scan.obstacles], [(None, .1), (.1, None)])
        self.assertNotIn('obstacle_partitioned', scan.events)

    def test_higher_surface_invalidates_previously_confirmed_height(self):
        scan = boundary_scan()
        roof = obstacle([0.1, 0.1, 0.05], [0.15, 0.15, 0.08])
        side = replace(obstacle([0.1, 0.1, 0.08], [0.15, 0.15, 0.12], possible_high=[0.2, 0.2, 0.4]), height_known=False)
        frame = replace(observation([self.edges[0]]), obstacles=(roof,))
        scan.update(frame)
        scan.update(replace(frame, obstacles=(side,)))
        self.assertFalse(scan.obstacles[0].height_known)
        self.assertGreater(scan.obstacles[0].possible_maximum[2], side.maximum[2])
        scan.update(replace(frame, obstacles=(replace(side, height_known=True),)))
        self.assertTrue(scan.obstacles[0].height_known)
        self.assertAlmostEqual(scan.obstacles[0].possible_maximum[2], 0.12)

    def test_current_unknown_overlap_requests_recorded_retreat(self):
        scan = boundary_scan()
        frame = observation([self.edges[0]], [0.1, 0.1, 0.3])
        scan.update(frame)
        decision = scan.update(frame, MotionResult("unknown", frame.camera_position, start_conflict=True))
        self.assertEqual(decision.status, "retreat")
        self.assertEqual(scan.edges[0].kind, "line")


class BoundaryViewTests(unittest.TestCase):
    """边缘扫描只验公共行为，不约束偏移数量或绕行内部状态。"""

    def frame(self, edges=None, *, timestamp=1., camera=(0.15, 0.08, 0.2), obstacles=()):
        if edges is None:
            edges = (edge([0., 0., 0.], [0.3, 0., 0.]),)
        return replace(observation(edges, camera), timestamp=timestamp, obstacles=obstacles,
                       camera_rotation=np.eye(3), fovy=90, image_shape=(401, 401))

    def setup_scan(self, *, max_stalled=2, max_frames=400, obstacles=()):
        scan = boundary_scan(replace(ScanConfig(), max_stalled=max_stalled, max_frames=max_frames))
        frame = self.frame(obstacles=obstacles)
        self.assertEqual(scan.update(frame).status, 'survey')
        return scan, frame

    def choose(self, scan, frame, key='frontier'):
        candidate = view_candidate(key, [0.28, 0.04, 0.18], [0.32, 0., 0.])
        decision = scan.select_view((candidate,), frame)
        self.assertEqual(decision.status, 'move', decision.reason)
        self.assertEqual(decision.view_key, key)
        np.testing.assert_array_equal(decision.joint_goal, candidate.joints)
        return candidate

    def test_frontier_targets_follow_measured_support_and_include_outside_view(self):
        scan, frame = self.setup_scan()
        tracked = scan.edges[0]
        targets = scan.local_view_targets()
        self.assertTrue(targets)
        positions = np.array([item['camera_position'] for item in targets])
        self.assertTrue(np.all(np.isfinite(positions)))
        self.assertTrue(all(item['kind'] == 'boundary' for item in targets))
        self.assertTrue(np.any((positions - tracked.anchor) @ tracked.inward < 0))
        self.assertTrue(np.any((positions - tracked.anchor) @ tracked.direction > tracked.support_high))
        changed_camera = replace(frame, camera_position=np.array([0.22, 0.11, 0.2]), timestamp=2.)
        scan.update(changed_camera, MotionResult('moving', changed_camera.camera_position))
        next_targets = scan.local_view_targets()
        np.testing.assert_allclose([item['look_at'] for item in next_targets],
                                   [item['look_at'] for item in targets], atol=1e-12)

    def test_candidate_scoring_uses_real_rotation_and_does_not_confirm_support(self):
        scan, frame = self.setup_scan()
        good = view_candidate('toward', [0.28, -0.04, 0.18], [0.32, 0., 0.])
        away = replace(good, key='away', camera_rotation=good.camera_rotation @ np.diag([1., -1., -1.]))
        bounds = (scan.edges[0].support_low, scan.edges[0].support_high)
        frames = scan.frames
        decision = scan.select_view((away, good), frame)
        self.assertEqual(decision.view_key, 'toward')
        np.testing.assert_array_equal(decision.joint_goal, good.joints)
        self.assertEqual((scan.edges[0].support_low, scan.edges[0].support_high), bounds)
        self.assertEqual(scan.frames, frames)
        self.assertEqual(scan.stalled, 0)
        self.assertFalse(scan.boundary_complete)

    def test_foreground_occlusion_keeps_a_safe_view_of_the_visible_edge_beyond_it(self):
        # 原前沿附近都在实体内；相机在已知顶面上方，可看到障碍末端之外的边。
        foreground = obstacle([0.285, -0.03, 0.], [0.4, 0.03, 0.08])
        scan, frame = self.setup_scan(obstacles=(foreground,))
        candidate = view_candidate('past-foreground', [0.34, 0., 0.3], [0.34, 0., 0.])
        tracked = scan.edges[0]
        before = (len(scan.edges), tracked.support_low, tracked.support_high,
                  scan.frames, scan.boundary_frames, scan.surface_frames, scan.stalled)
        events = scan.events.copy()
        decision = scan.select_view((candidate,), frame, MotionResult('clear', frame.camera_position))
        self.assertEqual(decision.status, 'move', decision.reason)
        self.assertEqual(decision.view_key, candidate.key)
        np.testing.assert_array_equal(decision.joint_goal, candidate.joints)
        self.assertEqual((len(scan.edges), tracked.support_low, tracked.support_high,
                          scan.frames, scan.boundary_frames, scan.surface_frames, scan.stalled), before)
        self.assertEqual(scan.events, events)
        self.assertIsNone(scan.grid, '远端收益预测不能创建台面确认格')
        self.assertFalse(scan.boundary_complete)
        self.assertFalse(scan.complete)

    def test_looking_beyond_occlusion_still_requires_real_fov_and_bounded_height(self):
        foreground = obstacle([0.285, -0.03, 0.], [0.4, 0.03, 0.08])
        good = view_candidate('past-foreground', [0.34, 0., 0.3], [0.34, 0., 0.])
        away = replace(good, key='away', camera_rotation=good.camera_rotation @ np.diag([1., -1., -1.]))
        outside_image = view_candidate('outside-image', [0.34, 0., 0.3], [0.04, 0., 0.3])
        for name, actor, candidate in (
                ('reversed-camera', foreground, away),
                ('outside-image', foreground, outside_image),
                ('unknown-height-column', replace(foreground, height_known=False), good)):
            with self.subTest(name=name):
                scan, frame = self.setup_scan(obstacles=(actor,))
                tracked = scan.edges[0]
                before = (tracked.support_low, tracked.support_high, scan.frames,
                          scan.boundary_frames, scan.stalled)
                decision = scan.select_view((candidate,), frame, MotionResult('clear', frame.camera_position))
                self.assertEqual(decision.status, 'incomplete')
                self.assertIsNone(decision.joint_goal)
                self.assertEqual((tracked.support_low, tracked.support_high, scan.frames,
                                  scan.boundary_frames, scan.stalled), before)
                self.assertEqual(scan.obstacles[0].height_known, actor.height_known)
                self.assertIsNone(scan.grid)
                self.assertFalse(scan.boundary_complete)
                self.assertFalse(scan.complete)
                self.assertNotIn('observation_views_exhausted', scan.events)

    def test_rejected_previews_do_not_spend_frames_or_stall_budget(self):
        scan, frame = self.setup_scan(max_stalled=1)
        frames, tracked = scan.frames, scan.edges[0]
        for index in range(12):
            receipt = None if index % 2 else MotionResult('clear', frame.camera_position)
            decision = scan.select_view((), frame, receipt)
            self.assertEqual(decision.status, 'incomplete')
        self.assertEqual(scan.phase, 'boundary')
        self.assertEqual(scan.frames, frames)
        self.assertEqual(scan.stalled, 0)
        self.assertIs(scan.edges[0], tracked)
        self.assertFalse(scan.complete)
        self.assertNotIn('observation_views_exhausted', scan.events)

    def test_same_time_execution_rejection_preserves_evidence_without_stalling(self):
        scan, frame = self.setup_scan(max_stalled=1)
        self.choose(scan, frame)
        decision = scan.update(frame, MotionResult('unknown', frame.camera_position, '执行前守卫拒绝'))
        self.assertNotEqual(decision.status, 'incomplete')
        self.assertEqual(scan.stalled, 0)
        self.assertEqual(len(scan.edges), 1)
        self.assertFalse(scan.boundary_complete)

    def test_motion_without_new_observation_counts_as_one_uninformative_view(self):
        scan, frame = self.setup_scan()
        self.choose(scan, frame)
        unchanged = replace(frame, timestamp=2., camera_position=np.array([0.2, 0.12, 0.2]))
        scan.update(unchanged, MotionResult('reached', unchanged.camera_position))
        self.assertEqual(scan.stalled, 1, '相机位移不能代替真实新信息')
        self.assertEqual(len(scan.edges), 1)
        self.assertAlmostEqual(scan.edges[0].support_high - scan.edges[0].support_low, 0.294)
        scan.update(unchanged, MotionResult('reached', unchanged.camera_position))
        self.assertEqual(scan.stalled, 1, '重复完成收据不能再扣一次无进展')

    def test_same_position_new_support_resets_stall_before_limit(self):
        scan, frame = self.setup_scan(max_stalled=1)
        self.choose(scan, frame)
        extended = self.frame((edge([-0.1, 0., 0.], [0.4, 0., 0.]),), timestamp=2.)
        decision = scan.update(extended, MotionResult('reached', extended.camera_position))
        self.assertNotEqual(decision.status, 'incomplete')
        self.assertEqual(scan.stalled, 0)
        self.assertAlmostEqual(scan.edges[0].support_high - scan.edges[0].support_low, 0.49)
        self.assertEqual(scan.edges[0].kind, 'line')

    def test_new_edge_is_fused_before_zero_progress_limit(self):
        scan, frame = self.setup_scan(max_stalled=1)
        self.choose(scan, frame)
        corner = self.frame((edge([0.3, 0., 0.], [0.3, 0.4, 0.]),), timestamp=2.)
        decision = scan.update(corner, MotionResult('reached', corner.camera_position))
        self.assertNotEqual(decision.status, 'incomplete')
        self.assertEqual(scan.stalled, 0)
        self.assertEqual(len(scan.edges), 2)
        self.assertEqual(scan.edges[0].kind, 'ray')

    def test_information_gained_in_motion_is_kept_until_view_completion(self):
        scan, frame = self.setup_scan(max_stalled=1)
        candidate = self.choose(scan, frame)
        extended = self.frame((edge([-0.1, 0., 0.], [0.4, 0., 0.]),), timestamp=2.)
        moving = scan.update(extended, MotionResult('moving', extended.camera_position))
        self.assertEqual(moving.view_key, candidate.key)
        np.testing.assert_array_equal(moving.joint_goal, candidate.joints)
        done = replace(extended, timestamp=3.)
        decision = scan.update(done, MotionResult('reached', done.camera_position))
        self.assertNotEqual(decision.status, 'incomplete')
        self.assertEqual(scan.stalled, 0)

    def test_only_real_obstacle_revision_counts_as_information(self):
        partial = replace(obstacle([0.02, 0.08, 0.], [0.04, 0.1, 0.04],
                                   possible_high=[0.04, 0.1, 0.5]), height_known=False)
        scan, frame = self.setup_scan(obstacles=(partial,))
        self.choose(scan, frame, 'height-info')
        measured = replace(partial, height_known=True)
        fresh = replace(frame, timestamp=2., obstacles=(measured,))
        scan.update(fresh, MotionResult('reached', fresh.camera_position))
        self.assertTrue(scan.obstacles[0].height_known)
        self.assertEqual(scan.stalled, 0)
        self.choose(scan, fresh, 'same-height')
        repeated = replace(fresh, timestamp=3.)
        scan.update(repeated, MotionResult('reached', repeated.camera_position))
        self.assertEqual(scan.stalled, 1, '更新last_seen时间不能冒充障碍信息增量')

    def test_in_motion_keeps_original_selected_view_and_does_not_stall(self):
        scan, frame = self.setup_scan(max_stalled=1)
        candidate = self.choose(scan, frame)
        for index in range(12):
            moving = replace(frame, timestamp=2. + index * 0.1)
            decision = scan.update(moving, MotionResult('moving', moving.camera_position))
            self.assertEqual(decision.view_key, candidate.key)
            np.testing.assert_array_equal(decision.joint_goal, candidate.joints)
        self.assertEqual(scan.stalled, 0)
        self.assertEqual(len(scan.edges), 1)

    def test_unknown_current_pose_requests_retreat_without_erasing_tracked_edge(self):
        scan, frame = self.setup_scan(max_stalled=1)
        self.choose(scan, frame)
        decision = scan.select_view((), frame, MotionResult('unknown', frame.camera_position, start_conflict=True))
        self.assertEqual(decision.status, 'retreat')
        self.assertEqual(scan.stalled, 0)
        self.assertEqual(len(scan.edges), 1)
        recovered = replace(frame, timestamp=2.)
        scan.update(recovered, MotionResult('reached', recovered.camera_position))
        self.assertEqual(scan.stalled, 0, '必要退回不算一次无信息扫描')

    def test_distinct_view_names_cannot_reset_no_information_limit(self):
        scan, frame = self.setup_scan(max_stalled=2)
        for index in range(2):
            self.choose(scan, frame, f'view-{index}')
            frame = replace(frame, timestamp=frame.timestamp + 1.)
            decision = scan.update(frame, MotionResult('reached', frame.camera_position))
        self.assertEqual(decision.status, 'incomplete')
        self.assertEqual(scan.stalled, 2)
        self.assertFalse(scan.boundary_complete)

    def test_frame_budget_still_stops_an_unfinished_active_view(self):
        scan, frame = self.setup_scan(max_frames=5)
        self.choose(scan, frame)
        for index in range(4):
            frame = replace(frame, timestamp=frame.timestamp + 0.1)
            decision = scan.update(frame, MotionResult('moving', frame.camera_position))
        self.assertEqual(decision.status, 'incomplete')
        self.assertEqual(scan.boundary_frames, 5)
        self.assertEqual(scan.frames, 5)
        self.assertEqual(scan.stalled, 0)
        self.assertIsNone(scan.grid)

    def test_unknown_height_blocks_overhead_prediction_but_not_all_side_views(self):
        case = SurfaceBeliefTests()
        scan = case.closed_scan()
        partial = replace(obstacle([0.02, 0.01, 0.03], [0.04, 0.03, 0.04]), height_known=False)
        frame = case.surface_observation(obstacles=(partial,))
        scan.update(frame)
        above = view_candidate('over-column', [0.03, 0.02, 0.1], [0.03, 0.02, 0.], kind='local')
        outside = view_candidate('outside-column', [0.03, 0.14, 0.1], [0.03, 0.04, 0.], kind='local')
        decision = scan.select_view((above, outside), frame, MotionResult('clear', frame.camera_position))
        self.assertEqual(decision.status, 'move', decision.reason)
        self.assertEqual(decision.view_key, 'outside-column')
        self.assertFalse(scan.obstacles[0].height_known)
        self.assertTrue(np.all(scan.grid.states == -1))
        over_only = SurfaceBeliefTests().closed_scan()
        cells = np.full(len(over_only.grid.states), -1, np.int32)
        cells[0] = 0
        measured = replace(frame, cells=cells)
        over_only.update(measured)
        before = over_only.grid.states.copy()
        exhausted = over_only.select_view((above,), measured, MotionResult('clear', measured.camera_position))
        self.assertEqual(exhausted.status, 'observe', '零收益候选耗尽应原地观察到时间出口')
        self.assertIsNone(exhausted.joint_goal, '不能去到未知柱体上方，也不能伪造可见证据')
        np.testing.assert_array_equal(over_only.grid.states, before)
        self.assertFalse(over_only.complete)
        self.assertNotIn('observation_views_exhausted', over_only.events)
        self.assertNotIn('coverage_reached', over_only.events)


class RouteTests(unittest.TestCase):
    def test_unknown_height_is_unbounded_and_horizontal_detour_is_allowed(self):
        item = replace(obstacle([0., 0., 0.1], [0.03, 0.03, 0.2], possible_high=[0.3, 0.3, 0.2]), height_known=False)
        observer = Observation()
        low = np.array([[[0.15, 0.15, 10.]]])
        high = low + 0.01
        self.assertEqual(observer.check_route(low, high, [item]).status, "unknown")
        self.assertEqual(observer.check_route(low + [1., 0., 0.], high + [1., 0., 0.], [item]).status, "clear")
        self.assertEqual(observer.check_route(low, high, [replace(item, height_known=True)]).status, "clear")

    def test_retracing_never_overrides_measured_occupied_space(self):
        item = obstacle([0.1, 0.1, 0.1], [0.2, 0.2, 0.2])
        low, high = np.array([[[0.12, 0.12, 0.12]]]), np.array([[[0.14, 0.14, 0.14]]])
        self.assertEqual(Observation().check_route(low, high, [item], retracing=True).status, "blocked")
    def test_camera_clearance_does_not_hide_arm_collision(self):
        observer = Observation()
        item = obstacle([0.1, 0.1, 0.1], [0.2, 0.2, 0.2])
        low = np.array([[[0., 0., 0.5], [0.13, 0.13, 0.13]]])
        high = low + 0.02
        self.assertEqual(observer.check_route(low, high, [item]).status, "blocked")

    def test_partial_obstacle_shadow_requires_evidence(self):
        observer = Observation()
        item = obstacle([0., 0., 0.1], [0.03, 0.03, 0.2], possible_low=[0., 0., 0.], possible_high=[0.3, 0.3, 0.3])
        low, high = np.array([[[0.15, 0.15, 0.15]]]), np.array([[[0.17, 0.17, 0.17]]])
        self.assertEqual(observer.check_route(low, high, [item]).status, "unknown")

    def test_current_depth_can_prove_shadow_region_empty(self):
        observer = Observation()
        points = depth_to_points(np.ones((100, 100)), [0., 0., 1.], np.eye(3), 90)
        frame = camera_frame(points, np.zeros((100, 100), dtype=bool), [0., 0., 1.], camera_rotation=np.eye(3), fovy=90)
        observer.update(frame)
        item = obstacle([0., 0., 0.1], [0.03, 0.03, 0.2], possible_low=[0., 0., 0.], possible_high=[0.3, 0.3, 0.3])
        low, high = np.array([[[0.15, 0.15, 0.15]]]), np.array([[[0.17, 0.17, 0.17]]])
        self.assertEqual(observer.check_route(low, high, [item]).status, "clear")
        frame.points[:] = np.nan
        self.assertEqual(observer.check_route(low, high, [item]).status, "unknown")
        observer.release()

    def test_occupied_route_takes_priority_and_reports_specific_obstacle(self):
        scan = boundary_scan()
        shadow = obstacle([0., 0., 0.1], [0.03, 0.03, 0.2], possible_low=[0., 0., 0.], possible_high=[0.3, 0.3, 0.3])
        solid = obstacle([0.14, 0.14, 0.14], [0.18, 0.18, 0.18], color=(1., 0.3, 0.))
        scan.update(replace(observation(), obstacles=(shadow, solid)))
        evidence = Observation().check_route(np.array([[[0.15, 0.15, 0.15]]]), np.array([[[0.17, 0.17, 0.17]]]), scan.obstacles)
        self.assertEqual(evidence.status, "blocked")
        self.assertEqual(evidence.obstacle_id, 2)

    def test_unknown_check_only_projects_relevant_route_overlap(self):
        observer = Observation()
        points = depth_to_points(np.ones((100, 100)), [0., 0., 1.], np.eye(3), 90)
        observer.update(camera_frame(points, np.zeros((100, 100), dtype=bool), [0., 0., 1.], camera_rotation=np.eye(3), fovy=90))
        item = obstacle([0.18, 0.18, 0.1], [0.2, 0.2, 0.2], possible_low=[-0.2, -0.2, 0.], possible_high=[0.2, 0.2, 0.4])
        low, high = np.array([[[-2., -0.01, 0.1]]]), np.array([[[0.1, 0.01, 0.3]]])
        self.assertEqual(observer.check_route(low, high, [item]).status, "clear")
        observer.frame.points[:] = np.nan
        self.assertEqual(observer.check_route(low, high, [item]).status, "unknown")


class PostPushBeliefTests(unittest.TestCase):
    def return_robot(self):
        from types import SimpleNamespace
        from simulation import Simulation
        class Robot(Simulation):
            @property
            def joints(self):
                return self.q.copy()
            @property
            def camera_position(self):
                return np.zeros(3)
            def _move_joints(self, goal, on_frame=None, *, waypoints, **kwargs):
                self.returned_path = np.vstack((self.joints, waypoints))
                self.returned_callback = on_frame
                self.q = goal.copy()
                return MotionResult('reached', self.camera_position)
        robot = Robot.__new__(Robot)
        robot.model = SimpleNamespace(jnt_range=np.tile([0., 1.], (6, 1)))
        robot.arm_joints = robot.qindices = np.array([0, 1])
        goal = np.array([.1, .5, 0., 0., 0., 0.])
        robot.q = np.array([.9, .5, 0., 0., 0., 0.])
        robot._push_trace = np.array([goal, robot.q])
        robot._push_contact_geoms = frozenset()
        robot.active_goal = robot.active_path = robot._release_contact = None
        return robot, goal

    @staticmethod
    def return_guard(q, motion=None):
        motion = np.zeros(6) if motion is None else np.abs(motion)
        # 关节空间中的矩形禁区；两端可用，原直线被挡，绕行也须连续证明。
        return float(np.max(abs(q[:2] - .5) - .1 - motion[:2]))

    def test_retraction_reuses_clear_original_trace_without_search(self):
        robot, goal = self.return_robot()
        robot._push_start_path = lambda *args, **kwargs: self.fail('原路通过时不应重新搜索')
        returned = robot.retract_push(clearance=lambda q, **kw: 1.)
        self.assertEqual(returned.status, 'reached')
        np.testing.assert_array_equal(robot.returned_path, [[.9, .5, 0., 0., 0., 0.], goal])
        self.assertIsNone(robot._push_trace)
        self.assertIsNone(robot.active_path)
        self.assertIsNone(robot._release_contact)

    def test_retraction_searches_and_checks_alternative_when_original_is_blocked(self):
        robot, goal = self.return_robot()
        original = robot._push_trace[::-1].copy()
        self.assertFalse(robot._clear_joint_path(original, self.return_guard))
        callback = object()
        returned = robot.retract_push(clearance=self.return_guard, on_frame=callback)
        self.assertEqual(returned.status, 'reached', returned.reason)
        self.assertGreater(len(robot.returned_path), 2)
        np.testing.assert_array_equal(robot.returned_path[0], original[0])
        np.testing.assert_array_equal(robot.returned_path[-1], goal)
        self.assertTrue(robot._clear_joint_path(robot.returned_path, self.return_guard))
        self.assertIs(robot.returned_callback, callback)
        self.assertIn('替代安全路线', returned.reason)

    def test_retraction_rejects_unverified_alternative_and_preserves_trace(self):
        robot, _ = self.return_robot()
        before, trace = robot.joints, robot._push_trace.copy()
        for candidate in (None, trace[::-1]):
            with self.subTest(candidate_missing=candidate is None):
                robot._push_start_path = lambda *args, **kwargs: candidate
                returned = robot.retract_push(clearance=self.return_guard)
                self.assertEqual(returned.status, 'blocked')
                np.testing.assert_array_equal(robot.joints, before)
                np.testing.assert_array_equal(robot._push_trace, trace)
                self.assertFalse(hasattr(robot, 'returned_path'))
                self.assertIsNone(robot.active_goal)
                self.assertIsNone(robot._release_contact)

    def test_retraction_replans_after_observation_pause_but_not_real_collision(self):
        robot, goal = self.return_robot()
        moved = robot._move_joints
        calls = []
        def paused(goal, on_frame=None, **kwargs):
            calls.append(goal.copy())
            if len(calls) == 1:
                robot.q[0] = .8
                return MotionResult('blocked', robot.camera_position)
            return moved(goal, on_frame, **kwargs)
        robot._move_joints = paused
        returned = robot.retract_push(clearance=lambda q, **kw: 1.)
        self.assertEqual(returned.status, 'reached')
        self.assertEqual(len(calls), 2)
        self.assertAlmostEqual(robot.returned_path[0, 0], .8)
        np.testing.assert_array_equal(robot.returned_path[-1], goal)
        robot, _ = self.return_robot()
        robot._move_joints = lambda *args, **kwargs: MotionResult('collision', np.zeros(3))
        robot._push_start_path = lambda *args, **kwargs: self.fail('真实碰撞后不能自动继续运动')
        self.assertEqual(robot.retract_push(clearance=lambda q, **kw: 1.).status, 'collision')
        self.assertIsNotNone(robot._push_trace)

    def test_folded_return_selects_endpoint_that_can_continue_observing(self):
        from simulation import Simulation
        robot = Simulation(planning_only=True, arm_motion='ideal')
        try:
            initial = robot.joints
            vertices = np.array([[.09, -.27, .05], [.37, -.27, .05], [.37, .27, .05], [.09, .27, .05]])
            returned = robot.move_folded(plane_center=vertices.mean(axis=0),
                clearance=lambda q, **kw: robot._start_pose_clearance(q, vertices, (), **kw),
                goal_check=lambda q: q[0] <= np.deg2rad(-10.) + 1e-12)
            self.assertEqual(returned.status, 'reached', returned.reason)
            self.assertAlmostEqual(robot.joints[0], np.deg2rad(-10.), places=10)
            np.testing.assert_allclose(robot.joints[1:], initial[1:], atol=1e-12)
            self.assertEqual(robot.safety_stops, 0)
            self.assertEqual(len(robot._fold_return_trace), 1)
        finally:
            robot.close()

    def test_folded_return_holds_when_no_observation_endpoint_is_safe(self):
        from simulation import Simulation
        robot = Simulation(planning_only=True, arm_motion='ideal')
        try:
            before, stamp = robot.joints, robot.data.time
            robot._push_start_path = lambda *args, **kwargs: self.fail('不安全终点不能交给路线搜索')
            returned = robot.move_folded(plane_center=np.zeros(3), clearance=lambda q, **kw: 1.,
                                         goal_check=lambda q: False)
            self.assertEqual(returned.status, 'blocked')
            np.testing.assert_array_equal(robot.joints, before)
            self.assertEqual(robot.data.time, stamp)
            self.assertEqual(robot.moves, 0)
        finally:
            robot.close()

    def test_return_uses_known_target_size_and_keeps_other_unknown_heights(self):
        from planning import TargetBelief
        scan = PlatformScan()
        scan.vertices = np.array([[0., 0., .025], [.4, 0., .025], [.4, .2, .025]])
        target = ObstacleBelief(4, np.array([.15, .13, .027]), np.array([.168, .148, .043]),
                               np.array([.15, .13, .025]), np.array([.168, .148, .043]),
                               np.array([1., 0., 0.]), False, 1.)
        blocker = replace(target, identifier=1, color=np.array([0., 1., 0.]))
        scan.obstacles = [blocker, target]
        scan.target = TargetBelief(4, np.array([.159, .139, .034]), np.eye(3), .018, .001, 1.)
        received = []
        class Robot:
            def _start_pose_clearance(self, q, vertices, obstacles, **kwargs):
                received.append((obstacles, kwargs))
                return 1.
        motion = np.full(6, .001)
        self.assertEqual(scan.check_post_push_route(Robot(), np.zeros(6), motion=motion, contact_obstacle=1), 1.)
        obstacles, kwargs = received[0]
        self.assertTrue(obstacles[1].height_known)
        self.assertAlmostEqual(obstacles[1].possible_maximum[2], .044)
        self.assertFalse(obstacles[0].height_known)
        self.assertFalse(target.height_known, '路线派生不能改写相机观测')
        np.testing.assert_array_equal(target.possible_maximum, [.168, .148, .043])
        np.testing.assert_array_equal(kwargs['motion'], motion)
        self.assertEqual(kwargs['pushing'], 1)

    def test_fold_candidate_survives_invalidation_and_rejects_new_route_obstacle(self):
        from simulation import Simulation
        robot = Simulation(planning_only=True, arm_motion='ideal')
        try:
            initial = robot.joints
            goal = initial.copy()
            goal[0] = .05
            self.assertEqual(robot._move_joints(goal).status, 'reached')
            robot.invalidate_routes()
            self.assertEqual(robot.executed_routes, [])
            self.assertGreater(len(robot._fold_return_trace), 2)
            before, stamp, moves = robot.joints, robot.data.time, robot.moves
            searched = []
            robot._push_start_path = lambda goal, clearance, **kwargs: searched.append(True)
            def blocked(q, motion=None):
                return abs(q[0] - .025) - .001 - abs(motion[0])
            refused = robot.move_folded(plane_center=np.zeros(3), clearance=blocked)
            self.assertEqual(refused.status, 'blocked')
            self.assertEqual(searched, [True])
            np.testing.assert_array_equal(robot.joints, before)
            self.assertEqual(robot.data.time, stamp)
            self.assertEqual(robot.moves, moves)
            def unexpected_search(goal, clearance):
                self.fail('重新验算通过的来路无需从零搜索')
            robot._push_start_path = unexpected_search
            returned = robot.move_folded(plane_center=np.zeros(3), clearance=lambda q, **kw: 1.)
            self.assertEqual(returned.status, 'reached')
            np.testing.assert_allclose(robot.joints, initial, atol=1e-12)
            self.assertEqual(len(robot._fold_return_trace), 1)
        finally:
            robot.close()

    def fixture(self):
        scan = PlatformScan(replace(ScanConfig(), surface_extra_seconds=None, surface_no_gain_seconds=15.))
        scan.plane = Plane(np.zeros(3), np.array([0., 0., 1.]))
        scan.vertices = [np.array(v) for v in ((0., -.1, 0.), (.4, -.1, 0.), (.4, .2, 0.), (0., .2, 0.))]
        scan.grid = PlaneGrid(scan.vertices, scan.plane.normal)
        scan.boundary_complete, scan.complete, scan.phase = True, True, 'next'
        scan._update_obstacles(replace(observation(), obstacles=(
            obstacle([.1, 0., .002], [.14, .04, .1], possible_low=[.1, 0., 0.], color=(0., 0., 1.)),
            obstacle([.3, .1, .002], [.34, .14, .08], possible_low=[.3, .1, 0.], color=(1., 0., 0.)))))
        scan.grid.states[:] = 0
        centers = scan.grid.centers
        for item in scan.obstacles:
            inside = np.all(centers[:, :2] >= item.minimum[:2], axis=1) & np.all(centers[:, :2] <= item.maximum[:2], axis=1)
            scan.grid.states[inside] = item.identifier
        class Robot:
            push_contact_gap = finger_fixture_gap
            def push_contact_offset(self, rotation, direction):
                return .008 * np.asarray(direction)
        pose = PushStartPose([.089, .02, .05], [1., 0., 0.], np.diag([-1., -1., 1.]))
        return scan, Robot(), pose, pose.position + .023 * pose.direction

    def test_action_invalidates_only_local_evidence_and_preserves_other_entity(self):
        import copy
        scan, robot, pose, end = self.fixture()
        old = scan.grid.states.copy()
        unaffected = copy.deepcopy(scan.obstacles[1])
        update = scan.finish_push(robot, pose, end, copy.deepcopy(scan.obstacles[0]), timestamp=10.)
        self.assertEqual(update['affected_ids'], [1])
        np.testing.assert_allclose(update['predicted_shift'], [.02, 0., 0.], atol=1e-12)
        self.assertGreater(update['invalidated_cells'], 0)
        self.assertFalse(np.any(scan.grid.states == 1))
        np.testing.assert_array_equal(scan.grid.states[old == 2], 2)
        for name in ('minimum', 'maximum', 'possible_minimum', 'possible_maximum', 'color'):
            np.testing.assert_array_equal(getattr(scan.obstacles[1], name), getattr(unaffected, name))
        self.assertTrue(scan.obstacles[0].uncertain)
        self.assertFalse(scan.obstacles[1].uncertain)

    def test_fresh_moved_evidence_replaces_old_box_and_freezes_unaffected_updates(self):
        import copy
        scan, robot, pose, end = self.fixture()
        scan.finish_push(robot, pose, end, copy.deepcopy(scan.obstacles[0]), timestamp=10.)
        other = copy.deepcopy(scan.obstacles[1])
        moved = obstacle([.12, 0., .002], [.16, .04, .1], possible_low=[.12, 0., 0.], color=(0., 0., 1.))
        untouched = obstacle([.299, .1, .002], [.34, .14, .08], possible_low=[.299, .1, 0.], color=(1., 0., 0.))
        scan._update_obstacles(replace(observation(), obstacles=(moved, untouched), timestamp=11.))
        self.assertEqual(len(scan.obstacles), 2)
        self.assertEqual(scan.frame_obstacle_ids.tolist(), [1, 2])
        np.testing.assert_array_equal(scan.obstacles[0].minimum, moved.minimum)
        self.assertFalse(scan.obstacles[0].uncertain)
        self.assertTrue(scan.obstacles[0].relocated)
        np.testing.assert_array_equal(scan.obstacles[1].minimum, other.minimum)
        self.assertEqual(scan.obstacles[1].last_seen, other.last_seen)

    def test_rescan_preserves_platform_and_unknowns_and_restarts_existing_idle_exit(self):
        import copy
        scan, robot, pose, end = self.fixture()
        scan.finish_push(robot, pose, end, copy.deepcopy(scan.obstacles[0]), timestamp=10.)
        grid = scan.grid
        vertices = [v.copy() for v in scan.vertices]
        unknown = grid.states < 0
        scan._used_view_keys.add('old')
        scan._folded_selected = True
        scan._surface_exit_token = 'surface_idle_timeout'
        scan.resume_surface(timestamp=15.)
        self.assertIs(scan.grid, grid)
        np.testing.assert_array_equal(scan.vertices, vertices)
        np.testing.assert_array_equal(grid.states[unknown], -1)
        self.assertFalse(scan.complete)
        self.assertEqual(scan.phase, 'surface')
        self.assertFalse(scan._used_view_keys)
        self.assertFalse(scan._folded_selected)
        self.assertEqual(scan.surface_exit_reason, '')
        scan._advance_surface_time(30.)
        self.assertEqual(scan.surface_exit_reason, 'surface_idle_timeout')

    def test_continuous_return_guard_rejects_new_obstacle_between_clear_samples(self):
        from simulation import Simulation
        robot = object.__new__(Simulation)
        clearance = lambda q, **kwargs: abs(q[0] - .37) - .0001 - abs(kwargs['motion'][0])
        self.assertFalse(robot._clear_joint_path(np.array([[0.], [1.]]), clearance))
        self.assertTrue(robot._clear_joint_path(np.array([[0.], [.2]]), clearance))


class PushUnknownAreaTests(unittest.TestCase):
    def fixture(self):
        scan = PlatformScan()
        scan.plane = Plane(np.zeros(3), np.array([0., 0., 1.]))
        scan.vertices = [np.array(v) for v in ((0., 0., 0.), (.12, 0., 0.), (.12, .12, 0.), (0., .12, 0.))]
        scan.grid = PlaneGrid(scan.vertices, scan.plane.normal)
        low, high = np.array([.04, .04, 0.]), np.array([.06, .06, .1])
        scan.obstacles = [ObstacleBelief(1, low.copy(), high.copy(), low.copy(), high.copy(), np.zeros(3), True, 0.)]
        scan.grid.states[:] = 0
        return scan, scan.obstacles[0]

    def test_own_unknown_footprint_is_excluded_and_evidence_is_unchanged(self):
        scan, selected = self.fixture()
        centers = scan.grid.centers
        inside = np.all(centers[:, :2] > selected.minimum[:2], axis=1) & np.all(centers[:, :2] < selected.maximum[:2], axis=1)
        scan.grid.states[inside] = -1
        saved = scan.grid.states.copy()
        for direction in ([1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.]):
            self.assertAlmostEqual(scan.push_unknown_area(selected, direction, .01), 0., places=12)
        np.testing.assert_array_equal(scan.grid.states, saved)

    def test_partial_cell_counts_even_when_its_center_is_outside_the_sweep(self):
        scan, selected = self.fixture()
        selected.possible_maximum[0] = .0615
        scan.grid.states[:] = -1
        # 新进入宽0.5mm、长20mm的条带；格中心在x=61mm，落在条带外。
        self.assertAlmostEqual(scan.push_unknown_area(selected, [1., 0., 0.], .0005), 10e-6, places=12)

    def test_whole_footprint_width_counts_unknown_away_from_the_centerline(self):
        scan, selected = self.fixture()
        x, y = scan.grid.centers[:, :2].T
        scan.grid.states[(x > .06) & (x < .07) & (y > .052) & (y < .06)] = -1
        self.assertAlmostEqual(scan.push_unknown_area(selected, [1., 0., 0.], .01), 80e-6, places=12)

    def test_all_unknown_area_is_penalized_without_a_150_square_mm_priority_group(self):
        scan, _ = self.fixture()
        self.assertGreater(scan.push_score(.001, 0.), scan.push_score(.001, 149e-6))
        candidates = [('-X', 0., 115), ('+Y', 71e-6, 651), ('+X', 1174e-6, 672), ('-Y', 785e-6, 469)]
        order = sorted(candidates, key=lambda item: scan.push_gain_rank(item[2] * 4e-6, .015, item[1]))
        self.assertEqual([item[0] for item in order], ['+Y', '+X', '-Y', '-X'])

    def test_static_pose_uses_unknown_penalty_before_face_center_error(self):
        scan, selected = self.fixture()
        x, y = scan.grid.centers[:, :2].T
        scan.grid.states[(x > .06) & (x < .07) & (y > .04) & (y < .06)] = -1
        class Robot:
            push_contact_gap = finger_fixture_gap
            def push_contact_offset(self, rotation, direction):
                return .008 * direction
            def solve_push_start(self, selected, direction, gap, vertices, obstacles, **kwargs):
                center = (selected.possible_minimum + selected.possible_maximum) / 2
                axis = int(np.argmax(abs(direction)))
                center[axis] = (selected.possible_minimum if direction[axis] > 0 else selected.possible_maximum)[axis]
                center[2] += 0. if direction[0] > 0 else (.001 if direction[0] < 0 else .002)
                rotation = np.column_stack((-direction, [direction[1], -direction[0], 0.], [0., 0., 1.]))
                return PushStartPose(center - (.008 + gap) * direction, direction, rotation)
        robot = Robot()
        np.testing.assert_array_equal(scan.plan_push_start(1, robot, gap=.003).direction, [1., 0., 0.])
        np.testing.assert_array_equal(scan.plan_push(1, robot, gap=.003, distance=.01)[0].direction, [-1., 0., 0.])

    def test_under_limit_unknown_direction_can_provide_a_static_pose(self):
        scan, selected = self.fixture()
        scan.grid.states[:] = -1
        class Robot:
            push_contact_gap = finger_fixture_gap
            def push_contact_offset(self, rotation, direction):
                return .008 * direction
            def solve_push_start(self, selected, direction, gap, vertices, obstacles, **kwargs):
                if direction[0] != 1.:
                    return None
                return PushStartPose([.029, .05, .05], direction, np.diag([-1., -1., 1.]))
        self.assertIsNotNone(scan.plan_push(1, Robot(), gap=.003, distance=.01))

    def test_static_command_also_rejects_excess_unknown_before_pose_search(self):
        scan, _ = self.fixture()
        scan.grid.states[:] = -1
        scan.push_unknown_limit = 100e-6
        class Robot:
            def solve_push_start(self, *args, **kwargs):
                raise AssertionError('超限候选不能进入姿态搜索')
        self.assertIsNone(scan.plan_push(1, Robot(), gap=.003, distance=.01))


class PushGainTests(unittest.TestCase):
    def fixture(self):
        return PushUnknownAreaTests().fixture()

    def test_net_gain_precedes_length_and_equal_score_selects_shortest(self):
        scan, _ = self.fixture()
        candidates = [('short_low_gain', .00014, .002, 117e-6),
                      ('large_net_gain', .002688, .016, 1174e-6),
                      ('equal_net_long', .0016, .020, 400e-6),
                      ('equal_net_short', .0016, .010, 400e-6),
                      ('more_raw_gain_more_risk', .002, .010, 1400e-6)]
        order = sorted(candidates, key=lambda value: scan.push_gain_rank(*value[1:]))
        self.assertEqual([value[0] for value in order],
                         ['large_net_gain', 'equal_net_short', 'equal_net_long',
                          'more_raw_gain_more_risk', 'short_low_gain'])

    def test_weights_change_the_tradeoff_and_fractional_cells_are_retained(self):
        low_risk, high_gain = (.0008, .006, .0001), (.002, .006, .0014)
        scan = PlatformScan()
        self.assertLess(scan.push_gain_rank(*low_risk), scan.push_gain_rank(*high_gain))
        scan = PlatformScan(push_weights=(2., 1.))
        self.assertGreater(scan.push_gain_rank(*low_risk), scan.push_gain_rank(*high_gain))
        scan = PlatformScan(push_weights=(1., 2.))
        self.assertLess(scan.push_gain_rank(*low_risk), scan.push_gain_rank(*high_gain))
        self.assertAlmostEqual(PlatformScan().push_score(12e-6, 2e-6), 2.5)

    def test_hard_limit_includes_boundary_and_cannot_be_offset_by_high_gain(self):
        scan = PlatformScan()
        self.assertAlmostEqual(scan.push_score(.002, 1500e-6), 125.)
        self.assertEqual(scan.push_score(100., np.nextafter(1500e-6, np.inf)), -np.inf)
        scan = PlatformScan(push_unknown_limit=0.)
        self.assertGreater(scan.push_score(.001, 0.), 0.)
        self.assertEqual(scan.push_score(.001, 1e-10), -np.inf)

    def test_invalid_weights_limits_or_area_cannot_produce_positive_score(self):
        for weights in ((-1., 1.), (0., 0.), (np.nan, 1.), (1., np.inf), (1.,), (1., 1., 1.)):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                PlatformScan(push_weights=weights)
        for limit in (-1., np.nan, np.inf):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                PlatformScan(push_unknown_limit=limit)
        for gain, area in ((np.nan, 0.), (np.inf, 0.), (-1., 0.), (1., np.nan), (1., np.inf), (1., -1.)):
            self.assertEqual(PlatformScan().push_score(gain, area), -np.inf)

    def test_support_limit_keeps_whole_footprint_inside_in_both_polygon_orders(self):
        scan, selected = self.fixture()
        for reverse in (False, True):
            if reverse:
                scan.vertices.reverse()
            for direction, limit in (([1., 0., 0.], .06), ([-1., 0., 0.], .04),
                                     ([0., 1., 0.], .06), ([0., -1., 0.], .04)):
                with self.subTest(reverse=reverse, direction=direction):
                    self.assertAlmostEqual(scan.push_distance_limit(selected, direction), limit)
        selected.possible_minimum[0] = -.001
        self.assertEqual(scan.push_distance_limit(selected, [1., 0., 0.]), 0.)

    def test_gain_uses_real_visibility_union_and_preserves_all_evidence(self):
        scan, selected = self.fixture()
        scan.grid.states[:] = -1
        view = ViewCandidate('real', 'observed_history', np.zeros(6), np.array([.02, .05, .15]), np.eye(3))
        metadata = replace(observation(), image_shape=(240, 320), fovy=70.)
        grid_before, box_before = scan.grid.states.copy(), selected.possible_minimum.copy()
        one_gain, one_indices = scan.predict_push_gain(selected, np.array([1., 0., 0.]), .02, [view], metadata)
        many_gain, many_indices = scan.predict_push_gain(selected, np.array([1., 0., 0.]), .02, [view, view], metadata)
        self.assertGreater(one_gain, 0.)
        self.assertEqual(one_gain, many_gain)
        np.testing.assert_array_equal(one_indices, many_indices)
        np.testing.assert_array_equal(scan.grid.states, grid_before)
        np.testing.assert_array_equal(selected.possible_minimum, box_before)

    def search_fixture(self, *, blocked_approach=False, center_line_limit=.006):
        scan, selected = self.fixture()
        scan.predict_push_gain = lambda item, direction, distance, views, metadata: (min(distance, .012), np.arange(3))
        scan.push_unknown_area = lambda *args: 100e-6
        scan.check_push_route = lambda *args, **kwargs: .01
        class Robot:
            push_tracking_error = np.zeros(1)
            def __init__(self):
                self.pool_calls, self.joint_calls, self.approach_calls = [], [], []
            def push_contact_gap(self, pose, selected):
                return .003
            def _push_start_candidates(self, item, direction, gap, vertices, obstacles, *, above=None):
                self.pool_calls.append(tuple(direction))
                if direction[0] != 1.:
                    return []
                return [(i, PushStartPose([.02, .05 + .001 * i, .05], direction, np.diag([-1., -1., 1.])),
                         np.array([float(i)])) for i in range(2)]
            def _push_start_joints(self, pose):
                index = int(round((pose.position[1] - .05) / .001))
                self.joint_calls.append(index)
                return np.array([float(index)])
            def _push_cartesian_path(self, pose, end, *, start):
                distance = float((end - pose.position) @ pose.direction) - .003
                # 最近面中点的姿态不能完成长推；偏移1mm的姿态可完成10mm。
                limit = .010 if start[0] == 1. or blocked_approach else center_line_limit
                return np.array([start, start + distance]) if distance <= limit + 1e-9 else None
            def _push_start_path(self, goal, clearance, *, tracking_error):
                np.testing.assert_array_equal(tracking_error, self.push_tracking_error)
                self.approach_calls.append(int(goal[0]))
                return None if blocked_approach and goal[0] == 0. else np.array([goal, goal])
            def _start_pose_clearance(self, *args, **kwargs):
                return .01
        return scan, selected, Robot()

    def test_joint_length_search_uses_alternative_pose_when_center_pose_fails(self):
        scan, selected, robot = self.search_fixture(center_line_limit=0.)
        pose, end, snapshot = scan.plan_push(1, robot, gap=.003, views=[object()], observation=object())
        self.assertAlmostEqual(float((end - pose.position) @ pose.direction) - .003, .010)
        self.assertAlmostEqual(pose.position[1], .051)
        self.assertEqual(set(robot.pool_calls), {(1., 0., 0.), (-1., 0., 0.),
                                                 (0., 1., 0.), (0., -1., 0.)})
        self.assertTrue({0, 1}.issubset(set(robot.joint_calls)))
        self.assertIn(1, robot.approach_calls)
        lengths = [item['distance_m'] for item in scan.push_evaluations if item['direction'] == '+X']
        self.assertTrue(any(abs(value - .010) < 1e-12 for value in lengths))
        self.assertTrue(all(0. < value <= .06 + 1e-12 for value in lengths))
        np.testing.assert_allclose(np.asarray(lengths) / .002, np.round(np.asarray(lengths) / .002), atol=1e-10)
        self.assertEqual(next(x for x in scan.push_evaluations if x['status'] == 'selected')['selected_start_candidate'], 1)
        snapshot.possible_minimum[:] = -1.
        np.testing.assert_array_equal(selected.possible_minimum, [.04, .04, 0.])

    def test_failed_extension_keeps_short_push_and_searches_another_contact_pose(self):
        scan, _, robot = self.search_fixture()
        pose, end, _ = scan.plan_push(1, robot, gap=.003, views=[object()], observation=object())
        self.assertAlmostEqual(float((end-pose.position) @ pose.direction)-.003, .010)
        self.assertAlmostEqual(pose.position[1], .051)
        self.assertEqual(set(robot.approach_calls), {0, 1})
        self.assertNotIn('stop_reason', scan.push_search_report)
        self.assertTrue(any(entry.get('stop_reason') == 'short_push_extension_rejected'
                            and entry['selected_start_candidate'] == 0 for entry in scan.push_evaluations))
        self.assertTrue(any(entry['status'] == 'qualified' and entry['direction'] == '+X'
                            and entry['selected_start_candidate'] == 0 for entry in scan.push_evaluations))

    def test_failed_extension_does_not_stop_a_more_useful_direction(self):
        scan, selected, robot = self.search_fixture()
        original = robot._push_start_candidates
        def candidates(item, direction, gap, vertices, obstacles, **kwargs):
            if direction[1] == 1.:
                return [(0., PushStartPose([.02, .051, .05], direction,
                    np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])), np.array([1.]))]
            return original(item, direction, gap, vertices, obstacles, above=kwargs.get('above'))[:1]
        robot._push_start_candidates = candidates
        pose, end, _ = scan.plan_push(1, robot, gap=.003, views=[object()], observation=object())
        np.testing.assert_array_equal(pose.direction, [0., 1., 0.])
        self.assertAlmostEqual(float((end-pose.position) @ pose.direction)-.003, .010)
        self.assertTrue(any(entry.get('stop_reason') == 'short_push_extension_rejected'
                            and entry['direction'] == '+X' for entry in scan.push_evaluations))

    def test_failed_approach_does_not_hide_another_usable_pose(self):
        scan, _, robot = self.search_fixture(blocked_approach=True)
        command = scan.plan_push(1, robot, gap=.003, views=[object()], observation=object())
        self.assertEqual(len(command), 3)
        self.assertAlmostEqual(command[0].position[1], .051)
        self.assertTrue({0, 1}.issubset(set(robot.approach_calls)))

    def test_missing_observation_history_cannot_generate_action(self):
        scan, _, robot = self.search_fixture()
        self.assertIsNone(scan.plan_push(1, robot, gap=.003))
        self.assertIsNone(scan.plan_push(1, robot, gap=.003, views=[object()]))
        self.assertEqual(robot.pool_calls, [])

    def test_no_predicted_gain_cannot_generate_action(self):
        scan, _, robot = self.search_fixture()
        scan.predict_push_gain = lambda *args: (0., np.empty(0, dtype=int))
        self.assertIsNone(scan.plan_push(1, robot, gap=.003, views=[object()], observation=object()))
        self.assertEqual(robot.joint_calls, [])

    def test_excess_unknown_rejects_even_huge_gain_before_route_search(self):
        scan, _, robot = self.search_fixture()
        scan.predict_push_gain = lambda *args: (100., np.arange(3))
        scan.push_unknown_area = lambda *args: scan.push_unknown_limit + 1e-6
        self.assertIsNone(scan.plan_push(1, robot, gap=.003, views=[object()], observation=object()))
        self.assertEqual(robot.joint_calls, [])
        self.assertTrue(all(x['status'] == 'unknown_sweep_limit_exceeded' for x in scan.push_evaluations if 'distance_m' in x))

    def test_nonpositive_net_gain_rejects_before_route_search(self):
        for area in (100e-6, 200e-6):
            scan, _, robot = self.search_fixture()
            scan.predict_push_gain = lambda *args: (100e-6, np.arange(3))
            scan.push_unknown_area = lambda *args: area
            self.assertIsNone(scan.plan_push(1, robot, gap=.003, views=[object()], observation=object()))
            self.assertEqual(robot.joint_calls, [])
            self.assertTrue(all(x['status'] == 'nonpositive_net_gain' for x in scan.push_evaluations if 'distance_m' in x))

    def test_route_proof_rejects_empty_and_single_point_paths(self):
        scan, _, _ = self.search_fixture()
        for path in (None, [], [np.zeros(6)]):
            self.assertFalse(scan.push_path_clear(None, None, None, None, path))


class PushSearchResumeTests(unittest.TestCase):
    def fixture(self):
        scan, selected, robot = PushGainTests().search_fixture()
        scan.push_path_clear = lambda *args: False
        return scan, selected, robot, [object()], object()

    def test_completed_rejections_are_not_recomputed_and_old_report_is_owned(self):
        from copy import deepcopy
        scan, _, robot, views, metadata = self.fixture()
        self.assertIsNone(scan.plan_push(1, robot, gap=.003, views=views, observation=metadata))
        original = scan.push_search_report
        snapshot = deepcopy(original)
        calls = list(robot.joint_calls)
        self.assertGreater(len(calls), 0)
        self.assertIsNone(scan.plan_push(1, robot, gap=.003, views=views, observation=metadata))
        self.assertTrue(scan.push_search_report['resumed'])
        self.assertEqual(scan.push_search_report['new_deep_checks'], 0)
        self.assertGreater(scan.push_search_report['retained_candidate_checks'], 0)
        self.assertTrue(scan.push_search_report['continuation_exhausted'])
        self.assertEqual(robot.joint_calls, calls)
        self.assertEqual(original, snapshot)

    def test_changed_belief_parameters_or_robot_discard_old_proof(self):
        for change in ('grid', 'obstacle', 'gap', 'tracking', 'robot', 'joints', 'joint_velocity', 'joint_control'):
            with self.subTest(change=change):
                scan, selected, robot, views, metadata = self.fixture()
                if change in ('joints', 'joint_velocity', 'joint_control'):
                    setattr(robot, change, np.zeros(6))
                self.assertIsNone(scan.plan_push(1, robot, gap=.003, views=views, observation=metadata))
                gap = .003
                if change == 'grid': scan.grid.states[0] = -1 if scan.grid.states[0] != -1 else 0
                if change == 'obstacle': selected.possible_minimum[0] += .0001
                if change == 'gap': gap = .004
                if change == 'tracking': robot.push_tracking_error = np.array([.001])
                if change == 'robot': robot = PushGainTests().search_fixture()[2]
                if change in ('joints', 'joint_velocity', 'joint_control'):
                    getattr(robot, change)[0] = .001
                count = len(robot.joint_calls)
                self.assertIsNone(scan.plan_push(1, robot, gap=gap, views=views, observation=metadata))
                self.assertFalse(scan.push_search_report['resumed'])
                self.assertEqual(scan.push_search_report['retained_candidate_checks'], 0)
                self.assertGreater(len(robot.joint_calls), count)

    def test_timeout_gets_more_time_and_cached_path_but_rejection_is_final(self):
        import os
        import time
        import planning
        from unittest.mock import patch
        scan, _, robot, views, metadata = self.fixture()
        original = planning._push_job
        timed_out, visits = True, []
        def job(snapshot, task, worker=None):
            if task['kind'] == 'seeds': return original(snapshot, task, worker)
            visits.append((task['retry_index'], task['deadline'] - time.monotonic(), task.get('prefix')))
            return dict(kind='deep', branch=task['branch'], pid=os.getpid(), affinity=[0],
                        status='timed_out' if timed_out else 'push_route_blocked',
                        path=np.array([[0.], [task['distance']]]))
        with patch.object(planning, '_push_job', job):
            self.assertIsNone(scan.plan_push(1, robot, gap=.003, views=views, observation=metadata))
            first = len(visits)
            self.assertGreater(first, 0)
            self.assertTrue(all(index == 0 and 9.9 < budget <= 10. for index, budget, _ in visits))
            timed_out = False
            self.assertIsNone(scan.plan_push(1, robot, gap=.003, views=views, observation=metadata))
            self.assertEqual(len(visits), 2 * first)
            self.assertTrue(all(index == 1 and 19.9 < budget <= 20. and prefix is not None
                                for index, budget, prefix in visits[first:]))
            self.assertIsNone(scan.plan_push(1, robot, gap=.003, views=views, observation=metadata))
            self.assertEqual(len(visits), 2 * first)
            self.assertEqual(scan.push_search_report['new_deep_checks'], 0)

    def test_resume_uses_untried_generated_seeds_instead_of_repeating_batches(self):
        scan, _, robot, views, metadata = self.fixture()
        original = robot._push_start_candidates
        batches = []
        def seeds(item, direction, gap, vertices, obstacles, *, above=None, seed_indices=None):
            batches.append(tuple(seed_indices))
            return original(item, direction, gap, vertices, obstacles, above=above) if 0 in seed_indices else []
        robot._push_start_candidates = seeds
        self.assertIsNone(scan.plan_push(1, robot, gap=.003, views=views, observation=metadata))
        first = len(batches)
        self.assertEqual({index for batch in batches for index in batch}, set(range(24)))
        self.assertIsNone(scan.plan_push(1, robot, gap=.003, views=views, observation=metadata))
        self.assertEqual({index for batch in batches[first:] for index in batch}, set(range(24, 40)))
        self.assertTrue(scan.push_search_report['continuation_exhausted'])


class GraspPushGainTests(unittest.TestCase):
    def fixture(self, *, two_blockers=False):
        scan = PlatformScan()
        low, high = np.array([.05, -.01, .01]), np.array([.07, .01, .22])
        selected = ObstacleBelief(1, low.copy(), high.copy(), low.copy(), high.copy(),
                                 np.array([.1, .7, 1.]), True, 0.)
        scan.obstacles = [selected]
        blocked = {1: ['approach', 'descent']}
        if two_blockers:
            low, high = np.array([-.07, -.01, .01]), np.array([-.05, .01, .22])
            scan.obstacles.append(ObstacleBelief(2, low.copy(), high.copy(), low.copy(), high.copy(),
                                                 np.array([1., .3, .1]), True, 0.))
            blocked[2] = ['approach']
        scan._grasp_clearance_routes = [dict(index=0, blocked=blocked,
            boxes=(np.array([[-.1, -.1, 0.]]), np.array([[.1, .1, .4]])))]
        scan._push_gain_context = {}
        return scan, selected

    def test_reverse_push_cannot_claim_progress_toward_its_own_far_exit(self):
        scan, selected = self.fixture()
        toward = scan._push_grasp_gain(None, selected, np.array([1., 0., 0.]), .02)
        self.assertAlmostEqual(toward['grasp_clearance_gain_m'], .02)
        self.assertIsNone(scan._push_grasp_gain(None, selected, np.array([-1., 0., 0.]), .02))
        self.assertIsNone(scan._push_grasp_gain(None, selected, np.array([0., -1., 0.]), .04))

    def test_different_directions_share_workspace_and_baseline(self):
        scan, selected = self.fixture()
        scan._grasp_clearance_routes.append(dict(index=1, blocked={1: ['approach']},
            boxes=(np.array([[-.1, -.5, 0.]]), np.array([[.1, .5, .4]]))))
        rows = [scan._push_grasp_gain(None, selected, np.array(vector), distance) for vector, distance in
                (([1., 0., 0.], .02), ([0., -1., 0.], .1), ([0., 1., 0.], .1))]
        self.assertTrue(all(row['grasp_route_pose'] == 0 for row in rows))
        self.assertTrue(all(abs(row['grasp_workspace_before_m'] - .05) < 1e-12 for row in rows))
        # 长度搜索仍使用候选方向的退出量，不能拿共同收益的最短出口替代它。
        self.assertAlmostEqual(rows[1]['required_clear_before_m'], .11)
        self.assertAlmostEqual(rows[1]['required_clear_after_m'], .01)
        self.assertAlmostEqual(rows[1]['grasp_clearance_gain_m'], .04)

    def test_other_blockers_remain_in_common_workspace_cost(self):
        scan, selected = self.fixture(two_blockers=True)
        row = scan._push_grasp_gain(None, selected, np.array([1., 0., 0.]), .05)
        self.assertAlmostEqual(row['required_clear_after_m'], 0.)
        self.assertAlmostEqual(row['grasp_workspace_before_m'], .1)
        self.assertAlmostEqual(row['grasp_workspace_after_m'], .05)
        other = scan._push_grasp_gain(None, scan.obstacles[1], np.array([-1., 0., 0.]), .02)
        self.assertEqual(row['grasp_route_pose'], other['grasp_route_pose'])
        self.assertEqual(row['grasp_workspace_before_m'], other['grasp_workspace_before_m'])

    def test_remaining_improvement_precedes_raw_predicted_displacement(self):
        common = dict(objective='grasp_route', required_clear_after_m=.02,
                      swept_unknown_area_m2=100e-6, distance_m=.04)
        useful = dict(common, grasp_clearance_gain_m=.02, grasp_workspace_after_m=.03, predicted_motion_m=.02)
        long = dict(common, grasp_clearance_gain_m=.001, grasp_workspace_after_m=.049, predicted_motion_m=.1)
        self.assertLess(PlatformScan.push_plan_rank(useful), PlatformScan.push_plan_rank(long))
        clear = dict(long, grasp_workspace_clear=True)
        self.assertLess(PlatformScan.push_plan_rank(clear), PlatformScan.push_plan_rank(useful))

    def test_fixed_workspace_does_not_switch_to_score_an_unrelated_blocker(self):
        scan, selected = self.fixture(two_blockers=True)
        scan._grasp_clearance_routes.append(dict(index=1, blocked={2: ['approach']},
            boxes=(np.array([[-.1, -.1, 0.]]), np.array([[0., .1, .4]]))))
        self.assertEqual(scan._grasp_push_workspace()[0]['index'], 1)
        self.assertIsNone(scan._push_grasp_gain(None, selected, np.array([1., 0., 0.]), .02))
        old = [(x.possible_minimum.copy(), x.possible_maximum.copy()) for x in scan.obstacles]
        row = scan._push_grasp_gain(None, scan.obstacles[1], np.array([-1., 0., 0.]), .02)
        self.assertEqual(row['grasp_route_pose'], 1)
        for item, (low, high) in zip(scan.obstacles, old):
            np.testing.assert_array_equal(item.possible_minimum, low)
            np.testing.assert_array_equal(item.possible_maximum, high)


class PushStartTests(unittest.TestCase):
    def test_platform_padding_rejects_submillimeter_top_and_side_clearance(self):
        import copy
        import mujoco
        from simulation import Simulation
        vertices = np.array([[.16, -.04, .05], [.24, -.04, .05],
                             [.24, .04, .05], [.16, .04, .05]])
        for axis, position in ((0, [.245, 0., .025]), (2, [.2, 0., .055])):
            with self.subTest(axis=axis):
                spec = mujoco.MjSpec()
                spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                                        pos=[.2, 0., .025], size=[.04, .04, .025])
                body = spec.worldbody.add_body(pos=position)
                body.add_joint(type=mujoco.mjtJoint.mjJNT_SLIDE, axis=np.eye(3)[axis].tolist())
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.005, 0., 0.], mass=.1)
                robot = object.__new__(Simulation)
                robot.model = spec.compile()
                robot.data = mujoco.MjData(robot.model)
                robot.scratch = mujoco.MjData(robot.model)
                robot.distance_model = copy.copy(robot.model)
                robot.distance_model.geom_contype[:] = 0
                robot.distance_model.geom_conaffinity[:] = 0
                robot.distance_data = mujoco.MjData(robot.distance_model)
                robot.distance_proxy = 0
                robot.robot_geom = np.array([False, True])
                robot.route_geoms = np.array([1])
                robot.route_radius = np.array([1.])
                robot.route_joint_mask = np.ones((1, 1), dtype=bool)
                saved_vertices = vertices.copy()
                clearance = robot._start_pose_clearance(np.array([.0005]), vertices, (), motion=np.zeros(1))
                self.assertLess(clearance, 0., '真实不碰撞的0.5毫米间隙仍应被规划膨胀拒绝')
                self.assertEqual(robot._contact(robot.scratch, tolerance=0.), '')
                self.assertGreater(robot._start_pose_clearance(np.array([.0015]), vertices, (),
                                                               motion=np.zeros(1)), 0.)
                np.testing.assert_array_equal(vertices, saved_vertices)

    def test_push_command_owns_obstacle_snapshot_and_includes_only_one_precontact_gap(self):
        scan = PlatformScan()
        scan.plane = Plane(np.array([0., 0., .05]), np.array([0., 0., 1.]))
        scan.vertices = [np.array(v) for v in ((.09, -.27, .05), (.37, -.27, .05),
                                              (.37, .27, .05), (.09, .27, .05))]
        scan.grid = PlaneGrid(scan.vertices, scan.plane.normal)
        scan.grid.states[:] = 0
        scan.obstacles = [ObstacleBelief(1, np.array([.24, -.16, .05]), np.array([.3, -.08, .26]),
                                        np.array([.24, -.16, .05]), np.array([.3, -.08, .26]),
                                        np.zeros(3), True, 0.)]
        class Robot:
            push_contact_depth = .008
            push_contact_gap = finger_fixture_gap
            def push_contact_offset(self, rotation, direction):
                return self.push_contact_depth * np.asarray(direction)
            def solve_push_start(self, selected, direction, gap, vertices, obstacles, *, travel):
                self.asserted_travel = travel
                if not np.array_equal(direction, [1., 0., 0.]):
                    return None
                return PushStartPose([.229, -.12, .095], direction, np.diag([-1., -1., 1.]))
        robot = Robot()
        pose, end, selected = scan.plan_push(1, robot, gap=.003, distance=.020)
        self.assertAlmostEqual(robot.asserted_travel, .023)
        np.testing.assert_allclose(end - pose.position, [.023, 0., 0.])
        selected.possible_minimum[:] = 0.
        np.testing.assert_array_equal(scan.obstacles[0].possible_minimum, [.24, -.16, .05])
        self.assertIsNone(scan.plan_push(1, robot, gap=.003, distance=.10), '物体终点不能越过平台支撑')
        for distance in (0., -.02, np.inf, np.nan):
            with self.assertRaises(ValueError):
                scan.plan_push(1, robot, gap=.003, distance=distance)

    def test_predicted_object_swept_box_subtracts_gap_and_keeps_other_obstacles(self):
        scan = PlatformScan()
        selected = ObstacleBelief(1, np.array([.24, -.16, .05]), np.array([.3, -.08, .26]),
                                 np.array([.24, -.16, .05]), np.array([.3, -.08, .26]), np.zeros(3), True, 0.)
        other = ObstacleBelief(2, np.ones(3), np.ones(3) * 2., np.ones(3), np.ones(3) * 2., np.ones(3), True, 0.)
        scan.obstacles = [selected, other]
        pose = PushStartPose([.229, -.12, .095], [1., 0., 0.], np.diag([-1., -1., 1.]))
        class Robot:
            push_contact_depth = .008
            push_contact_gap = finger_fixture_gap
            push_tracking_error = np.zeros(6)
            def push_contact_offset(self, rotation, direction):
                return self.push_contact_depth * np.asarray(direction)
            def _start_pose_clearance(self, q, vertices, boxes, *, motion, pushing, tracking_error):
                self.boxes, self.pushing = boxes, pushing
                np.testing.assert_array_equal(tracking_error, self.push_tracking_error)
                return .01
        robot = Robot()
        scan.check_push_route(robot, pose, pose.position + .023 * pose.direction, selected,
                              np.zeros(6), .5, motion=np.zeros(6), interval=(.4, .6))
        np.testing.assert_allclose(robot.boxes[0].possible_minimum, selected.possible_minimum + [.0062, 0., 0.])
        np.testing.assert_allclose(robot.boxes[0].possible_maximum, selected.possible_maximum + [.0108, 0., 0.])
        self.assertIs(robot.boxes[1], other)
        self.assertEqual(robot.pushing, 1)
        np.testing.assert_array_equal(selected.possible_minimum, [.24, -.16, .05])

    def test_executor_keeps_three_field_command_and_executes_only_checked_path(self):
        from types import SimpleNamespace
        from simulation import Simulation
        pose = PushStartPose([.23, -.09, .13], [1., 0., 0.], np.diag([-1., -1., 1.]))
        for blocked in (False, True):
            with self.subTest(blocked=blocked):
                robot = object.__new__(Simulation)
                robot.qindices = np.arange(5)
                robot.camera_id = 0
                robot.data = SimpleNamespace(qpos=np.zeros(6), cam_xpos=np.zeros((1, 3)))
                goal = np.r_[np.arange(1, 6) * .1, 0.]
                robot._push_start_joints = lambda command: goal.copy()
                robot._push_start_error = lambda command, target, *, clearance: ''
                guard = object()
                def plan_path(target, clearance, **kwargs):
                    self.assertIs(clearance, guard)
                    np.testing.assert_array_equal(target, goal)
                    np.testing.assert_array_equal(kwargs['tracking_error'], robot.push_tracking_error)
                    return None if blocked else np.array([robot.data.qpos.copy(), goal])
                robot._push_start_path = plan_path
                calls = []
                def move(step_goal, on_frame=None, *, record, contact_tolerance, hold_reference):
                    self.assertFalse(record)
                    self.assertEqual(contact_tolerance, 0.)
                    self.assertTrue(callable(hold_reference))
                    changed = np.flatnonzero(step_goal != robot.data.qpos).tolist()
                    self.assertEqual(changed, [0, 1, 2, 3, 4])
                    calls.append(changed)
                    np.testing.assert_array_equal(step_goal, goal)
                    robot.data.qpos[:] = step_goal
                    return MotionResult('reached', np.zeros(3))
                robot._move_joints = move
                result = robot.move_push_start(pose, clearance=guard)
                self.assertEqual(len(calls), 0 if blocked else 1)
                self.assertEqual(result.status, 'unreachable' if blocked else 'reached')
                self.assertEqual(robot.data.qpos[5], 0.)

    def test_bidirectional_path_avoids_middle_collision_with_clear_endpoints(self):
        from types import SimpleNamespace
        from simulation import Simulation
        robot = object.__new__(Simulation)
        robot.qindices = np.arange(2)
        robot.arm_joints = np.arange(2)
        start, goal = np.array([-.8, 0.]), np.array([.8, 0.])
        robot.data = SimpleNamespace(qpos=start.copy())
        robot.model = SimpleNamespace(jnt_range=np.array([[-1., 1.], [-1., 1.]]))
        low, high = np.array([-.1, -.3]), np.array([.1, .3])
        def clearance(q, *, motion=None):
            distance = float(np.maximum(low - q, q - high).max())
            return distance if motion is None else distance - np.max(abs(motion))
        self.assertGreater(clearance(start), 0.)
        self.assertGreater(clearance(goal), 0.)
        self.assertLess(clearance((start + goal) / 2), 0.)
        path = robot._push_start_path(goal, clearance)
        self.assertIsNotNone(path)
        self.assertGreater(len(path), 2)
        np.testing.assert_array_equal(path[0], start)
        np.testing.assert_allclose(path[-1], goal, atol=1e-12)
        np.testing.assert_array_equal(robot.data.qpos, start)
        for a, b in zip(path[:-1], path[1:]):
            self.assertTrue(all(clearance(a + s * (b - a)) > 0. for s in np.linspace(0, 1, 101)))
        self.assertIsNone(robot._push_start_path(np.zeros(2), clearance))

    def test_arrival_handoff_keeps_nominal_goal_and_original_tracking_guard(self):
        import mujoco
        from unittest.mock import Mock, patch
        from simulation import Simulation
        for fraction in (0., .5, 2.):
            with self.subTest(actual_error_fraction=fraction):
                robot = Simulation(planning_only=True, arm_motion='ideal')
                try:
                    goal = np.array([0., -.6, .6, np.pi / 2, 0., 0.])
                    nominal = goal.copy()
                    robot._set_scratch(goal)
                    site = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_SITE, 'fixed_finger_push')
                    rotation = robot.scratch.site_xmat[site].reshape(3, 3).copy()
                    pose = PushStartPose(robot.scratch.site_xpos[site], -rotation[:, 0], rotation)
                    robot._push_start_joints = Mock(return_value=goal)
                    robot._push_start_path = lambda target, guard, **kw: np.array([robot.joints, target])
                    def arrive(target, *args, **kwargs):
                        robot.data.qpos[:6] = target
                        robot.data.ctrl[:] = target
                        mujoco.mj_forward(robot.model, robot.data)
                        return MotionResult('reached', robot.camera_position)
                    robot._move_joints = arrive
                    arrival = robot.move_push_start(pose, clearance=lambda *a, **kw: .01)
                    self.assertEqual(arrival.status, 'reached', arrival.reason)
                    # 求解器返回数组随后改变，实际误差仍必须围绕原验收解检查。
                    goal[0] += .2
                    robot.data.qpos[4] += fraction * robot.push_tracking_error[4]
                    mujoco.mj_forward(robot.model, robot.data)
                    robot._push_start_joints = Simulation._push_start_joints.__get__(robot)
                    # 预测准备和正式执行通过同一入口读取名义起姿，公开副本不会修改交接。
                    cached = robot._push_start_joints(pose)
                    np.testing.assert_array_equal(cached, nominal)
                    cached[0] += .1
                    np.testing.assert_array_equal(robot._push_start_joints(pose), nominal)
                    def path(command, end, *, start):
                        np.testing.assert_array_equal(start, nominal)
                        return np.array([start, start])
                    robot._push_cartesian_path = Mock(side_effect=path)
                    guard, notification = Mock(return_value=-1.), Mock()
                    with patch('scipy.optimize.least_squares', side_effect=AssertionError('交接不应重新求逆解')):
                        result = robot.move_push(pose, pose.position + .001 * pose.direction, None,
                                                 clearance=guard, on_start=notification)
                    self.assertEqual(result.status, 'blocked')
                    self.assertEqual(result.reason, '实际起姿关节误差超出推动规划包络' if fraction > 1.
                                     else '固定姿态推动路线的整臂预检受阻')
                    self.assertEqual(robot._push_cartesian_path.call_count, int(fraction <= 1.))
                    self.assertEqual(bool(guard.call_count), fraction <= 1.)
                    notification.assert_not_called()
                    self.assertEqual(robot.moves, 0)
                    # 被拒绝的交接也只消费一次，重试不能复用旧证明。
                    robot._push_start_joints = Mock(return_value=None)
                    retry = robot.move_push(pose, pose.position + .001 * pose.direction, None, clearance=guard)
                    self.assertEqual(retry.status, 'unreachable')
                    robot._push_start_joints.assert_called_once()
                finally:
                    robot.close()

    def test_failed_arrival_or_changed_command_cannot_reuse_previous_handoff(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from simulation import Simulation
        pose = PushStartPose([.23, -.09, .13], [1., 0., 0.], np.diag([-1., -1., 1.]))
        for changed in (False, True):
            with self.subTest(changed_command=changed):
                robot = Simulation(planning_only=True)
                try:
                    robot._push_start_anchor = tuple(value.copy() for value in
                                                    (pose.position, pose.direction, pose.rotation, np.ones(6)))
                    with patch('scipy.optimize.least_squares', return_value=SimpleNamespace(x=np.zeros(5))) as solve:
                        if changed:
                            command = PushStartPose(pose.position + [.001, 0., 0.], pose.direction, pose.rotation)
                        else:
                            failure = robot.move_push_start(pose, clearance=lambda *a, **kw: .01)
                            self.assertEqual(failure.status, 'unreachable')
                            solve.reset_mock()
                            command = pose
                        result = robot.move_push(command, command.position + .001 * command.direction, None,
                                                 clearance=lambda *a, **kw: .01)
                        self.assertEqual(result.status, 'unreachable')
                        self.assertGreater(solve.call_count, 0)
                        self.assertEqual(robot.moves, 0)
                finally:
                    robot.close()

    def test_adaptive_edge_check_rejects_thin_obstacle_between_samples(self):
        from types import SimpleNamespace
        from simulation import Simulation
        robot = object.__new__(Simulation)
        robot.qindices = robot.arm_joints = np.arange(1)
        robot.data = SimpleNamespace(qpos=np.array([0.]))
        robot.model = SimpleNamespace(jnt_range=np.array([[-1., 1.]]))
        def clearance(q, *, motion=None):
            distance = abs(float(q[0]) - .113) - .0001
            return distance if motion is None else distance - abs(float(motion[0]))
        self.assertIsNone(robot._push_start_path(np.array([.8]), clearance, max_iterations=0))

    def test_interface_owns_arrays_and_rejects_invalid_postures(self):
        position, direction = np.array([.2, 0., .1]), np.array([2., 0., 0.])
        rotation = np.diag([-1., -1., 1.])
        pose = PushStartPose(position, direction, rotation)
        position[:] = 0.
        direction[:] = 0.
        rotation[:] = 0.
        np.testing.assert_allclose(pose.position, [.2, 0., .1])
        np.testing.assert_allclose(pose.direction, [1., 0., 0.])
        self.assertEqual(set(pose.to_dict()), {'position', 'direction', 'rotation'})
        with self.assertRaises(ValueError):
            pose.position[0] = 0.
        # 绕受力面法向转动不改变推向；覆盖水平边界及整个向下半空间。
        for degrees in (-90., -60., -1., 0., 1., 60., 90.):
            angle = np.deg2rad(degrees)
            roll = np.array([[1., 0., 0.], [0., np.cos(angle), -np.sin(angle)],
                             [0., np.sin(angle), np.cos(angle)]])
            with self.subTest(tip_degrees=degrees):
                horizontal_or_down = PushStartPose([.2, 0., .1], [1., 0., 0.],
                                                    np.diag([-1., -1., 1.]) @ roll)
                self.assertGreaterEqual(horizontal_or_down.rotation[2, 2], -1e-8)
        for degrees in (-90.01, 90.01):
            angle = np.deg2rad(degrees)
            roll = np.array([[1., 0., 0.], [0., np.cos(angle), -np.sin(angle)],
                             [0., np.sin(angle), np.cos(angle)]])
            with self.subTest(tip_degrees=degrees), self.assertRaises(ValueError):
                PushStartPose([.2, 0., .1], [1., 0., 0.], np.diag([-1., -1., 1.]) @ roll)
        angle = np.deg2rad(10.)
        tilt = np.array([[np.cos(angle), 0., np.sin(angle)], [0., 1., 0.],
                         [-np.sin(angle), 0., np.cos(angle)]])
        accepted = PushStartPose([.2, 0., .1], [1., 0., 0.], tilt @ np.diag([-1., -1., 1.]))
        self.assertGreater(accepted.rotation[2, 2], 0.)
        excessive = np.deg2rad(15.01)
        excessive_tilt = np.array([[np.cos(excessive), 0., np.sin(excessive)], [0., 1., 0.],
                                   [-np.sin(excessive), 0., np.cos(excessive)]])
        with self.assertRaises(ValueError):
            PushStartPose([.2, 0., .1], [1., 0., 0.], excessive_tilt @ np.diag([-1., -1., 1.]))
        for direction, rotation in (([0., 0., 0.], np.eye(3)),
                                    ([1., 0., 1.], np.eye(3)),
                                    ([1., 0., 0.], np.diag([-1., 1., -1.])),
                                    ([1., 0., 0.], np.eye(3) * 2)):
            with self.subTest(direction=direction, rotation=rotation.tolist()), self.assertRaises(ValueError):
                PushStartPose([.2, 0., .1], direction, rotation)

    def test_closest_feasible_face_uses_surface_gap_instead_of_reference_gap(self):
        scan = PlatformScan()
        scan.plane = Plane(np.array([0., 0., .05]), np.array([0., 0., 1.]))
        scan.vertices = [np.array(v) for v in ((.09, -.27, .05), (.37, -.27, .05),
                                              (.37, .27, .05), (.09, .27, .05))]
        scan.obstacles = [ObstacleBelief(1, np.array([.24, -.16, .05]), np.array([.3, -.08, .26]),
                                        np.array([.24, -.16, .05]), np.array([.3, -.08, .26]),
                                        np.zeros(3), True, 0.)]
        class Robot:
            push_contact_depth = .008
            push_contact_gap = finger_fixture_gap
            def push_contact_offset(self, rotation, direction):
                return self.push_contact_depth * np.asarray(direction)
            def solve_push_start(self, selected, direction, gap, vertices, obstacles):
                center = (selected.possible_minimum + selected.possible_maximum) / 2
                axis = int(np.argmax(abs(direction)))
                center[axis] = (selected.possible_minimum if direction[axis] > 0 else selected.possible_maximum)[axis]
                if direction[0] < 0:
                    return None
                # +Y 的可行点离中点最近；首个可行方向不能抢先返回。
                center[2] += .001 if direction[1] > 0 else .01
                rotation = np.column_stack((-direction, np.cross([0., 0., 1.], -direction), [0., 0., 1.]))
                return PushStartPose(center - (.008 + gap) * direction, direction, rotation)
        pose = scan.plan_push_start(1, Robot(), gap=.003)
        np.testing.assert_array_equal(pose.direction, [0., 1., 0.])
        self.assertAlmostEqual(pose.position[1], -.171)
        self.assertAlmostEqual(pose.position[2], .156)
        for gap in (0., -.003, np.nan, np.inf):
            with self.subTest(gap=gap), self.assertRaises(ValueError):
                scan.plan_push_start(1, Robot(), gap=gap)
        with self.assertRaises(ValueError):
            scan.plan_push_start(2, Robot(), gap=.003)
        scan.vertices = []
        self.assertIsNone(scan.plan_push_start(1, Robot(), gap=.003))


@unittest.skipUnless(INTEGRATION, "使用 --integration 运行实际静态整臂验证")
class PushStartSimulationTests(unittest.TestCase):
    def test_fixed_orientation_cartesian_path_and_preflight_failure_make_no_motion(self):
        import mujoco
        from simulation import Simulation
        robot = Simulation()
        try:
            pose = PushStartPose([.229, -.10, .095], [1., 0., 0.], np.diag([-1., -1., 1.]))
            q = robot._push_start_joints(pose)
            self.assertIsNotNone(q)
            robot.data.qpos[:] = q
            robot.data.ctrl[:] = q
            mujoco.mj_forward(robot.model, robot.data)
            before = robot.joints, robot.data.ctrl.copy(), float(robot.data.time)
            end = pose.position + .023 * pose.direction
            path = robot._push_cartesian_path(pose, end)
            self.assertIsNotNone(path)
            site = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_SITE, 'fixed_finger_push')
            for i, (a, b) in enumerate(zip(path[:-1], path[1:])):
                for f in np.linspace(0., 1., 9):
                    robot._set_scratch(a + f * (b - a))
                    target = pose.position + ((i + f) / (len(path) - 1)) * (end - pose.position)
                    self.assertLess(np.linalg.norm(robot.scratch.site_xpos[site] - target), .00005)
                    rotation = robot.scratch.site_xmat[site].reshape(3, 3)
                    self.assertLess(np.linalg.norm(rotation - pose.rotation), .002)
            for bad_end in (pose.position, pose.position - .01 * pose.direction, [1., 2.], end + [0., .001, 0.]):
                with self.assertRaises(ValueError):
                    robot._push_cartesian_path(pose, bad_end)
            scan, _, _, _ = PostPushBeliefTests().fixture()
            old_grid = scan.grid.states.copy()
            old_bounds = [(item.possible_minimum.copy(), item.possible_maximum.copy(), item.uncertain)
                          for item in scan.obstacles]
            starts = []
            def start(live):
                starts.append(float(live.data.time))
                scan.begin_push(live, pose, end, scan.obstacles[0], timestamp=float(live.data.time))
            result = robot.move_push(pose, end, None, clearance=lambda *a, **kw: -1., on_start=start)
            self.assertEqual(result.status, 'blocked')
            for a, b in zip(before, (robot.joints, robot.data.ctrl, robot.data.time)):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(robot.moves, 0)
            self.assertEqual(starts, [])
            self.assertIsNone(scan._motion_world)
            np.testing.assert_array_equal(scan.grid.states, old_grid)
            for item, old in zip(scan.obstacles, old_bounds):
                np.testing.assert_array_equal(item.possible_minimum, old[0])
                np.testing.assert_array_equal(item.possible_maximum, old[1])
                self.assertEqual(item.uncertain, old[2])
        finally:
            robot.close()

    def test_push_start_notification_is_once_after_checks_before_first_step(self):
        import mujoco
        from simulation import Simulation
        robot = Simulation()
        try:
            pose = PushStartPose([.229, -.10, .095], [1., 0., 0.], np.diag([-1., -1., 1.]))
            q = robot._push_start_joints(pose)
            self.assertIsNotNone(q)
            robot.data.qpos[:] = q
            robot.data.ctrl[:] = q
            mujoco.mj_forward(robot.model, robot.data)
            selected = ObstacleBelief(1, np.array([.3, .2, .05]), np.array([.32, .22, .1]),
                                     np.array([.3, .2, .05]), np.array([.32, .22, .1]),
                                     np.array([0., 0., 1.]), True, 0.)
            initial_time = float(robot.data.time)
            checks, starts, steps = [], [], []
            def clearance(*args, **kwargs):
                self.assertEqual(starts, [], '启动通知不能抢在最终预检之前')
                checks.append(1)
                return .01
            def start(live):
                self.assertTrue(checks)
                self.assertEqual(live.moves, 0)
                self.assertEqual(float(live.data.time), initial_time)
                starts.append(float(live.data.time))
            def step(live):
                self.assertEqual(starts, [initial_time])
                self.assertGreater(float(live.data.time), initial_time)
                steps.append(1)
            robot.move_push(pose, pose.position + .001 * pose.direction, selected,
                            clearance=clearance, on_start=start, on_step=step)
            self.assertEqual(starts, [initial_time])
            self.assertTrue(steps)
            self.assertEqual(robot.moves, 1)
        finally:
            robot.close()

    def test_environment_dofs_are_excluded_from_all_robot_state_and_route_outputs(self):
        import mujoco
        from simulation import Simulation
        spec = mujoco.MjSpec.from_file(str(Path(__file__).with_name('scene.xml')))
        body = spec.worldbody.add_body(name='movable', pos=[.27, -.12, .155])
        for suffix, axis in (('x', [1., 0., 0.]), ('y', [0., 1., 0.]), ('z', [0., 0., 1.])):
            body.add_joint(name='environment_' + suffix, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis, limited=False)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.03, .04, .105], mass=.1)
        robot = Simulation(spec)
        try:
            self.assertEqual(robot.data.qpos.shape, (9,))
            self.assertEqual(robot.joints.shape, (6,))
            self.assertEqual(robot.data.ctrl.shape, (6,))
            self.assertEqual(robot.route_joint_mask.shape[1], 6)
            before = robot.data.qpos.copy()
            goal = robot.joints
            snapshot = robot.joints
            snapshot[:] = 0.
            np.testing.assert_array_equal(robot.data.qpos, before)
            route = robot.route_geometry(goal)
            self.assertEqual(len(route), 2)
            np.testing.assert_array_equal(robot.data.qpos, before)
        finally:
            robot.close()

    @staticmethod
    def known_pose():
        return PushStartPose([.23149885299931025, -.09524624307000056, .09532721378011667],
                             [1., 0., 0.], np.diag([-1., -1., 1.]))

    @staticmethod
    def vertices():
        return np.array([[.09, -.27, .05], [.37, -.27, .05], [.37, .27, .05], [.09, .27, .05]])

    def test_synchronized_arrival_can_reach_from_a_nearby_safe_pose(self):
        import mujoco
        from simulation import Simulation
        robot = Simulation()
        try:
            # 旧夹具侵入1毫米台面膨胀。用独立运动学构造安全终点及其近邻，保留到达验收。
            target = np.array([0., -.6, .6, np.pi / 2, 0., 0.])
            robot._set_scratch(target)
            site = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_SITE, 'fixed_finger_push')
            rotation = robot.scratch.site_xmat[site].reshape(3, 3).copy()
            pose = PushStartPose(robot.scratch.site_xpos[site].copy(), -rotation[:, 0], rotation)
            self.assertGreater(robot._start_pose_clearance(target, self.vertices(), (), motion=np.zeros(6)), 0.)
            robot.data.qpos[:] = target
            robot.data.qpos[0] += .01
            robot.data.ctrl[:] = robot.data.qpos
            mujoco.mj_forward(robot.model, robot.data)
            self.assertGreater(robot._start_pose_clearance(robot.joints, self.vertices(), (), motion=np.zeros(6)), 0.)
            goal = robot._push_start_joints(pose)
            self.assertIsNotNone(goal)
            np.testing.assert_array_equal(robot.data.qpos, robot.data.ctrl)
            result = robot.move_push_start(pose, clearance=lambda q, **kw:
                                           robot._start_pose_clearance(q, self.vertices(), (), **kw))
            self.assertEqual(result.status, 'reached', result.reason)
            self.assertEqual(robot.moves, 1)
            self.assertEqual(robot.safety_stops, 0)
            site = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_SITE, 'fixed_finger_push')
            self.assertLess(np.linalg.norm(robot.data.site_xpos[site] - pose.position), .001)
            self.assertLess(abs(robot.data.qpos[5]), .0001)
        finally:
            robot.close()

    def test_blocked_belief_prevents_physical_arrival_without_using_world_truth(self):
        from simulation import Simulation
        robot = Simulation()
        try:
            before = robot.data.qpos.copy(), robot.data.time
            # 模拟环境仍为空；只有信念认为全机器人空间被另一实体占用。
            blocker = ObstacleBelief(2, np.array([-1., -1., -1.]), np.ones(3),
                                    np.array([-1., -1., -1.]), np.ones(3), np.zeros(3), True, 0.)
            result = robot.move_push_start(self.known_pose(), clearance=lambda q, **kw:
                                           robot._start_pose_clearance(q, self.vertices(), (blocker,), **kw))
            self.assertEqual(result.status, 'unreachable')
            np.testing.assert_array_equal(robot.data.qpos, before[0])
            self.assertEqual(robot.data.time, before[1])
            self.assertEqual(robot.moves, 0)
            self.assertEqual(robot.safety_stops, 0)
        finally:
            robot.close()

    def test_non_upward_initial_pose_and_independent_whole_arm_validation(self):
        import mujoco
        from simulation import Simulation
        spec = mujoco.MjSpec.from_file(str(Path(__file__).with_name('scene.xml')))
        spec.worldbody.add_geom(name='test_high', type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=(.27, -.12, .155), size=(.03, .04, .105))
        scan = PlatformScan()
        scan.plane = Plane(np.array([0., 0., .05]), np.array([0., 0., 1.]))
        scan.vertices = [np.array(v) for v in ((.09, -.27, .05), (.37, -.27, .05),
                                              (.37, .27, .05), (.09, .27, .05))]
        scan.obstacles = [ObstacleBelief(1, np.array([.24, -.16, .052]), np.array([.3, -.08, .26]),
                                        np.array([.24, -.16, .05]), np.array([.3, -.08, .26]),
                                        np.zeros(3), True, 0.)]
        class AuditSimulation(Simulation):
            def solve_push_start(self, *args):
                pose = super().solve_push_start(*args)
                if pose is not None:
                    solutions[json.dumps(pose.to_dict(), sort_keys=True)] = self.scratch.qpos.copy()
                return pose
        solutions = {}
        robot = AuditSimulation(spec)
        try:
            before = (robot.data.qpos.copy(), robot.data.qvel.copy(), robot.data.ctrl.copy(), robot.data.time)
            geometry = (robot.model.geom_size.copy(), robot.model.geom_pos.copy())
            pose = scan.plan_push_start(1, robot, gap=.003)
            self.assertIsNotNone(pose, '单高障碍必须能返回一个经过整臂检查的朝下起始姿态')
            q = solutions[json.dumps(pose.to_dict(), sort_keys=True)]
            truth = mujoco.MjData(robot.model)
            truth.qpos[:] = q
            mujoco.mj_forward(robot.model, truth)
            site = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_SITE, 'fixed_finger_push')
            np.testing.assert_allclose(pose.position, truth.site_xpos[site], atol=1e-9)
            np.testing.assert_allclose(pose.rotation, truth.site_xmat[site].reshape(3, 3), atol=1e-9)
            self.assertGreaterEqual(pose.rotation[2, 2], 0.)
            self.assertGreaterEqual((-pose.rotation[:, 0]) @ pose.direction, np.cos(np.deg2rad(15.)) - 1e-8)
            contact = pose.position + robot.push_contact_offset(pose.rotation, pose.direction)
            axis = int(np.argmax(abs(pose.direction)))
            face = (scan.obstacles[0].possible_minimum if pose.direction[axis] > 0 else scan.obstacles[0].possible_maximum)[axis]
            self.assertAlmostEqual((face - contact[axis]) * pose.direction[axis], .003, places=7)
            finger = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, 'fixed_finger_col')
            entity = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, 'test_high')
            self.assertAlmostEqual(mujoco.mj_geomDistance(robot.model, truth, finger, entity, .01, None),
                                   .003, places=6, msg='独立实体几何距离也必须是3毫米，倾斜边缘不能提前接触')
            self.assertTrue(all(c.dist > 0. for c in truth.contact
                                if robot.robot_geom[c.geom1] or robot.robot_geom[c.geom2]),
                            '独立真值检查不能出现整臂与自身、平台或障碍的碰撞')
            for own in robot.route_geoms:
                for entity in np.flatnonzero(~robot.robot_geom):
                    # 此查询只判定接触；大搜索半径会让远离台面的部分网格返回伪零值。
                    self.assertGreater(mujoco.mj_geomDistance(robot.model, truth, int(own), int(entity), 1e-6, None), 0.)
            for a, b in zip(before, (robot.data.qpos, robot.data.qvel, robot.data.ctrl, robot.data.time)):
                np.testing.assert_array_equal(a, b)
            for a, b in zip(geometry, (robot.model.geom_size, robot.model.geom_pos)):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(robot.moves, 0)
            # 爪根位置不受影响，但腕部出现另一实体时，整臂检查仍须拒绝。
            wrist = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, 'wrist_bracket_compact32_00')
            local, rotation = robot.model.geom_aabb[wrist], truth.geom_xmat[wrist].reshape(3, 3)
            center = truth.geom_xpos[wrist] + rotation @ local[:3]
            extent = abs(rotation) @ local[3:] + .001
            self.assertTrue(np.any(pose.position < center - extent) or np.any(pose.position > center + extent))
            blocker = ObstacleBelief(2, center - extent, center + extent, center - extent, center + extent,
                                    np.zeros(3), True, 0.)
            self.assertLessEqual(robot._start_pose_clearance(q, scan.vertices, [*scan.obstacles, blocker]), 0.)
        finally:
            robot.close()


@unittest.skipUnless(INTEGRATION, "使用 --integration 运行实际相机与机械臂测试")
class SimulationTests(unittest.TestCase):
    def test_missing_prescan_edges_are_collected_during_safe_bootstrap(self):
        from simulation import Simulation, continue_scan
        config = replace(ScanConfig(), surface_extra_seconds=None, surface_no_gain_seconds=15.)
        scan = PlatformScan(config)
        class PartialPrescan(Observation):
            def update(self, frame, *args, **kwargs):
                observed = super().update(frame, *args, **kwargs)
                # 强制预扫缺边，实际接入途中必须能累计新边而不中断安全运动。
                return replace(observed, edges=()) if scan.phase == 'prescan' else observed
        observer = PartialPrescan(config)
        robot = Simulation(capture_interval=config.capture_interval, obstacle_margin=config.obstacle_margin)
        try:
            result = continue_scan(scan, observer, robot)
            self.assertEqual(result.status, 'complete', result.reason)
            self.assertEqual(result.edge_kinds, ['segment'] * 4)
            self.assertEqual(sum(view['motion'] == 'reached' and view['kind'] == 'folded_prescan'
                                 for view in result.prescan_views), 15)
            self.assertGreater(result.prescan_grid_confirmed, 0)
            self.assertEqual(observer._prescan_frames, {})
            self.assertEqual(result.safety_stops, 0)
            self.assertLess(result.events.index('prescan_completed'), result.events.index('first_line'))
            self.assertGreaterEqual(result.coverage, .99)
        finally:
            observer.release()
            robot.close()

    def test_privileged_capture_exposes_only_visible_intrinsic_colors(self):
        import mujoco
        from simulation import Simulation
        initial = Simulation()
        try:
            camera = initial.capture()
            hidden_position = camera.camera_position + .4 * camera.camera_rotation[:, 2]
        finally:
            initial.close()
        scene = scene_with_obstacles('multiple')
        hidden_color = np.array([241, 8, 223], dtype=np.uint8)
        scene.worldbody.add_geom(name='unseen_color_probe', type=mujoco.mjtGeom.mjGEOM_BOX,
                                 pos=hidden_position, size=[.01] * 3, rgba=(* (hidden_color / 255.), 1.))
        robot = Simulation(scene)
        try:
            frame = robot.capture()
            finite = np.all(np.isfinite(frame.points), axis=-1)
            self.assertEqual(frame.entity_rgb.shape, frame.rgb.shape)
            self.assertTrue(np.all(frame.entity_rgb[~finite] == 0))
            self.assertTrue(np.any(finite))
            self.assertFalse(np.any(np.all(frame.entity_rgb == hidden_color, axis=-1)))
            self.assertTrue(np.any(np.all(frame.entity_rgb == np.round(np.array(ScanConfig().platform_rgb) * 255), axis=-1)))
            self.assertTrue(np.any(frame.entity_rgb[finite] != frame.rgb[finite]))
            first_rgb = frame.rgb.copy()
            np.testing.assert_array_equal(robot.capture().rgb, first_rgb)
        finally:
            robot.close()

    def test_initial_folded_pose_has_synchronized_control_and_first_frame_without_motion(self):
        from simulation import Simulation
        for factor in (None, 1, 3):
            with self.subTest(height_multiplier=factor):
                scene = None if factor is None else scene_with_obstacles('multiple', height_multiplier=factor)
                simulation = Simulation(scene)
                observer = Observation()
                try:
                    before = simulation.data.qpos.copy()
                    np.testing.assert_array_equal(before[simulation.qindices], np.deg2rad([0., -90., 10., 92., 0.]))
                    np.testing.assert_array_equal(simulation.data.ctrl, before)
                    np.testing.assert_array_equal(simulation.data.qvel, np.zeros(simulation.model.nv))
                    self.assertEqual(simulation.data.time, 0.)
                    self.assertEqual(simulation.moves, 0)
                    self.assertEqual(simulation._contact(simulation.data), '')
                    frame = simulation.capture()
                    self.assertEqual(frame.timestamp, 0.)
                    observed = observer.update(frame)
                    self.assertIsNotNone(observed.plane, '折叠初帧必须能识别工作平台')
                    check = lambda low, high, **kw: observer.check_route(low, high, [], **kw)
                    first = simulation.preview_prescan_view((0., -45.), 'prescan_00', check)
                    self.assertIsNotNone(first)
                    self.assertEqual(first.kind, 'folded_prescan', '初始化已折叠，不需要折叠接入动作')
                    np.testing.assert_allclose(first.joints, [0., -1.25, 0.4, 1.65, np.pi / 2, 0.], atol=1e-12)
                    # 三倍高场景的首帧应真实看到两个正前方障碍顶部，不能丢掉旧转姿观测。
                    if factor == 3:
                        self.assertEqual(len(observed.obstacles), 2)
                        self.assertTrue(all(item.height_known for item in observed.obstacles))
                        np.testing.assert_allclose(sorted(item.maximum[2] for item in observed.obstacles),
                                                   [.212, .260], atol=.002)
                    np.testing.assert_array_equal(simulation.data.qpos, before)
                    np.testing.assert_array_equal(simulation.data.ctrl, before)
                    self.assertEqual(simulation.data.time, 0.)
                    self.assertEqual(simulation.moves, 0)
                finally:
                    observer.release()
                    simulation.close()

    def test_folded_return_preserves_jaw_and_reuses_initial_arm_pose(self):
        import mujoco
        from simulation import Simulation
        simulation = Simulation()
        vertices = np.array([[.09, -.27, .05], [.37, -.27, .05],
                             [.37, .27, .05], [.09, .27, .05]])
        try:
            initial = simulation.joints
            simulation.data.qpos[0] = .02
            simulation.data.qpos[5] = .2
            simulation.data.ctrl[:] = simulation.joints
            mujoco.mj_forward(simulation.model, simulation.data)
            reached = simulation.move_folded(plane_center=vertices.mean(axis=0),
                clearance=lambda q, **kw: simulation._start_pose_clearance(q, vertices, (), **kw))
            self.assertEqual(reached.status, 'reached', reached.reason)
            np.testing.assert_allclose(simulation.joints[:5], initial[:5], atol=.015)
            self.assertAlmostEqual(simulation.joints[5], .2, delta=.015)
            self.assertEqual(simulation._contact(simulation.data, tolerance=0.), '')
            self.assertEqual(simulation.safety_stops, 0)
            self.assertIsNone(simulation.active_goal)
            self.assertIsNone(simulation.active_path)
        finally:
            simulation.close()

    def test_folded_return_rejects_blocked_goal_before_motion(self):
        import mujoco
        from simulation import Simulation
        simulation = Simulation()
        vertices = np.array([[.09, -.27, .05], [.37, -.27, .05],
                             [.37, .27, .05], [.09, .27, .05]])
        try:
            goal = simulation.joints
            simulation.data.qpos[0] = .02
            simulation.data.ctrl[:] = simulation.joints
            mujoco.mj_forward(simulation.model, simulation.data)
            before, control, stamp = simulation.joints, simulation.data.ctrl.copy(), simulation.data.time
            def guarded(q, **kwargs):
                # 调用方拒绝折叠终点所在的小段关节空间；起点仍通过原有几何检查。
                return min(simulation._start_pose_clearance(q, vertices, (), **kwargs),
                           abs(q[0]) - .005 - abs(kwargs.get('motion', np.zeros(6))[0]))
            self.assertGreater(guarded(before, motion=np.zeros(6)), 0.)
            self.assertLessEqual(guarded(goal, motion=np.zeros(6)), 0.)
            rejected = simulation.move_folded(plane_center=vertices.mean(axis=0), clearance=guarded)
            self.assertEqual(rejected.status, 'blocked')
            np.testing.assert_array_equal(simulation.joints, before)
            np.testing.assert_array_equal(simulation.data.ctrl, control)
            self.assertEqual(simulation.data.time, stamp)
            self.assertEqual(simulation.moves, 0)
        finally:
            simulation.close()

    def test_horizontal_route_without_edges_preserves_goal_and_continuous_guard(self):
        import mujoco
        from simulation import Simulation
        simulation = Simulation(scene_with_obstacles('multiple', height_multiplier=3))
        observer, planner = Observation(), PlatformScan()
        goal = np.array([0., -.575, -.21, 1.6, 0., .5])
        try:
            simulation.data.qpos[:] = [0., -1.25, .25, 1.5, np.pi/2, 0.]
            simulation.data.ctrl[:] = simulation.data.qpos
            mujoco.mj_forward(simulation.model, simulation.data)
            # 明确构造无边缘夹具，保留真实平台与障碍观测。
            seen = observer.update(simulation.capture())
            planner.update(replace(seen, edges=()))
            check = lambda low, high, **kw: observer.check_route(low, high, planner.obstacles, **kw)
            self.assertEqual(planner.edges, [])
            self.assertTrue(any(o.height_known for o in planner.obstacles))
            self.assertEqual(simulation.assess_route(goal, check).status, 'blocked')
            before, stamp, moves = simulation.data.qpos.copy(), simulation.data.time, simulation.moves
            view = simulation.preview_view(goal, 'start', 'boundary', check)
            self.assertIsNotNone(view)
            np.testing.assert_array_equal(view.joints, goal)
            np.testing.assert_array_equal(simulation.data.qpos, before)
            self.assertEqual(simulation.data.time, stamp)
            self.assertEqual(simulation.moves, moves)

            def observe_remaining(frame, motion):
                seen = observer.update(frame, reference_plane=planner.plane)
                planner.update(replace(seen, edges=()), motion)
                if simulation.active_goal is not None:
                    evidence = simulation.assess_remaining_route(check)
                    return None if evidence.status == 'clear' else evidence.status

            result = simulation.bootstrap(observe_remaining, check)
            self.assertEqual(result.status, 'reached', result.reason)
            np.testing.assert_allclose(simulation.data.qpos, goal, atol=.015)
            self.assertGreater(simulation.route_checks['horizontal'], 0)
            self.assertEqual(simulation.safety_stops, 0)
            self.assertEqual(planner.edges, [], '水平绕行无需边缘信念')
        finally:
            observer.release()
            simulation.close()

    def test_unknown_height_column_can_be_routed_without_edges(self):
        import mujoco
        from simulation import Simulation
        simulation = Simulation(scene_with_obstacles('multiple', height_multiplier=3))
        observer = Observation()
        try:
            simulation.data.qpos[:] = [0., -1.25, .25, 1.5, np.pi/2, 0.]
            simulation.data.ctrl[:] = simulation.data.qpos
            mujoco.mj_forward(simulation.model, simulation.data)
            seen = observer.update(simulation.capture())
            partial = tuple(replace(item, height_known=False) for item in seen.obstacles)
            self.assertGreater(len(partial), 0)
            # 保留侧面证据，禁止以新画面证明柱体上方为空；高度始终未知。
            observer.frame = None
            check = lambda low, high, **kw: observer.check_route(low, high, partial, **kw)
            goal = np.array([0., -.575, -.21, 1.6, 0., .5])
            self.assertEqual(simulation.assess_route(goal, check, start=goal).status, 'unknown')
            self.assertIsNone(simulation.preview_view(goal, 'over_column', 'boundary', check))
            # 30°时直连路线与可能范围实际相距约21mm（>18mm余量），原先的 unknown 来自盒-盒距离伪零；
            # 20°的直连路线按精确距离确实进入未知柱体，保留"必须走侧方路线"的场景。
            goal[0] = np.deg2rad(20.)
            self.assertEqual(simulation.assess_route(goal, check).status, 'unknown')
            self.assertIsNotNone(simulation.preview_view(goal, 'side_route', 'boundary', check))
            frames = 0

            def guard_remaining(frame, motion):
                nonlocal frames
                frames += 1
                evidence = simulation.assess_remaining_route(check)
                return None if evidence.status == 'clear' else evidence.status

            result = simulation.checked_q_goal(goal, guard_remaining, check)
            self.assertEqual(result.status, 'reached', result.reason)
            np.testing.assert_allclose(simulation.data.qpos, goal, atol=.015)
            self.assertGreater(frames, 0)
            self.assertTrue(all(not item.height_known for item in partial))
            self.assertGreater(simulation.route_checks['horizontal'], 0)
            self.assertEqual(simulation.safety_stops, 0)
        finally:
            observer.release()
            simulation.close()

    def test_remaining_route_detects_future_obstacle_outside_direct_path(self):
        import mujoco
        from simulation import Simulation
        simulation, observer = Simulation(), Observation()
        try:
            start = np.array([0., -1.25, .25, 1.5, np.pi/2, 0.])
            goal = np.array([0., -.575, -.21, 1.6, 0., .5])
            side_start, side_goal = start.copy(), goal.copy()
            side_start[0] = side_goal[0] = np.deg2rad(60.)
            path = np.array([start, side_start, side_goal, goal])
            simulation.data.qpos[:] = start
            mujoco.mj_forward(simulation.model, simulation.data)
            simulation._set_scratch(side_goal)
            center = simulation.scratch.geom_xpos[simulation.markers[0]].copy()
            hazard = obstacle(center - .003, center + .003)
            check = lambda low, high, **kw: observer.check_route(low, high, [hazard], **kw)
            self.assertEqual(simulation.assess_route(side_start, check).status, 'clear')
            self.assertEqual(simulation.assess_route(goal, check).status, 'clear')
            simulation.active_goal = goal
            simulation.active_path = path
            simulation.last_path_segment = 0
            self.assertEqual(simulation.assess_remaining_route(check).status, 'blocked')
            np.testing.assert_array_equal(simulation.data.qpos, start)
            self.assertEqual(simulation.moves, 0)
        finally:
            observer.release()
            simulation.close()

    def test_folded_prescan_entry_and_sweep_use_checked_real_poses(self):
        import mujoco
        from simulation import Simulation
        simulation = Simulation()
        observer = Observation()
        clear = lambda low, high, **kwargs: observer.check_route(low, high, [], **kwargs)
        try:
            # 用显式展开夹具继续覆盖从其他姿态接入预扫的原有路径。
            simulation.data.qpos[:] = 0.
            simulation.data.qvel[:] = 0.
            simulation.data.ctrl[:] = simulation.data.qpos
            mujoco.mj_forward(simulation.model, simulation.data)
            before, stamp = simulation.data.qpos.copy(), simulation.data.time
            entry = simulation.preview_prescan_view((0., -45.), 'prescan_00', clear)
            self.assertIsNotNone(entry)
            self.assertEqual(entry.kind, 'folded_entry')
            np.testing.assert_array_equal(simulation.data.qpos, before)
            self.assertEqual(simulation.data.time, stamp)
            self.assertEqual(simulation.moves, 0)
            self.assertEqual(simulation.move_view(entry, route_check=clear).status, 'reached')
            for angles in ((0., -45.), (-90., 0.), (90., 0.)):
                view = simulation.preview_prescan_view(angles, 'prescan_00', clear)
                self.assertIsNotNone(view)
                self.assertEqual(view.kind, 'folded_prescan')
                forward = -view.camera_rotation[:, 2]
                azimuth = np.rad2deg(np.arctan2(forward[1], forward[0]))
                elevation = np.rad2deg(np.arcsin(forward[2]))
                self.assertAlmostEqual(azimuth, angles[0], places=6)
                self.assertLess(abs(elevation - angles[1]), 29., '请求方向必须落入实际相机视野')
                self.assertEqual(simulation.move_view(view, route_check=clear).status, 'reached')
            before, stamp, moves = simulation.data.qpos.copy(), simulation.data.time, simulation.moves
            with self.assertRaises(ValueError):
                simulation.preview_prescan_view((0., 45.), 'prescan_00', clear)
            np.testing.assert_array_equal(simulation.data.qpos, before)
            self.assertEqual(simulation.data.time, stamp)
            self.assertEqual(simulation.moves, moves)
            self.assertEqual(simulation.safety_stops, 0)
            self.assertGreater(simulation.route_checks['clear'], 0)
        finally:
            observer.release()
            simulation.close()

    def test_three_tall_obstacles_are_observed_before_surface_scanning(self):
        from simulation import run_scan
        result = run_scan(scene=scene_with_obstacles('multiple', height_multiplier=3))
        self.assertEqual(result.status, 'complete', result.reason)
        self.assertEqual(result.edge_kinds, ['segment'] * 4)
        self._assert_grid_result(result, allow_exhausted=True)
        self._assert_grid_obstacle_evidence(result, 'multiple')
        self.assertIn('prescan_completed', result.events)
        self.assertIn('first_line', result.events, '预扫后应进入边缘扫描')
        self.assertLess(result.events.index('prescan_completed'), result.events.index('surface_scan_started'))
        self.assertGreater(result.route_checks['clear'], 0)
        arrivals = [view for view in result.prescan_views
                    if view['motion'] == 'reached' and view['kind'] == 'folded_prescan']
        self.assertEqual(len(arrivals), 15)
        self.assertEqual(arrivals[-1]['obstacles'], 3)
        self.assertEqual(arrivals[-1]['known_heights'], 3)
        self.assertEqual(result.safety_stops, 0)
        self.assertEqual(len(result.obstacles), 3)
        self.assertLessEqual(result.prescan_frames, ScanConfig().max_frames)
        self.assertLessEqual(result.prescan_peak_keyframes, 21)
        for item in result.obstacles:
            self.assertTrue(item['height_known'])
            top = item['maximum'][2]
            self.assertLess(min(abs(top - expected) for expected in (.26, .212)), .002)
        print('三倍高场景完整扫描通过；确认覆盖率、帧数：', result.coverage, result.frames, flush=True)

    def test_view_preview_preserves_live_state_and_executes_selected_joint_pose(self):
        from unittest.mock import patch
        from simulation import Simulation
        simulation = Simulation()
        observer = Observation()
        clear = lambda low, high, **kwargs: observer.check_route(low, high, [], **kwargs)
        try:
            self.assertEqual(simulation.bootstrap().status, 'reached')
            goal = simulation.data.qpos.copy()
            goal[:5] = [0., -1.25, 0.4, 1.65, np.pi/2]
            before, time, moves = simulation.data.qpos.copy(), simulation.data.time, simulation.moves
            candidate = simulation.preview_view(goal, 'folded-check', 'folded', clear)
            self.assertIsNotNone(candidate)
            np.testing.assert_array_equal(simulation.data.qpos, before)
            self.assertEqual(simulation.data.time, time)
            self.assertEqual(simulation.moves, moves)
            simulation._set_scratch(goal)
            np.testing.assert_allclose(candidate.camera_position, simulation.scratch.cam_xpos[simulation.camera_id])
            np.testing.assert_allclose(candidate.camera_rotation,
                                       simulation.scratch.cam_xmat[simulation.camera_id].reshape(3, 3))
            cached = replace(candidate, key='cached-local:ik0', kind='local',
                             camera_position=np.full(3, 99.), camera_rotation=np.eye(3))
            target = {'key': 'cached-local', 'kind': 'local', 'camera_position': candidate.camera_position,
                      'look_at': candidate.camera_position - candidate.camera_rotation[:, 2] * 0.12}
            alternate = before.copy()
            alternate[0] += 0.05
            with patch.object(simulation, 'preview_view', wraps=simulation.preview_view) as checked, \
                    patch.object(simulation, '_ik', return_value=alternate):
                pool = simulation.preview_views((target,), clear, folded=False, retry_views=(cached,))
            np.testing.assert_array_equal(checked.call_args_list[0].args[0], goal,
                                          '缓存的原目标必须首先经过既有完整路线预检')
            selected = [view for view in pool if view.key == cached.key]
            self.assertEqual(len(selected), 1, '同key重新IK不能替换已通过预检的原目标')
            np.testing.assert_array_equal(selected[0].joints, goal)
            np.testing.assert_allclose(selected[0].camera_position, candidate.camera_position)
            np.testing.assert_allclose(selected[0].camera_rotation, candidate.camera_rotation)
            solid = obstacle([-1., -1., -1.], [1., 1., 1.])
            blocked = lambda low, high, **kwargs: observer.check_route(low, high, [solid], **kwargs)
            self.assertEqual(simulation.preview_views((), blocked, folded=False, retry_views=(cached,)), (),
                             '保存的失败目标不能旁路当前已测占用检查')
            np.testing.assert_array_equal(simulation.data.qpos, before)
            self.assertEqual(simulation.data.time, time)
            self.assertEqual(simulation.moves, moves, '原目标重预检不得步进实际机器人')
            reached = simulation.move_view(candidate, route_check=clear)
            self.assertEqual(reached.status, 'reached', reached.reason)
            np.testing.assert_allclose(simulation.data.qpos, goal, atol=0.015)
            self.assertEqual(simulation.safety_stops, 0)
            self.assertLess(simulation.data.qpos[1], -1.)
            self.assertGreater(simulation.data.qpos[2], 0.3)
        finally:
            observer.release()
            simulation.close()

    def test_known_obstacle_rejects_view_preview_and_execution_without_motion(self):
        from simulation import Simulation
        simulation = Simulation()
        observer = Observation()
        solid = obstacle([-1., -1., -1.], [1., 1., 1.])
        clear = lambda low, high, **kwargs: observer.check_route(low, high, [], **kwargs)
        blocked = lambda low, high, **kwargs: observer.check_route(low, high, [solid], **kwargs)
        try:
            self.assertEqual(simulation.bootstrap().status, 'reached')
            goal = simulation.data.qpos.copy()
            goal[0] += 0.05
            candidate = simulation.preview_view(goal, 'local-check', 'local', clear)
            self.assertIsNotNone(candidate)
            before, moves, time = simulation.data.qpos.copy(), simulation.moves, simulation.data.time
            self.assertIsNone(simulation.preview_view(goal, 'blocked', 'local', blocked))
            result = simulation.move_view(candidate, route_check=blocked)
            self.assertEqual(result.status, 'blocked')
            np.testing.assert_array_equal(simulation.data.qpos, before)
            self.assertEqual(simulation.moves, moves)
            self.assertEqual(simulation.data.time, time)
        finally:
            observer.release()
            simulation.close()

    def test_scene_change_during_forward_motion_does_not_restore_old_certificate(self):
        from simulation import Simulation
        simulation = Simulation()
        try:
            invalidated = False
            def changed(frame, motion):
                nonlocal invalidated
                if frame.timestamp >= 0.5 and not invalidated:
                    simulation.invalidate_routes()
                    invalidated = True
            self.assertEqual(simulation.bootstrap(changed).status, "reached")
            self.assertTrue(invalidated)
            self.assertEqual(simulation.executed_routes, [])
            new_start = simulation.data.qpos.copy()
            goal = new_start.copy()
            goal[0] += 0.05
            self.assertEqual(simulation._move_joints(goal).status, "reached")
            np.testing.assert_array_equal(simulation.executed_routes[-1][0], new_start)
        finally:
            simulation.close()

    def test_scene_change_interrupts_retrace_and_invalidates_remaining_certificate(self):
        from simulation import Simulation
        simulation = Simulation()
        try:
            self.assertEqual(simulation.bootstrap().status, "reached")
            invalidated = False
            def changed(frame, motion):
                nonlocal invalidated
                if not invalidated:
                    simulation.invalidate_routes()
                    invalidated = True
            check = lambda low, high, **kwargs: Observation().check_route(low, high, [], retracing=True, **kwargs)
            result = simulation.retreat(changed, check)
            self.assertEqual(result.status, "interrupted", result.reason)
            self.assertIn("证明失效", result.reason)
            self.assertEqual(simulation.executed_routes, [])
            self.assertFalse(simulation.active_retrace)
            self.assertEqual(simulation.retreat(None, check).status, "unreachable")
        finally:
            simulation.close()

    def test_precise_distance_excludes_box_corner_and_retains_real_overlap(self):
        import mujoco
        from simulation import Simulation
        simulation = Simulation()
        try:
            start = simulation.data.qpos.copy()
            low, high = simulation.route_geometry(start)
            item = next(i for i, geom in enumerate(simulation.route_geoms)
                        if simulation.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX)
            geom = int(simulation.route_geoms[item])
            types, sizes = simulation.model.geom_type.copy(), simulation.model.geom_size.copy()
            # 三个坐标方向均离外包围盒 17 毫米，欧氏距离至少 sqrt(3)*17 毫米。
            outside = obstacle(high[0, item] + 0.017, high[0, item] + 0.018)
            observer = Observation()
            piece_low, piece_high = low[:, item:item + 1], high[:, item:item + 1]
            self.assertEqual(observer.check_route(piece_low, piece_high, [outside]).status, "blocked")
            refine = lambda key, a, b: simulation._intersects(start, start, 1, (key[0], item), a, b)
            self.assertEqual(observer.check_route(piece_low, piece_high, [outside], intersects=refine).status, "clear")
            center = simulation.scratch.geom_xpos[geom].copy()
            inside = obstacle(center - 0.001, center + 0.001)
            self.assertEqual(observer.check_route(piece_low, piece_high, [inside], intersects=refine).status, "blocked")
            np.testing.assert_array_equal(simulation.model.geom_type, types)
            np.testing.assert_array_equal(simulation.model.geom_size, sizes)
            np.testing.assert_array_equal(simulation.data.qpos, start)
            self.assertEqual(simulation.distance_data.ncon, 0, "独立距离模型不应计算环境真值接触")
        finally:
            simulation.close()

    def test_continuous_distance_check_catches_collision_between_clear_endpoints(self):
        from simulation import Simulation
        simulation = Simulation()
        try:
            # 固定展开的几何夹具，确保两端间距大于余量，再检查中途相交。
            start = np.zeros(simulation.model.nq)
            goal = start.copy()
            goal[0] += 0.6
            item = int(np.flatnonzero(simulation.route_geoms == simulation.markers[0])[0])
            simulation._set_scratch((start + goal) * 0.5)
            center = simulation.scratch.geom_xpos[simulation.markers[0]].copy()
            low, high = center - 0.001, center + 0.001
            self.assertFalse(simulation._intersects(start, start, 1, (0, item), low, high))
            self.assertFalse(simulation._intersects(goal, goal, 1, (0, item), low, high))
            self.assertTrue(simulation._intersects(start, goal, 1, (0, item), low, high))
        finally:
            simulation.close()

    def test_soft_limit_start_can_move_back_inside_but_invalid_goal_is_rejected(self):
        import mujoco
        from simulation import Simulation
        simulation = Simulation()
        try:
            simulation.data.qpos[-1] = simulation.model.jnt_range[-1, 1] + 0.00001
            mujoco.mj_forward(simulation.model, simulation.data)
            goal = simulation.data.qpos.copy()
            goal[-1] = simulation.model.jnt_range[-1, 1]
            self.assertEqual(simulation._move_joints(goal).status, "reached")
            goal[-1] += 0.01
            moves = simulation.moves
            self.assertEqual(simulation._move_joints(goal).status, "unreachable")
            self.assertEqual(simulation.moves, moves)
        finally:
            simulation.close()

    def test_recorded_route_can_be_retraced_under_new_shadow(self):
        from simulation import Simulation
        simulation = Simulation()
        try:
            initial = simulation.data.qpos.copy()
            self.assertEqual(simulation.bootstrap().status, "reached")
            self.assertEqual(simulation.executed_routes[-1].shape[1], 6)
            shadow = replace(obstacle([2., 2., 2.], [2.02, 2.02, 2.02],
                                      possible_low=[-1., -1., -1.], possible_high=[3., 3., 3.]), height_known=False)
            observer = Observation()
            check = lambda low, high, **kwargs: observer.check_route(low, high, [shadow], **kwargs)
            self.assertEqual(simulation.assess_route(initial, check).status, "unknown")
            result = simulation.retreat(None, lambda low, high, **kwargs: check(low, high, retracing=True, **kwargs))
            self.assertEqual(result.status, "reached", result.reason)
            np.testing.assert_allclose(simulation.data.qpos, initial, atol=0.015)
            self.assertEqual(simulation.executed_routes, [])
            self.assertEqual(simulation.route_checks["retraced"], 1)
            self.assertEqual(simulation.safety_stops, 0)
        finally:
            simulation.close()

    def test_interrupted_retrace_retains_remaining_verified_route(self):
        from simulation import Simulation
        simulation = Simulation()
        try:
            initial = simulation.data.qpos.copy()
            self.assertEqual(simulation.bootstrap().status, "reached")
            stop_at = simulation.data.time + 0.4
            signalled = False
            def interrupt(frame, motion):
                nonlocal signalled
                if frame.timestamp >= stop_at and not signalled:
                    signalled = True
                    return "interrupt"
            check = lambda low, high, **kwargs: Observation().check_route(low, high, [], retracing=True, **kwargs)
            result = simulation.retreat(interrupt, check)
            self.assertEqual(result.status, "interrupted", result.reason)
            np.testing.assert_array_equal(simulation.executed_routes[-1][-1], simulation.data.qpos)
            result = simulation.retreat(None, check)
            self.assertEqual(result.status, "reached", result.reason)
            np.testing.assert_allclose(simulation.data.qpos, initial, atol=0.015)
        finally:
            simulation.close()

    def test_retrace_requires_matching_terminal_and_does_not_move_arbitrarily(self):
        import mujoco
        from simulation import Simulation
        simulation = Simulation()
        try:
            check = lambda low, high, **kwargs: Observation().check_route(low, high, [], retracing=True, **kwargs)
            self.assertEqual(simulation.retreat(None, check).status, "unreachable")
            self.assertEqual(simulation.bootstrap().status, "reached")
            simulation.data.qpos[0] += 0.03
            mujoco.mj_forward(simulation.model, simulation.data)
            moves = simulation.moves
            result = simulation.retreat(None, check)
            self.assertEqual(result.status, "unreachable")
            self.assertIn("终点", result.reason)
            self.assertEqual(simulation.moves, moves)
        finally:
            simulation.close()

    def test_retrace_is_rejected_by_new_measured_obstacle(self):
        from simulation import Simulation
        simulation = Simulation()
        try:
            self.assertEqual(simulation.bootstrap().status, "reached")
            occupied = obstacle([-1., -1., -1.], [1., 1., 1.])
            observer = Observation()
            check = lambda low, high, **kwargs: observer.check_route(low, high, [occupied], retracing=True, **kwargs)
            moves, before = simulation.moves, simulation.data.qpos.copy()
            self.assertEqual(simulation.retreat(None, check).status, "blocked")
            self.assertEqual(simulation.moves, moves)
            np.testing.assert_array_equal(simulation.data.qpos, before)
        finally:
            simulation.close()

    def test_route_envelope_contains_intermediate_arm_geometry(self):
        from simulation import Simulation
        simulation = Simulation()
        try:
            start = simulation.data.qpos.copy()
            goal = np.array([0., -0.575, -0.21, 1.6, 0., 0.5])
            minimum, maximum = simulation.route_geometry(goal)
            local = simulation.model.geom_aabb[simulation.route_geoms]
            for interval in range(len(minimum)):
                for within in (0.19, 0.51, 0.83):
                    fraction = (interval + within) / len(minimum)
                    simulation._set_scratch(start + fraction * (goal - start))
                    rotation = simulation.scratch.geom_xmat[simulation.route_geoms].reshape(-1, 3, 3)
                    center = simulation.scratch.geom_xpos[simulation.route_geoms] + np.einsum("nij,nj->ni", rotation, local[:, :3])
                    extent = np.einsum("nij,nj->ni", np.abs(rotation), local[:, 3:])
                    self.assertTrue(np.all(center - extent >= minimum[interval] - 1e-12))
                    self.assertTrue(np.all(center + extent <= maximum[interval] + 1e-12))
        finally:
            simulation.close()

    def test_capture_during_motion_has_fixed_cadence_and_current_pose(self):
        from simulation import Simulation
        simulation = Simulation()
        samples, references, heights, joint_receipts = [], [], [], []

        def collect(frame, motion):
            self.assertIsNotNone(motion.joints)
            np.testing.assert_array_equal(motion.joints, simulation.data.qpos)
            self.assertFalse(np.shares_memory(motion.joints, simulation.data.qpos))
            joint_receipts.append((motion.joints, motion.joints.copy()))
            samples.append((frame.timestamp, motion.status, float(np.linalg.norm(simulation.data.qvel)),
                            frame.camera_position.copy()))
            references.append(weakref.ref(frame.points))
            self.assertEqual(frame.points.shape, (480, 640, 3))
            simulation._set_scratch(simulation.data.qpos.copy())
            np.testing.assert_allclose(frame.camera_position, simulation.scratch.cam_xpos[simulation.camera_id], atol=1e-12)
            seen = observe_platform(frame)
            if seen.plane is not None:
                heights.append(float(seen.plane.origin[2]))
            return None

        try:
            result = simulation.bootstrap(collect)
            self.assertEqual(result.status, "reached", result.reason)
            simulation._sample(collect, result, force=True)
            # 第二段不会重新起算采集节拍；到达后的额外帧仍保留。
            goal = simulation.data.qpos.copy()
            goal[0] += 0.05
            result = simulation._move_joints(goal, collect)
            self.assertEqual(result.status, "reached", result.reason)
            simulation._sample(collect, result, force=True)
            self.assertAlmostEqual(samples[-1][0], simulation.data.time)
            self.assertEqual(samples[-1][1], "reached")
            moving_times = np.array([t for t, status, _, _ in samples if status == "moving"])
            self.assertGreater(len(moving_times), 10)
            np.testing.assert_allclose(np.diff(moving_times), 0.1, atol=0.0011)
            self.assertTrue(any(speed > 0.05 for _, status, speed, _ in samples if status == "moving"))
            self.assertGreater(np.linalg.norm(samples[-1][3] - samples[0][3]), 0.02)
            self.assertGreater(len(heights), 5)
            np.testing.assert_allclose(heights, 0.05, atol=0.0002)
            gc.collect()
            self.assertTrue(all(reference() is None for reference in references), "桥接持有历史点云")
            for owned, original in joint_receipts:
                np.testing.assert_array_equal(owned, original, '后续实际运动不得改写旧帧关节收据')
        finally:
            simulation.close()

    def test_observation_can_interrupt_motion_then_settle(self):
        from simulation import Simulation
        simulation = Simulation()
        samples = []

        def interrupt(frame, motion):
            samples.append(frame.timestamp)
            return "interrupt" if abs(frame.timestamp - 0.5) < 0.002 else None

        try:
            result = simulation.bootstrap(interrupt)
            self.assertEqual(result.status, "interrupted", result.reason)
            self.assertAlmostEqual(simulation.data.time, 0.751, places=6)
            self.assertTrue(any(time > 0.6 for time in samples), "停稳过程中也应继续采集")
            self.assertLess(np.max(np.abs(simulation.data.qvel)), 0.05)
            self.assertGreater(np.max(np.abs(simulation.data.qpos - [0., -0.575, -0.21, 1.6, 0., 0.5])), 0.1)
        finally:
            simulation.close()

    def test_observe_cadence_and_timed_exit_keep_controller_safe_and_settled(self):
        """真实采集/控制验证20秒原地保持；计时栅格由显式单元夹具提供。"""
        from simulation import Simulation
        simulation, observer = Simulation(), Observation()
        check = lambda low, high, **kw: observer.check_route(low, high, [], **kw)
        samples, joint_receipts = [], []

        def collect(frame, motion):
            self.assertIsNotNone(motion.joints)
            np.testing.assert_array_equal(motion.joints, simulation.data.qpos)
            self.assertFalse(np.shares_memory(motion.joints, simulation.data.qpos))
            joint_receipts.append((motion.joints, motion.joints.copy()))
            samples.append((frame.timestamp, motion.status))
            simulation._set_scratch(simulation.data.qpos.copy())
            np.testing.assert_allclose(frame.camera_position,
                                       simulation.scratch.cam_xpos[simulation.camera_id], atol=1e-12)

        try:
            self.assertEqual(simulation.bootstrap(route_check=check).status, 'reached')
            simulation._sample(collect, MotionResult('reached', simulation.camera_position), force=True)
            moves, routes = simulation.moves, len(simulation.executed_routes)
            hold_goal, hold_start = simulation.data.ctrl.copy(), simulation.data.qpos.copy()
            for _ in range(200):
                self.assertEqual(simulation.observe(collect, check).status, 'observed')
                np.testing.assert_array_equal(simulation.data.ctrl, hold_goal, '原地等待不能持续追随反馈重设控制目标')
            np.testing.assert_allclose(simulation.data.qpos, hold_start, atol=0.0001,
                                       err_msg='原地持续采集不能使机械臂累计漂移')
            stationary_times = [time for time, status in samples if status == 'observing']
            self.assertEqual(len(stationary_times), 200)
            np.testing.assert_allclose(np.diff(stationary_times), 0.1, atol=0.0011)
            self.assertEqual(len(set(time for time, _ in samples)), len(samples), '原地观察不得重复 force 同时刻帧')
            self.assertEqual(simulation.moves, moves)
            self.assertEqual(len(simulation.executed_routes), routes)

            known = obstacle([-1., -1., -1.], [1., 1., 1.])
            unknown = obstacle([-2., -2., -2.], [-1.5, -1.5, -1.5],
                               possible_low=(-1., -1., -1.), possible_high=(1., 1., 1.))
            for item, status in ((known, 'blocked'), (unknown, 'unknown')):
                with self.subTest(status=status):
                    before = simulation.data.qpos.copy()
                    time, frames = float(simulation.data.time), len(samples)
                    rejected = simulation.observe(collect,
                                                  lambda low, high, **kw: observer.check_route(low, high, [item], **kw))
                    self.assertEqual(rejected.status, status)
                    self.assertEqual(rejected.start_conflict, status == 'unknown')
                    np.testing.assert_array_equal(rejected.joints, before)
                    self.assertFalse(np.shares_memory(rejected.joints, simulation.data.qpos))
                    joint_receipts.append((rejected.joints, rejected.joints.copy()))
                    np.testing.assert_array_equal(simulation.data.qpos, before)
                    self.assertEqual(float(simulation.data.time), time)
                    self.assertEqual(len(samples), frames)
                    self.assertEqual(simulation.moves, moves)

            fixture = SurfaceBeliefTests()
            scan = fixture.closed_scan(timestamp=float(simulation.data.time))
            cells = np.full(len(scan.grid.states), -1, np.int32)
            cells[:int(np.ceil(len(cells) * 0.99))] = 0
            goal = simulation.data.qpos.copy()
            goal[0] += 0.2
            terminal_times, speeds = [], []

            def timed_exit(frame, motion):
                collect(frame, motion)
                observed = replace(fixture.surface_observation(cells, timestamp=frame.timestamp),
                                   camera_position=frame.camera_position.copy())
                pending = scan.update(observed, motion)
                self.assertEqual(pending.status, 'survey')
                self.assertFalse(scan.complete, '出口就绪不能直接完成交接')
                self.assertIsNone(scan.active_view)
                evidence = simulation.assess_route(simulation.data.qpos.copy(), check)
                decision = scan.select_view((), observed, simulation._route_result(evidence))
                self.assertEqual(decision.status, 'complete')
                terminal_times.append(frame.timestamp)
                speeds.append(float(np.max(np.abs(simulation.data.qvel))))
                return decision.status

            result = simulation.checked_q_goal(goal, timed_exit, check)
            self.assertEqual(result.status, 'interrupted', result.reason)
            self.assertEqual(len(terminal_times), 1, '结束后只停稳，不继续增加观察帧')
            self.assertGreater(speeds[0], 0.05, '计时出口应确实发生在运动中')
            self.assertAlmostEqual(float(simulation.data.time) - terminal_times[0], 0.251, places=6)
            self.assertLess(float(np.max(np.abs(simulation.data.qvel))), 0.05)
            self.assertGreater(float(np.max(np.abs(simulation.data.qpos - goal))), 0.05)
            self.assertEqual(scan.surface_finished_at, terminal_times[0])
            self.assertEqual(scan.surface_exit_reason, 'coverage_99_reached')
            self.assertEqual(simulation.assess_route(simulation.data.qpos.copy(), check).status, 'clear')
            self.assertEqual(simulation.safety_stops, 0)
            for owned, original in joint_receipts:
                np.testing.assert_array_equal(owned, original, '20秒观察与后续运动不得修改旧收据')
        finally:
            observer.release()
            simulation.close()

    def test_frame_limit_stops_in_motion_and_keeps_compact_partial_belief(self):
        from simulation import run_scan
        for quota in (1, 10, 18):
            with self.subTest(quota=quota):
                result = run_scan(replace(ScanConfig(), max_frames=quota))
                self.assertEqual(result.status, "incomplete")
                self.assertEqual(result.frames, quota)
                self.assertEqual(result.moves, 0 if quota == 1 else 1)
                self.assertLessEqual(result.simulation_time, (quota - 1) * 0.1 + 0.252)
                self.assertEqual(result.vertices, [])
                self.assertLessEqual(len(result.belief), 4, '预扫仅保存紧凑临时边缘信念')
                self.assertEqual(result.stage, 'prescan')
                self.assertEqual(result.prescan_frames, quota)
                self.assertEqual(result.boundary_frames, 0)
                if quota == 1:
                    # 已批准的折叠起姿首帧可见平台；帧限额仍须及时停止。
                    self.assertIsNotNone(result.plane)
                    self.assertAlmostEqual(result.plane['origin'][2], .05, places=4)
                for belief in result.belief:
                    self.assertNotIn("points", belief)
                    for field in ('anchor', 'direction', 'inward'):
                        self.assertEqual(np.asarray(belief[field]).shape, (3,))
                        self.assertTrue(np.isfinite(belief[field]).all())
                    self.assertTrue(np.isfinite([belief['support_low'], belief['support_high']]).all())
                    self.assertLessEqual(belief['support_low'], belief['support_high'])

    def _assert_grid_result(self, result, *, allow_exhausted=False):
        self.assertEqual(result.stage, 'next')
        terminal = {'coverage_99_reached', 'surface_extra_time_elapsed', 'surface_idle_timeout'}
        self.assertIn(result.surface_exit_reason, terminal)
        self.assertEqual(set(result.events) & terminal, {result.surface_exit_reason})
        self.assertNotIn('observation_views_exhausted', result.events)
        self.assertIsNotNone(result.surface_started_at)
        self.assertIsNotNone(result.surface_finished_at)
        self.assertGreaterEqual(result.surface_finished_at, result.surface_started_at)
        if result.surface_exit_reason == 'coverage_99_reached':
            self.assertGreaterEqual(result.coverage + 1e-12, 0.99)
        elif result.surface_exit_reason == 'surface_extra_time_elapsed':
            self.assertGreaterEqual(result.coverage + 1e-12, 0.9)
            self.assertIsNotNone(result.coverage_90_at)
            self.assertGreaterEqual(result.surface_finished_at - result.coverage_90_at + 1e-9,
                                    ScanConfig().surface_extra_seconds)
        else:
            self.assertIsNotNone(result.last_grid_gain_at)
            self.assertGreaterEqual(result.surface_finished_at - result.last_grid_gain_at + 1e-9,
                                    ScanConfig().surface_no_gain_seconds)
        if result.coverage + 1e-12 >= 0.9:
            self.assertIn('coverage_reached', result.events)
        else:
            self.assertTrue(allow_exhausted, '未允许无新增超时交接时仍须达到90%')
            self.assertEqual(result.surface_exit_reason, 'surface_idle_timeout')
            self.assertNotIn('coverage_reached', result.events)
        self.assertEqual(result.grid['resolution'], 0.002)
        states = np.array(result.grid['states'], dtype=int)
        areas = np.array(result.grid['areas'], dtype=float)
        self.assertEqual(states.shape, areas.shape)
        self.assertTrue(np.all(states >= -1))
        if result.coverage + 1e-12 < 0.9:
            self.assertGreater(np.count_nonzero(states == -1), 0)
        self.assertGreater(len(states), 30000)
        self.assertAlmostEqual(float(areas[states >= 0].sum() / areas.sum()), result.coverage, places=10)
        labels = {item['id'] for item in result.obstacles}
        self.assertTrue(set(states[states > 0]).issubset(labels))
        self.assertGreater(np.count_nonzero(states == 0), 0)
        self.assertEqual(result.frames, result.prescan_frames + result.boundary_frames + result.surface_frames)
        self.assertLessEqual(result.prescan_frames, ScanConfig().max_frames)
        self.assertLessEqual(result.boundary_frames, ScanConfig().max_frames)
        self.assertIn('surface_scan_started', result.events)
        self.assertLess(result.events.index('prescan_started'), result.events.index('first_line'))
        self.assertLess(result.events.index('prescan_completed'), result.events.index('surface_scan_started'))
        self.assertEqual(len([v for v in result.prescan_views
                              if v['motion'] == 'reached' and v['kind'] == 'folded_prescan']), 15)
        self.assertLessEqual(result.prescan_peak_keyframes, 21)
        self.assertGreater(result.prescan_grid_confirmed, 0)
        for view in result.prescan_views:
            if view['motion'] == 'reached' and view['kind'] == 'folded_prescan':
                self.assertLess(abs(view['actual_azimuth'] - view['scan_angles'][0]), 2.)
        print('栅格确认覆盖率、空闲格、占用格、未知格：', result.coverage,
              np.count_nonzero(states == 0), np.count_nonzero(states > 0),
              np.count_nonzero(states == -1), flush=True)

    def _assert_grid_obstacle_evidence(self, result, case):
        """仅事后核对：实体内部不能成为 FREE，实测标签不能填充框外。"""
        centers = np.array(result.grid['centers'])
        states = np.array(result.grid['states'])
        for position, size, _ in OBSTACLE_CASES[case]:
            low, high = np.array(position) - size, np.array(position) + size
            interior = (np.all(centers[:, :2] > low[:2] + 0.002, axis=1)
                        & np.all(centers[:, :2] < high[:2] - 0.002, axis=1))
            self.assertFalse(np.any(states[interior] == 0), '障碍内部投影格被误确认空闲')
        for seen in result.obstacles:
            low, high = np.array(seen['minimum']), np.array(seen['maximum'])
            labeled = centers[states == seen['id'], :2]
            self.assertTrue(np.all(labeled >= low[:2] - 0.0021))
            self.assertTrue(np.all(labeled <= high[:2] + 0.0021))

    def test_empty_platform_scan(self):
        from simulation import run_scan
        result = run_scan()
        self.assertEqual(result.status, "complete", result.reason)
        self.assertEqual(result.safety_stops, 0)
        self.assertGreater(result.moves, 1)
        self._assert_grid_result(result)
        self.assertGreater(result.frames, result.moves * 2)
        self.assertEqual(result.edge_kinds, ["segment"] * 4)
        expected = np.array([[0.09, -0.27, 0.05], [0.37, -0.27, 0.05],
                             [0.37, 0.27, 0.05], [0.09, 0.27, 0.05]])
        # 真值只在扫描结束之后用于验收，扫描输入完全不包含这些坐标。
        actual = np.array(result.vertices)
        errors = np.linalg.norm(actual[:, None, :] - expected[None, :, :], axis=-1)
        self.assertTrue(np.all(errors.min(axis=0) < 0.006), errors.tolist())
        self.assertTrue(np.all(errors.min(axis=1) < 0.006), errors.tolist())
        print("空平台扫描顶点最大误差（毫米）：", float(errors.min(axis=0).max() * 1000))
        print("连续扫描帧数、运动段数、模拟时间（秒）：", result.frames, result.moves, result.simulation_time)

    def _assert_obstacle_scan(self, case):
        from simulation import run_scan
        result = run_scan(scene=scene_with_obstacles(case))
        json.dumps(asdict(result), allow_nan=False)  # 输出接口必须能直接序列化，不泄漏 NumPy 标量或数组。
        self.assertEqual(result.status, "complete", (case, result.reason, result.route_checks))
        self.assertEqual(result.edge_kinds, ["segment"] * 4)
        self._assert_grid_result(result, allow_exhausted=True)
        self.assertEqual(result.safety_stops, 0, "实际运行触发了接触中止")
        self.assertEqual(len(result.obstacles), len(OBSTACLE_CASES[case]), "障碍关联发生重复或遗漏")
        self.assertGreater(result.route_checks["clear"], 0)
        if case in ("interior", "corner"):
            self.assertGreater(result.route_checks["blocked"] + result.route_checks["unknown"], 0)
        if case == "multiple":
            self.assertEqual(result.prescan_views[-1]['obstacles'], 3,
                             '开始边缘跟踪前应已有三障碍的实测信念')
        expected = np.array([[0.09, -0.27, 0.05], [0.37, -0.27, 0.05],
                             [0.37, 0.27, 0.05], [0.09, 0.27, 0.05]])
        actual = np.array(result.vertices)
        errors = np.linalg.norm(actual[:, None, :] - expected[None, :, :], axis=-1)
        self.assertTrue(np.all(errors.min(axis=0) < 0.006), errors.tolist())
        self.assertTrue(np.all(errors.min(axis=1) < 0.006), errors.tolist())
        # 障碍真值仅用于事后核对点云提取结果，不传入观察和规划。
        matched_objects = set()
        for observed in result.obstacles:
            low, high = np.array(observed["minimum"]), np.array(observed["maximum"])
            candidates = []
            for position, size, _ in OBSTACLE_CASES[case]:
                real_low, real_high = np.array(position) - size, np.array(position) + size
                candidates.append(np.all(low >= real_low - 0.002) and np.all(high <= real_high + 0.002))
            self.assertTrue(any(candidates), observed)
            matched_objects.update(i for i, matches in enumerate(candidates) if matches)
        self.assertEqual(len(matched_objects), len(OBSTACLE_CASES[case]), "不同信念重复关联到同一物体")
        self._assert_grid_obstacle_evidence(result, case)
        labels = {"interior": "内部障碍", "edge": "靠边障碍", "corner": "遮角障碍", "tall": "高障碍", "multiple_visible": "三个可见障碍", "multiple": "原三障碍布局"}
        print(labels[case], "通过；帧数、运动段数、顶点最大误差（毫米）、路线检查：",
              result.frames, result.moves, float(errors.min(axis=0).max() * 1000), result.route_checks, flush=True)

    def test_interior_obstacle_scan(self):
        self._assert_obstacle_scan("interior")

    def test_edge_obstacle_scan(self):
        self._assert_obstacle_scan("edge")

    def test_corner_obstacle_scan(self):
        self._assert_obstacle_scan("corner")

    def test_tall_obstacle_scan(self):
        self._assert_obstacle_scan("tall")

    def test_three_visible_obstacle_scan(self):
        self._assert_obstacle_scan("multiple_visible")

    def test_three_obstacle_scan_with_initially_unseen_roof(self):
        # 原布局不变：第三个物体起初只有侧面进入视野，不能要求先看见顶部。
        self._assert_obstacle_scan("multiple")

    def test_wrong_platform_color_cannot_report_success(self):
        import mujoco
        from simulation import run_scan
        scene = mujoco.MjSpec.from_file(str(Path(__file__).with_name("scene.xml")))
        for material in scene.materials:
            if material.name == "table":
                material.rgba = [0.2, 0.5, 0.8, 1.]
        result = run_scan(replace(ScanConfig(), max_frames=20), scene=scene)
        self.assertEqual(result.status, "incomplete")
        self.assertEqual(result.vertices, [])
        self.assertIsNone(result.plane)


if __name__ == "__main__":
    unittest.main(verbosity=2)
