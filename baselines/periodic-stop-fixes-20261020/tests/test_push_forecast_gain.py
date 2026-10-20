"""推动收益改用预演终位姿的回归测试；放在 runtime/ 目录下运行：python -m unittest test_push_forecast_gain

数值取自 target-control/green 第二次推动（+Y 30mm，预演转角约 -7.6°，侧向漂移 +3.3mm）。
"""
import unittest

import numpy as np

from belief_motion import PredictedObstacle
from observation import ScanConfig
from planning import ObstacleBelief, PlatformScan


def yaw(degrees):
    a = np.deg2rad(degrees)
    return np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])


def predicted(center, rotation, half):
    center, half = np.asarray(center, float), np.asarray(half, float)
    extent = abs(rotation) @ half
    return PredictedObstacle(center, rotation, half, center - extent, center + extent, center - extent,
                             center + extent, center - extent, center + extent)


class PushForecastGainTests(unittest.TestCase):
    def setUp(self):
        self.half = np.array([.023, .04, .035])
        self.center = np.array([.23, .17, .06])  # 绿色障碍，目标在其 +X 侧
        low, high = self.center - self.half, self.center + self.half
        self.obstacle = ObstacleBelief(1, low, high, low.copy(), high.copy(), np.zeros(3), True, 0.)
        self.planner = PlatformScan(ScanConfig())
        self.planner.obstacles = [self.obstacle]
        self.planner._push_gain_context = {}
        # 抓取路线扫过体：目标周围的指尖区，加上向 -X 伸出的腕部区（只在 y<0.165 处）。
        boxes = (np.array([[.250, .150, .025], [.215, .150, .050]]),
                 np.array([[.282, .190, .150], [.282, .165, .150]]))
        self.planner._grasp_clearance_routes = [dict(index=0, blocked={1}, boxes=boxes)]
        self.direction = np.array([0., 1., 0.])

    def test_without_forecast_matches_nominal_translation(self):
        moved = PlatformScan._pushed_belief(self.obstacle, self.direction, .03)
        np.testing.assert_allclose(moved.possible_minimum, self.obstacle.possible_minimum + [0, .03, 0])
        np.testing.assert_allclose(moved.possible_maximum, self.obstacle.possible_maximum + [0, .03, 0])

    def test_unrotated_forecast_along_push_matches_nominal_translation(self):
        final = predicted(self.center + [0., .03, 0.], np.eye(3), self.half)
        nominal = self.planner._push_grasp_gain(None, self.obstacle, self.direction, .03)
        forecast = self.planner._push_grasp_gain(None, self.obstacle, self.direction, .03, final=final)
        self.assertEqual(nominal, forecast)

    def test_rotation_and_drift_toward_target_reduce_gain(self):
        # 名义平移 +Y 36mm 让障碍离开腕部区，-X 退出量从 38mm 降到 3mm；
        # 预演的 -7.6° 转角和 +3.3mm 漂移让它重新压进腕部区。
        nominal = self.planner._push_grasp_gain(None, self.obstacle, self.direction, .036)
        final = predicted(self.center + [.0033, .036, 0.], yaw(-7.6), self.half)
        forecast = self.planner._push_grasp_gain(None, self.obstacle, self.direction, .036, final=final)
        self.assertIsNotNone(nominal)
        forecast_gain = 0. if forecast is None else forecast["grasp_clearance_gain_m"]
        self.assertLess(forecast_gain, nominal["grasp_clearance_gain_m"])
        moved = PlatformScan._pushed_belief(self.obstacle, self.direction, .036, final)
        self.assertGreater(moved.possible_maximum[0], self.obstacle.possible_maximum[0] + .0033)

    def test_rotation_never_shrinks_box(self):
        final = predicted(self.center, yaw(30.), self.half)
        moved = PlatformScan._pushed_belief(self.obstacle, self.direction, 0., final)
        self.assertTrue(np.all(moved.possible_minimum <= self.obstacle.possible_minimum + 1e-12))
        self.assertTrue(np.all(moved.possible_maximum >= self.obstacle.possible_maximum - 1e-12))


if __name__ == "__main__":
    unittest.main()
