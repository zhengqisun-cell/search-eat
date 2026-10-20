"""携带抬升检查中手指盒与持物盒有界容差的回归测试；放在 runtime/ 目录下运行：
python -m unittest test_carried_finger_tolerance

r2 修改：携带目标时，fixed/moving_finger_col 与持物盒之间允许不超过 GRASP_SQUEEZE 的重叠。
1. 重叠小于 GRASP_SQUEEZE 时判为通过；重叠超过时仍判为相交，且间隙恰好放宽 GRASP_SQUEEZE。
   （扫掠查询的距离上限为 2µm，所以放宽量只在放宽后仍为负时可直接比较。）
2. 相对无容差的同一查询，重叠小于 GRASP_SQUEEZE 时原先判为相交。
3. 未携带目标（无持物几何）时，同一位置的间隙与容差无关。
"""
import unittest

import mujoco
import numpy as np

import simulation
from planning import ObstacleBelief

Q = np.array([0., -.6, .6, np.pi / 2, 0., 0.])
VERTICES = np.array([[.09, -.27, .05], [.37, -.27, .05], [.37, .27, .05], [.09, .27, .05]])
HALF = np.full(3, .009)
TARGET = 4


class CarriedFingerToleranceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = simulation.Simulation(planning_only=True, arm_motion="ideal")
        robot = cls.robot
        robot._set_scratch(Q)
        finger = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, "moving_finger_col")
        fixed = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_finger_col")
        cls.center = robot.scratch.geom_xpos[finger].copy()
        cls.rotation = robot.scratch.geom_xmat[finger].reshape(3, 3).copy()
        cls.size = robot.model.geom_size[finger].copy()
        # 持物盒放在动爪指身背离固定爪的一侧，只与动爪指身接近。
        away = cls.center - robot.scratch.geom_xpos[fixed]
        axis = int(np.argmax(abs(cls.rotation.T @ away)))
        cls.normal = cls.rotation[:, axis] * np.sign(cls.rotation[:, axis] @ away)
        cls.extent = cls.size[axis]

    @classmethod
    def tearDownClass(cls):
        cls.robot.close()

    def clearance(self, overlap, *, carried, squeeze):
        center = self.center + self.normal * (self.extent + HALF[0] - overlap)
        rotation = self.rotation
        low, high = center - abs(rotation) @ HALF, center + abs(rotation) @ HALF
        item = ObstacleBelief(TARGET, low, high, low, high, np.zeros(3), True, 0.)
        previous = simulation.GRASP_SQUEEZE
        simulation.GRASP_SQUEEZE = squeeze
        try:
            return self.robot._start_pose_clearance(
                Q, VERTICES, (item,), motion=np.zeros(6), grasping=TARGET, grasp_target=TARGET,
                held_geometry=(TARGET, center, rotation, HALF.copy(), 0.) if carried else None)
        finally:
            simulation.GRASP_SQUEEZE = previous

    def test_overlap_within_squeeze_passes(self):
        self.assertAlmostEqual(self.clearance(.0001, carried=True, squeeze=0.), -.0001, delta=2e-5)
        self.assertGreater(self.clearance(.0001, carried=True, squeeze=.0005), 0.)

    def test_overlap_beyond_squeeze_stays_blocked_by_the_remainder(self):
        strict = self.clearance(.0007, carried=True, squeeze=0.)
        relaxed = self.clearance(.0007, carried=True, squeeze=.0005)
        self.assertAlmostEqual(strict, -.0007, delta=2e-5)
        self.assertAlmostEqual(relaxed, -.0002, delta=2e-5)

    def test_tolerance_only_applies_while_carrying(self):
        self.assertEqual(self.clearance(.0001, carried=False, squeeze=0.),
                         self.clearance(.0001, carried=False, squeeze=.0005))
        self.assertLess(self.clearance(.0001, carried=False, squeeze=.0005), 0.)


if __name__ == "__main__":
    unittest.main()
