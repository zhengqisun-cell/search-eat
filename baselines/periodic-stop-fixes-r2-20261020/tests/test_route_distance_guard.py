"""盒-盒距离伪零守卫的回归测试；放在 runtime/ 目录下运行：python -m unittest test_route_distance_guard

1. 分离轴间隙下界从不超过精确盒-盒距离（独立的有界最小二乘求解）。
2. 冻结对称复测 green 在 25.923 秒的归档输入：真实距离约 26.66 mm，大于 18 mm 余量，不应判为阻挡；
   µm 级扰动下也不应出现阻挡。
"""
import unittest

import mujoco
import numpy as np
from scipy.optimize import minimize

import simulation

REF_START = np.array([-0.011700834918143388, 0.8307019280655084, -1.0634646289451268,
                      1.6580627293335335, 2.841206309382605, 0.0])
REF_GOAL = np.array([0.399491887302198, -1.25, 0.4, 1.65, 1.5707963267948966, 0.0])
REF_LOW = np.array([0.20699905490208523, -0.04000052116849736, 0.025001318663055216])
REF_HIGH = np.array([0.2530007352056842, 0.04000094810728802, 0.0950010249026235])


class BoxSeparationLowerBoundTests(unittest.TestCase):
    def test_lower_bound_never_exceeds_exact_distance(self):
        rng = np.random.default_rng(11)
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom type="box" size=".01 .01 .01"/></body>'
            '<body><freejoint/><geom type="box" size=".01 .01 .01"/></body></worldbody></mujoco>')
        data = mujoco.MjData(model)
        for trial in range(300):
            sizes = [rng.uniform(.002, .05, 3) for _ in range(2)]
            rotations = []
            for index in range(2):
                quat = rng.normal(size=4)
                matrix = np.empty(9)
                mujoco.mju_quat2Mat(matrix, quat / np.linalg.norm(quat))
                rotations.append(np.eye(3) if index and trial % 3 == 0 else matrix.reshape(3, 3))
            centers = [rng.uniform(-.1, .1, 3) for _ in range(2)]
            for index in range(2):
                model.geom_size[index] = sizes[index]
                data.geom_xpos[index] = centers[index]
                data.geom_xmat[index] = rotations[index].ravel()
            bound = simulation._box_separation_lower_bound(model, data, 0, 1)

            def objective(x):
                gap = centers[0] + rotations[0] @ x[:3] - centers[1] - rotations[1] @ x[3:]
                return gap @ gap, np.r_[2 * rotations[0].T @ gap, -2 * rotations[1].T @ gap]
            limits = np.r_[sizes[0], sizes[1]]
            exact = min(minimize(objective, rng.uniform(-limits, limits), jac=True, method="L-BFGS-B",
                                 bounds=list(zip(-limits, limits)), options=dict(ftol=1e-15, gtol=1e-12)).fun
                        for _ in range(3))
            self.assertLessEqual(bound, np.sqrt(max(exact, 0.)) + 1e-9)

    def test_archived_spurious_zero_route_is_not_blocked(self):
        robot = simulation.Simulation(planning_only=True, arm_motion="ideal")
        count = len(robot.route_geometry(REF_GOAL, start=REF_START)[0])
        self.assertFalse(robot._intersects(REF_START, REF_GOAL, count, (15, 49), REF_LOW, REF_HIGH))
        rng = np.random.default_rng(3)
        for _ in range(200):
            shift = rng.normal(0, 1e-6, 3)
            start = REF_START + rng.normal(0, 1e-7, 6) * np.r_[1, 1, 1, 1, 1, 0]
            self.assertFalse(robot._intersects(start, REF_GOAL, count, (15, 49), REF_LOW + shift, REF_HIGH + shift))


if __name__ == "__main__":
    unittest.main()
