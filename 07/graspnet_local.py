"""Local GraspNet wrapper for GraspSight-07.

This keeps 07 independent from the full ThinkGrasp repository while preserving
the small pose-conversion wrapper that ThinkGrasp used around graspnet-baseline.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as R


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_GRASPNET_ROOT = SCRIPT_DIR / "third_party" / "graspnet-baseline"
DEFAULT_CHECKPOINT = SCRIPT_DIR / "checkpoints" / "graspnet" / "checkpoint.tar"

GRASPNET_CONFIG = {
    "refine_approach_dist": 0.01,
    "dist_thresh": 0.05,
    "angle_thresh": 15,
    "mask_thresh": 0.5,
}


def _add_graspnet_paths(root: Path) -> None:
    root = root.resolve()
    paths = [
        root,
        root / "models",
        root / "dataset",
        root / "utils",
        root / "pointnet2",
        root / "knn",
    ]
    for path in reversed(paths):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


class GraspNetBaseLine:
    def __init__(
        self,
        root: Path,
        checkpoint_path: Path,
        num_point: int = 20000,
        num_view: int = 300,
        collision_thresh: float = 0.001,
        empty_thresh: float = 0.15,
        voxel_size: float = 0.01,
    ):
        _add_graspnet_paths(root)
        import torch
        from graspnet import GraspNet, pred_decode
        from graspnetAPI import GraspGroup
        from collision_detector import ModelFreeCollisionDetector

        self.torch = torch
        self.GraspNet = GraspNet
        self.pred_decode = pred_decode
        self.GraspGroup = GraspGroup
        self.ModelFreeCollisionDetector = ModelFreeCollisionDetector
        self.checkpoint_path = checkpoint_path
        self.num_point = num_point
        self.num_view = num_view
        self.collision_thresh = collision_thresh
        self.empty_thresh = empty_thresh
        self.voxel_size = voxel_size
        self.net = self.get_net()

    def get_net(self):
        net = self.GraspNet(
            input_feature_dim=0,
            num_view=self.num_view,
            num_angle=12,
            num_depth=4,
            cylinder_radius=0.05,
            hmin=-0.02,
            hmax_list=[0.01, 0.02, 0.03, 0.04],
            is_training=False,
        )
        device = self.torch.device("cuda:0" if self.torch.cuda.is_available() else "cpu")
        net.to(device)
        checkpoint = self.torch.load(self.checkpoint_path, map_location=device)
        net.load_state_dict(checkpoint["model_state_dict"])
        print(f"-> loaded checkpoint {self.checkpoint_path} (epoch: {checkpoint['epoch']})")
        net.eval()
        return net

    def get_and_process_data(self, cloud):
        cloud = cloud.voxel_down_sample(0.001)
        cloud_masked = np.asarray(cloud.points)
        color_masked = np.asarray(cloud.colors)

        if len(cloud_masked) >= self.num_point:
            idxs = np.random.choice(len(cloud_masked), self.num_point, replace=False)
        else:
            idxs1 = np.arange(len(cloud_masked))
            idxs2 = np.random.choice(len(cloud_masked), self.num_point - len(cloud_masked), replace=True)
            idxs = np.concatenate([idxs1, idxs2], axis=0)

        cloud_sampled = cloud_masked[idxs]
        color_sampled = color_masked[idxs]

        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(cloud_masked.astype(np.float32))
        cloud.colors = o3d.utility.Vector3dVector(color_masked.astype(np.float32))

        cloud_sampled = self.torch.from_numpy(cloud_sampled[np.newaxis].astype(np.float32))
        device = self.torch.device("cuda:0" if self.torch.cuda.is_available() else "cpu")
        return {
            "point_clouds": cloud_sampled.to(device),
            "cloud_colors": color_sampled,
        }, cloud

    def get_grasps(self, end_points):
        with self.torch.no_grad():
            end_points = self.net(end_points)
            grasp_preds = self.pred_decode(end_points)
        return self.GraspGroup(grasp_preds[0].detach().cpu().numpy())

    def inference(self, o3d_pcd):
        end_points, cloud = self.get_and_process_data(o3d_pcd)
        gg = self.get_grasps(end_points)
        if self.collision_thresh > 0:
            gg = self.collision_detection(gg, np.asarray(cloud.points))
        return gg

    def collision_detection(self, gg, cloud):
        detector = self.ModelFreeCollisionDetector(cloud, voxel_size=self.voxel_size)
        collision_mask = detector.detect(
            gg,
            approach_dist=0.05,
            collision_thresh=self.collision_thresh,
            empty_thresh=self.empty_thresh,
        )
        return gg[~collision_mask]


class Graspnet:
    def __init__(self, root: Path = DEFAULT_GRASPNET_ROOT, checkpoint_path: Path = DEFAULT_CHECKPOINT):
        self.root = root.resolve()
        self.checkpoint_path = checkpoint_path.resolve()
        if not self.root.exists():
            raise FileNotFoundError(f"GraspNet baseline root not found: {self.root}")
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"GraspNet checkpoint not found: {self.checkpoint_path}")
        self.config = dict(GRASPNET_CONFIG)
        self.graspnet_baseline = GraspNetBaseLine(self.root, self.checkpoint_path)

    def compute_grasp_pose(self, full_pcd):
        points = np.asarray(full_pcd.points)
        grasp_pcd = copy.deepcopy(full_pcd)
        grasp_pcd.points = o3d.utility.Vector3dVector(-points)

        gg = self.graspnet_baseline.inference(grasp_pcd)
        gg.translations = -gg.translations
        gg.rotation_matrices = -gg.rotation_matrices
        gg.translations = gg.translations + gg.rotation_matrices[:, :, 0] * self.config["refine_approach_dist"]
        return self.graspnet_baseline.collision_detection(gg, points)

    def assign_grasp_pose(self, gg, object_poses):
        grasp_poses = {}
        grasp_pose_set = []
        dist_thresh = self.config["dist_thresh"]
        angle_thresh = self.config["angle_thresh"]

        ts = gg.translations
        rs = gg.rotation_matrices
        depths = gg.depths
        scores = gg.scores

        ts = ts + rs[:, :, 0] * np.vstack((depths, depths, depths)).T
        eelink_rs = np.zeros(shape=(len(rs), 3, 3), dtype=np.float32)
        eelink_rs[:, :, 0] = rs[:, :, 2]
        eelink_rs[:, :, 1] = -rs[:, :, 1]
        eelink_rs[:, :, 2] = rs[:, :, 0]

        min_dists = np.inf * np.ones((len(rs)))
        min_object_ids = -1 * np.ones(shape=(len(rs)), dtype=np.int32)
        angle_mask = rs[:, 2, 0] < -np.cos(angle_thresh / 180.0 * np.pi)

        for i, object_name in enumerate(object_poses.keys()):
            object_pose = object_poses[object_name]
            dists = np.linalg.norm(ts - object_pose[:3, 3], axis=1)
            object_mask = np.logical_and(dists < min_dists, dists < dist_thresh)
            min_object_ids[object_mask] = i
            min_dists[object_mask] = dists[object_mask]

        remain_gg = []
        for i, object_name in enumerate(object_poses.keys()):
            obj_id_mask = min_object_ids == i
            add_angle_mask = obj_id_mask & angle_mask
            if np.sum(add_angle_mask) < self.config["mask_thresh"]:
                mask = obj_id_mask
            else:
                mask = add_angle_mask

            i_eelink_rs = eelink_rs[mask]
            i_gg = gg[mask]
            i_ts = ts[mask]
            if np.sum(mask) < self.config["mask_thresh"]:
                grasp_poses[object_name] = None
                continue

            grasp_poses[object_name] = []
            for j in range(len(i_gg)):
                remain_gg.append(i_gg[j].to_open3d_geometry())
                grasp_rotation_matrix = i_eelink_rs[j]
                if np.linalg.norm(np.cross(grasp_rotation_matrix[:, 0], grasp_rotation_matrix[:, 1]) - grasp_rotation_matrix[:, 2]) > 0.1:
                    grasp_rotation_matrix[:, 0] = -grasp_rotation_matrix[:, 0]
                grasp_pose = np.zeros(7)
                grasp_pose[:3] = i_ts[j]
                grasp_pose[-4:] = R.from_matrix(grasp_rotation_matrix).as_quat()
                grasp_poses[object_name].append(grasp_pose)
                grasp_pose_set.append(grasp_pose)

        return grasp_pose_set, grasp_poses, remain_gg

    def grasp_detection(self, full_pcd, object_poses=None):
        if object_poses is None:
            object_poses = {}
        gg = self.compute_grasp_pose(full_pcd)
        return self.assign_grasp_pose(gg, object_poses)
