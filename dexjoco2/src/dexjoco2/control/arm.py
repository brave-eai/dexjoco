"""Direct canonical-wrist IK using a calibrated fixed frame in the Lula model."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.spatial.transform import Rotation

from dexjoco2.robots.panda_sharpa import (
    ARM_JOINTS, ARM_TIP_FRAME, IK_FRAME, BASE_FRAME, WristFrame, pose7_to_matrix, sha256,
)
from dexjoco2.robots.kinematics import wrist_urdf


class IsaacArmController:
    def __init__(self, hand_controller, *, wrist_frame: WristFrame):
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension('isaacsim.robot_motion.motion_generation')
        from isaacsim.robot_motion.motion_generation import interface_config_loader

        self.robot = hand_controller.robot
        self.targets = hand_controller.targets
        self._solver_config = interface_config_loader.load_supported_lula_kinematics_solver_config('Franka')
        self.frame = IK_FRAME
        self.view = self.robot._articulation_view
        self.base_index = self.view.get_body_index(BASE_FRAME)
        self.ee_index = self.view.get_body_index(ARM_TIP_FRAME)
        self.side = self.targets.side
        self.set_wrist_frame(wrist_frame)
        self.status = 'Holding'
        self.target_pose = None
        self.requested_pose = None
        self.requested_action = None
        self.request_serial = 0
        # Check the reused kinematics against PhysX, including mounted base pose.
        measured = self.wrist_pose_matrix()
        position, rotation = self.solver.compute_forward_kinematics(
            self.frame, self.robot.get_joint_positions()[self.targets.arm_indices])
        if (np.linalg.norm(position - measured[:3, 3]) > 0.002
                or np.max(np.abs(rotation - measured[:3, :3])) > 0.02):
            raise ValueError('Wrist IK model does not match the loaded canonical wrist pose')

    def set_wrist_frame(self, wrist_frame: WristFrame):
        """Load the fixed task frame, including recorded calibration during replay."""
        from isaacsim.robot_motion.motion_generation import LulaKinematicsSolver

        config = self._solver_config
        urdf = wrist_urdf(config['urdf_path'], wrist_frame)
        # Lula loads the model eagerly; temporary paths are not episode identity.
        with TemporaryDirectory(prefix='dexjoco2-wrist-ik-') as directory:
            path = Path(directory) / 'robot.urdf'
            path.write_bytes(urdf)
            solver = LulaKinematicsSolver(**dict(config, urdf_path=str(path)))
        if tuple(solver.get_joint_names()) != ARM_JOINTS:
            raise ValueError('Installed Franka IK joint order differs from Panda arm order')
        if self.frame not in solver.get_all_frame_names():
            raise ValueError('IK model is missing the canonical wrist frame')
        self.kinematics_files = {
            'urdf_path': dict(sha256=hashlib.sha256(urdf).hexdigest(),
                             source_path=str(config['urdf_path']), source_sha256=sha256(config['urdf_path'])),
            'robot_description_path': dict(path=str(config['robot_description_path']),
                                          sha256=sha256(config['robot_description_path']))}
        self.solver, self.wrist_frame = solver, wrist_frame
        self._update_base()

    def _link_pose(self, index):
        # Live PhysX transforms; USD/Fabric is refreshed only on rendering frames.
        return np.asarray(self.view._physics_view.get_link_transforms()[0][index], dtype=float)

    def _update_base(self):
        base = self._link_pose(self.base_index)
        self.solver.set_robot_base_pose(base[:3], base[[6, 3, 4, 5]])

    def _body_matrix(self, index):
        pose = self._link_pose(index)
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
        matrix[:3, 3] = pose[:3]
        return matrix

    def link7_pose_matrix(self):
        """Measured physical arm-tip pose used to locate the mounted wrist."""
        return self._body_matrix(self.ee_index)

    def wrist_pose_matrix(self):
        return self.wrist_frame.to_wrist(self.link7_pose_matrix())

    def frame_metadata(self):
        return dict(robot_path=self.robot.prim_path, base_frame=BASE_FRAME, ik_frame=self.frame,
                    flange_frame=f'{self.side}_hand_flange', wrist_origin_frame=f'{self.side}_hand_wrist',
                    world_from_base=self._body_matrix(self.base_index).tolist(),
                    link7_to_canonical_wrist=self.wrist_frame.link7_to_wrist.tolist(),
                    calibration_source=getattr(self, 'wrist_calibration_source',
                        'live PhysX fixed mount at runtime initialization; reused across controller resets'),
                    kinematics_files=self.kinematics_files)

    def begin_engagement(self):
        indices = self.targets.arm_indices
        self.targets.positions[indices] = self.robot.get_joint_positions()[indices]
        from dexjoco2.control.actions import matrix_pose
        self.target_pose = self.wrist_pose_matrix()
        self.requested_pose = self.target_pose.copy()
        self.requested_action = matrix_pose(self.target_pose)
        self.status = 'Following'

    def solve(self, position, quaternion):
        """Accept a world canonical-wrist pose; retain the last target on failed IK."""
        request = np.r_[position, quaternion].astype(float)
        requested_pose = pose7_to_matrix(request)
        # Preserve the exact interface input, including failed requests. Do not
        # reconstruct this from FK or a matrix/quaternion round trip.
        self.requested_action = request
        self.request_serial = getattr(self, 'request_serial', 0) + 1
        self._update_base()
        current = self.robot.get_joint_positions()[self.targets.arm_indices]
        joints, success = self.solver.compute_inverse_kinematics(
            self.frame, request[:3], request[3:], warm_start=current,
            position_tolerance=0.001, orientation_tolerance=0.01)
        joints = np.asarray(joints, dtype=float)
        indices = self.targets.arm_indices
        valid = (success and joints.shape == (7,) and np.isfinite(joints).all()
                 and np.all(joints >= self.targets.lower[indices] - 1e-5)
                 and np.all(joints <= self.targets.upper[indices] + 1e-5))
        self.status = 'Following' if valid else 'IK failed; holding last arm target'
        self.requested_pose = requested_pose
        if not valid:
            return None
        joints = np.clip(joints, self.targets.lower[indices], self.targets.upper[indices])
        # Record the pose actually represented by the accepted joint command.
        accepted_position, accepted_rotation = self.solver.compute_forward_kinematics(self.frame, joints)
        self.target_pose = np.eye(4)
        self.target_pose[:3, 3], self.target_pose[:3, :3] = accepted_position, accepted_rotation
        return joints
