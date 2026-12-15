from __future__ import annotations
from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

import isaaclab.utils.math as math_utils
from isaaclab.sensors.ray_caster.multi_mesh_ray_caster_data import MultiMeshRayCasterData
from isaaclab.sensors.ray_caster.ray_cast_utils import obtain_world_pose_from_view
from isaaclab.utils.warp import raycast_dynamic_meshes
from isaaclab.sensors.ray_caster.multi_mesh_ray_caster import MultiMeshRayCaster

from ..torch_jit_utils import deform_quantize
import torchvision.transforms as transforms

if TYPE_CHECKING:
    from .sharpa_tacmap_cfg import SharpaTacmapCfg


class SharpaTacmap(MultiMeshRayCaster):
    """Sharpa Vision-Based Tactile Sensor (VBTS) based on ray casting from surface points and normals."""

    cfg: SharpaTacmapCfg
    UNSUPPORTED_TYPES: ClassVar[set[str]] = set()

    def __init__(self, cfg: SharpaTacmapCfg):
        # check data_types, no need to write additional functions as ray_caster_camera.py
        for name in cfg.data_types:
            if name not in ["distance_along_normal"]:
                raise ValueError(f"Unsupported data type: {name}")
        # initialize
        super().__init__(cfg)
        MultiMeshRayCaster.__init__(self, cfg)
        # create empty variables for storing output data
        self._data = MultiMeshRayCasterData()

    # view.count = num_envs * sensors_per_env
    def __str__(self) -> str:
        return (
            f"Sharpa VBTS @ '{self.cfg.prim_path}': \n"
            f"\tview type            : {self._view.__class__}\n"
            f"\tupdate period (s)    : {self.cfg.update_period}\n"
            f"\tnumber of meshes     : {self._num_envs} x {sum(self._num_meshes_per_env.values())}\n"
            f"\tnumber of sensors    : {self._view.count}\n"
            f"\tnumber of rays/sensor: {self.num_rays}\n"
            f"\ttotal number of rays : {self.num_rays * self._view.count}"
        )
    """
    Properties
    """

    @property
    def data(self) -> MultiMeshRayCasterData:
        # update sensors if needed
        self._update_outdated_buffers()
        # return the data
        return self._data
    """
    Operations.
    """

    def reset(self, env_ids: Sequence[int] | None = None):
        # reset the timestamps
        super().reset(env_ids)
        # resolve None
        if env_ids is None:
            env_ids = slice(None)
        # Reset the frame count
        self._frame[env_ids] = 0

    """
    Implementation.
    """

    # num_envs: number of environments created
    # N: number of points/norms

    # _w: world reference frame
    # _tar: target reference frame
    # _att: attached body reference frame
    # _b: baked reference frame

    def _initialize_rays_impl(self):
        # Create frame count buffer
        self._frame = torch.zeros(self._view.count, device=self._device, dtype=torch.long)

        # read the points and normals on the surface points array (load on CPU then copy to device)
        resolution_step = self.cfg.resolution_step
        pts_np = np.load(self.cfg.points_npy)[::resolution_step, ::resolution_step, :]
        nrm_np = np.load(self.cfg.normals_npy)[::resolution_step, ::resolution_step, :]
        # (x,y,3) reshape to (N, 3), N=x*y
        pts_np = np.asarray(pts_np).reshape(-1, 3)
        nrm_np = np.asarray(nrm_np).reshape(-1, 3)

        assert pts_np.shape[-1] == 3 and nrm_np.shape[-1] == 3
        assert pts_np.shape[0] == nrm_np.shape[0]
        # normalize normals just in case, may be uunnecessary
        nrm_norm = np.linalg.norm(nrm_np, axis=-1, keepdims=True) + 1e-12
        nrm_np = nrm_np / nrm_norm
        # to torch tensor and copy to device
        pts = torch.tensor(pts_np, dtype=torch.float32, device=self._device)
        nrms = torch.tensor(nrm_np, dtype=torch.float32, device=self._device)

        self.blur = transforms.GaussianBlur(kernel_size=(9//self.cfg.resolution_step, 9//self.cfg.resolution_step), sigma=(1.5, 1.5))

        self.pts = pts.clone()

        # correct scale
        pts = pts * self.cfg.correction_scale  # mm to m, or other dimension in the sim world
        nrms = -nrms  # flip normals as the normal directions are point outside
        pts_offset = self.cfg.pts_offsets  # meters
        pts = pts + pts_offset * nrms

        # Copy samples to each environment (num_envs, N, 3).
        self.num_rays = pts.shape[0]
        # create buffers after self.num_rays is properly set
        self._create_buffers()

        # ray_starts and ray_directions size become:
        # (num_envs, N, 3)
        # include the value of pts and nrms, in AttachedBody reference frame
        self.ray_starts_att = pts.unsqueeze(0).repeat(self._view.count, 1, 1)
        self.ray_directions_att = nrms.unsqueeze(0).repeat(self._view.count, 1, 1)
        # create buffer for storing ray hits (num_envs, N, 3)
        self.ray_hits_w = torch.zeros(self._view.count, self.num_rays, 3, device=self._device)

        # offset pose (same as camera)
        quat_w = math_utils.convert_camera_frame_orientation_convention(
            torch.tensor([self.cfg.offset.rot], device=self._device),
            origin=self.cfg.offset.convention, target="world"
        )
        self._offset_quat = quat_w.repeat(self._view.count, 1)
        self._offset_pos = torch.tensor(list(self.cfg.offset.pos), device=self._device).repeat(self._view.count, 1)
        
        self._ray_starts_w = torch.zeros(self._view.count, self.num_rays, 3, device=self.device)
        self._ray_directions_w = torch.zeros(self._view.count, self.num_rays, 3, device=self.device)

        # visualization of ray hits points (in debug_viz), show at most ~5k points
        self._viz_stride = max(1, self.num_rays // 5000)

        # how many samples per env when downsample with [::self._viz_stride]
        self._viz_count = (self.num_rays + self._viz_stride - 1) // self._viz_stride

        # Create a per-env buffer for visualization hits in WORLD coordinates
        # Shape: (num_envs, viz_count, 3)
        if not hasattr(self._data, "ray_hits_w"):
            self._data.ray_hits_w = torch.zeros(
                (self._view.count, self._viz_count, 3),
                device=self._device,
                dtype=torch.float32,
            )

    def _create_buffers(self):
        """
        Create buffers for storing data. used in initialization (_initialize_rays_impl).
        Note: different from ray_caster_camera, here num_rays is determined after loading points.npy
        """
        self._data.pos_w = torch.zeros((self._view.count, 3), device=self._device)
        self._data.quat_w = torch.zeros((self._view.count, 4), device=self._device)
        self._data.output = {}

        # data structure: [Num_envs, Num_rays, Mesh_id]
        self._data.output["distance_along_normal"] = torch.zeros((self._view.count, self.num_rays, 1), device=self._device, dtype=torch.uint8)
            
        # may switch to [Num_envs, H, W, Mesh_id] in future
        self._data.image_mesh_ids = torch.zeros(self._num_envs, self.num_rays, 1, device=self.device, dtype=torch.int16)

        # required by raycaster
        self.drift = torch.zeros((self._view.count, 3), device=self._device, dtype=torch.float32)
        self.bias  = torch.zeros((self._view.count, 3), device=self._device, dtype=torch.float32)
        self.ray_cast_drift = torch.zeros((self._view.count, 3), device=self._device, dtype=torch.float32)
    
    def _update_ray_infos(self, env_ids: Sequence[int]):
        """Updates the ray information buffers."""

        # compute poses from current view
        # pos_w sensor parent position in world frame
        pos_w, quat_w = obtain_world_pose_from_view(self._view, env_ids)
        pos_w, quat_w = math_utils.combine_frame_transforms(
            pos_w, quat_w, self._offset_pos[env_ids], self._offset_quat[env_ids]
        )
        # update the data
        self._data.pos_w[env_ids] = pos_w

        # note: full orientation is considered
        ray_starts_w = math_utils.quat_apply(quat_w.repeat(1, self.num_rays), self.ray_starts_att[env_ids])
        ray_starts_w += pos_w.unsqueeze(1)
        ray_directions_w = math_utils.quat_apply(quat_w.repeat(1, self.num_rays), self.ray_directions_att[env_ids])

        self._ray_starts_w[env_ids] = ray_starts_w
        self._ray_directions_w[env_ids] = ray_directions_w

    def _update_buffers_impl(self, env_ids: Sequence[int]):
        """Fills the buffers of the sensor data. main sensing logic implemented here."""
        self._update_ray_infos(env_ids)
        # increment frame count
        if env_ids is None:
            env_ids = torch.arange(self._num_envs, device=self.device)
        elif not isinstance(env_ids, torch.Tensor):
            env_ids = torch.tensor(env_ids, device=self.device)

        self._frame[env_ids] += 1

        # follow the multi_mesh_ray_caster
        # Update the mesh positions and rotations
        mesh_idx = 0
        for view, target_cfg in zip(self._mesh_views, self._raycast_targets_cfg):
            if not target_cfg.track_mesh_transforms:
                mesh_idx += self._num_meshes_per_env[target_cfg.prim_expr]
                continue

            # update position of the target meshes
            pos_w, ori_w = obtain_world_pose_from_view(view, None)
            pos_w = pos_w.squeeze(0) if len(pos_w.shape) == 3 else pos_w
            ori_w = ori_w.squeeze(0) if len(ori_w.shape) == 3 else ori_w

            if target_cfg.prim_expr in MultiMeshRayCaster.mesh_offsets:
                pos_offset, ori_offset = MultiMeshRayCaster.mesh_offsets[target_cfg.prim_expr]
                pos_w -= pos_offset
                ori_w = math_utils.quat_mul(ori_offset.expand(ori_w.shape[0], -1), ori_w)

            count = view.count
            if count != 1:  # Mesh is not global, i.e. we have different meshes for each env
                count = count // self._num_envs
                pos_w = pos_w.view(self._num_envs, count, 3)
                ori_w = ori_w.view(self._num_envs, count, 4)

            self._mesh_positions_w[:, mesh_idx : mesh_idx + count] = pos_w
            self._mesh_orientations_w[:, mesh_idx : mesh_idx + count] = ori_w
            mesh_idx += count

        # ray cast and store the hits
        self.ray_hits_w[env_ids], ray_depth, ray_normal, _, ray_mesh_ids = raycast_dynamic_meshes(
            self._ray_starts_w[env_ids],
            self._ray_directions_w[env_ids],
            mesh_ids_wp=self._mesh_ids_wp,  # list with shape num_envs x num_meshes_per_env
            max_dist=self.cfg.max_distance,
            mesh_positions_w=self._mesh_positions_w[env_ids],
            mesh_orientations_w=self._mesh_orientations_w[env_ids],
            return_distance=True,
            return_normal=False,
        )

        cpd_distance = ray_depth            # (N,)

        # CPD: advance-start second raycast just beyond the first hit
        cpd_eps = -1e-4          # tiny step beyond the surface

        # new start points = start + dir * (dist + eps)
        cpd_advance = (cpd_distance.clamp_min(0.0) + cpd_eps).unsqueeze(-1)            # (N,1)
            # use the same starts as first pass
        cpd_ray_starts = self._ray_starts_w[env_ids] + self._ray_directions_w[env_ids] * cpd_advance              # (N,3)

        # second pass from advanced starts
        _, cpd_ray_depth, _, _, _ = raycast_dynamic_meshes(
            cpd_ray_starts,
            -self._ray_directions_w[env_ids],
            mesh_ids_wp=self._mesh_ids_wp,  # list with shape num_envs x num_meshes_per_env
            max_dist=self.cfg.cpd_max_dist, # cpd_max_dist is defined in cfg, which should provide a relatively large value
            mesh_positions_w=self._mesh_positions_w[env_ids],
            mesh_orientations_w=self._mesh_orientations_w[env_ids],
            return_distance=True,
            return_normal=False,
            return_mesh_id=False,
        )

        # Invalidate when contact is detected on CPD pass
        cpd_keep = torch.isfinite(cpd_distance) & torch.isfinite(cpd_ray_depth)

        # filter out the "odd situation" that the points is outside the object mesh
        ray_depth_afterCPD = torch.where(cpd_keep, cpd_distance, torch.zeros_like(cpd_distance)) 

        # distances clipping policy
        if "distance_along_normal" in self._data.output:
            export_ray_depth = ray_depth_afterCPD.clone()
            export_ray_depth = torch.where(torch.isfinite(export_ray_depth), export_ray_depth, torch.zeros_like(export_ray_depth))

            export_ray_depth_quantize = deform_quantize(export_ray_depth.view(-1, self.num_rays, 1))
            export_ray_depth_quantize = export_ray_depth_quantize.reshape(len(env_ids), 240//self.cfg.resolution_step, 240//self.cfg.resolution_step)
            export_ray_depth_quantize = self.blur(export_ray_depth_quantize)

            self._data.output["distance_along_normal"][env_ids] = export_ray_depth_quantize.view(-1, self.num_rays, 1)


        if self.cfg.update_mesh_ids:
            self._data.image_mesh_ids[env_ids] = ray_mesh_ids.view(-1, self.num_rays, 1)
