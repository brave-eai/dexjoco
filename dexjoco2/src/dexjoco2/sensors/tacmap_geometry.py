"""Original USD surfaces and TacMap's two-pass, nearest-hit depth query.

Uses the same Isaac Lab triangulation and raycaster as upstream TacMap. No
PhysX cooking, collision approximations, contact gating, or depth clipping.
Imports requiring Isaac are deferred until a live sensor is constructed.
"""
import numpy as np


def interval_part(mesh, device):
    """Keep authored triangles and conservative local AABB for interval queries."""
    import warp as wp
    return dict(mesh=wp.Mesh(points=wp.array(mesh.vertices, dtype=wp.vec3, device=device),
                             indices=wp.array(mesh.faces.ravel(), dtype=wp.int32, device=device)),
                lower=mesh.vertices.min(axis=0) - 2e-6,
                upper=mesh.vertices.max(axis=0) + 2e-6)


def fixed_union(support, sources, stage, cache):
    """Build the exposed surface of solids that stay in place between resets."""
    import trimesh
    from pxr import UsdGeom, UsdPhysics
    from isaaclab.utils.mesh import create_trimesh_from_geom_mesh

    parts = [support]
    for target in sources:
        prim = stage.GetPrimAtPath(target)
        if not prim or not prim.IsA(UsdGeom.Mesh):
            raise ValueError(f'Missing fixed tactile mesh: {target}')
        ancestor = prim
        while ancestor and not ancestor.HasAPI(UsdPhysics.RigidBodyAPI):
            ancestor = ancestor.GetParent()
        if ancestor and not UsdPhysics.RigidBodyAPI(ancestor).GetKinematicEnabledAttr().Get():
            raise ValueError(f'Fixed tactile union contains a free body: {target}')
        part = create_trimesh_from_geom_mesh(prim)
        part.apply_transform(np.asarray(cache.GetLocalToWorldTransform(prim)).T)
        parts.append(part)

    # Snap in support-relative coordinates. World-space rounding can turn a
    # nanometre frame mismatch into a gap when the support height changes.
    origin = support.bounds[1].copy()
    for part in parts:
        part.vertices = np.round(part.vertices - origin, decimals=6)
    exterior = trimesh.boolean.union(parts, engine='manifold')
    exterior.apply_translation(origin)
    if not exterior.is_volume:
        raise ValueError(f'Invalid fixed tactile exterior from {sources}')
    return exterior


def build_targets(runtime, paths, hand_roots, device, *, support_intervals=False):
    """Bake scale/mesh offsets once, retaining live rigid poses for moving bodies.

    Meshes sharing a rigid frame use their authored triangles. Static supports
    with a fixedUnionWith relationship use the exterior of the joined solids
    in their current layout. Reset rebuilds the groups.
    """
    import trimesh
    import warnings
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from isaaclab.utils.mesh import create_trimesh_from_geom_mesh, create_trimesh_from_geom_shape
    from isaaclab.utils.warp import convert_to_warp_mesh

    groups = {}
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    for path in paths:
        prim = runtime.stage.GetPrimAtPath(path)
        if not prim:
            raise ValueError(f'Tactile target mesh is missing: {path}')
        if any(path == root or path.startswith(root + '/') for root in hand_roots):
            raise ValueError(f'Tactile target includes the robot hand: {path}')
        body = prim
        while body.GetParent() and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        dynamic = body.HasAPI(UsdPhysics.RigidBodyAPI)
        key = str(body.GetPath()) if dynamic else 'static'
        fixed_parts = prim.GetRelationship('tactile:fixedUnionWith').GetTargets()
        if fixed_parts:
            if dynamic:
                raise ValueError(f'Fixed tactile union requires a static support: {path}')
            # Keep this closed exterior independent of neighboring decorative meshes.
            key = path
        if key not in groups:
            reference = Gf.Matrix4d(1)
            view, link, view_index = None, None, None
            if dynamic:
                # Native poses contain translation/rotation, not scale. Keep all
                # authored nonuniform scale in vertices (also under articulation).
                pose = Gf.Transform(cache.GetLocalToWorldTransform(body))
                reference.SetRotate(pose.GetRotation())
                reference.SetTranslateOnly(pose.GetTranslation())
                view = next((obj for obj in runtime.objects if key in obj.prim_paths), None)
                if view is not None:
                    view_index = list(view.prim_paths).index(key)
                else:
                    robot = next((robot for root, robot in runtime.robots.items()
                                  if key == root or key.startswith(root + '/')), None)
                    if robot is None:
                        raise ValueError(f'Tactile rigid target is not registered: {key}')
                    link = (robot, robot._articulation_view.get_body_index(body.GetName()))
            groups[key] = dict(reference=reference, view=view, view_index=view_index, link=link,
                               parts=[], paths=[], topology_warnings=[])
        group = groups[key]
        mesh = (create_trimesh_from_geom_mesh(prim) if prim.IsA(UsdGeom.Mesh)
                else create_trimesh_from_geom_shape(prim))
        if not len(mesh.vertices) or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
            raise ValueError(f'Empty or nonfinite tactile target geometry: {path}')
        transform = cache.GetLocalToWorldTransform(prim) * group['reference'].GetInverse()
        mesh.apply_transform(np.asarray(transform).T)
        if not np.isfinite(mesh.vertices).all():
            raise ValueError(f'Nonfinite tactile target transform: {path}')
        if fixed_parts:
            mesh = fixed_union(mesh, fixed_parts, runtime.stage, cache)
        group['parts'].append(mesh)
        group['paths'].append(path)
    for key, group in groups.items():
        parts = group.pop('parts')
        merged = trimesh.util.concatenate(parts)
        group['mesh'] = convert_to_warp_mesh(merged.vertices, merged.faces, device=device)
        if support_intervals:
            from .tactile_topology import inspect_group_topology, topology_warning
            group['topology_report'] = inspect_group_topology(merged, parts, group['paths'], key)
            message = topology_warning(group['topology_report'])
            if message:
                group['topology_warnings'].append(message)
                warnings.warn(message, UserWarning, stacklevel=2)
            # Match the evaluated candidate: retain independent authored solids;
            # surfaces that close only together must stay in the same query mesh.
            query_parts = parts if group['topology_report']['all_parts_closed'] else [merged]
            group['interval_parts'] = [interval_part(part, device) for part in query_parts]
        group['triangles'] = len(merged.faces)
        del group['reference']
    return groups


def target_poses(entries):
    """Current target poses, with quaternions in wxyz order."""
    positions, orientations = [], []
    # All links of an articulation share one native transform read.
    robots = {id(e['link'][0]): e['link'][0] for e in entries if e['link'] is not None}
    transforms = {key: np.asarray(robot._articulation_view._physics_view.get_link_transforms()[0])
                  for key, robot in robots.items()}
    for entry in entries:
        if entry['link'] is not None:
            robot, index = entry['link']
            pose = transforms[id(robot)][index]
            pos, quat = pose[:3], pose[[6, 3, 4, 5]]
        elif entry['view'] is not None:
            p, q = entry['view'].get_world_poses()
            pos, quat = p[entry['view_index']], q[entry['view_index']]
        else:
            pos, quat = np.zeros(3), np.array([1, 0, 0, 0])
        positions.append(pos)
        orientations.append(quat)
    return np.asarray(positions), np.asarray(orientations)


def query_depth_mm(starts, directions, entries, positions, orientations):
    """Return unclipped float depth in mm using upstream nearest-hit + CPD.

    Both passes query ALL selected surfaces. In particular the reverse pass is
    not restricted to the first hit's mesh, matching TacMap's original behavior.
    A missing first or reverse hit produces zero. Raw 6–15 mm values remain raw.
    """
    import torch
    import warp as wp
    from isaaclab.utils.warp import raycast_dynamic_meshes

    batch = starts.shape[0]
    if not entries:
        return torch.zeros(starts.shape[:-1], dtype=starts.dtype, device=starts.device)
    mesh_ids = wp.array([[e['mesh'].id for e in entries]] * batch, dtype=wp.uint64,
                        device=str(starts.device))
    positions = torch.as_tensor(positions, dtype=torch.float32, device=starts.device)[None].expand(batch, -1, -1)
    orientations = torch.as_tensor(orientations, dtype=torch.float32, device=starts.device)[None].expand(batch, -1, -1)
    options = dict(mesh_ids_wp=mesh_ids, mesh_positions_w=positions, mesh_orientations_w=orientations,
                   return_distance=True, return_normal=False)
    _, depth, _, _, _ = raycast_dynamic_meshes(starts, directions, max_dist=.015, **options)
    reverse_starts = starts + directions * (depth.clamp_min(0) - .0001).unsqueeze(-1)
    _, reverse_depth, _, _, _ = raycast_dynamic_meshes(reverse_starts, -directions, max_dist=.5, **options)
    return torch.where(torch.isfinite(depth) & torch.isfinite(reverse_depth), depth,
                       torch.zeros_like(depth)) * 1000
