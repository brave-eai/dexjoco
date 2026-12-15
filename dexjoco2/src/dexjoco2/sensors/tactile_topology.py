"""Diagnose the surfaces actually grouped into each tactile query mesh."""
import numpy as np


def inspect_group_topology(merged, parts, paths, group):
    """Inspect welded copies only; never repair or replace query geometry.

    Zero-area triangles are excluded only from the diagnostic copy. In
    particular, do not fill holes, remove duplicate nonzero faces or fix winding:
    those operations can hide real interval-pairing problems or change cavities.
    """
    import trimesh

    def diagnostic_copy(mesh):
        copy = trimesh.Trimesh(mesh.vertices.copy(), mesh.faces.copy(), process=True)
        originally_closed = is_closed(copy)
        zero_area = copy.area_faces == 0
        copy.update_faces(~zero_area)
        copy.remove_unreferenced_vertices()
        return copy, int(zero_area.sum()), originally_closed

    def is_closed(mesh):
        return bool(len(mesh.faces) and mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0)

    # A sum of independently closed, outward surfaces still defines containment.
    # Welding touching solids can create nonmanifold edges (or collapse a tiny
    # face) in the diagnostic copy that do not exist in the original query mesh.
    inspected_parts = [diagnostic_copy(part) for part in parts]
    for path, (part, _, _) in zip(paths, inspected_parts):
        if not len(part.faces):
            raise ValueError(f'Tactile target has no nonzero-area triangles: {path}')
    # Removing a collinear triangle can expose a topological T-junction without
    # opening the geometric surface. Accept closure before or after exclusion.
    parts_closed = all(originally_closed or is_closed(part)
                       for part, _, originally_closed in inspected_parts)
    zero_count = sum(count for _, count, _ in inspected_parts)
    checked, welded_zero_count, originally_closed = diagnostic_copy(merged)
    if not len(checked.faces):
        raise ValueError(f'Tactile target group has no nonzero-area triangles: {group}; targets={paths}')

    counts = np.bincount(checked.edges_unique_inverse)
    boundary = int(np.count_nonzero(counts == 1))
    nonmanifold = int(np.count_nonzero(counts > 2))
    consistent = bool(checked.is_winding_consistent)
    closed = originally_closed or is_closed(checked)
    if closed or parts_closed:
        if zero_count:
            classification = 'degenerate_triangles_only'
        elif not parts_closed:
            classification = 'closed_after_grouping'
        else:
            classification = 'closed'
    elif boundary:
        classification = 'open_surface'
    elif nonmanifold:
        classification = 'nonmanifold_surface'
    else:
        classification = 'misoriented_surface'

    return dict(group=group, paths=list(paths), classification=classification,
                triangles=len(merged.faces), zero_area_triangles=zero_count,
                welded_zero_area_triangles=welded_zero_count,
                boundary_edges=boundary, nonmanifold_edges=nonmanifold,
                winding_consistent=consistent, group_closed=closed, all_parts_closed=parts_closed)


def topology_warning(report):
    """Reserve runtime warnings for unresolved group-level interval-pairing risks."""
    if report['group_closed'] or report['all_parts_closed']:
        return None
    return (f'Tactile interval pairing is not reliable for grouped target: {report["group"]}; '
            f'classification={report["classification"]}, boundary_edges={report["boundary_edges"]}, '
            f'nonmanifold_edges={report["nonmanifold_edges"]}, '
            f'winding_consistent={report["winding_consistent"]}, '
            f'zero_area_triangles={report["zero_area_triangles"]}, targets={len(report["paths"])}; '
            'see metadata.tactile.topology_report for target paths')
