"""Compare the drink silhouettes used by a Panda scene's renderer and contacts.

Example from the Panda directory
    python3 drink_geometry/measure_profiles.py supermarket_panda.xml candidate.xml --json /tmp/profiles.json

All lengths in mm. For each z plane in the body frame intersect the actual
triangles with that plane, then take the outermost support along each normal.
The inner surface of a recessed can bottom does not count as the external
wall. No recentering or radius fitting. Empty collision planes count as gaps
and are excluded from finite support errors. A single plane at a sloping
end or nearly empty hull seam can have a large error. The separate pad
metrics use the finite rectangular finger face and exact mesh clipping,
independent of axial sampling. All metrics are geometric, before deformation.
"""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "disable")
import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo_all6_panda_upright import DRINK_GEOM, DRINK_INSET, DRINK_SPECS


def mesh(model, gid, contact):
    """MuJoCo's compiled vertices include mesh scaling and inertia-frame changes."""
    if model.geom_type[gid] != mj.mjtGeom.mjGEOM_MESH:
        raise ValueError(f"Drink geom {gid} is not a mesh")
    mid = model.geom_dataid[gid]
    v0, f0 = model.mesh_vertadr[mid], model.mesh_faceadr[mid]
    verts = model.mesh_vert[v0:v0 + model.mesh_vertnum[mid]].astype(np.float64)
    rot = np.empty(9)
    mj.mju_quat2Mat(rot, model.geom_quat[gid])
    verts = 1000 * (verts @ rot.reshape(3, 3).T + model.geom_pos[gid])
    if contact:
        # Select the actual hull vertices, including any compiler simplification.
        start = model.mesh_graphadr[mid]
        if start >= 0:
            graph = model.mesh_graph[start:]
            n = int(graph[0])
            verts = verts[graph[2 + n:2 + 2*n]]
        faces = ConvexHull(verts).simplices
    else:
        faces = model.mesh_face[f0:f0 + model.mesh_facenum[mid]]
    return verts, faces


def supports(parts, z, directions):
    """External section support of the union, without bridging separate z slices."""
    result = np.full((len(z), len(directions)), np.nan)
    for vertices, faces in parts:
        edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        a, b = vertices[edges].transpose(1, 0, 2)
        dz = b[:, 2] - a[:, 2]
        # Horizontal edges at a ring have the same extremal points as their
        # adjoining sloped or vertical edges. Include both endpoints in z.
        lo = np.searchsorted(z, np.minimum(a[:, 2], b[:, 2]))
        hi = np.searchsorted(z, np.maximum(a[:, 2], b[:, 2]), side="right")
        counts = np.where(np.abs(dz) > 1e-12, hi-lo, 0)
        idx = np.repeat(np.arange(len(a)), counts)
        if not len(idx):
            continue
        plane = np.arange(len(idx)) + np.repeat(lo - counts.cumsum() + counts, counts)
        alpha = (z[plane] - a[idx, 2]) / dz[idx]
        xy = a[idx, :2] + alpha[:, None] * (b[idx, :2] - a[idx, :2])
        order = np.argsort(plane, kind="stable")
        plane, xy = plane[order], xy[order]
        first = np.r_[0, np.flatnonzero(np.diff(plane))+1]
        for i, j in zip(first, np.r_[first[1:], len(plane)]):
            h = (xy[i:j] @ directions.T).max(axis=0)
            result[plane[i]] = np.fmax(result[plane[i]], h)
    return result


def band_edges(parts, low, high):
    """Project triangles clipped to an axial slab, retaining the new cut edges."""
    edges = []
    for vertices, faces in parts:
        heights = vertices[faces, 2]
        mask = (heights.max(axis=1) >= low) & (heights.min(axis=1) <= high)
        for triangle in vertices[faces[mask]]:
            polygon = triangle
            for limit, sign in ((low, 1), (high, -1)):
                clipped = []
                previous = polygon[-1]
                for point in polygon:
                    inside = sign * (point[2] - limit) >= 0
                    if inside != (sign * (previous[2] - limit) >= 0):
                        f = (limit - previous[2]) / (point[2] - previous[2])
                        clipped.append(previous + f * (point - previous))
                    if inside:
                        clipped.append(point)
                    previous = point
                polygon = clipped
            edges.extend(zip(polygon, polygon[1:] + polygon[:1]))
    if not edges:
        raise ValueError("Empty grip band")
    return np.array(edges)[:, :, :2]


def pad_support(parts, normals, grasp, half_axis, half_lateral, offset):
    """First contact from each side along a sampled closing direction.

    The projected edge extrema in the pad strip occur at vertices or at
    crossings of the two lateral borders. Pair each direction with the
    opposing face in the same strip, including for an off-centre grasp.
    """
    edges = band_edges(parts, grasp-half_axis, grasp+half_axis)
    low, high = offset - half_lateral, offset + half_lateral
    result = np.empty((len(normals), 2))
    for i, normal in enumerate(normals):
        tangent = (-normal[1], normal[0])
        a, b = (edges @ tangent).T
        u, v = (edges @ normal).T
        candidates = [u[(a >= low) & (a <= high)]]
        for boundary in (low, high):
            crossing = (a < boundary) != (b < boundary)
            t = (boundary - a[crossing]) / (b[crossing] - a[crossing])
            candidates.append(u[crossing] + t * (v[crossing] - u[crossing]))
        h = np.concatenate(candidates)
        result[i] = h.max(), -h.min()
    return result


def pad_stats(vis, col, normals, grasp, half_axis, half_lateral, offset):
    """Nominal standing or horizontal grasp. No contact margins or dynamics."""
    args = (normals, grasp, half_axis, half_lateral, offset)
    ref, actual = pad_support(vis, *args), pad_support(col, *args)
    d = actual - ref
    width = d.sum(axis=1)
    return dict(half_axis_mm=half_axis, half_lateral_mm=half_lateral,
                lateral_offset_mm=offset,
                visual_width_range_mm=[ref.sum(axis=1).min(), ref.sum(axis=1).max()],
                collision_width_range_mm=[actual.sum(axis=1).min(), actual.sum(axis=1).max()],
                median_mm=np.median(abs(d)), p95_mm=np.percentile(abs(d), 95),
                max_mm=abs(d).max(), max_under_mm=max(0., -d.min()), max_over_mm=max(0., d.max()),
                width_p95_mm=np.percentile(abs(width), 95), width_max_mm=abs(width).max())


def intervals(parts):
    return sorted((v[:, 2].min(), v[:, 2].max()) for v, _ in parts)


def coverage(parts, lo, hi):
    # Exact axial gaps, independent of the z sampling used for the silhouettes.
    spans = intervals(parts)
    gaps, cursor, overlap = [], lo, 0.
    for lower, upper in spans:
        if upper <= lo or lower >= hi:
            continue
        lower, upper = max(lower, lo), min(upper, hi)
        if lower - cursor > 1e-4:
            gaps.append([cursor, lower])
        overlap += max(0., min(cursor, upper)-lower)
        cursor = max(cursor, upper)
    if hi-cursor > 1e-4:
        gaps.append([cursor, hi])
    return dict(count=len(spans), range_mm=[spans[0][0], max(b for a,b in spans)],
                gaps_mm=gaps, gap_total_mm=sum(b-a for a,b in gaps),
                gap_max_mm=max((b-a for a,b in gaps), default=0.), overlap_total_mm=overlap)


def stats(z, delta):
    usable = np.isfinite(delta).all(axis=1)
    values = dict(planes=len(z), shared_planes=int(usable.sum()))
    if not usable.any():
        return values
    d = delta[usable]
    half = d.shape[1]//2
    width = d[:, :half] + d[:, half:]
    i, j = np.unravel_index(np.argmax(np.abs(d)), d.shape)
    values.update(median_mm=np.median(abs(d)), p95_mm=np.percentile(abs(d), 95),
                  max_mm=np.abs(d).max(), worst_z_mm=z[usable][i],
                  worst_normal_deg=360*j/d.shape[1], signed_mean_mm=d.mean(),
                  max_under_mm=max(0., -d.min()), max_over_mm=max(0., d.max()),
                  under_0p5mm_pct=100*np.mean(d < -.5), over_0p5mm_pct=100*np.mean(d > .5),
                  width_p95_mm=np.percentile(abs(width), 95), width_max_mm=abs(width).max())
    return values


def evaluate(model, name, step, normals):
    vis, col = [], []
    for gid in np.flatnonzero(model.geom_bodyid == model.body(name).id):
        if model.geom_contype[gid] or model.geom_conaffinity[gid]:
            col.append(mesh(model, gid, True))
        elif model.geom_rgba[gid, 3] > 0:
            vis.append(mesh(model, gid, False))
    if not col or not vis:
        raise ValueError(f"{name} is missing collision or visual meshes")
    lo, hi = min(a for a,b in intervals(vis)), max(b for a,b in intervals(vis))
    z = np.arange(lo + .5*step, hi, step)
    ref = supports(vis, z, normals)
    actual = supports(col, z, normals)
    if np.isnan(ref).any():
        raise ValueError(f"Visual model {name} has empty sections, inspect the mesh")
    delta = actual-ref
    core = (z >= lo+2) & (z <= hi-2)
    grasp = (DRINK_GEOM[name][1]-DRINK_INSET[name])*1000
    lateral, _, pad = model.geom("left_finger_pad").size*1000
    region = (z >= grasp-pad) & (z <= grasp+pad)
    return dict(visual=coverage(vis, lo, hi), collision=coverage(col, lo, hi),
                full=stats(z, delta), side_excluding_2mm_ends=stats(z[core], delta[core]),
                grasp_center_mm=grasp, pad_half_height_mm=pad, grasp=stats(z[region], delta[region]),
                grasp_gap_mm=coverage(col, grasp-pad, grasp+pad)["gap_total_mm"],
                pad_standing=pad_stats(vis, col, normals, grasp, pad, lateral, 0.),
                # In the collector TCP X aligns with the lying drink's axis.
                # Nominal target is 1 mm below the centre, before the table clamp.
                pad_lying=pad_stats(vis, col, normals, grasp, lateral, pad, -1.))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scenes", nargs="+", type=Path)
    p.add_argument("--step-mm", default=.2, type=float)
    p.add_argument("--angles", default=72, type=int)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    if args.angles < 4 or args.angles%2 or not (0 < args.step_mm <= 1):
        p.error("Use an even angle count >= 4 and a step in (0, 1] mm")
    theta = np.arange(args.angles)*2*np.pi/args.angles
    normals = np.column_stack((np.cos(theta), np.sin(theta)))
    results = dict(mujoco=mj.__version__, step_mm=args.step_mm, directions=args.angles, scenes=[])
    for scene in args.scenes:
        model = mj.MjModel.from_xml_path(str(scene.resolve()))
        metrics = {name:evaluate(model, name, args.step_mm, normals) for name,*_ in DRINK_SPECS}
        results["scenes"].append(dict(path=str(scene), metrics=metrics))
        print(scene)
        print("body             hulls  gap_mm   med_mm   p95_mm   max_mm  grip_p95  grip_max  gap_grip  pad_up95 pad_lie95")
        for name, item in metrics.items():
            c, a, g = item["collision"], item["full"], item["grasp"]
            print(f'{name:16} {c["count"]:4d} {c["gap_total_mm"]:8.3f} '
                  f'{a["median_mm"]:8.3f} {a["p95_mm"]:8.3f} {a["max_mm"]:8.3f} '
                  f'{g.get("p95_mm", np.nan):9.3f} {g.get("max_mm", np.nan):9.3f} '
                  f'{item["grasp_gap_mm"]:9.3f} {item["pad_standing"]["p95_mm"]:9.3f} '
                  f'{item["pad_lying"]["p95_mm"]:9.3f}')
    if args.json:
        args.json.write_text(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2,
                                        default=lambda x:x.item())+"\n")


if __name__ == "__main__":
    main()
