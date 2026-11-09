#!/usr/bin/env python3
"""Write decimated copies of the v2 STLs to ./meshes (MuJoCo rejects STLs over 200k faces).

Only needed when the source meshes change. Requires: pip install numpy fast-simplification
"""
from pathlib import Path

import fast_simplification
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "meshes" / "v2"
DST = HERE / "meshes"
MAX_FACES = 40_000
STL_DTYPE = np.dtype([("normal", "<3f4"), ("verts", "<9f4"), ("attr", "<u2")])


def read_stl(path):
    data = np.fromfile(path, dtype=STL_DTYPE, offset=84)
    corners = data["verts"].reshape(-1, 3)
    # STL stores every triangle separately; weld shared corners so the mesh is connected.
    points, faces = np.unique(corners, axis=0, return_inverse=True)
    return points.astype(np.float64), faces.reshape(-1, 3)


def write_stl(path, points, faces):
    tris = points[faces]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
    data = np.zeros(len(faces), dtype=STL_DTYPE)
    data["normal"] = normals
    data["verts"] = tris.reshape(-1, 9)
    with open(path, "wb") as f:
        f.write(b"\0" * 80)
        np.array([len(faces)], dtype="<u4").tofile(f)
        data.tofile(f)


def main():
    DST.mkdir(exist_ok=True)
    for src in sorted(SRC.glob("*.stl")):
        points, faces = read_stl(src)
        if len(faces) > MAX_FACES:
            new_points, new_faces = fast_simplification.simplify(
                points, faces, target_reduction=1 - MAX_FACES / len(faces), agg=5
            )
        else:
            new_points, new_faces = points, faces
        write_stl(DST / src.name, new_points, new_faces)
        drift = np.abs(
            np.r_[new_points.min(0) - points.min(0), new_points.max(0) - points.max(0)]
        ).max()
        print(f"{src.name:18s} {len(faces):7d} -> {len(new_faces):6d} faces, bbox drift {drift:.3f} mm")


if __name__ == "__main__":
    main()
