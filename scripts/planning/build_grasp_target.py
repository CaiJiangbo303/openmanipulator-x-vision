import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

target = json.loads(
    (ROOT/"targets/target.json").read_text()
)

output = ROOT/"targets/grasp_target.json"
output.unlink(missing_ok=True)

data = np.load(
    ROOT/"targets/rgbd_snapshot.npz"
)

depth = data["depth"]
mask = data["mask"]
K = data["K"]
D = data["D"]
R = data["R"]
T = data["T"]

valid = (
    np.isfinite(depth) &
    (depth > 0.10) &
    (depth < 1.5)
)

v, u = np.where(valid)
z = depth[v, u]

pixels = np.column_stack(
    [u, v]
).astype(np.float64)

rays = cv2.undistortPoints(
    pixels.reshape(-1,1,2),
    K, D if D.size else None
).reshape(-1,2)

camera = np.column_stack([
    rays[:,0]*z,
    rays[:,1]*z,
    z
])

world = camera @ R.T + T

reference = np.asarray(
    target["world_xyz_m"]
)

rng = np.random.default_rng(42)

def fit_plane(points):

    assert len(points) >= 100

    sample = points[
        rng.choice(
            len(points),
            min(len(points), 5000),
            replace=False
        )
    ]

    A = np.column_stack([
        sample[:,0],
        sample[:,1],
        np.ones(len(sample))
    ])

    best = None
    best_count = 0

    for _ in range(180):

        ids = rng.choice(
            len(sample), 3, replace=False
        )

        try:
            coeff = np.linalg.solve(
                A[ids], sample[ids,2]
            )
        except np.linalg.LinAlgError:
            continue

        if np.linalg.norm(coeff[:2]) > 0.35:
            continue

        error = np.abs(
            A @ coeff - sample[:,2]
        )

        count = np.count_nonzero(
            error < 0.003
        )

        if count > best_count:
            best = coeff
            best_count = count

    assert best is not None, "PLANE NOT FOUND"

    A = np.column_stack([
        points[:,0],
        points[:,1],
        np.ones(len(points))
    ])

    inliers = np.abs(
        A @ best-points[:,2]
    ) < 0.003

    assert inliers.sum() >= 100

    coeff = np.linalg.lstsq(
        A[inliers],
        points[inliers,2],
        rcond=None
    )[0]

    rmse = np.sqrt(np.mean(
        (
            A[inliers] @ coeff
            - points[inliers,2]
        )**2
    ))

    return coeff, points[inliers], rmse


print("===== FROZEN RGB-D GEOMETRY =====")

# Fit the upper surface.
interior = cv2.erode(
    mask, np.ones((5,5), np.uint8)
)

top_points = world[
    (interior[v,u] > 0) &
    (np.linalg.norm(
        world-reference, axis=1
    ) < 0.05)
]

top_plane, top_inliers, top_rmse = (
    fit_plane(top_points)
)

top = np.median(top_inliers, axis=0)

top[2] = (
    top_plane[0]*top[0]
    + top_plane[1]*top[1]
    + top_plane[2]
)

# Fit the support surface from the same snapshot.
radius = np.linalg.norm(
    world[:,:2]-top[:2], axis=1
)

support_points = world[
    (mask[v,u] == 0) &
    (radius > 0.035) &
    (radius < 0.13) &
    (world[:,2] < top[2]-0.025) &
    (world[:,2] > top[2]-0.15)
]

plane, support_inliers, rmse = (
    fit_plane(support_points)
)

a, b, c = plane

normal = np.array([-a,-b,1.0])
normal /= np.linalg.norm(normal)

height = (
    top[2]-a*top[0]-b*top[1]-c
) / np.sqrt(1+a*a+b*b)

assert 0.025 < height < 0.12, (
    "INVALID OBJECT HEIGHT"
)

# Object center, assuming a cuboid resting on the plane.
center = top-normal*height/2

rect = cv2.minAreaRect(
    top_inliers[:,:2].astype(np.float32)
)

size_mm = np.array(rect[1])*1000

print("TOP CENTER MM =", top*1000)
print("SUPPORT PLANE =", plane)
print("SUPPORT INLIERS =", len(support_inliers))
print("SUPPORT RMSE MM =", rmse*1000)
print("TOP RMSE MM =", top_rmse*1000)
print("OBJECT HEIGHT MM =", height*1000)
print("OBSERVED TOP SIZE MM =", size_mm)
print("OBJECT CENTER MM =", center*1000)

# Initial side-grasp candidate.
grasp = center.copy()

direction = grasp[:2].copy()
direction /= np.linalg.norm(direction)

pregrasp = grasp.copy()
pregrasp[:2] -= direction*0.020

result = {
    "object": "blue block",
    "frame_id": "world",
    "source_timestamp": target["timestamp"],
    "top_center_m": top.tolist(),
    "object_center_m": center.tolist(),
    "object_height_m": float(height),
    "observed_top_size_mm": size_mm.tolist(),
    "support_plane": plane.tolist(),
    "support_normal": normal.tolist(),
    "support_rmse_mm": float(rmse*1000),
    "grasp_xyz_m": grasp.tolist(),
    "pregrasp_xyz_m": pregrasp.tolist(),
    "approach_distance_m": 0.020,
    "object_width_mm": 40.0,
    "frozen": True,
    "execution_authorized": False
}

output.write_text(
    json.dumps(result, indent=2)
)

print("\n===== MOVEIT GRASP TARGET =====")
print("PREGRASP MM =", pregrasp*1000)
print("GRASP MM =", grasp*1000)
print("TARGET FILE =", output)
print("GRASP TARGET GENERATION = PASS")
print("NEW CAMERA FRAMES USED = 0")
print("MOTION REQUESTS = 0")
