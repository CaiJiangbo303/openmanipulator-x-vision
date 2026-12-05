import numpy as np
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation
from manipulator_grasp.kinematics import Arm

tree = ET.parse("peer/config/robot/robot.urdf")

joints = {
    j.find("child").get("link"): j
    for j in tree.findall("joint")
}

arm = Arm(tcp_offset=(0.0207, 0.0, 0.0))

def transform(xyz, rotation):
    T = np.eye(4)
    T[:3, :3] = rotation
    T[:3, 3] = xyz
    return T

def urdf_fk(q):
    values = dict(zip(
        ["joint1", "joint2", "joint3", "joint4"], q
    ))

    chain = []
    link = "end_effector_link"

    while link in joints:
        joint = joints[link]
        chain.append(joint)
        link = joint.find("parent").get("link")

    assert link == "world", link

    T = np.eye(4)

    for j in reversed(chain):
        origin = j.find("origin")

        xyz = [0., 0., 0.]
        rpy = [0., 0., 0.]

        if origin is not None:
            xyz = np.fromstring(
                origin.get("xyz", "0 0 0"), sep=" "
            )
            rpy = np.fromstring(
                origin.get("rpy", "0 0 0"), sep=" "
            )

        T = T @ transform(
            xyz,
            Rotation.from_euler("xyz", rpy).as_matrix()
        )

        if j.get("type") == "revolute":
            axis = np.fromstring(
                j.find("axis").get("xyz"), sep=" "
            )

            T = T @ transform(
                [0, 0, 0],
                Rotation.from_rotvec(
                    axis * values[j.get("name")]
                ).as_matrix()
            )

    T = T @ transform(
        [0.0207, 0, 0], np.eye(3)
    )

    return T

home = np.array([
    0.05215535,
    -0.8145438,
    0.84982536,
    -0.03681554
])

rng = np.random.default_rng(20261204)
samples = [home]

for _ in range(100):
    samples.append(
        home + rng.uniform(-0.15, 0.15, 4)
    )

errors = []

for q in samples:
    a = arm.fk(q)[:3, 3]
    b = urdf_fk(q)[:3, 3]

    errors.append(np.linalg.norm(a-b)*1000)

print("===== HOME FK =====")
print("V1 IK TCP:", arm.fk(home)[:3, 3])
print("Peer URDF TCP:", urdf_fk(home)[:3, 3])

print("===== FK COMPARISON =====")
print("Samples:", len(errors))
print("Mean error mm:", np.mean(errors))
print("RMS error mm:", np.sqrt(np.mean(np.square(errors))))
print("Max error mm:", np.max(errors))

if max(errors) <= 1.0:
    print("FK CONSISTENCY PASS")
else:
    print("FK CONSISTENCY NEEDS REVIEW")
