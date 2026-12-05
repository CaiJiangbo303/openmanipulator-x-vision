import time
import numpy as np

from dynamic_task.grasp_reference import (
    GraspReference, v1
)


class GraspReferenceV2(GraspReference):

    def __init__(self):

        super().__init__()

        self.last_report = 0.
        self.last_ok = False

    def seeds(self,xyz,pitch):

        # Peer FINAL analytical kinematics.
        x,y,z = xyz

        radial = np.hypot(x-.012,y)

        q1 = -np.arctan2(y,x-.012)

        l1 = np.hypot(.024,.128)
        l2 = .124

        alpha = np.arctan2(.128,.024)

        wx = radial-.126*np.cos(pitch)
        wz = -z-.0765+.126*np.sin(pitch)

        d = (
            wx*wx+wz*wz-l1*l1-l2*l2
        )/(2*l1*l2)

        if abs(d)>1.:
            return []

        solutions = []

        for delta in (
            np.arccos(d),
            -np.arccos(d)
        ):

            first = (
                np.arctan2(wz,wx)
                -np.arctan2(
                    l2*np.sin(delta),
                    l1+l2*np.cos(delta)
                )
            )

            q2 = alpha-first
            q3 = -alpha-delta
            q4 = pitch-q2-q3

            q = np.array([q1,q2,q3,q4])

            if (
                np.all(
                    q>=np.asarray(v1.LOW)+v1.IK_MARGIN
                )
                and np.all(
                    q<=np.asarray(v1.HIGH)-v1.IK_MARGIN
                )
            ):
                solutions.append(q)

        return solutions

    def solve(self,geometry,q):

        self.last_ok = False

        pre = np.asarray(
            geometry["pregrasp_xyz_m"]
        )

        grasp = np.asarray(
            geometry["grasp_xyz_m"]
        )

        pitches = (
            [self.pitch]
            if self.pitch is not None
            else np.deg2rad(
                np.arange(-20.,20.01,.5)
            )
        )

        candidates = []

        stats = {
            "IK_PAIR":0,
            "FK_PAIR":0,
            "WORKSPACE_PAIR":0,
            "BRANCH_PAIR":0
        }

        for pitch in pitches:

            for p in self.seeds(pre,pitch):

                for g in self.seeds(grasp,pitch):

                    stats["IK_PAIR"] += 1

                    if (
                        np.linalg.norm(
                            self.arm.fk(p)[:3,3]-pre
                        )>.002
                        or np.linalg.norm(
                            self.arm.fk(g)[:3,3]-grasp
                        )>.002
                    ):
                        continue

                    stats["FK_PAIR"] += 1

                    if not (
                        self.inside(p)
                        and self.inside(g)
                    ):
                        continue

                    stats["WORKSPACE_PAIR"] += 1

                    if np.max(np.abs(g-p))>.4:
                        continue

                    stats["BRANCH_PAIR"] += 1

                    cost = (
                        np.linalg.norm(p-q)
                        +.2*np.linalg.norm(g-p)
                    )

                    candidates.append(
                        (cost,pitch,p,g)
                    )

        now = time.monotonic()

        report = now-self.last_report>=1.

        if report:

            self.last_report = now

            print(
                "LIVE GRASP MM =",
                np.round(grasp*1000,2),
                "IK STATS =",stats,
                flush=True
            )

        if not candidates:
            return None

        _,pitch,p,g = min(
            candidates,key=lambda x:x[0]
        )

        self.pitch = pitch
        self.last_ok = True

        if report:

            print(
                "PEER IK = PASS",
                "PITCH DEG =",
                round(np.rad2deg(pitch),2),
                "PHYSICAL TCP MM =",
                np.round(
                    self.physical.fk(g)[:3,3]*1000,2
                ),
                flush=True
            )

        return {
            "pitch":pitch,
            "pregrasp_q":p,
            "grasp_q":g,
            "pregrasp_tcp":
                self.physical.fk(p)[:3,3],
            "grasp_tcp":
                self.physical.fk(g)[:3,3]
        }
