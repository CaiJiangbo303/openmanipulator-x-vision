import numpy as np

from dynamic_task.controller_v3 import v1


class GraspReference:

    def __init__(self):

        # Peer MoveIt end_effector_link.
        self.arm = v1.Arm(
            tcp_offset=(0.,0.,0.)
        )

        # Original V2.1 physical fingertip TCP.
        self.physical = v1.Arm(
            tcp_offset=v1.TCP_OFFSET
        )

        self.pitch = None

        self.lower = np.array([
            v1.SAFE_X[0],
            v1.SAFE_Y[0],
            v1.SAFE_Z[0]
        ])

        self.upper = np.array([
            v1.SAFE_X[1],
            v1.SAFE_Y[1],
            v1.SAFE_Z[1]
        ])

    def inside(self,q):

        tcp = self.physical.fk(q)[:3,3]

        return (
            np.all(tcp >= self.lower+.005)
            and np.all(tcp <= self.upper-.005)
        )

    def solve(self,geometry,q):

        pre = np.asarray(
            geometry["pregrasp_xyz_m"]
        )

        grasp = np.asarray(
            geometry["grasp_xyz_m"]
        )

        candidates = []

        current_pitch = float(
            np.sum(q[1:])
        )

        pitches = (
            [self.pitch]
            if self.pitch is not None
            else [current_pitch] + list(
                np.deg2rad(
                    [0,5,-5,10,-10,15,-15,20,-20]
                )
            )
        )

        for pitch in pitches:

            psol = self.arm.ik(
                pre,pitch,
                margin=v1.IK_MARGIN
            )

            gsol = self.arm.ik(
                grasp,pitch,
                margin=v1.IK_MARGIN
            )

            for p in psol:

                p = np.asarray(p,dtype=float)

                if not self.inside(p):
                    continue

                if np.linalg.norm(
                    self.arm.fk(p)[:3,3]-pre
                )>.002:
                    continue

                for g in gsol:

                    g = np.asarray(g,dtype=float)

                    if not self.inside(g):
                        continue

                    if np.linalg.norm(
                        self.arm.fk(g)[:3,3]-grasp
                    )>.002:
                        continue

                    if np.max(
                        np.abs(g-p)
                    )>.4:
                        continue

                    cost = (
                        np.linalg.norm(p-q)
                        + .2*np.linalg.norm(g-p)
                    )

                    candidates.append(
                        (cost,pitch,p,g)
                    )

        if not candidates:
            return None

        _,pitch,p,g = min(
            candidates,key=lambda x:x[0]
        )

        self.pitch = pitch

        return {
            "pitch":pitch,
            "pregrasp_q":p,
            "grasp_q":g,
            "pregrasp_tcp":
                self.physical.fk(p)[:3,3],
            "grasp_tcp":
                self.physical.fk(g)[:3,3]
        }
