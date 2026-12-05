"""Mathematical verification of Q1 leg FK / Jacobians / E0 formula against MuJoCo (CPU only).

Checks: joint ordering, FK vs MuJoCo geom positions, analytic J vs MuJoCo mj_jac, analytic J vs
finite differences, left/right mirror symmetry, body/world frame transform, static zero velocity,
and analytic no-slip velocity consistency of the E0 formula with a random floating-base twist.

Run:
  PYTHONPATH=<worktree>/q1_supermimic/src <venv-python> env_runtime/scripts/state_est/test_kinematics.py
"""
from __future__ import annotations

import json
import sys

import mujoco
import numpy as np
import torch

from q1_supermimic.assets.q1_asset import Q1_CANONICAL_JOINT_NAMES, Q1_URDF_PATH, build_q1_mjspec
from q1_supermimic.state_estimation.contact import ContactCfg
from q1_supermimic.state_estimation.e0_kinematic import E0Cfg, E0KinematicEstimator
from q1_supermimic.state_estimation.q1_kinematics import Q1LegKinematics

rng = np.random.default_rng(0)
torch.set_default_dtype(torch.float64)


def quat_to_R(q):  # wxyz
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def main() -> int:
    spec = build_q1_mjspec(Q1_URDF_PATH, include_visuals=False)
    m = spec.compile()
    d = mujoco.MjData(m)
    kin = Q1LegKinematics(Q1_URDF_PATH)
    res: dict[str, object] = {}

    # 1. joint ordering
    jnames = [m.joint(i).name for i in range(m.njnt) if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE]
    res["joint_order_matches_canonical"] = tuple(jnames) == tuple(Q1_CANONICAL_JOINT_NAMES)
    qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in Q1_CANONICAL_JOINT_NAMES])
    vadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in Q1_CANONICAL_JOINT_NAMES])
    lo = np.array([m.jnt_range[m.joint(n).id][0] for n in Q1_CANONICAL_JOINT_NAMES])
    hi = np.array([m.jnt_range[m.joint(n).id][1] for n in Q1_CANONICAL_JOINT_NAMES])

    fk_err, jac_err, fd_err, noslip_err, frame_err = [], [], [], [], []
    for trial in range(200):
        q = lo + (hi - lo) * rng.uniform(0.1, 0.9, size=22)
        quat = rng.normal(size=4); quat /= np.linalg.norm(quat)
        if quat[0] < 0:
            quat = -quat
        pos = rng.normal(size=3) * 0.5
        d.qpos[:3] = pos; d.qpos[3:7] = quat; d.qpos[qadr] = q
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        R = quat_to_R(quat)
        qt = torch.tensor(q)
        for side in ("left", "right"):
            centers = kin.feet[side].sphere_centers
            P, J, _, _ = kin.foot_points(qt, side, centers)
            body = m.body(f"{side}_ankle_roll_link").id
            gids = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
            mj_pts = np.array([d.geom_xpos[g] for g in gids])
            ours_w = pos + (R @ P.numpy().T).T
            # match each mujoco sphere to nearest of ours (geom order may differ)
            dmat = np.linalg.norm(mj_pts[:, None] - ours_w[None], axis=-1)
            fk_err.append(dmat.min(1).max())
            leg_dofs = vadr[0:6] if side == "left" else vadr[6:12]
            for k in range(4):
                jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
                mujoco.mj_jac(m, d, jacp, jacr, ours_w[k], body)
                jac_err.append(np.abs(jacp[:, leg_dofs] - R @ J[k].numpy()).max())
            # finite differences of our FK
            eps = 1e-6
            sl = slice(0, 6) if side == "left" else slice(6, 12)
            Jfd = np.zeros((4, 3, 6))
            for i in range(6):
                dqv = np.zeros(22); dqv[sl.start + i] = eps
                Pp, _, _, _ = kin.foot_points(torch.tensor(q + dqv), side, centers)
                Pm, _, _, _ = kin.foot_points(torch.tensor(q - dqv), side, centers)
                Jfd[:, :, i] = (Pp - Pm).numpy() / (2 * eps)
            fd_err.append(np.abs(Jfd - J.numpy()).max())

        # 6. no-slip consistency with random floating-base twist (MuJoCo full Jacobian)
        w_b = rng.normal(size=3) * 1.0
        dq = rng.normal(size=22) * 2.0
        side = "left" if trial % 2 == 0 else "right"
        body = m.body(f"{side}_ankle_roll_link").id
        c = kin.feet[side].sole_center
        Pc, _, _, _ = kin.foot_points(qt, side, c.unsqueeze(0))
        pw = pos + R @ Pc[0].numpy()
        jacp = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jacp, None, pw, body)
        qvel = np.zeros(m.nv); qvel[3:6] = w_b; qvel[vadr] = dq
        v_lin_w = -(jacp @ qvel)          # freejoint linear dofs have identity Jacobian
        qvel[0:3] = v_lin_w
        frame_err.append(np.abs(jacp @ qvel).max())  # point velocity must be ~0
        v_true_b = R.T @ v_lin_w
        # E0 single-foot estimate with that foot's sole centre
        _, J1, _, _ = kin.foot_points(qt, side, c.unsqueeze(0))
        sl = slice(0, 6) if side == "left" else slice(6, 12)
        v_e0 = -(J1[0].numpy() @ dq[sl] + np.cross(w_b, Pc[0].numpy()))
        noslip_err.append(np.abs(v_e0 - v_true_b).max())

    res["fk_max_err_m"] = float(max(fk_err))
    res["jac_vs_mujoco_max_err"] = float(max(jac_err))
    res["jac_vs_fd_max_err"] = float(max(fd_err))
    res["noslip_point_vel_residual"] = float(max(frame_err))
    res["e0_noslip_body_vel_max_err_mps"] = float(max(noslip_err))

    # 5. mirror symmetry (URDF itself is slightly asymmetric: hip y 0.067658 vs 0.067094 etc.)
    mirror = np.array([1, -1, -1, 1, 1, -1], dtype=float)
    sym = []
    for _ in range(200):
        ql = np.zeros(22)
        ql[0:6] = lo[0:6] + (hi[0:6] - lo[0:6]) * rng.uniform(0.2, 0.8, 6)
        ql[6:12] = ql[0:6] * mirror
        if np.any(ql[6:12] < lo[6:12]) or np.any(ql[6:12] > hi[6:12]):
            continue
        qt = torch.tensor(ql)
        Pl, _, _, _ = kin.foot_points(qt, "left", kin.feet["left"].sole_center.unsqueeze(0))
        Pr, _, _, _ = kin.foot_points(qt, "right", kin.feet["right"].sole_center.unsqueeze(0))
        pr = Pr[0].numpy().copy(); pr[1] = -pr[1]
        sym.append(np.abs(Pl[0].numpy() - pr).max())
    res["mirror_symmetry_max_err_m"] = float(max(sym))
    res["mirror_symmetry_mean_err_m"] = float(np.mean(sym))

    # 7. static: dq = 0, w = 0 -> v = 0 exactly; default pose height
    e0 = E0KinematicEstimator(kin, E0Cfg(contact=ContactCfg()))
    qdef = torch.tensor([-0.2, 0, 0, 0.5, -0.2, 0, -0.2, 0, 0, 0.5, -0.2, 0, 0, 0, 0, 0.14, 0, 1.3, 0, -0.14, 0, 1.3])
    pf = e0.per_foot(qdef[None], torch.zeros(1, 22), torch.zeros(1, 3), torch.tensor([[0.0, 0.0, -1.0]]))
    res["static_v_feet_max_abs"] = float(pf["v_feet"].abs().max())
    res["default_pose_pelvis_height_from_kin_m"] = float(pf["depth"][0].max())
    res["default_pose_pelvis_height_sim_verified_m"] = 0.42324  # q1_asset.py:78 comment

    tol = {
        "fk_max_err_m": 1e-6, "jac_vs_mujoco_max_err": 1e-6, "jac_vs_fd_max_err": 1e-6,
        "noslip_point_vel_residual": 1e-9, "e0_noslip_body_vel_max_err_mps": 1e-6,
        "mirror_symmetry_max_err_m": 3e-3, "static_v_feet_max_abs": 1e-12,
    }
    passed = {k: (res[k] <= v) for k, v in tol.items()}
    passed["joint_order_matches_canonical"] = bool(res["joint_order_matches_canonical"])
    passed["default_height_within_2mm"] = abs(res["default_pose_pelvis_height_from_kin_m"] - 0.42324) < 2e-3
    res["passed"] = passed
    res["ALL_PASS"] = all(passed.values())
    print(json.dumps(res, indent=2))
    return 0 if res["ALL_PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
