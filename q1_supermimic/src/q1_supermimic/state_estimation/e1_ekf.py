"""E1: contact-aided error-state EKF (IMU propagation + leg-kinematics foot-position updates).

Bloesch-style filter (Bloesch et al., RSS 2012 "State Estimation for Legged Robots: Consistent
Fusion of Leg Kinematics and IMU"), batched over robots/episodes in torch (CPU, float64).

Nominal state:  p_w (3), v_w (3), R_wb (SO3), foot contact points p_L, p_R (world, 3+3),
                accelerometer bias b_a (3), gyro bias b_g (3)
Error state (21): [dp, dv, dtheta(body, right-perturbation), dpL, dpR, dba, dbg]

Process:   a_w = R (f_imu - b_a) + g ;  omega = omega_imu - b_g
           (IMU measures SPECIFIC FORCE f = R^T (a_w - g); gravity is added back here)
Updates:   y_i = FK_i(q) = R^T (p_i - p) + n          (per foot, contact-confidence weighted)
           optional flat-ground pseudo-measurement p_i,z = 0 for confident stance feet
           optional AHRS gravity-direction pseudo-measurement (vendor IMU quaternion roll/pitch)
Robustness: per-foot chi^2 innovation gating -> slip suspected -> foot re-anchored;
           data gaps / time jumps -> filter re-initialised; dt<=0 samples skipped.

Covariance is NOT a correctness certificate: un-modelled systematic slip (ice) produces small
innovations with low covariance. Benchmarks check covariance-vs-error calibration explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .q1_kinematics import skew

G = 9.81
IDX = {"p": slice(0, 3), "v": slice(3, 6), "th": slice(6, 9), "fL": slice(9, 12), "fR": slice(12, 15),
       "ba": slice(15, 18), "bg": slice(18, 21)}
N_ERR = 21


def so3_exp(phi: torch.Tensor) -> torch.Tensor:
    th = phi.norm(dim=-1, keepdim=True).clamp(min=1e-12)[..., None]
    K = skew(phi)
    eye = torch.eye(3, device=phi.device, dtype=phi.dtype).expand_as(K)
    small = (th < 1e-6)
    A = torch.where(small, torch.ones_like(th), torch.sin(th) / th)
    Bc = torch.where(small, 0.5 * torch.ones_like(th), (1 - torch.cos(th)) / th ** 2)
    return eye + A * K + Bc * (K @ K)


def quat_wxyz_to_R(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def R_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    w = torch.sqrt((1 + tr).clamp(min=1e-12)) / 2
    x = torch.sqrt((1 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2]).clamp(min=0)) / 2
    y = torch.sqrt((1 - R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2]).clamp(min=0)) / 2
    z = torch.sqrt((1 - R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2]).clamp(min=0)) / 2
    x = torch.copysign(x, R[..., 2, 1] - R[..., 1, 2])
    y = torch.copysign(y, R[..., 0, 2] - R[..., 2, 0])
    z = torch.copysign(z, R[..., 1, 0] - R[..., 0, 1])
    q = torch.stack([w, x, y, z], -1)
    return q / q.norm(dim=-1, keepdim=True)


@dataclass
class E1Cfg:
    sigma_acc: float = 0.35        # accel white noise density [m/s^2/sqrt(Hz)]
    sigma_gyro: float = 0.02       # gyro white noise density [rad/s/sqrt(Hz)]
    sigma_ba: float = 0.005        # accel bias random walk
    sigma_bg: float = 0.0005       # gyro bias random walk
    sigma_foot_stance: float = 0.015  # stance foot random walk [m/sqrt(s)] (absorbs rolling / micro-slip)
    sigma_foot_swing: float = 5.0     # effectively free foot in swing
    sigma_kin: float = 0.006       # FK measurement noise [m]
    sigma_height: float = 0.006    # flat-ground pseudo-measurement noise [m]
    sigma_ahrs: float = 0.03       # AHRS gravity-direction noise [unit vector]
    use_flat_ground: bool = True
    use_ahrs_gravity: bool = True
    # 'pos'  : Bloesch foot-position updates (y = FK point; needs a NON-migrating foot point)
    # 'vel'  : per-foot kinematic velocity updates (material-point velocity, immune to contact-point
    #          migration during heel-toe roll) + kinematic height update on p_z
    # 'both' : vel + pos (pos with inflated noise)
    meas_mode: str = "vel"
    sigma_vel: float = 0.08        # per-foot kinematic velocity noise [m/s]
    sigma_hkin: float = 0.01       # kinematic height measurement noise [m]
    pos_noise_scale_both: float = 3.0
    contact_eps: float = 0.02
    stance_thresh: float = 0.5
    gate_chi2: float = 16.27       # chi2(3) 99.9%
    max_gap_s: float = 0.05        # larger timestamp jump -> re-initialise
    # IMU extrinsics (pelvis <- imu). Sim: identity/zero (imu_in_pelvis at pelvis origin).
    # Real Q1: rotation assumed identity, translation UNMEASURED (REAL_UNVERIFIED).
    R_pelvis_imu: tuple = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    r_imu_in_pelvis: tuple = (0.0, 0.0, 0.0)
    init_pos_sigma: float = 0.01
    init_vel_sigma: float = 0.3
    init_ori_sigma: float = 0.03
    init_ba_sigma: float = 0.1
    init_bg_sigma: float = 0.01


class E1ContactEKF:
    version = "E1-ckf-0.1"

    def __init__(self, cfg: E1Cfg | None = None):
        self.cfg = cfg or E1Cfg()

    # ------------------------------------------------------------------
    def _init(self, B, R0, y_feet, h0, v0=None):
        c = self.cfg
        dt = torch.float64
        st = {
            "p": torch.zeros(B, 3, dtype=dt), "v": torch.zeros(B, 3, dtype=dt) if v0 is None else v0.clone(),
            "R": R0.clone(), "ba": torch.zeros(B, 3, dtype=dt), "bg": torch.zeros(B, 3, dtype=dt),
        }
        st["p"][:, 2] = h0
        pf = st["p"][:, None] + (st["R"][:, None] @ y_feet.unsqueeze(-1)).squeeze(-1)
        st["fL"], st["fR"] = pf[:, 0], pf[:, 1]
        P = torch.zeros(B, N_ERR, N_ERR, dtype=dt)
        d = torch.cat([torch.full((3,), c.init_pos_sigma), torch.full((3,), c.init_vel_sigma),
                       torch.full((3,), c.init_ori_sigma), torch.full((6,), 0.02),
                       torch.full((3,), c.init_ba_sigma), torch.full((3,), c.init_bg_sigma)]).to(dt) ** 2
        P[:] = torch.diag(d)
        st["P"] = P
        return st

    def _merge(self, st, new, mask):
        for k in st:
            m = mask.view(-1, *([1] * (st[k].dim() - 1)))
            st[k] = torch.where(m, new[k], st[k])
        return st

    def _propagate(self, st, w_imu, f_imu, dt, p_contact, w_dot):
        c = self.cfg
        B = w_imu.shape[0]
        Rpi = torch.tensor(c.R_pelvis_imu, dtype=torch.float64)
        r = torch.tensor(c.r_imu_in_pelvis, dtype=torch.float64).expand(B, 3)
        w = (Rpi @ w_imu.unsqueeze(-1)).squeeze(-1) - st["bg"]
        f = (Rpi @ f_imu.unsqueeze(-1)).squeeze(-1)
        # lever-arm compensation: f_pelvis = f_imu - wdot x r - w x (w x r)
        f = f - torch.cross(w_dot, r, dim=-1) - torch.cross(w, torch.cross(w, r, dim=-1), dim=-1) - st["ba"]
        g = torch.tensor([0.0, 0.0, -G], dtype=torch.float64)
        R = st["R"]
        a_w = (R @ f.unsqueeze(-1)).squeeze(-1) + g
        dtc = dt[:, None]
        st["p"] = st["p"] + st["v"] * dtc + 0.5 * a_w * dtc ** 2
        st["v"] = st["v"] + a_w * dtc
        st["R"] = R @ so3_exp(w * dtc)
        A = torch.zeros(B, N_ERR, N_ERR, dtype=torch.float64)
        eye3 = torch.eye(3, dtype=torch.float64)
        A[:, IDX["p"], IDX["v"]] = eye3
        A[:, IDX["v"], IDX["th"]] = -R @ skew(f)
        A[:, IDX["v"], IDX["ba"]] = -R
        A[:, IDX["th"], IDX["th"]] = -skew(w)
        A[:, IDX["th"], IDX["bg"]] = -eye3
        F = torch.eye(N_ERR, dtype=torch.float64) + A * dt[:, None, None]
        q = torch.zeros(B, N_ERR, dtype=torch.float64)
        q[:, IDX["v"]] = c.sigma_acc ** 2
        q[:, IDX["th"]] = c.sigma_gyro ** 2
        q[:, IDX["ba"]] = c.sigma_ba ** 2
        q[:, IDX["bg"]] = c.sigma_bg ** 2
        for i, k in enumerate(("fL", "fR")):
            pc = p_contact[:, i].clamp(min=c.contact_eps)
            stance_var = c.sigma_foot_stance ** 2 / pc
            var = torch.where(p_contact[:, i] > c.stance_thresh, stance_var, torch.full_like(pc, c.sigma_foot_swing ** 2))
            q[:, IDX[k]] = var[:, None]
        Q = torch.diag_embed(q * dt[:, None])
        st["P"] = F @ st["P"] @ F.transpose(-1, -2) + Q
        return st

    def _update(self, st, y_feet, p_contact, g_ahrs, v_feet=None, h_kin=None):
        c = self.cfg
        B = y_feet.shape[0]
        R = st["R"]
        Rt = R.transpose(-1, -2)
        rows_H, rows_r, rows_n = [], [], []
        slip = torch.zeros(B, 2, dtype=torch.bool)
        use_pos = c.meas_mode in ("pos", "both")
        use_vel = c.meas_mode in ("vel", "both")
        if use_vel:
            assert v_feet is not None and h_kin is not None
            hv = (Rt @ st["v"].unsqueeze(-1)).squeeze(-1)
            for i in range(2):
                H = torch.zeros(B, 3, N_ERR, dtype=torch.float64)
                H[:, :, IDX["v"]] = Rt
                H[:, :, IDX["th"]] = skew(hv)
                r = v_feet[:, i] - hv
                pc = p_contact[:, i].clamp(min=c.contact_eps)
                var = torch.where(p_contact[:, i] > c.stance_thresh, c.sigma_vel ** 2 / pc, torch.full_like(pc, 1e4))
                n = var[:, None].expand(B, 3).clone()
                S = H @ st["P"] @ H.transpose(-1, -2) + torch.diag_embed(n)
                d2 = (r.unsqueeze(-2) @ torch.linalg.solve(S, r.unsqueeze(-1))).squeeze(-1).squeeze(-1)
                sl = (p_contact[:, i] > c.stance_thresh) & (d2 > c.gate_chi2)
                slip[:, i] = sl
                n = torch.where(sl[:, None], torch.full_like(n, 1e4), n)   # reject slipping foot
                rows_H.append(H); rows_r.append(r); rows_n.append(n)
            any_st = p_contact.max(-1).values > c.stance_thresh
            Hh = torch.zeros(B, 1, N_ERR, dtype=torch.float64)
            Hh[:, 0, IDX["p"].start + 2] = 1.0
            rows_H.append(Hh); rows_r.append((h_kin - st["p"][:, 2])[:, None])
            rows_n.append(torch.where(any_st, torch.full_like(h_kin, c.sigma_hkin ** 2), torch.full_like(h_kin, 1e4))[:, None])
        for i, k in enumerate(("fL", "fR")):
            if not use_pos:
                continue
            h = (Rt @ (st[k] - st["p"]).unsqueeze(-1)).squeeze(-1)
            H = torch.zeros(B, 3, N_ERR, dtype=torch.float64)
            H[:, :, IDX["p"]] = -Rt
            H[:, :, IDX["th"]] = skew(h)
            H[:, :, IDX[k]] = Rt
            r = y_feet[:, i] - h
            sk = c.sigma_kin * (c.pos_noise_scale_both if use_vel else 1.0)
            n = torch.full((B, 3), sk ** 2, dtype=torch.float64)
            # chi2 gating only meaningful for anchored (stance) feet
            S = H @ st["P"] @ H.transpose(-1, -2) + torch.diag_embed(n)
            d2 = (r.unsqueeze(-2) @ torch.linalg.solve(S, r.unsqueeze(-1))).squeeze(-1).squeeze(-1)
            is_stance = p_contact[:, i] > c.stance_thresh
            sl = is_stance & (d2 > c.gate_chi2)
            slip[:, i] = sl
            # slip suspected: re-anchor this foot (decorrelate & inflate its covariance)
            if sl.any():
                P = st["P"].clone()
                idx = IDX[k]
                P[sl, idx, :] = 0.0
                P[sl, :, idx] = 0.0
                P[sl, idx, idx] = torch.eye(3, dtype=torch.float64) * c.sigma_foot_swing ** 2
                st["P"] = P
            rows_H.append(H); rows_r.append(r); rows_n.append(n)
            if c.use_flat_ground and not use_vel:
                Hz = torch.zeros(B, 1, N_ERR, dtype=torch.float64)
                Hz[:, 0, IDX[k].start + 2] = 1.0
                rz = (0.0 - st[k][:, 2:3])
                nz = torch.where(is_stance, c.sigma_height ** 2 / p_contact[:, i].clamp(min=c.contact_eps),
                                 torch.full_like(p_contact[:, i], 1e4))[:, None]
                rows_H.append(Hz); rows_r.append(rz); rows_n.append(nz)
        if c.use_ahrs_gravity and g_ahrs is not None:
            down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64).expand(B, 3)
            hg = (Rt @ down.unsqueeze(-1)).squeeze(-1)
            Hg = torch.zeros(B, 3, N_ERR, dtype=torch.float64)
            Hg[:, :, IDX["th"]] = skew(hg)
            rows_H.append(Hg); rows_r.append(g_ahrs - hg)
            rows_n.append(torch.full((B, 3), c.sigma_ahrs ** 2, dtype=torch.float64))
        H = torch.cat(rows_H, 1)
        r = torch.cat(rows_r, 1)
        Rn = torch.diag_embed(torch.cat(rows_n, 1))
        P = st["P"]
        S = H @ P @ H.transpose(-1, -2) + Rn
        K = torch.linalg.solve(S, H @ P).transpose(-1, -2)   # P H^T S^-1 (S, P symmetric)
        dx = (K @ r.unsqueeze(-1)).squeeze(-1)
        IKH = torch.eye(N_ERR, dtype=torch.float64) - K @ H
        P = IKH @ P @ IKH.transpose(-1, -2) + K @ Rn @ K.transpose(-1, -2)
        st["P"] = 0.5 * (P + P.transpose(-1, -2))
        st["p"] = st["p"] + dx[:, IDX["p"]]
        st["v"] = st["v"] + dx[:, IDX["v"]]
        st["R"] = st["R"] @ so3_exp(dx[:, IDX["th"]])
        st["fL"] = st["fL"] + dx[:, IDX["fL"]]
        st["fR"] = st["fR"] + dx[:, IDX["fR"]]
        st["ba"] = st["ba"] + dx[:, IDX["ba"]]
        st["bg"] = st["bg"] + dx[:, IDX["bg"]]
        return st, slip

    # ------------------------------------------------------------------
    @torch.no_grad()
    def run_sequence(self, t, gyro, acc, y_feet, p_contact, R_ahrs, h_kin, reset=None, v_init=None, v_feet=None):
        """All inputs (B,T,...): t [s]; gyro, acc (IMU frame); y_feet (B,T,2,3) soft contact points
        in pelvis frame (from leg FK); p_contact (B,T,2) deployable contact probability; R_ahrs
        (B,T,3,3) vendor-AHRS orientation (used for init and roll/pitch pseudo-measurement only);
        h_kin (B,T) kinematic height (init only); reset (B,T) bool episode starts.
        Returns per-step body-frame velocity, world pose, covariances, slip flags."""
        B, T = gyro.shape[:2]
        f64 = lambda x: x.to(torch.float64)
        t, gyro, acc, y_feet, p_contact, R_ahrs, h_kin = map(f64, (t, gyro, acc, y_feet, p_contact, R_ahrs, h_kin))
        if v_feet is not None:
            v_feet = f64(v_feet)
        down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64)
        out = {k: torch.zeros(B, T, *s, dtype=torch.float64) for k, s in
               (("v_b", (3,)), ("v_w", (3,)), ("p_w", (3,)), ("quat", (4,)), ("cov_v_b", (3, 3)),
                ("cov_p", (3, 3)), ("ba", (3,)), ("bg", (3,)), ("w_b", (3,)))}
        out["slip"] = torch.zeros(B, T, 2, dtype=torch.bool)
        out["reinit"] = torch.zeros(B, T, dtype=torch.bool)
        st = self._init(B, R_ahrs[:, 0], y_feet[:, 0], h_kin[:, 0], None if v_init is None else f64(v_init[:, 0]))
        w_prev = gyro[:, 0].clone()
        for k in range(T):
            if k == 0:
                need = torch.ones(B, dtype=torch.bool)
                dt = torch.zeros(B, dtype=torch.float64)
            else:
                dt = t[:, k] - t[:, k - 1]
                need = dt > self.cfg.max_gap_s
                if reset is not None:
                    need = need | reset[:, k]
            if k > 0 and need.any():
                new = self._init(B, R_ahrs[:, k], y_feet[:, k], h_kin[:, k],
                                 None if v_init is None else f64(v_init[:, k]))
                st = self._merge(st, new, need)
                out["reinit"][:, k] = need
            prop = (~need) & (dt > 0)
            dtp = torch.where(prop, dt, torch.zeros_like(dt))
            w_dot = torch.where(prop[:, None], (gyro[:, k] - w_prev) / dtp.clamp(min=1e-6)[:, None], torch.zeros_like(w_prev))
            st = self._propagate(st, gyro[:, k], acc[:, k], dtp, p_contact[:, k], w_dot)
            g_meas = (R_ahrs[:, k].transpose(-1, -2) @ down).squeeze(-1) if self.cfg.use_ahrs_gravity else None
            st, slip = self._update(st, y_feet[:, k], p_contact[:, k], g_meas,
                                    None if v_feet is None else v_feet[:, k], h_kin[:, k])
            w_prev = gyro[:, k]
            Rt = st["R"].transpose(-1, -2)
            out["v_b"][:, k] = (Rt @ st["v"].unsqueeze(-1)).squeeze(-1)
            out["v_w"][:, k] = st["v"]
            out["p_w"][:, k] = st["p"]
            out["quat"][:, k] = R_to_quat_wxyz(st["R"])
            Pvv = st["P"][:, IDX["v"], IDX["v"]]
            out["cov_v_b"][:, k] = Rt @ Pvv @ st["R"]
            out["cov_p"][:, k] = st["P"][:, IDX["p"], IDX["p"]]
            out["ba"][:, k], out["bg"][:, k] = st["ba"], st["bg"]
            Rpi = torch.tensor(self.cfg.R_pelvis_imu, dtype=torch.float64)
            out["w_b"][:, k] = (Rpi @ gyro[:, k].unsqueeze(-1)).squeeze(-1) - st["bg"]
            out["slip"][:, k] = slip
        return out
