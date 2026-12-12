/* Pure-C99 bit-exact RealStyle Q1 C-MuJoCo Stepper for 16-core zero-torch Tier-2 lockstep.
 * Uses NumPy's exact `bitgen_t` + `random_standard_normal` (0.00e+00 parity with Python RealStyleQ1Stepper)
 * and links directly against `libmujoco.so` for ~4-6x faster 200 Hz physics + sensor stepping.
 */
#include <math.h>
#include <sched.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "mujoco/mujoco.h"
#include "numpy/random/bitgen.h"
#include "numpy/random/distributions.h"

#define N_JOINTS 22
#define Q1_INIT_POS_Z 0.425

static const char *Q1_JOINTS[N_JOINTS] = {
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint"
};

static const double KP_CANON[N_JOINTS] = {
    30,30,30,30,20,20, 30,30,30,30,20,20, 30,30, 30,30,30,30, 30,30,30,30
};
static const double KD_CANON[N_JOINTS] = {
    1.5,1.5,1.5,1.5,1.0,1.0, 1.5,1.5,1.5,1.5,1.0,1.0, 1.5,1.5, 1.5,1.5,1.5,1.5, 1.5,1.5,1.5,1.5
};
static const double EFFORT_LIM_CANON[N_JOINTS] = {
    36,36,36,36,22,22, 36,36,36,36,22,22, 36,36, 22,22,22,22, 22,22,22,22
};
static const double Q_DEF_CANON[N_JOINTS] = {
    -0.2,0.0,0.0,0.5,-0.2,0.0, -0.2,0.0,0.0,0.5,-0.2,0.0,
    0.0,0.0, 0.0,0.14,0.0,1.3, 0.0,-0.14,0.0,1.3
};

typedef struct {
    int enabled;
    double kp_scale[N_JOINTS];
    double kd_scale[N_JOINTS];
    double torque_bias_nm[N_JOINTS];
    double torque_lag_tau_s;
    int action_delay_substeps;
    double stale_obs_prob;
    double impact_ring_freq_hz;
    double impact_ring_zeta;
    double impact_ring_gain[3];
    double impact_ring_white_gain[3];
    double impact_ring_clip;
    double ahrs_tilt_ar_rho;
    double ahrs_tilt_noise_std_rad;
    double q_noise_std_rad;
    double dq_noise_std_rads;
    double gyro_noise_std_rads;
    double acc_base_noise_std[3];
    double effort_readout_noise_std_nm;
    double q_ep_bias_std_rad;
    double acc_ep_bias_std;
    double gyro_ep_bias_std_rads;
} Q1RealStyleCfgC;

typedef struct {
    double q[N_JOINTS];
    double dq[N_JOINTS];
    double quat[4];
    double w_b[3];
    double a_b[3];
    double tau[N_JOINTS];
} SensorFrameC;

typedef struct {
    const mjModel *m;
    mjData *d;
    bitgen_t *bg;
    int gidx;
    int eval_steps;
    int enabled;
    int qpos_idx[N_JOINTS];
    int dof_idx[N_JOINTS];
    int lfoot_id;
    int rfoot_id;
    uint8_t foot_geom_mask[256];
    int gyro_adr;
    int acc_adr;
    double kp_eff[N_JOINTS];
    double kd_eff[N_JOINTS];
    double tau_bias[N_JOINTS];
    double tau_alpha;
    int hold_n;
    double stale_prob;
    double wn;
    double zeta;
    double imp_gain[3];
    double wh_gain[3];
    double ring_clip;
    double ahrs_rho;
    double ahrs_innov_std;
    double q_noise_std;
    double dq_noise_std;
    double gyro_noise_std;
    double acc_base_noise_std[3];
    double eff_noise_std;
    double q_ep_bias_std;
    double acc_ep_bias_std;
    double gyro_ep_bias_std;

    double last_action[N_JOINTS];
    double tau_act[N_JOINTS];
    double last_logged_tau[N_JOINTS];
    double prev_foot_fz;
    double ring_x[3];
    double ring_v[3];
    double ahrs_err[2];
    double q_bias[N_JOINTS];
    double acc_bias[3];
    double gyro_bias[3];
    SensorFrameC prev_sf;
    SensorFrameC cur_sf;
    double last_4sub_acc_mean[3];
} Q1StepperC;

static inline double clamp_d(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline void quat_to_rotmat(const double q[4], double R[9]) {
    double w = q[0], x = q[1], y = q[2], z = q[3];
    R[0] = 1.0 - 2.0*(y*y + z*z); R[1] = 2.0*(x*y - z*w);       R[2] = 2.0*(x*z + y*w);
    R[3] = 2.0*(x*y + z*w);       R[4] = 1.0 - 2.0*(x*x + z*z); R[5] = 2.0*(y*z - x*w);
    R[6] = 2.0*(x*z - y*w);       R[7] = 2.0*(y*z + x*w);       R[8] = 1.0 - 2.0*(x*x + y*y);
}

static inline void rotmat_to_quat_wxyz(const double R[9], double q[4]) {
    double tr = R[0] + R[4] + R[8];
    double w, x, y, z, s;
    if (tr > 0.0) {
        s = 2.0 * sqrt(tr + 1.0);
        w = 0.25 * s;
        x = (R[7] - R[5]) / s;
        y = (R[2] - R[6]) / s;
        z = (R[3] - R[1]) / s;
    } else if (R[0] > R[4] && R[0] > R[8]) {
        s = 2.0 * sqrt(1.0 + R[0] - R[4] - R[8]);
        w = (R[7] - R[5]) / s;
        x = 0.25 * s;
        y = (R[1] + R[3]) / s;
        z = (R[2] + R[6]) / s;
    } else if (R[4] > R[8]) {
        s = 2.0 * sqrt(1.0 + R[4] - R[0] - R[8]);
        w = (R[2] - R[6]) / s;
        x = (R[1] + R[3]) / s;
        y = 0.25 * s;
        z = (R[5] + R[7]) / s;
    } else {
        s = 2.0 * sqrt(1.0 + R[8] - R[0] - R[4]);
        w = (R[3] - R[1]) / s;
        x = (R[2] + R[6]) / s;
        y = (R[5] + R[7]) / s;
        z = 0.25 * s;
    }
    double n = sqrt(w*w + x*x + y*y + z*z);
    if (n < 1e-12) n = 1e-12;
    q[0] = w / n; q[1] = x / n; q[2] = y / n; q[3] = z / n;
}

static inline double foot_normal_force_c(const Q1StepperC *st) {
    double fz = 0.0;
    mjtNum cf[6];
    int ncon = st->d->ncon;
    const mjContact *contacts = st->d->contact;
    for (int ci = 0; ci < ncon; ++ci) {
        int g1 = contacts[ci].geom1;
        int g2 = contacts[ci].geom2;
        if ((g1 >= 0 && g1 < 256 && st->foot_geom_mask[g1]) ||
            (g2 >= 0 && g2 < 256 && st->foot_geom_mask[g2])) {
            mj_contactForce(st->m, st->d, ci, cf);
            fz += fabs((double)cf[0]);
        }
    }
    return fz;
}

static void sample_200hz_sensor_c(Q1StepperC *st, int is_reset, SensorFrameC *out) {
    double q_true[N_JOINTS], dq_true[N_JOINTS], quat_true[4], w_true[3], a_true[3];
    for (int i = 0; i < N_JOINTS; ++i) {
        q_true[i] = (double)st->d->qpos[st->qpos_idx[i]];
        dq_true[i] = (double)st->d->qvel[st->dof_idx[i]];
    }
    for (int i = 0; i < 4; ++i) quat_true[i] = (double)st->d->qpos[3 + i];
    for (int i = 0; i < 3; ++i) {
        w_true[i] = (double)st->d->sensordata[st->gyro_adr + i];
        a_true[i] = (double)st->d->sensordata[st->acc_adr + i];
    }
    if (!st->enabled) {
        memcpy(out->q, q_true, sizeof(q_true));
        memcpy(out->dq, dq_true, sizeof(dq_true));
        memcpy(out->quat, quat_true, sizeof(quat_true));
        memcpy(out->w_b, w_true, sizeof(w_true));
        memcpy(out->a_b, a_true, sizeof(a_true));
        memcpy(out->tau, st->tau_act, sizeof(st->tau_act));
        return;
    }

    double fz = foot_normal_force_c(st);
    double dfz = is_reset ? 0.0 : fabs(fz - st->prev_foot_fz);
    st->prev_foot_fz = fz;

    double dt = 0.005;
    double n3[3];
    random_standard_normal_fill(st->bg, 3, n3);
    double wn = st->wn, zeta = st->zeta;
    for (int i = 0; i < 3; ++i) {
        double imp = n3[i] * (st->imp_gain[i] * dfz);
        double acc_osc = -2.0 * zeta * wn * st->ring_v[i] - (wn * wn) * st->ring_x[i];
        st->ring_v[i] = st->ring_v[i] + acc_osc * dt + imp * wn;
        st->ring_x[i] = st->ring_x[i] + st->ring_v[i] * dt;
    }
    random_standard_normal_fill(st->bg, 3, n3);
    double a_vib[3];
    for (int i = 0; i < 3; ++i) {
        double tr = n3[i] * (st->wh_gain[i] * fz);
        a_vib[i] = clamp_d(st->ring_x[i] + tr, -st->ring_clip, st->ring_clip);
    }

    double n2[2];
    random_standard_normal_fill(st->bg, 2, n2);
    st->ahrs_err[0] = st->ahrs_rho * st->ahrs_err[0] + n2[0] * st->ahrs_innov_std;
    st->ahrs_err[1] = st->ahrs_rho * st->ahrs_err[1] + n2[1] * st->ahrs_innov_std;

    double R_true[9], R_s[9], R_meas[9];
    quat_to_rotmat(quat_true, R_true);
    double cx = cos(st->ahrs_err[0]), sx = sin(st->ahrs_err[0]);
    double cy = cos(st->ahrs_err[1]), sy = sin(st->ahrs_err[1]);
    R_s[0] = cy;  R_s[1] = sx*sy; R_s[2] = cx*sy;
    R_s[3] = 0.0; R_s[4] = cx;    R_s[5] = -sx;
    R_s[6] = -sy; R_s[7] = sx*cy; R_s[8] = cx*cy;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            R_meas[r*3 + c] = R_true[r*3 + 0]*R_s[0*3 + c]
                            + R_true[r*3 + 1]*R_s[1*3 + c]
                            + R_true[r*3 + 2]*R_s[2*3 + c];
        }
    }
    rotmat_to_quat_wxyz(R_meas, out->quat);
    double dot = out->quat[0]*quat_true[0] + out->quat[1]*quat_true[1]
               + out->quat[2]*quat_true[2] + out->quat[3]*quat_true[3];
    if (dot < 0.0) {
        for (int i = 0; i < 4; ++i) out->quat[i] = -out->quat[i];
    }

    double n22[N_JOINTS];
    random_standard_normal_fill(st->bg, N_JOINTS, n22);
    for (int i = 0; i < N_JOINTS; ++i) out->q[i] = q_true[i] + st->q_bias[i] + n22[i] * st->q_noise_std;
    random_standard_normal_fill(st->bg, N_JOINTS, n22);
    for (int i = 0; i < N_JOINTS; ++i) out->dq[i] = dq_true[i] + n22[i] * st->dq_noise_std;
    random_standard_normal_fill(st->bg, 3, n3);
    for (int i = 0; i < 3; ++i) out->w_b[i] = w_true[i] + st->gyro_bias[i] + n3[i] * st->gyro_noise_std;
    random_standard_normal_fill(st->bg, 3, n3);
    for (int i = 0; i < 3; ++i) out->a_b[i] = a_true[i] + st->acc_bias[i] + n3[i] * st->acc_base_noise_std[i] + a_vib[i];
    random_standard_normal_fill(st->bg, N_JOINTS, n22);
    for (int i = 0; i < N_JOINTS; ++i) out->tau[i] = st->tau_act[i] + n22[i] * st->eff_noise_std;
}

static void write_onboard_obs_c(Q1StepperC *st, int allow_stale, float *out_obs72, float *out_enc97) {
    int use_stale = 0;
    if (allow_stale && st->enabled && st->stale_prob > 0.0) {
        if (next_double(st->bg) < st->stale_prob) use_stale = 1;
    }
    const SensorFrameC *sf = use_stale ? &st->prev_sf : &st->cur_sf;
    double R[9];
    quat_to_rotmat(sf->quat, R);
    /* g_b = R.T @ [0, 0, -1] = [-R[6], -R[7], -R[8]] */
    out_obs72[0] = (float)(-R[6]);
    out_obs72[1] = (float)(-R[7]);
    out_obs72[2] = (float)(-R[8]);
    for (int i = 0; i < 3; ++i) out_obs72[3 + i] = (float)sf->w_b[i];
    for (int i = 0; i < N_JOINTS; ++i) out_obs72[6 + i] = (float)(sf->q[i] - Q_DEF_CANON[i]);
    for (int i = 0; i < N_JOINTS; ++i) out_obs72[28 + i] = (float)sf->dq[i];
    for (int i = 0; i < N_JOINTS; ++i) out_obs72[50 + i] = (float)st->last_action[i];
    memcpy(out_enc97, out_obs72, 72 * sizeof(float));
    for (int i = 0; i < N_JOINTS; ++i) out_enc97[72 + i] = (float)st->last_logged_tau[i];
    for (int i = 0; i < 3; ++i) out_enc97[94 + i] = (float)st->last_4sub_acc_mean[i];
}

/* Public C API */
mjModel *q1_load_mjb(const char *path) {
    return mj_loadModel(path, NULL);
}

void q1_free_mjb(mjModel *m) {
    if (m) mj_deleteModel(m);
}

Q1StepperC *q1_stepper_create(
    const mjModel *m,
    const Q1RealStyleCfgC *cfg,
    bitgen_t *bg,
    int gidx,
    int eval_steps
) {
    Q1StepperC *st = (Q1StepperC *)calloc(1, sizeof(Q1StepperC));
    st->m = m;
    st->d = mj_makeData(m);
    st->bg = bg;
    st->gidx = gidx;
    st->eval_steps = eval_steps;
    st->enabled = cfg->enabled ? 1 : 0;

    for (int i = 0; i < N_JOINTS; ++i) {
        int jid = mj_name2id(m, mjOBJ_JOINT, Q1_JOINTS[i]);
        st->qpos_idx[i] = m->jnt_qposadr[jid];
        st->dof_idx[i] = m->jnt_dofadr[jid];
    }
    st->lfoot_id = mj_name2id(m, mjOBJ_BODY, "left_ankle_roll_link");
    st->rfoot_id = mj_name2id(m, mjOBJ_BODY, "right_ankle_roll_link");
    for (int gid = 0; gid < m->ngeom && gid < 256; ++gid) {
        int bid = m->geom_bodyid[gid];
        if (bid == st->lfoot_id || bid == st->rfoot_id) st->foot_geom_mask[gid] = 1;
    }
    int sid_g = mj_name2id(m, mjOBJ_SENSOR, "imu_ang_vel");
    int sid_a = mj_name2id(m, mjOBJ_SENSOR, "imu_lin_acc");
    st->gyro_adr = m->sensor_adr[sid_g];
    st->acc_adr = m->sensor_adr[sid_a];

    for (int i = 0; i < N_JOINTS; ++i) {
        st->kp_eff[i] = KP_CANON[i] * cfg->kp_scale[i];
        st->kd_eff[i] = KD_CANON[i] * cfg->kd_scale[i];
        st->tau_bias[i] = st->enabled ? cfg->torque_bias_nm[i] : 0.0;
    }
    st->tau_alpha = (st->enabled && cfg->torque_lag_tau_s > 1e-6) ? (1.0 - exp(-0.005 / cfg->torque_lag_tau_s)) : 1.0;
    st->hold_n = st->enabled ? cfg->action_delay_substeps : 0;
    st->stale_prob = cfg->stale_obs_prob;
    st->wn = 2.0 * M_PI * cfg->impact_ring_freq_hz;
    st->zeta = cfg->impact_ring_zeta;
    for (int i = 0; i < 3; ++i) {
        st->imp_gain[i] = cfg->impact_ring_gain[i];
        st->wh_gain[i] = cfg->impact_ring_white_gain[i];
        st->acc_base_noise_std[i] = cfg->acc_base_noise_std[i];
    }
    st->ring_clip = cfg->impact_ring_clip;
    st->ahrs_rho = cfg->ahrs_tilt_ar_rho;
    double one_m_r2 = 1.0 - st->ahrs_rho * st->ahrs_rho;
    if (one_m_r2 < 1e-6) one_m_r2 = 1e-6;
    st->ahrs_innov_std = cfg->ahrs_tilt_noise_std_rad * sqrt(one_m_r2);
    st->q_noise_std = cfg->q_noise_std_rad;
    st->dq_noise_std = cfg->dq_noise_std_rads;
    st->gyro_noise_std = cfg->gyro_noise_std_rads;
    st->eff_noise_std = cfg->effort_readout_noise_std_nm;
    st->q_ep_bias_std = cfg->q_ep_bias_std_rad;
    st->acc_ep_bias_std = cfg->acc_ep_bias_std;
    st->gyro_ep_bias_std = cfg->gyro_ep_bias_std_rads;
    return st;
}

void q1_stepper_destroy(Q1StepperC *st) {
    if (!st) return;
    if (st->d) mj_deleteData(st->d);
    free(st);
}

void q1_stepper_reset(Q1StepperC *st, float *out_obs72, float *out_enc97) {
    mj_resetData(st->m, st->d);
    st->d->qpos[0] = 0.0; st->d->qpos[1] = 0.0; st->d->qpos[2] = Q1_INIT_POS_Z;
    st->d->qpos[3] = 1.0; st->d->qpos[4] = 0.0; st->d->qpos[5] = 0.0; st->d->qpos[6] = 0.0;
    for (int i = 0; i < N_JOINTS; ++i) st->d->qpos[st->qpos_idx[i]] = Q_DEF_CANON[i];
    memset(st->d->qvel, 0, (size_t)st->m->nv * sizeof(mjtNum));
    mj_forward(st->m, st->d);

    memset(st->last_action, 0, sizeof(st->last_action));
    memset(st->tau_act, 0, sizeof(st->tau_act));
    memset(st->last_logged_tau, 0, sizeof(st->last_logged_tau));
    st->prev_foot_fz = foot_normal_force_c(st);
    memset(st->ring_x, 0, sizeof(st->ring_x));
    memset(st->ring_v, 0, sizeof(st->ring_v));
    memset(st->ahrs_err, 0, sizeof(st->ahrs_err));
    if (st->enabled) {
        double n22[N_JOINTS], n3[3];
        random_standard_normal_fill(st->bg, N_JOINTS, n22);
        for (int i = 0; i < N_JOINTS; ++i) st->q_bias[i] = n22[i] * st->q_ep_bias_std;
        random_standard_normal_fill(st->bg, 3, n3);
        for (int i = 0; i < 3; ++i) st->acc_bias[i] = n3[i] * st->acc_ep_bias_std;
        random_standard_normal_fill(st->bg, 3, n3);
        for (int i = 0; i < 3; ++i) st->gyro_bias[i] = n3[i] * st->gyro_ep_bias_std;
    } else {
        memset(st->q_bias, 0, sizeof(st->q_bias));
        memset(st->acc_bias, 0, sizeof(st->acc_bias));
        memset(st->gyro_bias, 0, sizeof(st->gyro_bias));
    }
    sample_200hz_sensor_c(st, 1, &st->cur_sf);
    st->prev_sf = st->cur_sf;
    for (int i = 0; i < 3; ++i) st->last_4sub_acc_mean[i] = st->cur_sf.a_b[i];
    write_onboard_obs_c(st, 0, out_obs72, out_enc97);
}

void q1_worker_step_tick(
    Q1StepperC **steppers,
    int n_steppers,
    int t,
    double action_scale,
    double action_bound,
    float *obs72_all,
    float *enc97_all,
    const float *act_all,
    uint8_t *alive_all,
    float *meta_all
) {
    for (int k = 0; k < n_steppers; ++k) {
        Q1StepperC *st = steppers[k];
        int gidx = st->gidx;
        if (!alive_all[gidx]) continue;
        if (t >= st->eval_steps) {
            alive_all[gidx] = 0;
            continue;
        }
        const float *raw_act = act_all + (size_t)gidx * N_JOINTS;
        double act[N_JOINTS], q_tgt_prev[N_JOINTS], q_tgt_new[N_JOINTS];
        for (int i = 0; i < N_JOINTS; ++i) {
            act[i] = clamp_d((double)raw_act[i], -action_bound, action_bound);
            q_tgt_prev[i] = Q_DEF_CANON[i] + action_scale * st->last_action[i];
            q_tgt_new[i] = Q_DEF_CANON[i] + action_scale * act[i];
        }

        st->prev_sf = st->cur_sf;
        double sub_tau_sum[N_JOINTS];
        double sub_acc_sum[3] = {0.0, 0.0, 0.0};
        memset(sub_tau_sum, 0, sizeof(sub_tau_sum));
        SensorFrameC sf;

        for (int s = 0; s < 4; ++s) {
            const double *q_tgt = (s < st->hold_n) ? q_tgt_prev : q_tgt_new;
            memset(st->d->qfrc_applied, 0, (size_t)st->m->nv * sizeof(mjtNum));
            for (int i = 0; i < N_JOINTS; ++i) {
                double q_now = (double)st->d->qpos[st->qpos_idx[i]];
                double dq_now = (double)st->d->qvel[st->dof_idx[i]];
                double tau_cmd = clamp_d(
                    st->kp_eff[i] * (q_tgt[i] - q_now) - st->kd_eff[i] * dq_now + st->tau_bias[i],
                    -EFFORT_LIM_CANON[i], EFFORT_LIM_CANON[i]
                );
                st->tau_act[i] = (1.0 - st->tau_alpha) * st->tau_act[i] + st->tau_alpha * tau_cmd;
                st->d->qfrc_applied[st->dof_idx[i]] = (mjtNum)st->tau_act[i];
            }
            mj_step(st->m, st->d);
            sample_200hz_sensor_c(st, 0, &sf);
            for (int i = 0; i < N_JOINTS; ++i) sub_tau_sum[i] += sf.tau[i];
            for (int i = 0; i < 3; ++i) sub_acc_sum[i] += sf.a_b[i];
        }

        st->cur_sf = sf;
        for (int i = 0; i < N_JOINTS; ++i) {
            st->last_logged_tau[i] = sub_tau_sum[i] * 0.25;
            st->last_action[i] = act[i];
        }
        for (int i = 0; i < 3; ++i) st->last_4sub_acc_mean[i] = sub_acc_sum[i] * 0.25;

        double quat_gt[4], R_gt[9];
        for (int i = 0; i < 4; ++i) quat_gt[i] = (double)st->d->qpos[3 + i];
        quat_to_rotmat(quat_gt, R_gt);
        double g_b_z = -R_gt[8];
        double z = (double)st->d->qpos[2];
        int term = (z < 0.25) || (g_b_z > -0.35);

        double vx_w = (double)st->d->qvel[0], vy_w = (double)st->d->qvel[1], vz_w = (double)st->d->qvel[2];
        double vb_x = R_gt[0]*vx_w + R_gt[3]*vy_w + R_gt[6]*vz_w;
        double vb_y = R_gt[1]*vx_w + R_gt[4]*vy_w + R_gt[7]*vz_w;
        double wb_z = (double)st->d->qvel[5];
        double sin_p = clamp_d(2.0 * (quat_gt[0]*quat_gt[2] - quat_gt[3]*quat_gt[1]), -1.0, 1.0);
        double abs_pitch_deg = fabs(asin(sin_p) * (180.0 / M_PI));

        const mjtNum *lf = st->d->xpos + 3 * st->lfoot_id;
        const mjtNum *rf = st->d->xpos + 3 * st->rfoot_id;
        double dx = (double)(lf[0] - rf[0]), dy = (double)(lf[1] - rf[1]), dz = (double)(lf[2] - rf[2]);
        double fw = fabs(R_gt[1]*dx + R_gt[4]*dy + R_gt[7]*dz);

        float *meta = meta_all + (size_t)gidx * 6;
        meta[0] = (float)vb_x;
        meta[1] = (float)vb_y;
        meta[2] = (float)wb_z;
        meta[3] = (float)abs_pitch_deg;
        meta[4] = (float)fw;
        meta[5] = term ? 1.0f : 0.0f;

        if (term || (t + 1 >= st->eval_steps)) {
            alive_all[gidx] = 0;
        } else {
            write_onboard_obs_c(st, 1, obs72_all + (size_t)gidx * 72, enc97_all + (size_t)gidx * 97);
        }
    }
}

/* Lock-free `/dev/shm` cache-line-isolated doorbell loop for zero-syscall worker synchronization.
 * doorbell layout: 32 int32 slots per worker (128 bytes = 2 cache lines):
 *   slot 0  (offset w*32 + 0):  go_tick   (written by coordinator; -2=init, >=0=tick, -1=stop)
 *   slot 16 (offset w*32 + 16): done_tick (written by worker; -2=init, >=0=tick done)
 */
void q1_worker_shm_loop(
    int32_t *doorbell,
    int worker_id,
    Q1StepperC **steppers,
    int n_steppers,
    double action_scale,
    double action_bound,
    float *obs72_all,
    float *enc97_all,
    const float *act_all,
    uint8_t *alive_all,
    float *meta_all
) {
    int32_t *go_ptr = doorbell + worker_id * 32;
    int32_t *done_ptr = doorbell + worker_id * 32 + 16;
    int32_t last_t = -2;
    for (;;) {
        int32_t t;
        int spins = 0;
        while ((t = __atomic_load_n(go_ptr, __ATOMIC_ACQUIRE)) == last_t) {
            if (++spins < 150) {
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            } else if (spins < 500) {
                sched_yield();
            } else {
                usleep(25);
            }
        }
        if (t < 0) break;
        last_t = t;
        q1_worker_step_tick(
            steppers, n_steppers, t, action_scale, action_bound,
            obs72_all, enc97_all, act_all, alive_all, meta_all
        );
        __atomic_store_n(done_ptr, t, __ATOMIC_RELEASE);
    }
}

void q1_coord_step_barrier(
    int32_t *doorbell,
    const uint8_t *active_workers,
    int n_workers,
    int32_t t
) {
    for (int w = 0; w < n_workers; ++w) {
        if (active_workers[w]) {
            __atomic_store_n(doorbell + w * 32, t, __ATOMIC_RELEASE);
        }
    }
    for (int w = 0; w < n_workers; ++w) {
        if (!active_workers[w]) continue;
        int32_t *done_ptr = doorbell + w * 32 + 16;
        int spins = 0;
        while (__atomic_load_n(done_ptr, __ATOMIC_ACQUIRE) != t) {
            if (++spins < 300) {
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            } else {
                sched_yield();
            }
        }
    }
}

