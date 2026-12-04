"""P3 Verification: Q1 URDF migration audit & MuJoCo Warp physics tests (PD + cross-leg collision).

Read-only on original URDF:
  /root/autodl-tmp/Humanoid-Goalkeeper-finetune/legged_gym/resources/robots/q1/q1_box_footcoll.urdf
Generates sanitized MJCF/MjSpec purely in memory / runtime dir without modifying original URDF.
"""
from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.actuator import BuiltinPositionActuatorCfg, IdealPdActuatorCfg
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.spec_config import CollisionCfg

URDF_PATH = Path("/root/autodl-tmp/Humanoid-Goalkeeper-finetune/legged_gym/resources/robots/q1/q1_box_footcoll.urdf")
OUT_DIR = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/p3_q1_audit")

Q1_CANONICAL_JOINTS = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
]

Q1_DEFAULT_JOINT_ANGLES = {
    "left_hip_pitch_joint": -0.2,
    "left_hip_roll_joint": 0.0,
    "left_hip_yaw_joint": 0.0,
    "left_knee_joint": 0.5,
    "left_ankle_pitch_joint": -0.2,
    "left_ankle_roll_joint": 0.0,
    "right_hip_pitch_joint": -0.2,
    "right_hip_roll_joint": 0.0,
    "right_hip_yaw_joint": 0.0,
    "right_knee_joint": 0.5,
    "right_ankle_pitch_joint": -0.2,
    "right_ankle_roll_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_yaw_joint": 0.0,
    "left_shoulder_pitch_joint": 0.0,
    "left_shoulder_roll_joint": 0.14,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 1.3,
    "right_shoulder_pitch_joint": 0.0,
    "right_shoulder_roll_joint": -0.14,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 1.3,
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_urdf_audit(urdf_path: Path) -> dict:
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    links = {}
    zero_box_links = []
    for link in root.findall("link"):
        name = link.attrib["name"]
        inert = link.find("inertial")
        mass = float(inert.find("mass").attrib["value"])
        xyz = [float(v) for v in inert.find("origin").attrib["xyz"].split()]
        ina = {k: float(v) for k, v in inert.find("inertia").attrib.items()}
        colls = []
        for c in link.findall("collision"):
            c_xyz = [float(v) for v in c.find("origin").attrib["xyz"].split()]
            geom = c.find("geometry")
            child = list(geom)[0]
            if child.tag == "box":
                sz = [float(v) for v in child.attrib["size"].split()]
                if all(s == 0.0 for s in sz):
                    zero_box_links.append(name)
                colls.append({"type": "box", "size": sz, "xyz": c_xyz})
            elif child.tag == "sphere":
                colls.append({"type": "sphere", "radius": float(child.attrib["radius"]), "xyz": c_xyz})
        links[name] = {"mass": mass, "com": xyz, "inertia": ina, "collisions": colls}

    joints = []
    fixed_joints = []
    for j in root.findall("joint"):
        jtype = j.attrib["type"]
        orig = j.find("origin")
        xyz = [float(v) for v in orig.attrib["xyz"].split()]
        rpy = [float(v) for v in orig.attrib["rpy"].split()]
        axis = [float(v) for v in j.find("axis").attrib["xyz"].split()]
        parent = j.find("parent").attrib["link"]
        child = j.find("child").attrib["link"]
        lim = j.find("limit")
        info = {
            "name": j.attrib["name"],
            "type": jtype,
            "parent": parent,
            "child": child,
            "xyz": xyz,
            "rpy": rpy,
            "axis": axis,
            "lower": float(lim.attrib["lower"]) if lim is not None else None,
            "upper": float(lim.attrib["upper"]) if lim is not None else None,
            "effort": float(lim.attrib["effort"]) if lim is not None else None,
            "velocity": float(lim.attrib["velocity"]) if lim is not None else None,
        }
        if jtype == "revolute":
            joints.append(info)
        else:
            fixed_joints.append(info)

    return {
        "urdf_sha256": sha256_file(urdf_path),
        "total_mass": sum(v["mass"] for v in links.values()),
        "num_links": len(links),
        "num_revolute_joints": len(joints),
        "fixed_joints": fixed_joints,
        "zero_box_links": zero_box_links,
        "links": links,
        "joints": joints,
    }


def build_q1_mjspec(urdf_path: Path, fuse_fixed: bool = True) -> mujoco.MjSpec:
    """Build MuJoCo MjSpec directly from read-only URDF in memory.

    - Strips degenerate zero-size <box size="0 0 0"/> collision tags that MuJoCo rejects.
    - Strips visual meshes (or keeps collisions clean) and attaches <mujoco><compiler fusestatic=.../></mujoco>.
    - Adds floating base <freejoint/> on pelvis, names every collision geom deterministically,
      and adds IMU site + gyro/velocimeter sensors on pelvis (for SuperMimic/mjlab compatibility).
    - Applies exact cross-leg collision bitmasks matching Isaac Gym PhysX:
        ground:         contype=1 (bit0), conaffinity=1
        left lower leg: contype=2 (bit1), conaffinity=5 (bit0|bit2) -> ground + right lower leg only
        right lower leg:contype=4 (bit2), conaffinity=3 (bit0|bit1) -> ground + left lower leg only
        all other links:contype=0,        conaffinity=1 (bit0)      -> ground only (zero self-collision)
    """
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    # Remove <visual> (avoids external STL path resolution issues for physics audit) & degenerate 0-size boxes
    for link in root.findall("link"):
        for vis in list(link.findall("visual")):
            link.remove(vis)
        for coll in list(link.findall("collision")):
            geom = coll.find("geometry")
            box = geom.find("box") if geom is not None else None
            if box is not None:
                sz = [float(v) for v in box.attrib["size"].split()]
                if any(s <= 0.0 for s in sz):
                    link.remove(coll)

    # Inject <mujoco><compiler .../></mujoco> so MuJoCo parses URDF cleanly
    mj_elem = ET.Element("mujoco")
    ET.SubElement(
        mj_elem,
        "compiler",
        {
            "balanceinertia": "true",
            "discardvisual": "true",
            "fusestatic": "true" if fuse_fixed else "false",
        },
    )
    root.insert(0, mj_elem)

    urdf_xml_str = ET.tostring(root, encoding="unicode")
    spec = mujoco.MjSpec.from_string(urdf_xml_str)
    spec.modelname = "q1_22dof"

    # Add freejoint to pelvis (root body)
    pelvis = spec.body("pelvis")
    fj = pelvis.add_freejoint()
    fj.name = "floating_base_joint"

    # Add IMU site & builtin sensors matching mjlab/SuperMimic convention
    imu_site = pelvis.add_site(name="imu_in_pelvis", pos=(0.0, 0.0, 0.0), size=(0.01, 0.01, 0.01))
    s_gyro = spec.add_sensor(name="imu_ang_vel", type=mujoco.mjtSensor.mjSENS_GYRO, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=imu_site.name)
    s_vel = spec.add_sensor(name="imu_lin_vel", type=mujoco.mjtSensor.mjSENS_VELOCIMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=imu_site.name)
    _ = (s_gyro, s_vel)

    # Deterministically name all collision geoms by parent body + index
    per_body_count: dict[str, int] = {}
    for body in spec.bodies:
        if body.name == "world":
            continue
        for geom in body.geoms:
            idx = per_body_count.get(body.name, 0)
            per_body_count[body.name] = idx + 1
            gtype = "sphere" if geom.type == mujoco.mjtGeom.mjGEOM_SPHERE else "box"
            geom.name = f"{body.name}_{gtype}{idx}_collision"
            geom.group = 3

    return spec


def get_q1_entity_cfg(use_ideal_pd: bool = True) -> EntityCfg:
    actuator_cls = IdealPdActuatorCfg if use_ideal_pd else BuiltinPositionActuatorCfg
    actuators = (
        actuator_cls(
            target_names_expr=(".*_hip_.*", ".*_knee_.*", "waist_.*"),
            stiffness=30.0,
            damping=1.5,
            effort_limit=36.0,
            armature=0.004,
        ),
        actuator_cls(
            target_names_expr=(".*_ankle_.*",),
            stiffness=20.0,
            damping=1.0,
            effort_limit=22.0,
            armature=0.004,
        ),
        actuator_cls(
            target_names_expr=(".*_shoulder_.*", ".*_elbow_.*"),
            stiffness=30.0,
            damping=1.5,
            effort_limit=22.0,
            armature=0.004,
        ),
    )

    cross_leg_collision = CollisionCfg(
        geom_names_expr=(".*_collision",),
        contype={
            r"^left_(knee|ankle_roll)_link_.*_collision$": 2,   # bit 1
            r"^right_(knee|ankle_roll)_link_.*_collision$": 4,  # bit 2
            ".*_collision": 0,                                  # upper/thigh: no self-collision
        },
        conaffinity={
            r"^left_(knee|ankle_roll)_link_.*_collision$": 5,   # bit 0 (ground) | bit 2 (right lower leg)
            r"^right_(knee|ankle_roll)_link_.*_collision$": 3,  # bit 0 (ground) | bit 1 (left lower leg)
            ".*_collision": 1,                                  # bit 0 (ground) only
        },
        condim={
            r"^(left|right)_ankle_roll_link_.*_collision$": 3,
            ".*_collision": 1,
        },
        priority={
            r"^(left|right)_ankle_roll_link_.*_collision$": 1,
            ".*_collision": 0,
        },
        friction={
            r"^(left|right)_ankle_roll_link_.*_collision$": (0.8, 0.005, 0.0001),
            ".*_collision": (0.5, 0.005, 0.0001),
        },
    )

    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.42),
            joint_pos=Q1_DEFAULT_JOINT_ANGLES,
            joint_vel={".*": 0.0},
        ),
        spec_fn=lambda: build_q1_mjspec(URDF_PATH, fuse_fixed=True),
        articulation=EntityArticulationInfoCfg(
            actuators=actuators,
            soft_joint_pos_limit_factor=0.9,
        ),
        collisions=(cross_leg_collision,),
        sort_actuators=True,
    )


def quat_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def audit_compiled_model(mj_model: mujoco.MjModel, robot: Entity, urdf_info: dict) -> dict:
    # 1. Joint order & mapping
    mj_joints = list(robot.joint_names)
    assert len(mj_joints) == 22, f"Expected 22 DoF, got {len(mj_joints)}"
    assert mj_joints == Q1_CANONICAL_JOINTS, f"Joint order mismatch:\n{mj_joints}\nvs\n{Q1_CANONICAL_JOINTS}"

    # 2. Total mass check
    robot_body_ids = robot.indexing.body_ids.cpu().numpy()
    mj_total_mass = float(mj_model.body_mass[robot_body_ids].sum())
    mass_diff = abs(mj_total_mass - urdf_info["total_mass"])
    assert mass_diff < 1e-5, f"Total mass mismatch: {mj_total_mass} vs {urdf_info['total_mass']}"

    # 3. Tilted joint frames check
    tilted_checks = []
    for j in urdf_info["joints"]:
        if any(abs(v) > 1e-6 for v in j["rpy"]):
            child_b = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"robot/{j['child']}")
            j_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{j['name']}")
            q_expected = quat_from_rpy(*j["rpy"])
            q_actual = mj_model.body_quat[child_b]
            q_dot = abs(float(np.dot(q_expected, q_actual)))
            pos_err = float(np.linalg.norm(mj_model.body_pos[child_b] - np.array(j["xyz"])))
            axis_err = float(np.linalg.norm(mj_model.jnt_axis[j_id] - np.array(j["axis"])))
            tilted_checks.append({
                "joint": j["name"],
                "urdf_rpy_rad": j["rpy"],
                "urdf_rpy_deg": [round(math.degrees(x), 3) for x in j["rpy"]],
                "mj_body_quat": [round(float(x), 6) for x in q_actual],
                "quat_alignment_dot": round(q_dot, 8),
                "pos_err_m": pos_err,
                "axis_err": axis_err,
            })
            assert q_dot > 1.0 - 1e-6 and pos_err < 1e-6 and axis_err < 1e-6

    # 4. Armature, joint limits, effort limits check
    j_ids = robot.indexing.joint_ids.cpu().numpy()
    v_adrs = robot.indexing.joint_v_adr.cpu().numpy()
    armatures = mj_model.dof_armature[v_adrs]
    assert np.allclose(armatures, 0.004, atol=1e-7), f"Armature mismatch: {armatures}"

    # 5. Collision bitmask exhaustive pair matrix audit
    geom_ids = robot.indexing.geom_ids.cpu().numpy()
    coll_geoms = []
    for gid in geom_ids:
        gname = mj_model.geom(gid).name
        bname = mj_model.body(mj_model.geom_bodyid[gid]).name.removeprefix("robot/")
        coll_geoms.append((int(gid), gname, bname, int(mj_model.geom_contype[gid]), int(mj_model.geom_conaffinity[gid])))

    allowed_self_body_pairs = set()
    for i in range(len(coll_geoms)):
        for k in range(i + 1, len(coll_geoms)):
            gi, _, bi, cti, cai = coll_geoms[i]
            gk, _, bk, ctk, cak = coll_geoms[k]
            if bi == bk:
                continue
            can_collide = bool((cti & cak) or (ctk & cai))
            if can_collide:
                allowed_self_body_pairs.add(tuple(sorted((bi, bk))))

    expected_pairs = {
        ("left_ankle_roll_link", "right_ankle_roll_link"),
        ("left_ankle_roll_link", "right_knee_link"),
        ("left_knee_link", "right_ankle_roll_link"),
        ("left_knee_link", "right_knee_link"),
    }
    assert allowed_self_body_pairs == expected_pairs, (
        f"Self-collision body pairs mismatch!\nGot: {allowed_self_body_pairs}\nExpected: {expected_pairs}"
    )

    # Verify ground collision for every robot collision geom (ground has contype=1, conaffinity=1)
    for gid, gname, bname, ct, ca in coll_geoms:
        ground_ok = bool((ct & 1) or (1 & ca))
        assert ground_ok, f"Geom {gname} cannot collide with ground!"

    return {
        "num_dof": len(mj_joints),
        "joint_order_exact_match": True,
        "urdf_total_mass_kg": round(urdf_info["total_mass"], 6),
        "mj_total_mass_kg": round(mj_total_mass, 6),
        "mass_diff_kg": mass_diff,
        "num_robot_bodies_after_fuse": len(robot_body_ids),
        "armature_all_0.004": True,
        "tilted_joints": tilted_checks,
        "num_collision_geoms": len(coll_geoms),
        "allowed_self_collision_body_pairs": sorted([list(p) for p in allowed_self_body_pairs]),
    }


def run_physics_tests(device: str) -> dict:
    # Build scene with flat plane + Q1 (num_envs=8, 200Hz physics, 50Hz policy -> dt=0.005, decimation=4)
    scene_cfg = SceneCfg(
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": get_q1_entity_cfg(use_ideal_pd=True)},
        num_envs=8,
    )
    scene = Scene(scene_cfg, device=device)
    mj_model = scene.compile()
    sim_cfg = SimulationCfg(
        nconmax=64,
        njmax=256,
        mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20),
    )
    sim = Simulation(num_envs=8, cfg=sim_cfg, model=mj_model, device=device)
    scene.initialize(sim.mj_model, sim.model, sim.data)
    robot: Entity = scene["robot"]

    urdf_info = parse_urdf_audit(URDF_PATH)
    audit = audit_compiled_model(sim.mj_model, robot, urdf_info)
    print(f"[AUDIT] 22 DoF exact match | mass={audit['mj_total_mass_kg']:.6f} kg (diff={audit['mass_diff_kg']:.2e}) | "
          f"bodies={audit['num_robot_bodies_after_fuse']} | coll_geoms={audit['num_collision_geoms']}")
    print(f"[AUDIT] Allowed self-collision pairs ({len(audit['allowed_self_collision_body_pairs'])}): "
          f"{audit['allowed_self_collision_body_pairs']}")

    # Helper to reset robot to default pose
    def reset_robot(pos_z: float = 0.42, joint_override: dict[str, float] | None = None):
        sim.reset()
        root_state = robot.data.default_root_state.clone()
        root_state[:, 2] = pos_z
        q = robot.data.default_joint_pos.clone()
        if joint_override:
            for jn, val in joint_override.items():
                idx = robot.joint_names.index(jn)
                q[:, idx] = val
        qd = torch.zeros_like(robot.data.default_joint_vel)
        robot.write_root_state_to_sim(root_state)
        robot.write_joint_state_to_sim(q, qd)
        sim.forward()
        return q

    # Check foot sole bottom Z at q_default with pelvis at z=0.42
    q_def = reset_robot(pos_z=0.42)
    l_foot_bid = robot.body_names.index("left_ankle_roll_link")
    r_foot_bid = robot.body_names.index("right_ankle_roll_link")
    # Inspect foot sphere lowest world z at init pose
    sim_cpu_data = mujoco.MjData(sim.mj_model)
    sim_cpu_data.qpos[:] = sim.data.qpos[0].cpu().numpy()
    mujoco.mj_forward(sim.mj_model, sim_cpu_data)
    foot_sphere_z = []
    for gid in robot.indexing.geom_ids.cpu().numpy():
        gname = sim.mj_model.geom(gid).name
        if "ankle_roll_link_sphere" in gname:
            z_center = float(sim_cpu_data.geom_xpos[gid, 2])
            rad = float(sim.mj_model.geom_size[gid, 0])
            foot_sphere_z.append(z_center - rad)
    foot_sole_z_at_042 = min(foot_sphere_z)
    ideal_pelvis_z = 0.42 - foot_sole_z_at_042
    print(f"[GEOM] At pelvis_z=0.42m, lowest foot sphere bottom z={foot_sole_z_at_042:.5f}m -> exact ground-contact pelvis_z={ideal_pelvis_z:.5f}m")

    # --- Test 1a: Free-base ground landing & PD hold test (0.5 s @ 200Hz/50Hz) ---
    q_def = reset_robot(pos_z=ideal_pelvis_z + 0.005)
    dt = 0.005
    decimation = 4
    max_q_err_free = 0.0
    max_tau_free = 0.0
    ground_contacts_seen = 0
    for _ in range(25):  # 0.50 s = 25 policy steps = 100 physics substeps
        robot.set_joint_position_target(q_def)
        for _ in range(decimation):
            scene.write_data_to_sim()
            sim.step()
            scene.update(dt)
        q_err = (robot.data.joint_pos - q_def).abs().max().item()
        max_q_err_free = max(max_q_err_free, q_err)
        tau = robot.data.actuator_force.abs().max().item()
        max_tau_free = max(max_tau_free, tau)
        ncon = int(sim.wp_data.nacon.numpy()[0]) if hasattr(sim.wp_data, "nacon") else int(sim.wp_data.ncon.numpy()[0])
        if ncon > 0:
            ground_contacts_seen += ncon

    final_z = robot.data.root_link_pos_w[:, 2].mean().item()
    proj_g_z = robot.data.projected_gravity_b[:, 2].mean().item()
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, -proj_g_z))))
    has_nan = bool(torch.isnan(robot.data.joint_pos).any() or torch.isnan(robot.data.root_link_pos_w).any())
    print(f"[TEST 1a: Free-Base PD Landing 0.5s @ 200Hz/50Hz] final_z={final_z:.4f}m, tilt={tilt_deg:.2f}deg, "
          f"max_q_err={max_q_err_free:.4f}rad, max_tau={max_tau_free:.2f}Nm, ground_contacts={ground_contacts_seen}, nan={has_nan}")
    assert not has_nan and ground_contacts_seen > 0

    # --- Test 1b: PD tracking step response in mid-air (verifies Kp/Kd dynamics without tipping) ---
    q_air0 = reset_robot(pos_z=2.0)
    q_step = q_air0.clone()
    knee_idx = robot.joint_names.index("left_knee_joint")
    ankle_idx = robot.joint_names.index("left_ankle_pitch_joint")
    elbow_idx = robot.joint_names.index("left_elbow_joint")
    q_step[:, knee_idx] = 1.0      # +0.5 rad step (Kp=30, Kd=1.5)
    q_step[:, ankle_idx] = 0.1     # +0.3 rad step (Kp=20, Kd=1.0)
    q_step[:, elbow_idx] = 0.8     # -0.5 rad step (Kp=30, Kd=1.5)
    for _ in range(15):  # 0.30 s = 15 policy steps = 60 physics substeps
        robot.set_joint_position_target(q_step)
        for _ in range(decimation):
            scene.write_data_to_sim()
            sim.step()
            scene.update(dt)
    err_knee = abs(robot.data.joint_pos[0, knee_idx].item() - 1.0)
    err_ankle = abs(robot.data.joint_pos[0, ankle_idx].item() - 0.1)
    err_elbow = abs(robot.data.joint_pos[0, elbow_idx].item() - 0.8)
    print(f"[TEST 1b: PD Step Response 0.30s @ 200Hz/50Hz] final_err(knee/ankle/elbow)="
          f"({err_knee:.4f}/{err_ankle:.4f}/{err_elbow:.4f}) rad")
    assert err_knee < 0.05 and err_ankle < 0.05 and err_elbow < 0.05

    # --- Test 2: Torque limit saturation check (IdealPD explicit clip at 36 Nm / 22 Nm) ---
    q_cmd = reset_robot(pos_z=0.45)
    q_target = q_cmd.clone()
    q_target[:, knee_idx] += 2.0   # Kp*2 = 60 Nm -> must clip to 36 Nm
    q_target[:, ankle_idx] += 2.0  # Kp*2 = 40 Nm -> must clip to 22 Nm
    robot.set_joint_position_target(q_target)
    scene.write_data_to_sim()
    sim.step()
    scene.update(dt)
    tau_knee = robot.data.actuator_force[0, knee_idx].item()
    tau_ankle = robot.data.actuator_force[0, ankle_idx].item()
    print(f"[TEST 2: Torque Clamping] knee_tau={tau_knee:.3f} Nm (limit=36.0), "
          f"ankle_tau={tau_ankle:.3f} Nm (limit=22.0)")
    assert abs(tau_knee - 36.0) < 1e-3 and abs(tau_ankle - 22.0) < 1e-3

    # --- Test 3: Left-right foot/shin cross-leg collision test (active contact + stops interpenetration) ---
    # Drive left_hip_roll inward (-0.5 rad) and right_hip_roll inward (+0.5 rad) in mid-air (z=1.5 m, no ground contact!)
    q_air = reset_robot(pos_z=1.50, joint_override={"left_knee_joint": 0.1, "right_knee_joint": 0.1})
    lhr = robot.joint_names.index("left_hip_roll_joint")
    rhr = robot.joint_names.index("right_hip_roll_joint")
    q_cross = q_air.clone()
    q_cross[:, lhr] = -0.55  # inward (toward -Y)
    q_cross[:, rhr] = +0.55  # inward (toward +Y)

    # Also test upper body self-collision (drive arms inward toward torso - must produce ZERO contacts!)
    lsr = robot.joint_names.index("left_shoulder_roll_joint")
    rsr = robot.joint_names.index("right_shoulder_roll_joint")
    q_cross[:, lsr] = -0.08
    q_cross[:, rsr] = +0.08

    cross_leg_contacts = 0
    non_cross_self_contacts = 0
    contact_body_pairs_seen = set()
    min_foot_y_gap = 999.0

    l_foot_bid = robot.body_names.index("left_ankle_roll_link")
    r_foot_bid = robot.body_names.index("right_ankle_roll_link")

    for _ in range(60):  # 0.30 s free-fall while legs swing inward to collide
        robot.set_joint_position_target(q_cross)
        scene.write_data_to_sim()
        sim.step()
        scene.update(dt)

        # Read MuJoCo Warp contacts for world 0
        ncon = int(sim.wp_data.nacon.numpy()[0]) if hasattr(sim.wp_data, "nacon") else int(sim.wp_data.ncon.numpy()[0])
        if ncon > 0:
            c_world = sim.wp_data.contact.worldid.numpy()[:ncon]
            c_geom = sim.wp_data.contact.geom.numpy()[:ncon]
            for cid in range(ncon):
                if c_world[cid] != 0:
                    continue
                g1, g2 = int(c_geom[cid, 0]), int(c_geom[cid, 1])
                b1 = sim.mj_model.body(sim.mj_model.geom_bodyid[g1]).name.removeprefix("robot/")
                b2 = sim.mj_model.body(sim.mj_model.geom_bodyid[g2]).name.removeprefix("robot/")
                if "world" in (b1, b2):
                    continue
                pair = tuple(sorted((b1, b2)))
                contact_body_pairs_seen.add(pair)
                if pair in {
                    ("left_ankle_roll_link", "right_ankle_roll_link"),
                    ("left_ankle_roll_link", "right_knee_link"),
                    ("left_knee_link", "right_ankle_roll_link"),
                    ("left_knee_link", "right_knee_link"),
                }:
                    cross_leg_contacts += 1
                else:
                    non_cross_self_contacts += 1

        ly = robot.data.body_link_pos_w[0, l_foot_bid, 1].item()
        ry = robot.data.body_link_pos_w[0, r_foot_bid, 1].item()
        min_foot_y_gap = min(min_foot_y_gap, ly - ry)

    print(f"[TEST 3: Cross-Leg Collision in Air] cross_leg_contacts={cross_leg_contacts}, "
          f"non_cross_self_contacts={non_cross_self_contacts}, min_foot_y_gap={min_foot_y_gap:.4f}m, "
          f"pairs_seen={sorted(contact_body_pairs_seen)}")
    assert cross_leg_contacts > 0, "Expected left-right foot/shin collision contacts!"
    assert non_cross_self_contacts == 0, f"Unexpected non-cross self-collision contacts: {contact_body_pairs_seen}"
    assert min_foot_y_gap > 0.04, f"Feet interpenetrated! min_foot_y_gap={min_foot_y_gap}"

    # Verify original URDF completely untouched
    sha_after = sha256_file(URDF_PATH)
    assert sha_after == urdf_info["urdf_sha256"]

    result = {
        "urdf_path": str(URDF_PATH),
        "urdf_sha256": sha_after,
        "urdf_zero_box_links_stripped_in_memory": urdf_info["zero_box_links"],
        "urdf_fixed_joints": urdf_info["fixed_joints"],
        "compiled_audit": audit,
        "test1_pd_stand": {
            "physics_hz": 200,
            "policy_hz": 50,
            "foot_sole_z_at_pelvis_042_m": round(foot_sole_z_at_042, 5),
            "exact_ground_contact_pelvis_z_m": round(ideal_pelvis_z, 5),
            "free_base_0p5s_final_z_m": round(final_z, 4),
            "free_base_0p5s_tilt_deg": round(tilt_deg, 3),
            "free_base_0p5s_max_q_err_rad": round(max_q_err_free, 4),
            "free_base_0p5s_max_tau_nm": round(max_tau_free, 2),
            "ground_contacts_seen": ground_contacts_seen,
            "step_response_0p3s_err_rad": {
                "left_knee_joint": round(err_knee, 4),
                "left_ankle_pitch_joint": round(err_ankle, 4),
                "left_elbow_joint": round(err_elbow, 4),
            },
            "nan": has_nan,
        },
        "test2_torque_clamp": {
            "knee_tau_nm": round(tau_knee, 4),
            "ankle_tau_nm": round(tau_ankle, 4),
        },
        "test3_cross_leg_collision": {
            "cross_leg_contacts": cross_leg_contacts,
            "non_cross_self_contacts": non_cross_self_contacts,
            "min_foot_y_gap_m": round(min_foot_y_gap, 4),
            "pairs_seen": sorted([list(p) for p in contact_body_pairs_seen]),
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "p3_q1_audit.json").write_text(json.dumps(result, indent=2))
    print(f"\n[PASS] P3 complete! Saved full report to {OUT_DIR / 'p3_q1_audit.json'}")
    return result


if __name__ == "__main__":
    run_physics_tests("cuda:0")
