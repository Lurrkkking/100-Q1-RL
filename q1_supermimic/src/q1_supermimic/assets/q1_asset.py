"""Q1 22-DoF Humanoid asset builder and constants for mjlab / MuJoCo Warp.

Reads the original URDF strictly read-only without modification:
  /root/autodl-tmp/Humanoid-Goalkeeper-finetune/legged_gym/resources/robots/q1/q1_box_footcoll.urdf
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
# Lazy-imported inside get_q1_entity_cfg() so non-mjlab training/export never loads mujoco_warp

Q1_URDF_PATH = Path(
    "/root/autodl-tmp/Humanoid-Goalkeeper-finetune/legged_gym/resources/robots/q1/q1_box_footcoll.urdf"
)
Q1_MESH_DIR = Q1_URDF_PATH.parent / "meshes"

# Exact 22-DoF canonical hardware / URDF DFS order
Q1_CANONICAL_JOINT_NAMES: tuple[str, ...] = (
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
)

# Original Q1 default standing pose [rad] (matches Q1GoalkeeperRobotCfg & AMP expert default_dof_pos)
Q1_DEFAULT_JOINT_ANGLES: dict[str, float] = {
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

# Action scale matching original Q1 real-robot deploy contract: q_target = q_default + 0.25 * action
Q1_ACTION_SCALE: float = 0.25
# Smooth bounded action range: ±8.0 * 0.25 = ±2.0 rad around q_default (covers 100% Q1 ROM)
Q1_ACTION_BOUND: float = 8.0

# Verified ground-contact pelvis Z at q_default is 0.42324 m; spawn at 0.425 m (+1.76 mm clearance)
Q1_INIT_POS_Z: float = 0.425

# Foot sole sphere bottom offset below ankle_roll_link origin: z=-0.032 - radius(0.008) = -0.040 m
Q1_FOOT_SOLE_Z_OFFSET: float = 0.040

# Bodies tracked by differentiable FK (feet for gait/clearance/spacing + elbows for AMP)
Q1_FK_BODY_NAMES: tuple[str, ...] = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_elbow_link",
    "right_elbow_link",
)

# Original Q1 effort limits [Nm] in canonical order (for telemetry & saturation audit)
Q1_EFFORT_LIMITS_CANON: tuple[float, ...] = (
    36.0, 36.0, 36.0, 36.0, 22.0, 22.0,  # left leg
    36.0, 36.0, 36.0, 36.0, 22.0, 22.0,  # right leg
    36.0, 36.0,                          # waist
    22.0, 22.0, 22.0, 22.0,              # left arm
    22.0, 22.0, 22.0, 22.0,              # right arm
)


def build_q1_mjspec(
    urdf_path: Path = Q1_URDF_PATH,
    include_visuals: bool = False,
) -> mujoco.MjSpec:
    """Build MuJoCo MjSpec in memory from the read-only Q1 URDF.

    - Strips the 6 degenerate zero-size <box size="0 0 0"/> collision tags rejected by MuJoCo.
    - Preserves all masses, inertias, tilted joint frames (±20 deg hips, ±5 deg shoulders),
      and all 26 valid collision geoms (incl. 1 box + 4 corner spheres per foot).
    - Adds floating base freejoint and IMU site/sensors on pelvis.
    """
    assert urdf_path.exists(), f"Missing Q1 URDF: {urdf_path}"
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    for link in root.findall("link"):
        if not include_visuals:
            for vis in list(link.findall("visual")):
                link.remove(vis)
        else:
            for vis in link.findall("visual"):
                mesh = vis.find("geometry/mesh")
                if mesh is not None and "filename" in mesh.attrib:
                    fname = Path(mesh.attrib["filename"]).name
                    mesh.attrib["filename"] = fname
        for coll in list(link.findall("collision")):
            geom = coll.find("geometry")
            box = geom.find("box") if geom is not None else None
            if box is not None:
                sz = [float(v) for v in box.attrib["size"].split()]
                if any(s <= 0.0 for s in sz):
                    link.remove(coll)

    mj_elem = ET.Element("mujoco")
    compiler_attrs = {
        "balanceinertia": "true",
        "discardvisual": "false" if include_visuals else "true",
        "fusestatic": "true",
    }
    if include_visuals:
        compiler_attrs["meshdir"] = str(Q1_MESH_DIR.resolve())
        compiler_attrs["strippath"] = "true"
    ET.SubElement(mj_elem, "compiler", compiler_attrs)
    root.insert(0, mj_elem)

    urdf_xml_str = ET.tostring(root, encoding="unicode")
    spec = mujoco.MjSpec.from_string(urdf_xml_str)
    spec.modelname = "q1_22dof"

    pelvis = spec.body("pelvis")
    fj = pelvis.add_freejoint()
    fj.name = "floating_base_joint"

    # Tracking camera & light for rendering/Viser
    pelvis.add_light(pos=(0.0, 0.0, 2.0), mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM, castshadow=False)
    pelvis.add_camera(
        name="track",
        pos=(1.2, -1.0, 0.4),
        xyaxes=(0.64, 0.77, 0.0, -0.18, 0.15, 0.97),
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )

    imu_site = pelvis.add_site(name="imu_in_pelvis", pos=(0.0, 0.0, 0.0), size=(0.01, 0.01, 0.01))
    spec.add_sensor(
        name="imu_ang_vel",
        type=mujoco.mjtSensor.mjSENS_GYRO,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname=imu_site.name,
    )
    spec.add_sensor(
        name="imu_lin_vel",
        type=mujoco.mjtSensor.mjSENS_VELOCIMETER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname=imu_site.name,
    )
    spec.add_sensor(
        name="imu_lin_acc",
        type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname=imu_site.name,
    )

    # Deterministically name collision geoms (and separate visual geoms when included)
    per_body_coll: dict[str, int] = {}
    per_body_vis: dict[str, int] = {}
    for body in spec.bodies:
        if body.name == "world":
            continue
        for geom in body.geoms:
            if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
                idx = per_body_vis.get(body.name, 0)
                per_body_vis[body.name] = idx + 1
                geom.name = f"{body.name}_visual{idx}"
                geom.group = 2
                geom.contype = 0
                geom.conaffinity = 0
            else:
                idx = per_body_coll.get(body.name, 0)
                per_body_coll[body.name] = idx + 1
                gtype = "sphere" if geom.type == mujoco.mjtGeom.mjGEOM_SPHERE else "box"
                geom.name = f"{body.name}_{gtype}{idx}_collision"
                geom.group = 3

    return spec


def get_q1_entity_cfg(
    use_ideal_pd: bool = True,
    include_visuals: bool = False,
):
    from mjlab.actuator import BuiltinPositionActuatorCfg, IdealPdActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
    from mjlab.utils.spec_config import CollisionCfg
    """Create verified Q1 22-DoF EntityCfg with original PD, armature, limits, and cross-leg collision."""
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

    # Exact cross-leg + ipsilateral elbow-to-pelvis/thigh self-collision filter:
    #   ground:                         contype=1   (bit0), conaffinity=1
    #   left lower leg (knee/ankle):    contype=2   (bit1), conaffinity=5   (bit0 | bit2)
    #   right lower leg (knee/ankle):   contype=4   (bit2), conaffinity=3   (bit0 | bit1)
    #   left elbow/forearm:             contype=8   (bit3), conaffinity=97  (bit0 | bit5 | bit6)
    #   right elbow/forearm:            contype=16  (bit4), conaffinity=161 (bit0 | bit5 | bit7)
    #   pelvis:                         contype=32  (bit5), conaffinity=25  (bit0 | bit3 | bit4)
    #   left thigh (hip_roll/hip_yaw):  contype=64  (bit6), conaffinity=9   (bit0 | bit3)
    #   right thigh (hip_roll/hip_yaw): contype=128 (bit7), conaffinity=17  (bit0 | bit4)
    #   other links:                    contype=0,          conaffinity=1   (bit0 only)
    cross_leg_collision = CollisionCfg(
        geom_names_expr=(".*_collision",),
        contype={
            r"^left_(knee|ankle_roll)_link_.*_collision$": 2,
            r"^right_(knee|ankle_roll)_link_.*_collision$": 4,
            r"^left_elbow_link_.*_collision$": 8,
            r"^right_elbow_link_.*_collision$": 16,
            r"^pelvis_.*_collision$": 32,
            r"^left_hip_(roll|yaw)_link_.*_collision$": 64,
            r"^right_hip_(roll|yaw)_link_.*_collision$": 128,
            ".*_collision": 0,
        },
        conaffinity={
            r"^left_(knee|ankle_roll)_link_.*_collision$": 5,
            r"^right_(knee|ankle_roll)_link_.*_collision$": 3,
            r"^left_elbow_link_.*_collision$": 97,
            r"^right_elbow_link_.*_collision$": 161,
            r"^pelvis_.*_collision$": 25,
            r"^left_hip_(roll|yaw)_link_.*_collision$": 9,
            r"^right_hip_(roll|yaw)_link_.*_collision$": 17,
            ".*_collision": 1,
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
            pos=(0.0, 0.0, Q1_INIT_POS_Z),
            joint_pos=Q1_DEFAULT_JOINT_ANGLES,
            joint_vel={".*": 0.0},
        ),
        spec_fn=lambda: build_q1_mjspec(Q1_URDF_PATH, include_visuals=include_visuals),
        articulation=EntityArticulationInfoCfg(
            actuators=actuators,
            soft_joint_pos_limit_factor=0.9,
        ),
        collisions=(cross_leg_collision,),
        sort_actuators=True,
    )
