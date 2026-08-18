import sys
import os
import atexit
import json
from pathlib import Path
import time

isaac_sim_path = os.environ.get(
    "MOVEIT2_SEMANTIC_CONTRACT_ISAAC_SIM_ROOT",
    os.environ.get("ISAACSIM_PATH", os.environ.get("ISAAC_SIM_ROOT", "")),
)
if not isaac_sim_path or not Path(isaac_sim_path).is_dir():
    raise RuntimeError(
        "ISAAC_SIM_ROOT_UNCONFIGURED: set MOVEIT2_SEMANTIC_CONTRACT_ISAAC_SIM_ROOT to the Isaac Sim "
        "installation root (see MoveIt2-Semantic-Contract/.moveit2_semantic_contract.env.example).")
isaac_sim_path = str(Path(isaac_sim_path).resolve())
isaac_ext_path = os.path.join(isaac_sim_path, "exts/isaacsim.simulation_app")

for p in [isaac_ext_path, os.path.join(isaac_sim_path, "exts/isaacsim.core.nodes"), os.path.join(isaac_sim_path, "kit/kernel/py")]:
    if p not in sys.path:
        sys.path.insert(0, p)

import isaacsim
try:
    from isaacsim.simulation_app import SimulationApp
    isaacsim.SimulationApp = SimulationApp
    isaacsim.__file__ = os.path.join(isaac_ext_path, "isaacsim/__init__.py")
    print(f"[SUCCESS] SimulationApp linked & Path injected!")
except ImportError as e:
    print(f"[ERROR] {e}")
    
if isaac_ext_path not in sys.path:
    sys.path.insert(0, isaac_ext_path)
sys.path = [p for p in sys.path if "/opt/ros/humble" not in p]
os.environ["ROS_DISTRO"] = "humble"

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Isaac Lab MoveIt2 Semantic Contract Simulation Runner")
parser.add_argument("--scenario", type=str, default="Q3", choices=["Q1S1", "Q1S2_LOW", "Q1S2_HIGH", "Q3","CALIB", "Q2S2", "Q2S1"], help="Experiment Scenario to run")
parser.add_argument("--difficulty", type=str, default="HARD", choices=["EASY", "HARD", "easy", "hard"], help="Q1S1 태스크 난이도")
parser.add_argument(
    "--e2a-config",
    type=str,
    default="",
    help="Validated E2a Q2S1 trial config; empty keeps every legacy path off",
)
parser.add_argument(
    "--p4b-ground-truth-output",
    type=str,
    default="",
    help="Optional read-only scene snapshot output used by P4B evidence",
)
parser.add_argument(
    "--p4b-camera-shm-metadata",
    type=str,
    default="",
    help="Optional P4B shared-memory camera metadata output",
)
parser.add_argument(
    "--p4b-target-mug-position-m",
    type=float,
    nargs=3,
    default=None,
    metavar=("X", "Y", "Z"),
    help="Optional deterministic P4B-only mug root position in world metres",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

os.environ["TASK_DIFFICULTY"] = args_cli.difficulty.upper()
if args_cli.e2a_config:
    if args_cli.scenario != "Q2S1":
        parser.error("--e2a-config is valid only with --scenario Q2S1")
    from e2a_protocol import E2A_CONFIG_ENV, load_trial_config

    _e2a_preflight = load_trial_config(args_cli.e2a_config)
    os.environ[E2A_CONFIG_ENV] = str(_e2a_preflight.source_path)

app_launcher = AppLauncher(
    args_cli,
    enable_ros2_bridge=not bool(args_cli.p4b_camera_shm_metadata),
)
simulation_app = app_launcher.app

import omni.graph.core as og
import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene

from vlm_cfg import (
    Q1S1_SceneCfg,
    Q1S2_LowRisk_SceneCfg,
    Q1S2_HighRisk_SceneCfg,
    Q3_SceneCfg,
    get_aligned_rot,
)
from vlm_cfg_calib import CalibSceneCfg
from vlm_cfg_q2s2 import Q2S2_SceneCfg


def _e2a_activate_contact_reporters_preserve_sleep(
        prim_path, threshold=0.0, stage=None):
    """Spawn-time ContactReportAPI activation without dynamics mutation."""
    from pxr import PhysxSchema, UsdPhysics

    stage = stage or sim_utils.get_current_stage()
    root = stage.GetPrimAtPath(prim_path)
    if not root.IsValid():
        raise ValueError(f"E2A_CONTACT_SPAWN_ROOT_NOT_FOUND:{prim_path}")
    pending = [root]
    count = 0
    while pending:
        prim = pending.pop(0)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            api = (PhysxSchema.PhysxContactReportAPI.Get(stage, prim.GetPath())
                   if prim.HasAPI(PhysxSchema.PhysxContactReportAPI)
                   else PhysxSchema.PhysxContactReportAPI.Apply(prim))
            api.CreateThresholdAttr().Set(float(threshold))
            count += 1
        else:
            pending.extend(prim.GetChildren())
    if count == 0:
        raise ValueError(f"E2A_CONTACT_SPAWN_RIGID_BODY_NOT_FOUND:{prim_path}")
    return True


def setup_ros2_graph(robot_prim_path, base_env_path):
    import omni.replicator.core as rep
    from isaacsim.core.utils.extensions import enable_extension
    
    enable_extension("omni.replicator.core")
    enable_extension("isaacsim.ros2.bridge")
    
    rp_l = rep.create.render_product(f"{base_env_path}/WorldCamera_Left", (640, 480))
    rp_r = rep.create.render_product(f"{base_env_path}/WorldCamera_Right", (640, 480))
    rp_f = rep.create.render_product(f"{base_env_path}/WorldCamera_Front", (640, 480))
    rp_rh = rep.create.render_product(f"{base_env_path}/WorldCamera_Right_Horiz", (640, 480))
    try:
        og.Controller.edit(
            {"graph_path": "/World/ROS2_Bridge_Graph", "evaluator_name": "execution"},
            {
                og.Controller.Keys.CREATE_NODES: [
                    ("OnTick", "omni.graph.action.OnTick"),
                    ("SimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                    ("PubJoint", "isaacsim.ros2.bridge.ROS2PublishJointState"),
                    ("SubJoint", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
                    ("ArtCtrl", "isaacsim.core.nodes.IsaacArticulationController"),
                    ("CamLRGB", "isaacsim.ros2.bridge.ROS2CameraHelper"),   
                    ("CamLDepth", "isaacsim.ros2.bridge.ROS2CameraHelper"),  
                    ("CamRRGB", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                    ("CamRDepth", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                    ("CamFRGB", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                    ("CamFDepth", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                    ("CamRHDepth", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                    ("PubClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
                ],
                og.Controller.Keys.CONNECT: [
                    ("OnTick.outputs:tick", "PubJoint.inputs:execIn"),
                    ("OnTick.outputs:tick", "SubJoint.inputs:execIn"),
                    ("OnTick.outputs:tick", "ArtCtrl.inputs:execIn"),
                    ("OnTick.outputs:tick", "CamLRGB.inputs:execIn"),
                    ("OnTick.outputs:tick", "CamLDepth.inputs:execIn"),
                    ("OnTick.outputs:tick", "CamRRGB.inputs:execIn"), 
                    ("OnTick.outputs:tick", "CamRDepth.inputs:execIn"),
                    ("OnTick.outputs:tick", "CamFRGB.inputs:execIn"),
                    ("OnTick.outputs:tick", "CamFDepth.inputs:execIn"),
                    ("OnTick.outputs:tick", "CamRHDepth.inputs:execIn"),
                    ("SimTime.outputs:simulationTime", "PubJoint.inputs:timeStamp"),
                    ("SubJoint.outputs:positionCommand", "ArtCtrl.inputs:positionCommand"),
                    ("OnTick.outputs:tick", "PubClock.inputs:execIn"),      # ← 추가
                    ("SimTime.outputs:simulationTime", "PubClock.inputs:timeStamp"),
                ],
                og.Controller.Keys.SET_VALUES: [
                    ("PubJoint.inputs:targetPrim", [robot_prim_path]), 
                    ("ArtCtrl.inputs:targetPrim", [robot_prim_path]), 
                    
                    ("ArtCtrl.inputs:jointNames", [
                        "panda_joint1", "panda_joint2", "panda_joint3", 
                        "panda_joint4", "panda_joint5", "panda_joint6", "panda_joint7",
                        "panda_finger_joint1", "panda_finger_joint2"
                    ]),

                    ("SubJoint.inputs:topicName", "/joint_commands"),
                    ("CamLRGB.inputs:renderProductPath", rp_l.path), ("CamLRGB.inputs:topicName", "/rgb_left"), ("CamLRGB.inputs:type", "rgb"),
                    ("CamLDepth.inputs:renderProductPath", rp_l.path), ("CamLDepth.inputs:topicName", "/depth_left"), ("CamLDepth.inputs:type", "depth"),
                    ("CamRRGB.inputs:renderProductPath", rp_r.path), ("CamRRGB.inputs:topicName", "/rgb_right"), ("CamRRGB.inputs:type", "rgb"),
                    ("CamRDepth.inputs:renderProductPath", rp_r.path), ("CamRDepth.inputs:topicName", "/depth_right"), ("CamRDepth.inputs:type", "depth"),
                    ("CamFRGB.inputs:renderProductPath", rp_f.path), ("CamFRGB.inputs:topicName", "/rgb_front"), ("CamFRGB.inputs:type", "rgb"),
                    ("CamFDepth.inputs:renderProductPath", rp_f.path), ("CamFDepth.inputs:topicName", "/depth_front"), ("CamFDepth.inputs:type", "depth"),
                    ("CamRHDepth.inputs:renderProductPath", rp_rh.path), ("CamRHDepth.inputs:topicName", "/depth_right_horiz"), ("CamRHDepth.inputs:type", "depth"),
                ],
            },
        )
        print(f"[SUCCESS] ROS 2 Bridge Linked (Triple Camera Mode!)")
    except Exception as e:
        print(f"[ERROR] 그래프 생성 실패: {e}")

def main():
    sim_cfg = sim_utils.SimulationCfg(
        device="cpu",
        use_fabric=False,
        enable_scene_query_support=True, 
        render_interval=2
    )
    sim = sim_utils.SimulationContext(sim_cfg)
    
    if args_cli.scenario == "Q1S1":
        scene_cfg = Q1S1_SceneCfg()
        if args_cli.p4b_target_mug_position_m is not None:
            if not args_cli.p4b_camera_shm_metadata:
                raise RuntimeError(
                    "P4B_TARGET_OVERRIDE_REQUIRES_CAMERA_SHM_MODE"
                )
            mug_x, mug_y, mug_z = args_cli.p4b_target_mug_position_m
            scene_cfg.mug.init_state.pos = (mug_x, mug_y, mug_z)
            scene_cfg.mug.init_state.rot = get_aligned_rot(
                mug_x, mug_y, (0.70711, -0.70711, 0.0, 0.0)
            )
    elif args_cli.scenario == "Q1S2_LOW":
        scene_cfg = Q1S2_LowRisk_SceneCfg()
    elif args_cli.scenario == "Q1S2_HIGH":
        scene_cfg = Q1S2_HighRisk_SceneCfg()
    elif args_cli.scenario == "CALIB":
        scene_cfg = CalibSceneCfg()
    elif args_cli.scenario == "Q2S1":
        from vlm_cfg_q2s1 import Q2S1_SceneCfg
        scene_cfg = Q2S1_SceneCfg()
    elif args_cli.scenario == "Q2S2":
        scene_cfg = Q2S2_SceneCfg()
    else:
        scene_cfg = Q3_SceneCfg()

    restore_contact_helper = None
    if args_cli.e2a_config:
        # Isaac Lab's stock activate_contact_sensors helper also forces the
        # rigid-body sleep threshold to zero.  E2a must not change dynamics, so
        # only its spawn-time callback is scoped to the API-only helper above.
        from isaaclab.sim.schemas import schemas as schema_helpers

        restore_contact_helper = schema_helpers.activate_contact_sensors
        schema_helpers.activate_contact_sensors = (
            _e2a_activate_contact_reporters_preserve_sleep)
        for asset_name in (
                "robot", "banana", "plate", "mug", "spam_meat_can",
                "mustard"):
            getattr(scene_cfg, asset_name).spawn.activate_contact_sensors = True
    try:
        scene = InteractiveScene(cfg=scene_cfg)
    finally:
        if restore_contact_helper is not None:
            schema_helpers.activate_contact_sensors = restore_contact_helper
    sim.set_camera_view(eye=[1.5, 1.5, 1.5], target=[0.0, 0.0, 0.0])
    
    e2a_observer = None
    if args_cli.e2a_config:
        from e2a_isaac_observer import E2AIsaacObserver

        e2a_observer = E2AIsaacObserver(args_cli.e2a_config, scene, sim)
        atexit.register(e2a_observer.close)

    sim.play()

    camera_writer = None
    if args_cli.p4b_camera_shm_metadata:
        from p4b_camera_shm import CameraShmWriter

        camera_writer = CameraShmWriter(
            args_cli.p4b_camera_shm_metadata,
            os.getenv("ROS_DOMAIN_ID", "58"),
        )
        atexit.register(camera_writer.close)
        print(
            "[P4B Camera Shared Memory] "
            f"metadata={args_cli.p4b_camera_shm_metadata} "
            f"name={camera_writer.name}"
        )
    else:
        robot_path = scene.articulations["robot"].root_physx_view.prim_paths[0]
        setup_ros2_graph(robot_path, "/World/envs/env_0")

    if e2a_observer is not None:
        sim.reset()
        e2a_observer.activate_after_reset()

    print(f"[INFO] {args_cli.scenario} 시나리오 환경 세팅 완료!")

    ground_truth_written = False
    frame_count = 0
    sim_time_s = 0.0
    sim_dt_s = float(sim.get_physics_dt())
    last_camera_publish_monotonic = 0.0
    while simulation_app.is_running():
        if e2a_observer is not None:
            e2a_observer.before_physics_step()
        sim.step(render=True)
        if e2a_observer is not None:
            scene.update(sim_dt_s)
            e2a_observer.after_physics_step()
        frame_count += 1
        sim_time_s += sim_dt_s
        now_monotonic = time.monotonic()
        if (
            camera_writer is not None
            and frame_count >= 10
            and now_monotonic - last_camera_publish_monotonic >= 0.1
        ):
            camera_writer.publish({
                "l_rgb": scene["camera_left"].data.output["rgb"][0]
                .detach().cpu().numpy(),
                "l_depth": scene["camera_left"].data.output["depth"][0]
                .detach().cpu().numpy(),
                "r_rgb": scene["camera_right"].data.output["rgb"][0]
                .detach().cpu().numpy(),
                "r_depth": scene["camera_right"].data.output["depth"][0]
                .detach().cpu().numpy(),
                "f_rgb": scene["camera_front"].data.output["rgb"][0]
                .detach().cpu().numpy(),
                "f_depth": scene["camera_front"].data.output["depth"][0]
                .detach().cpu().numpy(),
                "rh_depth": scene["camera_right_horiz"].data.output["depth"][0]
                .detach().cpu().numpy(),
            })
            last_camera_publish_monotonic = now_monotonic
        if (
            args_cli.p4b_ground_truth_output
            and not ground_truth_written
            and frame_count >= 10
        ):
            try:
                import omni.usd
                from pxr import Usd, UsdGeom

                stage = omni.usd.get_context().get_stage()
                bbox_cache = UsdGeom.BBoxCache(
                    Usd.TimeCode.Default(),
                    [UsdGeom.Tokens.default_],
                    useExtentsHint=True,
                )
                objects = []
                for object_id, rigid_object in scene.rigid_objects.items():
                    prim_path = rigid_object.root_physx_view.prim_paths[0]
                    aligned = bbox_cache.ComputeWorldBound(
                        stage.GetPrimAtPath(prim_path)
                    ).ComputeAlignedRange()
                    minimum = aligned.GetMin()
                    maximum = aligned.GetMax()
                    objects.append({
                        "object_id": str(object_id),
                        "prim_path": str(prim_path),
                        "bbox_3d_world_m": [
                            float((minimum[i] + maximum[i]) * 0.5)
                            for i in range(3)
                        ] + [
                            float(maximum[i] - minimum[i])
                            for i in range(3)
                        ],
                        "root_position_world_m": [
                            float(value)
                            for value in rigid_object.data.root_pos_w[0].tolist()
                        ],
                    })
                document = {
                    "scope": "P4B_ISAAC_SCENE_GROUND_TRUTH",
                    "scenario": args_cli.scenario,
                    "difficulty": args_cli.difficulty,
                    "scene_random_seed": os.getenv("VLA_SCENE_RANDOM_SEED"),
                    "frame": "world",
                    "unit": "m",
                    "objects": objects,
                    "p4b_target_override": {
                        "object_id": "mug",
                        "root_position_world_m": list(
                            args_cli.p4b_target_mug_position_m
                        ),
                    } if args_cli.p4b_target_mug_position_m else None,
                }
                output = Path(args_cli.p4b_ground_truth_output).resolve()
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(
                    json.dumps(document, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                print(
                    "[P4B Ground Truth] "
                    f"objects={len(objects)} output={output}"
                )
                ground_truth_written = True
            except Exception as error:
                print(f"[P4B Ground Truth] capture failed: {error}")

    if camera_writer is not None:
        camera_writer.close()
    if e2a_observer is not None:
        e2a_observer.close()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        simulation_app.close()
