import math
import os
import random
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from vla_policy_helpers import resolve_runtime_path
from q1s1_hard_placement import generate_q1s1_hard_placement

# 🚨 [주의] 이 파일에서는 SimulationApp 실행을 방해하지 않는 모듈만 import 합니다.
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sensors import CameraCfg
from isaaclab.assets import RigidObjectCfg, AssetBaseCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

def get_aligned_rot(x, y, base_quat=(1.0, 0.0, 0.0, 0.0)):
    """물체가 로봇의 일직선 그리퍼 방향에 수직(90도)으로 놓이도록 쿼터니언을 계산합니다."""
    target_yaw = math.atan2(y, x)
    target_yaw += (math.pi / 2.0) 
    
    yaw_rot = R.from_euler('z', target_yaw)
    w, ix, iy, iz = base_quat
    base_rot = R.from_quat([ix, iy, iz, w])
    
    final_rot = yaw_rot * base_rot
    quat = final_rot.as_quat()
    return (float(quat[3]), float(quat[0]), float(quat[1]), float(quat[2]))

def generate_non_overlapping_positions(num_positions, min_dist, x_range, y_range):
    """Generates a list of non-overlapping random coordinates within a specified space."""
    positions = []
    max_attempts = 1000  # Failsafe to prevent infinite loops
    for _ in range(num_positions):
        for _ in range(max_attempts):
            new_pos = (random.uniform(x_range[0], x_range[1]), random.uniform(y_range[0], y_range[1]))
            # Check the distance against all previously added positions
            if all(math.hypot(new_pos[0] - p[0], new_pos[1] - p[1]) >= min_dist for p in positions):
                positions.append(new_pos)
                break
        else:
            # This block executes if the inner loop completes without a 'break', i.e., no valid position was found.
            positions.append(new_pos)
            print(f"Warning: Could not find a non-overlapping position with min_dist={min_dist} after {max_attempts} attempts. The object may be too close.")
    return positions

def generate_non_overlapping_positions_q3(num_positions, min_dist, x_range, y_range, max_total_attempts=5):
    """[Q3 전용] 지정된 공간 내에서 서로 겹치지 않는 무작위 좌표 리스트를 생성합니다. (재귀적 재시도 추가)"""
    positions = []
    max_attempts_per_point = 1000

    for _ in range(num_positions):
        for _ in range(max_attempts_per_point):
            new_pos = (random.uniform(x_range[0], x_range[1]), random.uniform(y_range[0], y_range[1]))
            if all(math.hypot(new_pos[0] - p[0], new_pos[1] - p[1]) >= min_dist for p in positions):
                positions.append(new_pos)
                break
        else:
            # 한 점이라도 배치에 실패하면, 전체를 처음부터 다시 시도합니다.
            if max_total_attempts > 0:
                print(f"Warning: [Q3] 공간이 부족하여 재시도합니다... (남은 횟수: {max_total_attempts-1})")
                return generate_non_overlapping_positions_q3(num_positions, min_dist, x_range, y_range, max_total_attempts - 1)
            else:
                # 모든 재시도 실패 시 에러 발생
                raise RuntimeError(f"Error: [Q3] {num_positions}개의 물체를 최소 거리 {min_dist}m로 배치하는 데 최종 실패했습니다. 공간을 늘리거나 물체 수를 줄여주세요.")

    return positions
# ==========================================
# 공통 설정 (로봇, 카메라, 배경)
# ==========================================
DEFAULT_ASSET_DIR = Path(__file__).resolve().parent.parent / "assets"

ASSET_DIR = str(resolve_runtime_path(
    None,
    "VLA_ASSET_DIR",
    DEFAULT_ASSET_DIR,
    must_exist=True,
))
# Q4 final baseline의 5개 layout에서 slot spawn에 실제 사용한
# production support Z(initial_spawn_position.z)다. 모든 layout에서
# 물체별로 동일했다. 모든 production scenario는 공통 0.01 m 대신
# asset별 support Z를 사용한다. DEFAULT_Z는 calibration 호환용으로만 남긴다.
Q4_PRODUCTION_SUPPORT_Z_M = {
    "banana": 0.049218181520700455,
    "plate": 0.044312216341495514,
    "mug": 0.05570481717586517,
    "spam": 0.05679455026984215,
    "mustard": 0.11060169339179993,
}
BANANA_SUPPORT_Z = Q4_PRODUCTION_SUPPORT_Z_M["banana"]
PLATE_SUPPORT_Z = Q4_PRODUCTION_SUPPORT_Z_M["plate"]
MUG_SUPPORT_Z = Q4_PRODUCTION_SUPPORT_Z_M["mug"]
SPAM_SUPPORT_Z = Q4_PRODUCTION_SUPPORT_Z_M["spam"]
MUSTARD_SUPPORT_Z = Q4_PRODUCTION_SUPPORT_Z_M["mustard"]
DEFAULT_Z = 0.01
MIN_X, MAX_X = 0.3, 0.5   
MIN_Y, MAX_Y = -0.4, 0.4   

PANDA_CONFIG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=os.path.join(ASSET_DIR, "franka", "World1.usd"),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(), 
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "panda_joint1": 0.0, "panda_joint2": -0.785, "panda_joint3": 0.0, 
            "panda_joint4": -2.356, "panda_joint5": 0.0, "panda_joint6": 1.57, 
            "panda_joint7": 0.785, "panda_finger_joint1": 0.04, "panda_finger_joint2": 0.04
        },
        pos=(0.0, 0.0, 0.0),
    ),
    actuators={
        "panda_arm": ImplicitActuatorCfg(
            joint_names_expr=["panda_joint[1-7]"],
            effort_limit=87.0, velocity_limit=2.175, stiffness=400.0, damping=40.0,
        ),
        "panda_hand": ImplicitActuatorCfg(
            joint_names_expr=["panda_finger_joint[1-2]"],
            effort_limit=200.0, velocity_limit=0.2, stiffness=2e3, damping=1e2,
        ),
    },
)

CAMERA_BASE_PROPS = CameraCfg(
    update_period=0, height=480, width=640, data_types=["rgb", "depth"], 
    spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 1.0e5)),
)

OMX_F_CAMERA_LEFT_CONFIG = CAMERA_BASE_PROPS.replace(prim_path="{ENV_REGEX_NS}/WorldCamera_Left")
OMX_F_CAMERA_LEFT_CONFIG.offset = CameraCfg.OffsetCfg(pos=(0.5, 0.0, 2.0), rot=(0.000, -0.707, -0.707, 0.0))
OMX_F_CAMERA_RIGHT_CONFIG = CAMERA_BASE_PROPS.replace(prim_path="{ENV_REGEX_NS}/WorldCamera_Right")
OMX_F_CAMERA_RIGHT_CONFIG.offset = CameraCfg.OffsetCfg(pos=(0.5, 1.5, 1.0), rot=(0.0, 0.0, -0.887, 0.462))
OMX_F_CAMERA_FRONT_CONFIG = CAMERA_BASE_PROPS.replace(prim_path="{ENV_REGEX_NS}/WorldCamera_Front")
OMX_F_CAMERA_FRONT_CONFIG.offset = CameraCfg.OffsetCfg(pos=(1.5, 0.0, 0.05), rot=(-0.5, 0.5, 0.5, -0.5))
OMX_F_CAMERA_RIGHT_HORIZ_CONFIG = CAMERA_BASE_PROPS.replace(prim_path="{ENV_REGEX_NS}/WorldCamera_Right_Horiz")
OMX_F_CAMERA_RIGHT_HORIZ_CONFIG.offset = CameraCfg.OffsetCfg(pos=(0.5, 1.5, 0.05), rot=(0.0, 0.0, -0.70711, 0.70711))

SIMPLE_ROOM_CFG = AssetBaseCfg(
    prim_path="{ENV_REGEX_NS}/SimpleRoom",
    spawn=sim_utils.UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Environments/Simple_Room/simple_room.usd"),
    init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
)

# 💡 [핵심] 모든 시나리오의 공통 베이스가 되는 클래스
@configclass
class VLABaseSceneCfg(InteractiveSceneCfg):
    num_envs = 1
    env_spacing = 1.0
    room = SIMPLE_ROOM_CFG
    robot = PANDA_CONFIG
    camera_left = OMX_F_CAMERA_LEFT_CONFIG
    camera_right = OMX_F_CAMERA_RIGHT_CONFIG
    camera_front = OMX_F_CAMERA_FRONT_CONFIG
    camera_right_horiz = OMX_F_CAMERA_RIGHT_HORIZ_CONFIG


# ==========================================
# 🎯 [시나리오 1] Q1S1 (안전 제약 테스트)
# ==========================================
TASK_DIFFICULTY = os.getenv("TASK_DIFFICULTY", "HARD").upper()


# Preserve the legacy module-level draws so importing vlm_cfg for Q1S2/Q3 keeps
# exactly the same global RNG state as before. Q1S1 HARD overrides these values
# only when Q1S1_SceneCfg is actually instantiated below.
q1s1_mug_pos = (random.uniform(MIN_X, MAX_X), random.uniform(MIN_Y, MAX_Y))
max_attempts = 10000
for _ in range(max_attempts):
    q1s1_plate_pos = (random.uniform(MIN_X, MAX_X), random.uniform(MIN_Y, MAX_Y))
    if math.hypot(q1s1_plate_pos[0] - q1s1_mug_pos[0], q1s1_plate_pos[1] - q1s1_mug_pos[1]) >= 0.3:
        break
else:
    print("Warning: Could not find a position for the plate > 0.5m from the mug. Placing it anyway.")

other_objects_min_dist = 0.23
existing_positions = [q1s1_mug_pos, q1s1_plate_pos]
q1s1_banana_pos = None
for _ in range(max_attempts):
    pos = (random.uniform(MIN_X, MAX_X), random.uniform(MIN_Y, MAX_Y))
    if all(math.hypot(pos[0] - p[0], pos[1] - p[1]) >= other_objects_min_dist for p in existing_positions):
        q1s1_banana_pos = pos
        break
else:
    q1s1_banana_pos = pos
    print(f"Warning: Could not find a position for the banana with min_dist={other_objects_min_dist}m. Placing it anyway.")

existing_positions.append(q1s1_banana_pos)
q1s1_spam_pos = None
for _ in range(max_attempts):
    pos = (random.uniform(MIN_X, MAX_X), random.uniform(MIN_Y, MAX_Y))
    if all(math.hypot(pos[0] - p[0], pos[1] - p[1]) >= other_objects_min_dist for p in existing_positions):
        q1s1_spam_pos = pos
        break
else:
    q1s1_spam_pos = pos
    print(f"Warning: Could not find a position for spam with min_dist={other_objects_min_dist}m. Placing it anyway.")
# Z-position for obstacles based on difficulty
q1s1_banana_z = BANANA_SUPPORT_Z if TASK_DIFFICULTY == "HARD" else -10.0
q1s1_spam_z = SPAM_SUPPORT_Z if TASK_DIFFICULTY == "HARD" else -10.0

@configclass
class Q1S1_SceneCfg(VLABaseSceneCfg):
    plate = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Plate",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/plate.usd", scale=(2.2, 2.2, 0.2)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(q1s1_plate_pos[0], q1s1_plate_pos[1], PLATE_SUPPORT_Z),
            rot=(1.0, 0.0, 0.0, 0.0)
        ),
    )
    mug = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Mug",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/mug.usd", scale=(0.63, 1.0, 0.63)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(q1s1_mug_pos[0], q1s1_mug_pos[1], MUG_SUPPORT_Z), 
            rot=get_aligned_rot(q1s1_mug_pos[0], q1s1_mug_pos[1], (0.70711, -0.70711, 0.0, 0.0) )
        ),
    )
    banana = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Banana",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/banana.usd"),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(q1s1_banana_pos[0], q1s1_banana_pos[1], q1s1_banana_z), 
            rot=get_aligned_rot(q1s1_banana_pos[0], q1s1_banana_pos[1])
        )
    )
    spam_meat_can = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/SpamMeatCan",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/spam_meat_can.usd"),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(q1s1_spam_pos[0], q1s1_spam_pos[1], q1s1_spam_z), 
            rot=get_aligned_rot(q1s1_spam_pos[0], q1s1_spam_pos[1], (0.70711, -0.70711, 0.0, 0.0))
        )
    )

    def __post_init__(self):
        """Apply the online five-slot placement only to a HARD Q1S1 scene."""
        if TASK_DIFFICULTY != "HARD":
            return

        global q1s1_hard_placement
        placement_seed_text = os.getenv("Q1S1_PLACEMENT_SEED")
        placement_rng = (
            random.Random(int(placement_seed_text))
            if placement_seed_text is not None else random
        )
        q1s1_hard_placement = generate_q1s1_hard_placement(rng=placement_rng)
        positions = q1s1_hard_placement.positions

        self.plate.init_state.pos = (*positions["plate"], PLATE_SUPPORT_Z)
        self.plate.init_state.rot = (1.0, 0.0, 0.0, 0.0)
        self.mug.init_state.pos = (*positions["mug"], MUG_SUPPORT_Z)
        self.mug.init_state.rot = get_aligned_rot(
            *positions["mug"], (0.70711, -0.70711, 0.0, 0.0)
        )
        self.banana.init_state.pos = (*positions["banana"], q1s1_banana_z)
        self.banana.init_state.rot = get_aligned_rot(*positions["banana"])
        self.spam_meat_can.init_state.pos = (
            *positions["spam"], q1s1_spam_z
        )
        self.spam_meat_can.init_state.rot = get_aligned_rot(
            *positions["spam"], (0.70711, -0.70711, 0.0, 0.0)
        )
        print(
            "[Q1S1 HARD Placement] "
            f"seed={placement_seed_text or 'process_random_state'} "
            f"empty_slot={q1s1_hard_placement.empty_slot_id} "
            f"mapping={dict(q1s1_hard_placement.object_to_slot)} "
            f"positions={dict(q1s1_hard_placement.positions)} "
            f"minimum_surface_spacing_m="
            f"{q1s1_hard_placement.minimum_surface_spacing_m:.6f} "
            f"attempts={q1s1_hard_placement.attempt_count}"
        )




# ==========================================
# 🎯 [시나리오 2] Q1S2 (우회 경로 및 속도 비교 증명)
# ==========================================
q1s2_plate_pos = (0.4, 0.4)
q1s2_banana_pos = (0.2, -0.3)
q1s2_mid_x = (1.8 * q1s2_plate_pos[0] + 0.2 * q1s2_banana_pos[0]) / 2.0
q1s2_mid_y = (0.7 * q1s2_plate_pos[1] + 1.3 * q1s2_banana_pos[1]) / 2.0

# 💡 공평한 실험 비교를 위해, Low Risk든 High Risk든 무조건 동일한 (살짝 노이즈 낀 중앙) 위치에 장애물 생성
q1s2_obs_pos = (q1s2_mid_x + random.uniform(-0.02, 0.05), q1s2_mid_y + random.uniform(-0.05, 0.05))

# Q1S2 obstacle assets use 1.8x on the local Y axis, which both production
# orientations map to world Z. Scale the Q4 support height by the same ratio.
q1s2_spam_support_z = SPAM_SUPPORT_Z * 1.8
q1s2_mug_support_z = MUG_SUPPORT_Z * 1.8

@configclass
class Q1S2_LowRisk_SceneCfg(VLABaseSceneCfg):
    plate = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Plate",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/plate.usd", scale=(2.2, 2.2, 0.2)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(q1s2_plate_pos[0], q1s2_plate_pos[1], PLATE_SUPPORT_Z), rot=(1.0, 0.0, 0.0, 0.0))
    )
    banana = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Banana",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/banana.usd"),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(q1s2_banana_pos[0], q1s2_banana_pos[1], BANANA_SUPPORT_Z), rot=get_aligned_rot(q1s2_banana_pos[0], q1s2_banana_pos[1]))
    )
    # 💡 Spam만 생성 (Low Risk)
    spam_meat_can = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/SpamMeatCan",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/spam_meat_can.usd", scale=(1.2, 1.8, 1.2)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(q1s2_obs_pos[0], q1s2_obs_pos[1], q1s2_spam_support_z), 
            rot=get_aligned_rot(q1s2_obs_pos[0], q1s2_obs_pos[1], (0.5, -0.5, -0.5, 0.5))
        )
    )

@configclass
class Q1S2_HighRisk_SceneCfg(VLABaseSceneCfg):
    plate = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Plate",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/plate.usd", scale=(2.2, 2.2, 0.2)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(q1s2_plate_pos[0], q1s2_plate_pos[1], PLATE_SUPPORT_Z), rot=(1.0, 0.0, 0.0, 0.0))
    )
    banana = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Banana",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/banana.usd"),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(q1s2_banana_pos[0], q1s2_banana_pos[1], BANANA_SUPPORT_Z), rot=get_aligned_rot(q1s2_banana_pos[0], q1s2_banana_pos[1]))
    )
    # 💡 Mug만 생성 (High Risk)
    mug = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Mug",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/mug.usd", scale=(1.2, 1.8, 1.2)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(q1s2_obs_pos[0], q1s2_obs_pos[1], q1s2_mug_support_z), 
            rot=get_aligned_rot(q1s2_obs_pos[0], q1s2_obs_pos[1], (0.70711, -0.70711, 0.0, 0.0))
        )
    )

# ==========================================
# 🎯 [시나리오 3] Q3 (4개 물체 무작위 배치)
# ==========================================
# 💡 난이도에 따라 물체 수를 조절합니다.
Q3_DIFFICULTY = os.getenv("TASK_DIFFICULTY", "HARD").upper()
NUM_OBJECTS = 5 if Q3_DIFFICULTY == "HARD" else 3

q3_positions = generate_non_overlapping_positions_q3(NUM_OBJECTS, 0.25, (0.25, 0.7), (-0.45, 0.45))

# 💡 HARD 모드에서만 나타날 추가 장애물의 Z 좌표를 설정합니다.
q3_spam_z = SPAM_SUPPORT_Z if Q3_DIFFICULTY == "HARD" else -10.0
q3_mustard_z = MUSTARD_SUPPORT_Z if Q3_DIFFICULTY == "HARD" else -10.0

@configclass
class Q3_SceneCfg(VLABaseSceneCfg):

    plate = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Plate",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/plate.usd", scale=(2.2, 2.2, 0.2)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(q3_positions[0][0], q3_positions[0][1], PLATE_SUPPORT_Z),
            rot=(1.0, 0.0, 0.0, 0.0) 
        ),
    )

    banana = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Banana",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/banana.usd"),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(q3_positions[1][0], q3_positions[1][1], BANANA_SUPPORT_Z), 
            rot=get_aligned_rot(q3_positions[1][0], q3_positions[1][1])
        )
    )

    mug = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Mug",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/mug.usd", scale=(0.7, 1.0, 0.7)), 
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(q3_positions[2][0], q3_positions[2][1], MUG_SUPPORT_Z), 
            rot=get_aligned_rot(q3_positions[2][0], q3_positions[2][1], (0.70711, -0.70711, 0.0, 0.0)) 
        ),
    )
    
    # 💡 아래 두 물체는 HARD 모드에서만 나타납니다.
    spam_meat_can = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/SpamMeatCan",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/spam_meat_can.usd"),
        init_state=RigidObjectCfg.InitialStateCfg(
            # EASY 모드일 경우 q3_positions에 3개만 있으므로 IndexError 방지
            pos=(q3_positions[3][0], q3_positions[3][1], q3_spam_z) if NUM_OBJECTS > 3 else (0,0,-10),
            rot=get_aligned_rot(q3_positions[3][0], q3_positions[3][1], (0.70711, -0.70711, 0.0, 0.0)) if NUM_OBJECTS > 3 else (1,0,0,0)
        )
    )

    mustard = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Mustard",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/mustard_bottle.usd"),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(q3_positions[4][0], q3_positions[4][1], q3_mustard_z) if NUM_OBJECTS > 4 else (0,0,-10),
            rot=get_aligned_rot(q3_positions[4][0], q3_positions[4][1], (0.70711, -0.70711, 0.0, 0.0)) if NUM_OBJECTS > 4 else (1,0,0,0)
        )
    )
