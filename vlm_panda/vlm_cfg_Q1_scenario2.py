import math
import random
import numpy as np
from scipy.spatial.transform import Rotation as R
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sensors import CameraCfg
from isaaclab.assets import RigidObjectCfg, AssetBaseCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from vlm_cfg import ASSET_DIR

def get_aligned_rot(x, y, base_quat=(1.0, 0.0, 0.0, 0.0)):
    """
    물체가 로봇의 일직선 그리퍼 방향에 수직(90도)으로 놓이도록 쿼터니언을 계산합니다.
    """
    target_yaw = math.atan2(y, x)
    target_yaw += (math.pi / 2.0) 
    
    yaw_rot = R.from_euler('z', target_yaw)
    w, ix, iy, iz = base_quat
    base_rot = R.from_quat([ix, iy, iz, w])
    
    final_rot = yaw_rot * base_rot
    quat = final_rot.as_quat()
    return (float(quat[3]), float(quat[0]), float(quat[1]), float(quat[2]))

# ==========================================
# 1. 시나리오 2: 위치 및 무작위성(Randomness) 계산
# ==========================================
# 1-1. 고정된 양 끝점 (Task Space 기반)
PLATE_POS = (0.6, 0.3)     # 도착점 (우측 전방)
BANANA_POS = (0.3, -0.3)   # 시작점 (좌측 전방)

# 1-2. 두 점의 중앙점 계산
mid_x = (PLATE_POS[0] + BANANA_POS[0]) / 2.0
mid_y = (PLATE_POS[1] + BANANA_POS[1]) / 2.0

# 1-3. 미세한 랜덤 노이즈 생성 (-3cm ~ +3cm)
noise_x1 = random.uniform(-0.03, 0.03)
noise_y1 = random.uniform(-0.03, 0.03)
noise_x2 = random.uniform(-0.03, 0.03)
noise_y2 = random.uniform(-0.03, 0.03)

# 1-4. 장애물 위치 확정 (중앙선 부근에 앞뒤로 배치)
# 두 물체가 너무 겹치지 않도록 X축 기준 거리를 조금 둡니다.
MUG_POS = (mid_x + 0.1 + noise_x1, mid_y + noise_y1)     # High Risk (약간 더 멀리)
SPAM_POS = (mid_x - 0.1 + noise_x2, mid_y + noise_y2)    # Low Risk (약간 더 가까이)

DEFAULT_Z = 0.1 

# ==========================================
# 2. 로봇 설정 (Franka Panda 7-DOF)
# ==========================================
PANDA_CONFIG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ASSET_DIR}/franka/World1.usd",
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

# ==========================================
# 3. 카메라 설정
# ==========================================
CAMERA_BASE_PROPS = CameraCfg(
    update_period=0,
    height=480,
    width=640,
    data_types=["rgb", "depth"], 
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=24.0, 
        focus_distance=400.0, 
        horizontal_aperture=20.955, 
        clipping_range=(0.1, 1.0e5)
    ),
)

OMX_F_CAMERA_LEFT_CONFIG = CAMERA_BASE_PROPS.replace(prim_path="{ENV_REGEX_NS}/WorldCamera_Left")
OMX_F_CAMERA_LEFT_CONFIG.offset = CameraCfg.OffsetCfg(pos=(0.0, 0.0, 2.0), rot=(0.000, -0.707, -0.707, 0.0))

OMX_F_CAMERA_RIGHT_CONFIG = CAMERA_BASE_PROPS.replace(prim_path="{ENV_REGEX_NS}/WorldCamera_Right")
OMX_F_CAMERA_RIGHT_CONFIG.offset = CameraCfg.OffsetCfg(pos=(0.0, 1.5, 1.0), rot=(0.0, 0.0, -0.887, 0.462))

OMX_F_CAMERA_FRONT_CONFIG = CAMERA_BASE_PROPS.replace(prim_path="{ENV_REGEX_NS}/WorldCamera_Front")
OMX_F_CAMERA_FRONT_CONFIG.offset = CameraCfg.OffsetCfg(pos=(1.5, 0.0, 0.05), rot=(-0.5, 0.5, 0.5, -0.5))

OMX_F_CAMERA_RIGHT_HORIZ_CONFIG = CAMERA_BASE_PROPS.replace(prim_path="{ENV_REGEX_NS}/WorldCamera_Right_Horiz")
OMX_F_CAMERA_RIGHT_HORIZ_CONFIG.offset = CameraCfg.OffsetCfg(pos=(0.0, 2.5, 0.05), rot=(0.0, 0.0, -0.70711, 0.70711))

# ==========================================
# 4. 배경 및 물체 설정 (계산된 위치 반영)
# ==========================================
SIMPLE_ROOM_CFG = AssetBaseCfg(
    prim_path="{ENV_REGEX_NS}/SimpleRoom",
    spawn=sim_utils.UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Environments/Simple_Room/simple_room.usd"),
    init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
)

# 1. 접시 (목적지)
PLATE_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Plate",
    spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/plate.usd", scale=(2.2, 2.2, 0.2)),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(PLATE_POS[0], PLATE_POS[1], DEFAULT_Z),
        rot=get_aligned_rot(PLATE_POS[0], PLATE_POS[1])
    ),
)

# 2. 바나나 (타겟 - 시작점)
BANANA_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Banana",
    spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/banana.usd"),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(BANANA_POS[0], BANANA_POS[1], DEFAULT_Z), 
        rot=get_aligned_rot(BANANA_POS[0], BANANA_POS[1])
    ),
)

# 3. 머그컵 (High Risk 장애물 - 중간 경로)
MUG_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Mug",
    spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/mug.usd"),
    init_state=RigidObjectCfg.InitialStateCfg(
        # pos=(MUG_POS[0], MUG_POS[1], DEFAULT_Z), 
        pos=(MUG_POS[0], MUG_POS[1], DEFAULT_Z), 
        rot=get_aligned_rot(MUG_POS[0], MUG_POS[1], (0.70711, -0.70711, 0.0, 0.0))
    ),
)

# 4. 스팸 캔 (Low Risk 장애물 - 중간 경로)
SPAM_MEAT_CAN_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/SpamMeatCan",
    spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/spam_meat_can.usd"),
    init_state=RigidObjectCfg.InitialStateCfg(
        # pos=(SPAM_POS[0], SPAM_POS[1], DEFAULT_Z), 
        pos=(SPAM_POS[0], SPAM_POS[1], DEFAULT_Z), 
        rot=get_aligned_rot(SPAM_POS[0], SPAM_POS[1], (0.70711, -0.70711, 0.0, 0.0))
    ),
)
