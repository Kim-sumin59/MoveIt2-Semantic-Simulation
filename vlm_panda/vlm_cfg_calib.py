# ==========================================
# 🎯 [캘리브레이션] PCD X축 오차 측정용
# mug 5개를 고정 좌표에 배치
# X, Y 방향으로 분산 배치하여 오차 패턴 파악
# ==========================================
#
# 배치 좌표:
#   mug_1: X=0.30, Y=0.00   (X 가까운 거리, Y 중앙)
#   mug_2: X=0.50, Y=0.00   (X 먼 거리, Y 중앙)
#   mug_3: X=0.40, Y=0.30   (Y 양수 방향)
#   mug_4: X=0.40, Y=-0.30  (Y 음수 방향)
#   mug_5: X=0.40, Y=0.00   (X 중간, Y 중앙)
#
# 측정 방법:
#   1. Isaac Sim에서 이 씬 로드
#   2. test_pcd_fusion.py 실행
#   3. 각 Object의 Center X와 실제 좌표 비교

import math
import os
from scipy.spatial.transform import Rotation as R

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sensors import CameraCfg
from isaaclab.assets import RigidObjectCfg, AssetBaseCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from vlm_cfg import (
    get_aligned_rot,
    ASSET_DIR,
    DEFAULT_Z,
    PANDA_CONFIG,
    CAMERA_BASE_PROPS,
    OMX_F_CAMERA_LEFT_CONFIG,
    OMX_F_CAMERA_RIGHT_CONFIG,
    OMX_F_CAMERA_FRONT_CONFIG,
    OMX_F_CAMERA_RIGHT_HORIZ_CONFIG,
    SIMPLE_ROOM_CFG,
    VLABaseSceneCfg,
)

# 고정 좌표 (Isaac Sim world frame 기준)
CALIB_MUG_POSITIONS = [
    (0.30, 0.00),   # mug_1: X 가까운, Y 중앙
    (0.50, 0.00),   # mug_2: X 먼, Y 중앙
    (0.40, 0.30),   # mug_3: Y 양수
    (0.40, -0.30),  # mug_4: Y 음수
    (0.40, 0.00),   # mug_5: X 중간, Y 중앙
]

MUG_SCALE = (0.60, 1.0, 0.60)  # Q1S1과 동일한 스케일

@configclass
class CalibSceneCfg(VLABaseSceneCfg):
    """PCD 캘리브레이션용 씬 — mug 5개 고정 배치"""

    mug_1 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Mug_1",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/mug.usd", scale=MUG_SCALE),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(CALIB_MUG_POSITIONS[0][0], CALIB_MUG_POSITIONS[0][1], DEFAULT_Z),
            rot=get_aligned_rot(CALIB_MUG_POSITIONS[0][0], CALIB_MUG_POSITIONS[0][1],
                                (0.70711, -0.70711, 0.0, 0.0))
        ),
    )

    mug_2 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Mug_2",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/mug.usd", scale=MUG_SCALE),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(CALIB_MUG_POSITIONS[1][0], CALIB_MUG_POSITIONS[1][1], DEFAULT_Z),
            rot=get_aligned_rot(CALIB_MUG_POSITIONS[1][0], CALIB_MUG_POSITIONS[1][1],
                                (0.70711, -0.70711, 0.0, 0.0))
        ),
    )

    mug_3 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Mug_3",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/mug.usd", scale=MUG_SCALE),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(CALIB_MUG_POSITIONS[2][0], CALIB_MUG_POSITIONS[2][1], DEFAULT_Z),
            rot=get_aligned_rot(CALIB_MUG_POSITIONS[2][0], CALIB_MUG_POSITIONS[2][1],
                                (0.70711, -0.70711, 0.0, 0.0))
        ),
    )

    mug_4 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Mug_4",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/mug.usd", scale=MUG_SCALE),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(CALIB_MUG_POSITIONS[3][0], CALIB_MUG_POSITIONS[3][1], DEFAULT_Z),
            rot=get_aligned_rot(CALIB_MUG_POSITIONS[3][0], CALIB_MUG_POSITIONS[3][1],
                                (0.70711, -0.70711, 0.0, 0.0))
        ),
    )

    mug_5 = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Mug_5",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/mug.usd", scale=MUG_SCALE),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(CALIB_MUG_POSITIONS[4][0], CALIB_MUG_POSITIONS[4][1], DEFAULT_Z),
            rot=get_aligned_rot(CALIB_MUG_POSITIONS[4][0], CALIB_MUG_POSITIONS[4][1],
                                (0.70711, -0.70711, 0.0, 0.0))
        ),
    )


# 실제 좌표 출력 (비교용)
if __name__ == "__main__":
    print("=" * 50)
    print("캘리브레이션 물체 실제 좌표 (Isaac Sim 기준)")
    print("=" * 50)
    for i, (x, y) in enumerate(CALIB_MUG_POSITIONS, 1):
        print(f"mug_{i}: X={x:.3f}  Y={y:.3f}  Z={DEFAULT_Z}")
    print("=" * 50)
    print("test_pcd_fusion.py 실행 후 Center X,Y와 비교하세요.")