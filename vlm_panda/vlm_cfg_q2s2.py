# ==========================================
# 🎯 [Q2S2] Policy TTL 검증 실험
# mug: (0.4+noise, 0.5) → destination: (0.4+noise, -0.5)
# carry 경로가 (0.4, 0.0)을 통과 → 장애물 주입 위치
# ==========================================

import math
import random
from scipy.spatial.transform import Rotation as R

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.utils import configclass

from vlm_cfg import (
    get_aligned_rot,
    ASSET_DIR,
    MUG_SUPPORT_Z,
    PLATE_SUPPORT_Z,
    VLABaseSceneCfg,
)

# X 방향 노이즈 (최대 0.1)
noise_x = random.uniform(-0.1, 0.1)

@configclass
class Q2S2_SceneCfg(VLABaseSceneCfg):
    """
    Policy TTL 검증 실험 씬.

    mug  → (0.4+noise,  0.4, Q4-derived support Z): 출발지
    plate → (0.4+noise, -0.4, Q4-derived support Z): 목적지
    carry 경로가 (0.4, 0.0)을 통과
    → CARRY_START 후 1초에 [0.4, 0.0, 0.2] 장애물 주입

    실험:
        policy ttl 0   → baseline (제약 없음)
        policy ttl 90  → ours (90초 유지)
        inject on
        mug 잡아 plate
        inject off
    """

    mug = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Mug",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ASSET_DIR}/mug.usd",
            scale=(0.60, 1.0, 0.60)
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.4 + noise_x, 0.4, MUG_SUPPORT_Z),
            rot=get_aligned_rot(0.4 + noise_x, 0.4, (0.70711, -0.70711, 0.0, 0.0))
        ),
    )

    plate = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Plate",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ASSET_DIR}/plate.usd",
            scale=(2.2, 2.2, 0.2)
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.4 + noise_x, -0.4, PLATE_SUPPORT_Z),
            rot=(1.0, 0.0, 0.0, 0.0)
        ),
    )


if __name__ == "__main__":
    print("=" * 50)
    print("Q2S2 씬 좌표")
    print("=" * 50)
    print(f"noise_x:     {noise_x:.3f}")
    print(f"mug:         X={0.4 + noise_x:.3f}  Y= 0.5  Z={MUG_SUPPORT_Z}")
    print(f"plate:       X={0.4 + noise_x:.3f}  Y=-0.5  Z={PLATE_SUPPORT_Z}")
    print(f"장애물 주입:  X=0.4  Y= 0.0  Z=0.2 (고정)")
    print("=" * 50)
    print("실험 순서:")
    print("  policy ttl 0  → inject on → mug 잡아 plate → inject off")
    print("  policy ttl 90 → inject on → mug 잡아 plate → inject off")
