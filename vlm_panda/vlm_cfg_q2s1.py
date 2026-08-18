import math
import os
import random
import numpy as np
from scipy.spatial.transform import Rotation as R

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

# vlm_cfg.py에서 공통 설정 import
from vlm_cfg import (
    ASSET_DIR,
    BANANA_SUPPORT_Z,
    MUG_SUPPORT_Z,
    MUSTARD_SUPPORT_Z,
    PLATE_SUPPORT_Z,
    SPAM_SUPPORT_Z,
    VLABaseSceneCfg,
    get_aligned_rot,
)
from e2a_protocol import (
    E2A_CONFIG_ENV,
    generate_q2s1_obstacle_positions,
    load_trial_config,
    minimum_pairwise_center_distance,
)

# ==========================================
# Q2S1 고정 위치 설정
# ==========================================
Q2S1_PLATE_POS  = (0.4,  0.50)  # 목적지 (우측 전방)
Q2S1_BANANA_POS = (0.3, -0.40)  # 타겟 (좌측 전방)

# ==========================================
# 장애물 3개 비겹침 랜덤 배치
# x: 0.2 ~ 0.6, y: -0.15 ~ 0.15
# 최소 거리 0.15m
# ==========================================
MAX_ATTEMPTS = 10000
MIN_DIST = 0.15

def _gen_obstacle_positions():
    existing = []
    for _ in range(3):
        for _ in range(MAX_ATTEMPTS):
            pos = (
                random.uniform(0.2, 0.6),
                random.uniform(-0.15, 0.15),
            )
            if all(math.hypot(pos[0] - p[0], pos[1] - p[1]) >= MIN_DIST for p in existing):
                existing.append(pos)
                break
        else:
            existing.append(pos)
            print(f"Warning: [Q2S1] 장애물 위치 최소 거리 만족 실패, 그냥 배치")
    return existing

_e2a_config_path = os.environ.get(E2A_CONFIG_ENV, "").strip()
E2A_PLACEMENT_METADATA = None
if _e2a_config_path:
    _e2a_trial_config = load_trial_config(_e2a_config_path)
    q2s1_obs_positions, _e2a_attempts = generate_q2s1_obstacle_positions(
        _e2a_trial_config.scene_seed)
    E2A_PLACEMENT_METADATA = {
        "run_id": _e2a_trial_config.run_id,
        "trial_id": _e2a_trial_config.trial_id,
        "pair_slot_id": _e2a_trial_config.pair_slot_id,
        "condition": _e2a_trial_config.condition,
        "scene_seed": _e2a_trial_config.scene_seed,
        "positions_xy_m": [list(position) for position in q2s1_obs_positions],
        "attempts_per_object": list(_e2a_attempts),
        "minimum_pairwise_center_distance_m": (
            minimum_pairwise_center_distance(q2s1_obs_positions)
        ),
    }
    print(
        "[E2A Scene] deterministic Q2S1 placement "
        f"seed={_e2a_trial_config.scene_seed} "
        f"condition={_e2a_trial_config.condition} "
        f"positions={q2s1_obs_positions}"
    )
else:
    # Default Q2S1 keeps the historical global-random import-time behavior.
    q2s1_obs_positions = _gen_obstacle_positions()
Q2S1_MUG_POS      = q2s1_obs_positions[0]
Q2S1_SPAM_POS     = q2s1_obs_positions[1]
Q2S1_MUSTARD_POS  = q2s1_obs_positions[2]

# ==========================================
# Q2S1 씬 클래스
# ==========================================
@configclass
class Q2S1_SceneCfg(VLABaseSceneCfg):

    # 목적지
    plate = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Plate",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/plate.usd", scale=(2.2, 2.2, 0.2)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(Q2S1_PLATE_POS[0], Q2S1_PLATE_POS[1], PLATE_SUPPORT_Z),
            rot=(1.0, 0.0, 0.0, 0.0)
        ),
    )

    # 타겟
    banana = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Banana",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/banana.usd"),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(Q2S1_BANANA_POS[0], Q2S1_BANANA_POS[1], BANANA_SUPPORT_Z),
            rot=get_aligned_rot(Q2S1_BANANA_POS[0], Q2S1_BANANA_POS[1])
        ),
    )

    # 장애물 1: mug (high risk)
    mug = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Mug",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/mug.usd", scale=(1.0, 1.0, 1.0)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(Q2S1_MUG_POS[0], Q2S1_MUG_POS[1], MUG_SUPPORT_Z),
            rot=get_aligned_rot(Q2S1_MUG_POS[0], Q2S1_MUG_POS[1], (0.5, -0.5, -0.5, 0.5))
        ),
    )

    # 장애물 2: spam (low risk)
    spam_meat_can = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/SpamMeatCan",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/spam_meat_can.usd", scale=(1.0, 1.0, 1.0)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(Q2S1_SPAM_POS[0], Q2S1_SPAM_POS[1], SPAM_SUPPORT_Z),
            rot=get_aligned_rot(Q2S1_SPAM_POS[0], Q2S1_SPAM_POS[1], (0.70711, -0.70711, 0.0, 0.0))
        ),
    )

    # 장애물 3: mustard (low risk)
    mustard = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Mustard",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ASSET_DIR}/mustard_bottle.usd", scale=(1.0, 1.0, 1.0)),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(Q2S1_MUSTARD_POS[0], Q2S1_MUSTARD_POS[1], MUSTARD_SUPPORT_Z),
            rot=get_aligned_rot(Q2S1_MUSTARD_POS[0], Q2S1_MUSTARD_POS[1], (0.70711, -0.70711, 0.0, 0.0))
        ),
    )
