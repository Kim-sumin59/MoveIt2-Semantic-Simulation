"""MoveIt2 Semantic Contract ROS 2 VLA agent for bounded semantic planning and geometry updates."""

from __future__ import annotations

import json
import os
import queue
import re
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import open3d as o3d
from scipy.optimize import linear_sum_assignment
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation as R

try:
    import torch
    _HAS_TORCH = torch.cuda.is_available()
    _TC_DEVICE = torch.device("cuda") if _HAS_TORCH else torch.device("cpu")
except ImportError:
    _HAS_TORCH = False
    _TC_DEVICE = None

import torch
from PIL import Image as PILImage
from huggingface_hub.constants import HF_HUB_CACHE
from transformers import (
    AutoProcessor,
    PaliGemmaForConditionalGeneration,
)
from vla_policy_helpers import (
    GROUNDING_DINO_MODEL_ID,
    COMMAND_SCHEMA_VERSION,
    build_virtual_wall_remove_obstacles,
    NAMING_PROMPT,
    PALIGEMMA_GENERATION_ARGUMENTS,
    PALIGEMMA_MODEL_ID,
    PRODUCTION_ROBOT_KEYWORDS,
    UPRIGHT_PROMPT,
    decode_generated_answer,
    parse_cli_bare_object_move_command,
    parse_cli_coordinate_command,
    parse_cli_task_command,
    parse_production_fragility,
    parse_production_name,
    parse_production_upright,
    reduced_retry_speed_scaling,
    resolve_runtime_path,
    validate_safety_margin_m,
    validate_command_payload,
    virtual_wall_collision_id,
)
from e2a_protocol import active_blackout_index

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from sensor_msgs.msg import Image as ROSImage
from cv_bridge import CvBridge



def _load_hf_pretrained(
    loader,
    model_id: str,
    *,
    local_files_only: bool,
    cache_path: str,
    **kwargs,
):
    try:
        return loader.from_pretrained(
            model_id,
            local_files_only=local_files_only,
            **kwargs,
        )
    except Exception as exc:
        if not local_files_only:
            raise
        raise RuntimeError(
            "VLM_LOCAL_CACHE_INCOMPLETE: "
            f"model_id='{model_id}' local_files_only=True "
            f"cache_path='{cache_path}'. The local Hugging Face cache may be "
            "incomplete, or HOME/HF_HOME/HF_HUB_CACHE may point to the wrong "
            "location. No online fallback was attempted."
        ) from exc

IMG_W: int   = 640
IMG_H: int   = 480
FX: float    = (24.0 / 20.955) * IMG_W  
FY: float    = FX
CX: float    = IMG_W / 2.0
CY: float    = IMG_H / 2.0

DEPTH_MIN_PER_CAM: list = [
    1.00,   # tf_l  
    0.30,   # tf_f  
    0.30,   # tf_rh 
]

DEPTH_MAX_PER_CAM: list = [
    2.00,   # tf_l  
    1.70,   # tf_f  
    1.80,   # tf_rh 
]

ROI_X = (0.0,  1.0)   
ROI_Y = (-0.7,  0.7)
ROI_Z = (-0.05, 0.50)

VOXEL_SIZE: float = 0.012  

PLANE_DIST_THRESH:  float = 0.010   
PLANE_RANSAC_N:     int   = 3
PLANE_ITERS:        int   = 1000    
PLANE_REFIT_THRESH: float = 0.015 

CLUSTER_EPS:     float = 0.040  
CLUSTER_MIN_PTS: int   = 15     

OBJ_MIN_EXTENT: float = 0.015  
OBJ_MAX_EXTENT: float = 0.450
OBJ_MAX_Z:      float = 0.400
OBJ_ORIGIN_R:   float = 0.10   

VLM_CROP_PAD: int = 64   

TRACK_MAX_DIST:   float = 0.15
TRACK_STABLE_MIN: int   = 3
EMA_ALPHA:        float = 0.85  

SCENE_PUB_HZ: float = 20.0  

LOG_PERF:      bool = True
LOG_PERF_FREQ: int  = 30



class Track:
    _uid_ctr: int = 0

    def __init__(self, centroid: np.ndarray, extent: np.ndarray) -> None:
        Track._uid_ctr += 1
        self.uid:           int        = Track._uid_ctr
        self.label:         str        = f"unknown_{self.uid}"
        self.fragility:     str        = "Level 1"
        self.is_upright:    bool       = False
        self.is_static:     bool       = False      
        self.centroid:      np.ndarray = centroid.copy()
        self.extent:        np.ndarray = extent.copy()
        self.frames_seen:   int        = 1
        self.frames_lost:   int        = 0
        self.labelled:      bool       = False

    def update(self, centroid: np.ndarray, extent: np.ndarray) -> None:
        self.centroid     = EMA_ALPHA * centroid + (1.0 - EMA_ALPHA) * self.centroid
        self.frames_seen += 1
        self.frames_lost  = 0

    @property
    def bbox6(self) -> list:
        return [*self.centroid.tolist(), *self.extent.tolist()]



class FastPointTracker:
    _uid_ctr: int = 0

    def __init__(
        self,
        tf_l:  np.ndarray,   # left
        tf_f:  np.ndarray,   # front   
        tf_rh: np.ndarray,   # right-horizontal 
    ) -> None:
        self._tfs = [tf_l, tf_f, tf_rh]   # exactly 3 — Left, Front, RH

        u_idx = np.arange(IMG_W, dtype=np.float32) + 0.5 - CX
        v_idx = np.arange(IMG_H, dtype=np.float32) + 0.5 - CY
        u_grid, v_grid = np.meshgrid(u_idx, v_idx)
        self._x_fac: np.ndarray = (u_grid / FX).astype(np.float32)
        self._y_fac: np.ndarray = (v_grid / FY).astype(np.float32)

        self._plane_abcd: Optional[np.ndarray] = None
        self._tracks: list[Track] = []
        self._timing: deque = deque(maxlen=LOG_PERF_FREQ)
        self._frame_count: int = 0

        if _HAS_TORCH:
            print(f"[FastPointTracker] GPU DBSCAN 활성화 (torch.cdist, device=cuda)")
        else:
            print("[FastPointTracker] CPU 모드 (CUDA 없음)")


    def process(
        self,
        depth_l:  np.ndarray,   # left overhead
        depth_f:  np.ndarray,   # front
        depth_rh: np.ndarray,   # right-horizontal
    ) -> list[Track]:
        t0 = time.perf_counter()

        pts = self._fuse([depth_l, depth_f, depth_rh])
        t1 = time.perf_counter()

        pts = self._roi_crop(pts)
        t2 = time.perf_counter()
        n_raw = len(pts)

        if n_raw < 30:
            self._age_tracks()
            self._frame_count += 1
            return self.live_tracks

        pts = self._voxel_hash(pts, VOXEL_SIZE)
        t3 = time.perf_counter()
        n_voxel = len(pts)

        pts_obj, refitted = self._remove_plane(pts)
        t4 = time.perf_counter()
        n_obj = len(pts_obj)

        if n_obj < CLUSTER_MIN_PTS:
            self._age_tracks()
            self._frame_count += 1
            return self.live_tracks

        clusters = self._cluster(pts_obj)
        t5 = time.perf_counter()

        self._associate(clusters)
        t6 = time.perf_counter()

        self._frame_count += 1
        self._timing.append({
            'fuse':   (t1 - t0) * 1e3,
            'crop':   (t2 - t1) * 1e3,
            'voxel':  (t3 - t2) * 1e3,
            'ransac': (t4 - t3) * 1e3,
            'dbscan': (t5 - t4) * 1e3,
            'match':  (t6 - t5) * 1e3,
            'total':  (t6 - t0) * 1e3,
            'n_raw':  n_raw,
            'n_vox':  n_voxel,
            'n_obj':  n_obj,
            'n_cl':   len(clusters),
            'refit':  refitted,
        })
        #if LOG_PERF and self._frame_count % LOG_PERF_FREQ == 0:

        return self.live_tracks

    @property
    def live_tracks(self) -> list[Track]:
        return [t for t in self._tracks if t.frames_lost == 0]

    @property
    def all_tracks(self) -> list[Track]:
        return list(self._tracks)


    def _fuse(self, depths: list) -> np.ndarray:
        """Convert depth images into a fused world-frame point cloud."""
        parts: list = []
        for i, (depth_raw, tf) in enumerate(zip(depths, self._tfs)):
            depth_max = DEPTH_MAX_PER_CAM[i] if i < len(DEPTH_MAX_PER_CAM) else DEPTH_MAX_PER_CAM[-1]
            depth_min = DEPTH_MIN_PER_CAM[i] if i < len(DEPTH_MIN_PER_CAM) else DEPTH_MIN_PER_CAM[-1]
            depth = depth_raw.copy()
            depth[(depth < depth_min) | (depth > depth_max)] = 0.0
            valid = depth > 0.0
            if not np.any(valid):
                continue
            z     = depth[valid]
            x     = self._x_fac[valid] * z
            y     = self._y_fac[valid] * z
            ones  = np.ones(len(z), dtype=np.float32)
            pts_c = np.stack([x, y, z, ones], axis=1)
            pts_w = (tf @ pts_c.T).T[:, :3]
            parts.append(pts_w.astype(np.float32))
        if not parts:
            return np.empty((0, 3), dtype=np.float32)
        return np.concatenate(parts, axis=0)


    @staticmethod
    def _roi_crop(pts: np.ndarray) -> np.ndarray:
        if len(pts) == 0:
            return pts
        mask = (
            (pts[:, 0] >= ROI_X[0]) & (pts[:, 0] <= ROI_X[1]) &
            (pts[:, 1] >= ROI_Y[0]) & (pts[:, 1] <= ROI_Y[1]) &
            (pts[:, 2] >= ROI_Z[0]) & (pts[:, 2] <= ROI_Z[1])
        )
        return pts[mask]


    @staticmethod
    def _voxel_hash(pts: np.ndarray, voxel_size: float) -> np.ndarray:
        """NumPy voxel hash downsampling (quantise → unique → first-hit)"""
        if len(pts) == 0:
            return pts
        idx      = np.floor(pts / voxel_size).astype(np.int32)
        key_view = idx.view(np.dtype((np.void, idx.dtype.itemsize * 3))).ravel()
        _, first = np.unique(key_view, return_index=True)
        return pts[first]


    def _remove_plane(self, pts: np.ndarray) -> tuple:
        """Remove the fitted plane, refitting when the cached residual is high."""
        refitted = False

        if self._plane_abcd is not None:
            a, b, c, d = self._plane_abcd
            dists = pts[:, 0]*a + pts[:, 1]*b + pts[:, 2]*c + d
            cache_valid = float(np.median(np.abs(dists))) < PLANE_REFIT_THRESH
        else:
            cache_valid = False
            dists = None

        if not cache_valid:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts)
            plane_model, _ = pcd.segment_plane(
                distance_threshold=PLANE_DIST_THRESH,
                ransac_n=PLANE_RANSAC_N,
                num_iterations=PLANE_ITERS,
            )
            self._plane_abcd = np.array(plane_model, dtype=np.float64)
            a, b, c, d = self._plane_abcd
            dists    = pts[:, 0]*a + pts[:, 1]*b + pts[:, 2]*c + d
            refitted = True

        obj_mask = np.abs(dists) > PLANE_DIST_THRESH
        return pts[obj_mask], refitted


    def _cluster(self, pts: np.ndarray) -> list:
        """Cluster points with GPU DBSCAN when available, otherwise Open3D."""
        if len(pts) < CLUSTER_MIN_PTS:
            return []

        if _HAS_TORCH:
            labels = self._cluster_gpu(pts)
        else:
            labels = self._cluster_cpu(pts)

        if len(labels) == 0 or labels.max() < 0:
            return []

        clusters = []
        for lbl in range(int(labels.max()) + 1):
            mask     = labels == lbl
            c_pts    = pts[mask]
            centroid = c_pts.mean(axis=0)
            mn, mx   = c_pts.min(axis=0), c_pts.max(axis=0)
            extent   = mx - mn

            if max(extent) > OBJ_MAX_EXTENT:                  continue
            if min(extent) < OBJ_MIN_EXTENT:                  continue
            if float(centroid[2]) > OBJ_MAX_Z:               continue
            if np.linalg.norm(centroid[:2]) < OBJ_ORIGIN_R:  continue

            clusters.append({'centroid': centroid, 'extent': extent})

        return clusters

    @staticmethod
    def _cluster_gpu(pts: np.ndarray) -> np.ndarray:
        """Cluster points with a GPU distance matrix and sparse components."""
        import torch
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        pts_t    = torch.from_numpy(pts).to(_TC_DEVICE)
        dist_mat = torch.cdist(pts_t, pts_t)                  # (N,N) GPU
        neighbor_mask = (dist_mat < CLUSTER_EPS)
        neighbor_mask.fill_diagonal_(False)

        neighbor_count = neighbor_mask.sum(dim=1).cpu().numpy()
        is_core = neighbor_count >= CLUSTER_MIN_PTS

        if not is_core.any():
            return np.full(len(pts), -1, dtype=np.int32)

        mask_np  = neighbor_mask.cpu().numpy()
        core_adj = mask_np & is_core[:, None]
        sparse   = csr_matrix(core_adj.astype(np.uint8))
        n_comp, comp_labels = connected_components(
            sparse, directed=False, return_labels=True)

        labels = np.where(is_core, comp_labels, -1).astype(np.int32)

        unique = np.unique(labels[labels >= 0])
        remap  = np.full(n_comp, -1, dtype=np.int32)
        for new_id, old_id in enumerate(unique):
            remap[old_id] = new_id
        labels = np.where(labels >= 0, remap[labels], -1)
        return labels

    @staticmethod
    def _cluster_cpu(pts: np.ndarray) -> np.ndarray:
        """Open3D CPU DBSCAN fallback"""
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        return np.array(
            pcd.cluster_dbscan(
                eps=CLUSTER_EPS,
                min_points=CLUSTER_MIN_PTS,
                print_progress=False,
            )
        )


    def _associate(self, clusters: list) -> None:
        self._age_tracks()

        if not clusters:
            return

        if not self._tracks:
            for c in clusters:
                self._tracks.append(Track(c['centroid'].copy(), c['extent'].copy()))
            return

        tc   = np.array([t.centroid for t in self._tracks])
        cc   = np.array([c['centroid'] for c in clusters])
        cost = np.linalg.norm(tc[:, np.newaxis] - cc[np.newaxis], axis=2)

        row_idx, col_idx = linear_sum_assignment(cost)
        matched_t: set = set()
        matched_c: set = set()

        for r, c in zip(row_idx, col_idx):
            if cost[r, c] <= TRACK_MAX_DIST:
                self._tracks[r].frames_lost = 0
                self._tracks[r].update(clusters[c]['centroid'], clusters[c]['extent'])
                matched_t.add(r)
                matched_c.add(c)

        for j, cluster in enumerate(clusters):
            if j not in matched_c:
                self._tracks.append(
                    Track(cluster['centroid'].copy(), cluster['extent'].copy()))

    def _age_tracks(self) -> None:
        for t in self._tracks:
            t.frames_lost += 1


    def _print_timing(self) -> None:
        if not self._timing:
            return
        keys = ['fuse', 'crop', 'voxel', 'ransac', 'dbscan', 'match', 'total']
        avg  = {k: float(np.mean([f[k] for f in self._timing])) for k in keys}
        fps  = 1000.0 / max(avg['total'], 0.01)
        pct_cached = float(np.mean([not f['refit'] for f in self._timing])) * 100
        n_raw = float(np.mean([f['n_raw'] for f in self._timing]))
        n_vox = float(np.mean([f['n_vox'] for f in self._timing]))
        n_obj = float(np.mean([f['n_obj'] for f in self._timing]))
        n_cl  = float(np.mean([f['n_cl']  for f in self._timing]))
        raw_target = 80_000
        diet_warn = " *** RAW TOO HIGH — lower DEPTH_MAX ***" if n_raw > raw_target else ""
        cluster_warn = " *** NO CLUSTERS — check DEPTH_MAX/ROI_Z/CLUSTER_EPS ***" if n_cl < 0.5 else ""
        print(
            f"\n[FastPointTracker | frame={self._frame_count} | "
            f"avg {len(self._timing)} frames]\n"
            f"  fuse={avg['fuse']:.1f}ms  crop={avg['crop']:.1f}ms  "
            f"voxel={avg['voxel']:.1f}ms  ransac={avg['ransac']:.1f}ms  "
            f"dbscan={avg['dbscan']:.1f}ms  match={avg['match']:.1f}ms\n"
            f"  TOTAL={avg['total']:.1f}ms -> {fps:.1f} Hz  "
            f"plane_cached={pct_cached:.0f}%\n"
            f"  pts: raw={n_raw:.0f}{diet_warn}  voxel={n_vox:.0f}  "
            f"obj={n_obj:.0f}  clusters={n_cl:.1f}{cluster_warn}\n"
            f"  DEPTH_MAX(L/F/RH)={DEPTH_MAX_PER_CAM}  ROI_Z={ROI_Z}  "
            f"CLUSTER_EPS={CLUSTER_EPS}  PLANE_REFIT_THRESH={PLANE_REFIT_THRESH}"
        )



class VLAFastAgent(Node):
    """ROS 2 node for perception, semantic inference, and planner updates."""

    def __init__(self) -> None:
        super().__init__('vla_fast_agent')

        # E2a instrumentation is enabled only through MOVEIT2_SEMANTIC_CONTRACT_E2A_CONFIG.
        from e2a_agent_recorder import E2AAgentRecorder
        self._e2a = E2AAgentRecorder.from_environment()
        self._e2a_blackout_effective = False
        self._e2a_blackout_reference_monotonic_ns: int | None = None
        self._e2a_active_blackout_index: int | None = None
        self._e2a_identity_bound = False

        self.declare_parameter("safety_margin_m", 0.05)
        self.safety_margin_m = validate_safety_margin_m(
            self.get_parameter("safety_margin_m").value)
        self.get_logger().info(
            "[Safety Margin] configured safety_margin_m="
            f"{self.safety_margin_m:.3f} m; collision inflation is applied "
            "once by the C++ adapter")
        default_q2s2b_results_root = os.getenv(
            "VLA_Q2S2B_RESULTS_ROOT", "/tmp/moveit2_semantic_contract_q2s2b_results")
        self.declare_parameter(
            "q2s2b_results_root", default_q2s2b_results_root)
        self._configured_q2s2b_results_root = resolve_runtime_path(
            self.get_parameter("q2s2b_results_root").value,
            None,
            default_q2s2b_results_root,
        )
        self.get_logger().info(
            f"[Q2S2b] results_root={self._configured_q2s2b_results_root}")

        def _tf(pos, quat_wxyz, pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0):
            w, x, y, z = quat_wxyz
            rot = R.from_quat([x, y, z, w])
            if any([pitch_deg, yaw_deg, roll_deg]):
                rot = rot * R.from_euler('xyz',
                                         [pitch_deg, yaw_deg, roll_deg],
                                         degrees=True)
            m = np.eye(4, dtype=np.float32)
            m[:3, :3] = rot.as_matrix()
            m[:3,  3] = pos
            return m

        tf_l  = _tf((0.5,  0.0, 2.0),  (0.000, -0.707, -0.707,  0.0))
        tf_r  = _tf((0.5,  1.5, 1.0),  (0.0,    0.0,  -0.887,   0.462),
                    pitch_deg=-1.0)
        tf_f  = _tf((1.5,  0.0, 0.05), (-0.5,   0.5,   0.5,    -0.5))
        tf_rh = _tf((0.5,  1.5, 0.05), (0.0,    0.0,  -0.70711, 0.70711))

        self._tracker = FastPointTracker(tf_l, tf_f, tf_rh)

        self._tf_l_inv  = np.linalg.inv(tf_l)
        self._tf_r_inv  = np.linalg.inv(tf_r) 
        self._tf_f_inv  = np.linalg.inv(tf_f)
        self._tf_r_fwd  = tf_r

        self._cam_priority: list = [
            ("right", self._tf_r_inv, "r_rgb"),
        ]

        _keys = ('l_rgb', 'l_depth', 'r_rgb', 'r_depth', 'f_rgb', 'f_depth', 'rh_depth')
        self._slot: dict = {k: None for k in _keys}
        self._slot_lock  = threading.Lock()
        self._new_data   = threading.Event()

        self.publisher  = self.create_publisher(String, '/vla/command', 10)
        self.spatial_publisher = self.create_publisher(String, '/vla/spatial', 10)
        self.vlm_event_pub = self.create_publisher(
            String, '/vla/vlm_events', 10)
        self.experiment_event_pub = self.create_publisher(
            String, '/vla/experiment_event', 10)
        self._e2a_clock_marker_pub = (
            self.create_publisher(String, '/vla/e2a_clock_marker', 20)
            if self._e2a is not None else None)
        self.create_subscription(
            String, '/vla/execution_status', self._status_cb, 10)
        p4b_camera_metadata = os.getenv("P4B_CAMERA_SHM_METADATA", "").strip()
        if not p4b_camera_metadata:
            self.create_subscription(ROSImage, '/rgb_left',
                                     self._make_cb('l_rgb'),   10)
            self.create_subscription(ROSImage, '/depth_left',
                                     self._make_cb('l_depth'), 10)
            self.create_subscription(ROSImage, '/rgb_right',
                                     self._make_cb('r_rgb'),   10)
            self.create_subscription(ROSImage, '/depth_right',
                                     self._make_cb('r_depth'), 10)
            self.create_subscription(ROSImage, '/rgb_front',
                                     self._make_cb('f_rgb'),   10)
            self.create_subscription(ROSImage, '/depth_front',
                                     self._make_cb('f_depth'), 10)
            self.create_subscription(ROSImage, '/depth_right_horiz',
                                     self._make_cb('rh_depth'), 10)
        self._p4b_camera_relay = None
        if p4b_camera_metadata:
            from p4b_camera_shm_relay import P4BCameraShmRelay

            self._p4b_camera_relay = P4BCameraShmRelay(
                self, p4b_camera_metadata)

        self.pending_target:       object = None
        self.pending_destination:  object = None
        self.pending_action:       str    = "none"
        self.current_goal:         object = None
        self.current_action:       str    = "none"
        self.current_destination:  object = None  
        self.ignored_obstacle_tag: object = None
        self._removed_tags:        set    = set()  
        self.forbidden_zones:      dict   = {}
        self._active_virtual_wall_ids: set[str] = set()
        self._virtual_wall_lock = threading.Lock()
        self._last_pub_time:       float  = 0.0

        self._retry_count: int = 0
        self._retry_processing: bool = False
        self._retry_lock = threading.Lock()
        self._MAX_RETRIES: int = 1
        self._last_eef_pos = None 

        self.is_baseline_mode: bool = False
        self.episode_data: dict = {} 
        self.force_keep_upright: Optional[bool] = None

        self.fragility_map = {
            "Level 1": 0.0036, "Level 2": 0.0091,
            "Level 3": 2.57, "Level 4": 999.0,
        }
        self._robot_kw = set(PRODUCTION_ROBOT_KEYWORDS)

        self.lut_tree:  object = None
        self.lut_m_eff: object = None
        try:
            lut_path = Path(__file__).resolve().parent / "franka_lut_data.npz"
            lut = np.load(lut_path, allow_pickle=False)
            self.lut_tree  = KDTree(lut['points'])
            self.lut_m_eff = lut['m_eff']
            self.get_logger().info(f"LUT loaded: {len(lut['points'])} pts")
        except Exception as e:
            self.get_logger().warn(f"LUT unavailable ({e})")

        local_only_raw = os.environ.get("VLA_HF_LOCAL_ONLY", "1").strip()
        if local_only_raw not in {"0", "1"}:
            self.get_logger().warn(
                "Invalid VLA_HF_LOCAL_ONLY="
                f"'{local_only_raw}'; using local-only default '1'")
            local_only_raw = "1"
        hf_local_files_only = local_only_raw == "1"
        hf_cache_path = str(Path(HF_HUB_CACHE).expanduser().resolve())
        self.get_logger().info(
            "[Hugging Face Load] "
            f"model_id='{PALIGEMMA_MODEL_ID}' "
            f"local_files_only={hf_local_files_only} "
            f"HOME='{os.environ.get('HOME', '<unset>')}' "
            f"HF_HOME='{os.environ.get('HF_HOME', '<unset>')}' "
            f"hf_cache_path='{hf_cache_path}'")
        self.get_logger().info("Loading PaliGemma-3B ...")
        _dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._device = _dev

        self._dino_device = torch.device("cpu")
        try:
            self.vlm_proc = _load_hf_pretrained(
                AutoProcessor,
                PALIGEMMA_MODEL_ID,
                local_files_only=hf_local_files_only,
                cache_path=hf_cache_path,
            )
            self.vlm_model = _load_hf_pretrained(
                PaliGemmaForConditionalGeneration,
                PALIGEMMA_MODEL_ID,
                local_files_only=hf_local_files_only,
                cache_path=hf_cache_path,
                torch_dtype=torch.bfloat16,
            ).to(_dev).eval()

            self.get_logger().info("Loading Grounding-DINO ...")
            from transformers import AutoModelForZeroShotObjectDetection
            self.dino_proc = _load_hf_pretrained(
                AutoProcessor,
                GROUNDING_DINO_MODEL_ID,
                local_files_only=hf_local_files_only,
                cache_path=hf_cache_path,
            )
            self.dino_model = _load_hf_pretrained(
                AutoModelForZeroShotObjectDetection,
                GROUNDING_DINO_MODEL_ID,
                local_files_only=hf_local_files_only,
                cache_path=hf_cache_path,
            ).to(self._dino_device).eval()
        except RuntimeError as exc:
            if str(exc).startswith("VLM_LOCAL_CACHE_INCOMPLETE"):
                self.get_logger().error(str(exc))
            raise

        self._dino_queue: list        = []
        self._dino_lock:  threading.Lock = threading.Lock()

        self._label_queue: list         = []
        self._label_lock:  threading.Lock = threading.Lock()
        threading.Thread(target=self._dino_worker,  daemon=True).start()
        threading.Thread(target=self._label_worker, daemon=True).start()

        self._running = True
        self._sent_tags: set = set()
        self._ignored_dest_tag: str = None
        self._depth_blackout_active: bool = False      
        self._depth_blackout_until: float = 0.0
        self._q2s2_inject_active: bool  = False
        self._q2s2_inject_at:    float  = 0.0
        self._q2s2_injected:     bool   = False
        self._force_policy_ttl: Optional[int] = None 
        self._trial_policy_ttl: Optional[int] = None
        self._policy_keep_upright: bool = False 
        self._policy_expire_time: float = 0.0
        self.experiment_mode: str = "" 
        self._no_policy_replan: bool = False
        self.force_replan_pub = self.create_publisher(String, '/vla/force_replan', 10)
        self._forced_replan_at:   float = 0.0
        self._forced_replan_done: bool  = False
        self._q2s2b_lock = threading.RLock()
        self._q2s2b_run_id: Optional[str] = None
        self._q2s2b_trial_counter: int = 0
        self._q2s2b_active_trial_id: Optional[str] = None
        self._q2s2b_trial_start_monotonic_ns: Optional[int] = None
        self._q2s2b_event_guard: set = set()
        self._q2s2b_trigger_count: int = 0
        self._q2s2b_carry_move_start_monotonic_ns: Optional[int] = None
        self._q2s2b_last_policy_decision: Optional[dict] = None
        self._q2s2b_results_root = self._configured_q2s2b_results_root
        self._q2s2b_artifact_queue = queue.Queue(maxsize=4)
        self._q2s2b_artifact_stop = threading.Event()
        self._q2s2b_artifact_reporting_enabled = True
        self._q2s2b_artifact_pending_lock = threading.Lock()
        self._q2s2b_artifact_pending: dict = {}
        self._q2s2b_artifact_thread = threading.Thread(
            target=self._q2s2b_artifact_writer_loop,
            name="q2s2b-crop-writer",
            daemon=True,
        )
        self._q2s2b_artifact_thread.start()
        if self._e2a is not None:
            self.experiment_mode = "e2a_object_ttl"
            self.force_keep_upright = True
            self._force_policy_ttl = self._e2a.config.policy_ttl_sec
            self._trial_policy_ttl = self._e2a.config.policy_ttl_sec
            self.get_logger().warn(
                "[E2a] master gate active: Q2S1 fixed policy and 1.6-s blackout")
        threading.Thread(target=self._spatial_publish_loop, daemon=True).start()
        threading.Thread(target=self._proc_loop, daemon=True).start()
        threading.Thread(target=self._cli_loop, daemon=True).start()

        self.get_logger().info("VLAFastAgent ready (CPU-optimised)")

    def _begin_episode(self) -> None:
        """Reset per-trial replanning state while preserving CLI experiment settings."""
        if self._q2s2b_active_trial_id is not None:
            self._end_q2s2b_trial(
                success=False,
                final_status="INTERRUPTED",
                failure_stage="new task",
                failure_reason="USER_INTERRUPTED")
        self.episode_data = {"t_received": time.time()}
        self._retry_count = 0
        self._forced_replan_at = 0.0
        self._forced_replan_done = False
        self._last_eef_pos = None
        self._policy_keep_upright = False
        self._policy_expire_time = 0.0
        self._trial_policy_ttl = self._force_policy_ttl
        self._q2s2_injected = False
        with self._retry_lock:
            self._retry_processing = False

    def _start_q2s2b_run(self) -> None:
        """Start a logging-only Q2S2b session without changing policy state."""
        with self._q2s2b_lock:
            self._q2s2b_run_id = datetime.now().strftime("q2s2b_%Y%m%d_%H%M%S_%f")
            self._q2s2b_trial_counter = 0
            self._q2s2b_active_trial_id = None
            self._q2s2b_trial_start_monotonic_ns = None
            self._q2s2b_event_guard.clear()
            self._q2s2b_trigger_count = 0
            self._q2s2b_carry_move_start_monotonic_ns = None
            self._q2s2b_last_policy_decision = None
        self.get_logger().info(
            f"[Q2S2b Event] logging run started: {self._q2s2b_run_id}")

    def _begin_q2s2b_trial(self) -> Optional[str]:
        if self.experiment_mode != "forced_replan":
            return None
        with self._q2s2b_lock:
            if self._q2s2b_run_id is None:
                self._start_q2s2b_run()
            self._q2s2b_trial_counter += 1
            self._q2s2b_active_trial_id = f"trial_{self._q2s2b_trial_counter:04d}"
            self._q2s2b_trial_start_monotonic_ns = None
            self._q2s2b_event_guard.clear()
            self._q2s2b_trigger_count = 0
            self._q2s2b_carry_move_start_monotonic_ns = None
            self._q2s2b_last_policy_decision = None
            return self._q2s2b_active_trial_id

    def _publish_q2s2b_event(
            self, event_type: str, *, dedupe_key: Optional[str] = None,
            **fields) -> Optional[dict]:
        with self._q2s2b_lock:
            if self._q2s2b_run_id is None or self._q2s2b_active_trial_id is None:
                return None
            key = dedupe_key or event_type
            if key in self._q2s2b_event_guard:
                return None
            self._q2s2b_event_guard.add(key)
            event = {
                "run_id": self._q2s2b_run_id,
                "trial_id": self._q2s2b_active_trial_id,
                "event_type": event_type,
                "wall_time_ns": time.time_ns(),
                "monotonic_time_ns": time.monotonic_ns(),
                **fields,
            }
            event["event_id"] = (
                f"{event['run_id']}:{event['trial_id']}:{key}")
        try:
            self.experiment_event_pub.publish(String(data=json.dumps(event)))
            self.get_logger().info(
                f"[Q2S2b Event] {event_type} trial={event['trial_id']}")
        except Exception as exc:
            self.get_logger().error(
                f"[Q2S2b Event] publish failed type={event_type}: {exc}")
        return event

    def _publish_q2s2b_artifact_status(
            self, metadata: dict, status: str,
            error: Optional[str] = None) -> None:
        event = {
            "run_id": metadata["run_id"],
            "trial_id": metadata["trial_id"],
            "event_type": "ARTIFACT_STATUS",
            "event_id": f"{metadata['job_id']}:{status.lower()}",
            "wall_time_ns": time.time_ns(),
            "monotonic_time_ns": time.monotonic_ns(),
            "status": status,
            "source_event_id": metadata["source_event_id"],
            "phase": metadata["phase"],
            "artifact_type": "crop_png",
            "artifact_path": metadata["path"],
            "crop_path": metadata["path"],
            "artifact_save_error": error,
        }
        try:
            self.experiment_event_pub.publish(String(data=json.dumps(event)))
        except Exception as exc:
            self.get_logger().error(
                f"[Q2S2b Artifact] error event publish failed: {exc}")

    def _q2s2b_artifact_writer_loop(self) -> None:
        while (not self._q2s2b_artifact_stop.is_set() or
               not self._q2s2b_artifact_queue.empty()):
            try:
                metadata, mode, size, pixels = (
                    self._q2s2b_artifact_queue.get(timeout=0.1))
            except queue.Empty:
                continue

            error = None
            try:
                crop_path = Path(metadata["path"])
                crop_path.parent.mkdir(parents=True, exist_ok=True)
                crop = PILImage.frombytes(mode, size, pixels)
                crop.save(crop_path)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                if self._q2s2b_artifact_reporting_enabled:
                    self.get_logger().error(
                        f"[Q2S2b Artifact] crop save failed "
                        f"path={metadata['path']}: {error}")
            finally:
                with self._q2s2b_artifact_pending_lock:
                    self._q2s2b_artifact_pending.pop(metadata["job_id"], None)
                self._q2s2b_artifact_queue.task_done()

            if self._q2s2b_artifact_reporting_enabled:
                self._publish_q2s2b_artifact_status(
                    metadata, "FAILED" if error is not None else "SAVED", error)

    def _queue_q2s2b_crop(
            self, image: Optional[PILImage.Image], phase: str
    ) -> tuple[Optional[str], Optional[str]]:
        if image is None:
            return None, None
        with self._q2s2b_lock:
            run_id = self._q2s2b_run_id
            trial_id = self._q2s2b_active_trial_id
        if run_id is None or trial_id is None:
            return None, None

        crop_path = self._q2s2b_results_root / run_id / "trials" / trial_id / f"{phase}_crop.png"
        metadata = {
            "job_id": f"{run_id}:{trial_id}:crop:{phase}",
            "run_id": run_id,
            "trial_id": trial_id,
            "phase": phase,
            "path": str(crop_path),
            "source_event_id": (
                f"{run_id}:{trial_id}:POLICY_DECISION:{phase}"),
        }
        try:
            mode = str(image.mode)
            size = (int(image.size[0]), int(image.size[1]))
            pixels = bytes(image.tobytes())
        except Exception as exc:
            error = f"CROP_COPY_FAILED: {type(exc).__name__}: {exc}"
            self.get_logger().error(
                f"[Q2S2b Artifact] crop copy failed path={crop_path}: {error}")
            return None, error

        with self._q2s2b_artifact_pending_lock:
            self._q2s2b_artifact_pending[metadata["job_id"]] = dict(metadata)
        try:
            self._q2s2b_artifact_queue.put_nowait(
                (dict(metadata), mode, size, pixels))
            return str(crop_path), None
        except queue.Full:
            with self._q2s2b_artifact_pending_lock:
                self._q2s2b_artifact_pending.pop(metadata["job_id"], None)
            error = f"ARTIFACT_QUEUE_FULL: {metadata['job_id']}"
            self.get_logger().error(f"[Q2S2b Artifact] {error}")
            return None, error

    def _shutdown_q2s2b_artifact_writer(self, timeout_sec: float = 2.0) -> None:
        self._q2s2b_artifact_stop.set()
        self._q2s2b_artifact_thread.join(timeout=max(0.0, timeout_sec))
        with self._q2s2b_artifact_pending_lock:
            unresolved = [dict(item) for item in self._q2s2b_artifact_pending.values()]
        for metadata in unresolved:
            self._publish_q2s2b_artifact_status(
                metadata,
                "FAILED",
                f"ARTIFACT_FLUSH_TIMEOUT: {metadata['job_id']}",
            )
        if unresolved:
            self.get_logger().error(
                f"[Q2S2b Artifact] shutdown left {len(unresolved)} "
                "crop artifact(s) unresolved")
        self._q2s2b_artifact_reporting_enabled = False

    def _end_q2s2b_trial(
            self, *, success: bool, final_status: str,
            failure_stage: Optional[str], failure_reason: Optional[str]) -> None:
        with self._q2s2b_lock:
            start_ns = self._q2s2b_trial_start_monotonic_ns
            retry_count = self._retry_count
            forced_replan_count = self._q2s2b_trigger_count
        total_duration = (
            (time.monotonic_ns() - start_ns) / 1e9 if start_ns is not None else None)
        self._publish_q2s2b_event(
            "TRIAL_END",
            success=bool(success),
            final_status=final_status,
            failure_stage=failure_stage,
            failure_reason=failure_reason,
            forced_replan_count=forced_replan_count,
            retry_count=retry_count,
            total_duration_sec=total_duration,
        )
        with self._q2s2b_lock:
            self._q2s2b_active_trial_id = None
            self._q2s2b_trial_start_monotonic_ns = None
            self._q2s2b_carry_move_start_monotonic_ns = None
            self._q2s2b_last_policy_decision = None


    def _make_cb(self, key: str):
        def _cb(msg: ROSImage) -> None:
            with self._slot_lock:
                self._slot[key] = msg
                all_ready = all(v is not None for v in self._slot.values())
            if all_ready:
                self._new_data.set()
        return _cb

    def _status_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            status = data.get("status", "")
            if self._e2a is not None:
                self._e2a.status(data)

            if status == "CARRY_RETRY":
                self._publish_q2s2b_event(
                    "CARRY_RETRY_RECEIVED",
                    keep_upright_cpp=data.get("keep_upright"),
                    policy_active_cpp=data.get("policy_active"),
                    ttl_remaining_cpp_sec=data.get("ttl_remaining"),
                    speed_scaling_cpp=data.get("speed_scaling"),
                    failed_step=data.get("failed_step"),
                    reason=data.get("reason"),
                    eef_x=data.get("eef_x"),
                    eef_y=data.get("eef_y"),
                    eef_z=data.get("eef_z"),
                    retry_count=self._retry_count + 1,
                )

            self.episode_data["t_feedback"] = time.time()
            self._save_to_csv(status)

            if status == "ABORTED" and self.current_goal:
                self._remove_virtual_walls(
                    "task aborted", clear_configuration=False)
                self._retry_count += 1

                failed_step = data.get("failed_step", "")
                reason      = data.get("reason", "")

                self.get_logger().warn(
                    f"[Retry {self._retry_count}/{self._MAX_RETRIES}] "
                    f"step='{failed_step}' reason='{reason}' "
                    f"target='{self.current_goal}'")

                if self._retry_count > self._MAX_RETRIES:
                    self.get_logger().error(
                        f"[Retry] 최대 재시도 횟수({self._MAX_RETRIES}회) 초과 — "
                        f"task '{self.current_goal}' 포기합니다.")
                    self._end_q2s2b_trial(
                        success=False,
                        final_status="ABORTED",
                        failure_stage=failed_step,
                        failure_reason=reason)
                    self._remove_virtual_walls(
                        "terminal task failure", clear_configuration=True)
                    self.current_goal        = None
                    self.current_action      = None
                    self.current_destination = None
                    self._retry_count        = 0
                    self._ignored_dest_tag = None
                else:
                    if reason == "CARTESIAN_FAILED":
                        for t in self._tracker.all_tracks:
                            if (self.current_goal and
                                    isinstance(self.current_goal, str) and
                                    self.current_goal.lower() in t.label.lower()):
                                if t.fragility not in ("Level 1", "Level 2"):
                                    old_frag = t.fragility
                                    t.fragility = "Level 2"
                                    self.get_logger().warn(
                                        f"[Feedback] '{t.label}' 취성 상향: "
                                        f"{old_frag} → Level 2 (속도 제한 강화)")
                                break
                    elif reason in ("CONTROL_FAILED", "START_TOLERANCE"):
                        current_speed = self.episode_data.get("speed_limit", 0.5)
                        reduced_speed = reduced_retry_speed_scaling(current_speed)
                        self.episode_data["speed_limit"] = reduced_speed
                        self.get_logger().warn(
                            f"[Feedback] 속도 문제({reason}) → "
                            f"speed {current_speed:.2f} → {reduced_speed:.2f}으로 재시도")

                    elif reason == "EXECUTION_FAILED":
                        current_speed = self.episode_data.get("speed_limit", 0.5)
                        reduced_speed = reduced_retry_speed_scaling(current_speed)
                        self.episode_data["speed_limit"] = reduced_speed
                        self.get_logger().warn(
                            f"[Feedback] 실행 실패({reason}) → "
                            f"speed {current_speed:.2f} → {reduced_speed:.2f}으로 재시도")
                    elif reason == "OBSTACLE_BLOCKED":
                        self.get_logger().warn(
                            f"[OBSTACLE_BLOCKED] 1초 대기 후 재계획 "
                            f"(retry {self._retry_count}/{self._MAX_RETRIES})")
                        time.sleep(1.0)

                    self.pending_target      = self.current_goal
                    self.pending_action      = self.current_action
                    self.pending_destination = self.current_destination

            elif status == "SUCCESS":
                self._end_q2s2b_trial(
                    success=True,
                    final_status="SUCCESS",
                    failure_stage=None,
                    failure_reason=None)
                self._remove_virtual_walls(
                    "task success", clear_configuration=True)
                self.get_logger().info(
                    f"[Task] SUCCESS: '{self.current_goal}' 완료 "
                    f"(총 {self._retry_count}회 재시도)")
                self.current_goal        = None
                self.current_action      = None
                self.current_destination = None
                self.ignored_obstacle_tag = None
                self._sent_tags.clear()
                self._removed_tags.clear()
                self._retry_count        = 0
                self._ignored_dest_tag = None
            elif status == "PRE_CARRY":
                self.get_logger().info("🔔 [PRE_CARRY] 수신 — destination blind 처리")
                if self.current_destination:
                    live = self._tracker.all_tracks
                    q = self.current_destination.lower()
                    for t in live:
                        if q in t.label.lower():
                            remove_msg = {"obstacles": [{
                                "tag": t.label, "uid": int(t.uid), "action": "REMOVE"
                            }]}
                            self.spatial_publisher.publish(String(data=json.dumps(remove_msg)))
                            self._ignored_dest_tag = t.label
                            self._sent_tags.discard(t.label)
                            break
            elif status == "CARRY_START":
                self.get_logger().info("🚀 [CARRY_START] 수신!")
            elif status == "CARRY_MOVE_START":
                self.get_logger().info("🚀 [CARRY_MOVE_START] 수신!")
                with self._q2s2b_lock:
                    if (self._q2s2b_active_trial_id is not None and
                            self._q2s2b_carry_move_start_monotonic_ns is None):
                        self._q2s2b_carry_move_start_monotonic_ns = time.monotonic_ns()
                if self.experiment_mode == "forced_replan" and not self._forced_replan_done:
                    self._forced_replan_at   = time.time() + 1.0
                    self._forced_replan_done = False
                    self.get_logger().warn("[Q2S2b] CARRY_MOVE_START — 1초 후 강제 재계획 예정")
                if self.experiment_mode == "e2a_object_ttl":
                    if self._e2a_blackout_reference_monotonic_ns is None:
                        reference_ns = time.monotonic_ns()
                        self._e2a_blackout_reference_monotonic_ns = reference_ns
                        self._e2a_active_blackout_index = None
                        self._e2a_blackout_effective = False
                        self._e2a.arm_blackout_schedule(reference_ns)
                        self.get_logger().info(
                            "[E2a] recurrent blackout schedule armed "
                            f"onsets={self._e2a.config.blackout_onsets_sec}")
                elif self.experiment_mode == "occlusion_test":
                    self._depth_blackout_active = True
                    self._depth_blackout_until = time.time() + 1.6
                    self.get_logger().info("🕶️ [Q2S1] Depth blackout 시작 (1.6초)")
                if self.experiment_mode == "obstacle_inject":
                    self._q2s2_inject_at = time.time() + 1.0
                    self._q2s2_injected  = False
                    self.get_logger().warn(
                        "[Q2S2] ⚠ CARRY_START 감지 — 1초 후 장애물 주입 예정")
            elif status == "CARRY_END":
                if self.ignored_obstacle_tag:
                    self._ignored_dest_tag = str(self.ignored_obstacle_tag)
            elif status == "CARRY_RETRY":
                self._remove_virtual_walls(
                    "carry retry", clear_configuration=False)
                with self._retry_lock:  
                    if self._retry_processing:
                        return
                    self._retry_processing = True

                if self._retry_count >= self._MAX_RETRIES:
                    self.get_logger().warn("🔄 [CARRY_RETRY] 최대 재시도 초과 → 포기")
                    if self._e2a is not None:
                        self._e2a.terminal_failure(
                            final_status="RETRY_LIMIT_EXCEEDED",
                            failed_step=data.get("failed_step"),
                            reason=data.get("reason"),
                        )
                    self._end_q2s2b_trial(
                        success=False,
                        final_status="RETRY_LIMIT_EXCEEDED",
                        failure_stage=data.get("failed_step"),
                        failure_reason=data.get("reason"))
                    self._remove_virtual_walls(
                        "retry limit exceeded", clear_configuration=True)
                    self.current_goal = None
                    self._is_executing = False
                    self._retry_processing = False
                    return
                self._retry_count += 1 
                self.episode_data["t_vlm_done"] = None
                eef_x = data.get("eef_x")
                eef_y = data.get("eef_y")
                eef_z = data.get("eef_z")
                if eef_x is not None:
                    self._last_eef_pos = np.array([eef_x, eef_y, eef_z])
                cpp_keep_upright = data.get("keep_upright")
                cpp_policy_active = data.get("policy_active")
                cpp_ttl_remaining = data.get("ttl_remaining", 0.0)
                cpp_speed_scaling = data.get("speed_scaling", self.episode_data.get("speed_limit", 0.5))
                self.get_logger().warn(
                    "🔄 [CARRY_RETRY] C++ policy "
                    f"keep_upright={cpp_keep_upright} active={cpp_policy_active} "
                    f"ttl_remaining={cpp_ttl_remaining:.3f}s speed_scaling={cpp_speed_scaling:.3f}")
                reason = data.get("reason", "")
                if reason in ("CONTROL_FAILED", "START_TOLERANCE"):
                    current_speed = float(cpp_speed_scaling)
                    reduced_speed = reduced_retry_speed_scaling(current_speed)
                    self.episode_data["speed_limit"] = reduced_speed
                    self.get_logger().warn(
                        f"🔄 [CARRY_RETRY] 속도 문제 → speed {current_speed:.2f} → {reduced_speed:.2f}으로 재시도")
                else:
                    self.get_logger().warn("🔄 [CARRY_RETRY] carry 재시작")
                if self.current_destination:
                    live = self._tracker.all_tracks
                    q = self.current_destination.lower()
                    for t in live:
                        if q in t.label.lower():
                            remove_msg = {"obstacles": [{
                                "tag": t.label, "uid": int(t.uid), "action": "REMOVE"
                            }]}
                            self.spatial_publisher.publish(String(data=json.dumps(remove_msg)))
                            self._ignored_dest_tag = t.label
                            self._sent_tags.discard(t.label)
                            break
                self._forced_replan_done = True 
                self._forced_replan_at   = 0.0  
                if self._no_policy_replan:
                    self.episode_data["keep_upright"] = False
                    self.episode_data["speed_limit"]  = 1.0
                    self.get_logger().warn("[Q2S2b] No Policy — keep_upright=False, speed=1.0")

                self.pending_target      = self.current_goal
                self.pending_action      = "carry_only"
                self.pending_destination = self.current_destination
                self._retry_processing = False
            elif status in {"TIMEOUT", "CANCELED", "CANCELLED", "REJECTED"}:
                self._remove_virtual_walls(
                    f"terminal status {status}", clear_configuration=True)
        except Exception as e:
            self.get_logger().error(f"Status parse: {e}")



    def _spatial_publish_loop(self):
        while self._running:
            try:
                self._spatial_publish_cb()
            except Exception as e:
                print(f"[spatial_loop] error: {e}")
            if (self.experiment_mode == "obstacle_inject"
                    and not self._q2s2_injected
                    and self._q2s2_inject_at > 0
                    and time.time() >= self._q2s2_inject_at):
                self._q2s2_injected = True
                inject_obs = [{
                    "tag": "q2s2_injected_obstacle",
                    "action": "ADD",
                    "source": "q2s2_test",
                    "bbox_3d": [0.4, 0.1, 0.15, 0.05, 0.05, 0.05],  # cx,cy,cz,sx,sy,sz
                    "temporal": {"ttl": "PERMANENT"},
                    "risk": "high"
                }]
                self.spatial_publisher.publish(
                    String(data=json.dumps({"obstacles": inject_obs})))
                self.get_logger().warn(
                    "[Q2S2] 🚨 장애물 주입 완료! 재계획 트리거됩니다.")
            if (self.experiment_mode == "forced_replan"
                    and not self._forced_replan_done
                    and self._forced_replan_at > 0
                    and time.time() >= self._forced_replan_at):
                self._forced_replan_done = True
                with self._q2s2b_lock:
                    self._q2s2b_trigger_count += 1
                    trigger_count = self._q2s2b_trigger_count
                    carry_move_start_ns = self._q2s2b_carry_move_start_monotonic_ns
                self.force_replan_pub.publish(String(data="trigger"))
                trigger_wall_ns = time.time_ns()
                trigger_monotonic_ns = time.monotonic_ns()
                self._publish_q2s2b_event(
                    "FORCED_REPLAN_TRIGGERED",
                    dedupe_key=f"FORCED_REPLAN_TRIGGERED:{trigger_count}",
                    wall_time_ns=trigger_wall_ns,
                    monotonic_time_ns=trigger_monotonic_ns,
                    trigger_count=trigger_count,
                    carry_move_start_monotonic_time_ns=carry_move_start_ns,
                )
                self.get_logger().warn("🔄 [Q2S2b] 강제 재계획 신호 전송!")
            time.sleep(0.05)

    def _e2a_prebind_scene_identities(self, live: list) -> bool:
        """Bind the known E2a identities before a paired trial begins."""
        if self._e2a is None:
            return False
        if self._e2a_identity_bound:
            return True
        reference_path = self._e2a.config.output_dir / "scene_readiness.json"
        if not reference_path.is_file():
            return False
        stable = [
            track for track in live
            if track.frames_lost == 0 and track.frames_seen >= TRACK_STABLE_MIN
        ]
        expected_names = (
            "banana", "plate", "mug", "spam_meat_can", "mustard")
        if len(stable) < len(expected_names):
            return False
        document = json.loads(reference_path.read_text(encoding="utf-8"))
        references = {
            row["object_id"]: row for row in document.get("objects", [])
            if row.get("object_id") in expected_names
        }
        if set(references) != set(expected_names):
            raise RuntimeError(
                "E2A_SCENE_IDENTITY_REFERENCE_INCOMPLETE:"
                f"{sorted(references)}")
        expected_centroids = np.asarray([
            [
                (float(references[name]["aabb_min_world_m"][axis])
                 + float(references[name]["aabb_max_world_m"][axis])) * 0.5
                for axis in range(3)
            ]
            for name in expected_names
        ], dtype=np.float64)
        track_centroids = np.asarray(
            [track.centroid for track in stable], dtype=np.float64)
        delta = expected_centroids[:, None, :] - track_centroids[None, :, :]
        cost = np.linalg.norm(delta, axis=2)
        rows, columns = linear_sum_assignment(cost)
        if len(rows) != len(expected_names):
            return False
        proposals = []
        for row_index, column_index in zip(rows.tolist(), columns.tolist()):
            xy_error = float(np.linalg.norm(delta[row_index, column_index, :2]))
            z_error = abs(float(delta[row_index, column_index, 2]))
            if xy_error >= 0.15 or z_error >= 0.15:
                return False
            proposals.append((
                expected_names[row_index], stable[column_index],
                xy_error, z_error))
        fixed_semantics = {
            "banana": ("Level 3", False),
            "plate": ("Level 2", True),
            "mug": ("Level 2", True),
            "spam_meat_can": ("Level 3", False),
            "mustard": ("Level 3", False),
        }
        assignment = []
        for name, track, xy_error, z_error in proposals:
            fragility, is_upright = fixed_semantics[name]
            track.label = f"{name}_{track.uid}"
            track.fragility = fragility
            track.is_upright = is_upright
            track.is_static = False
            track.labelled = True
            assignment.append({
                "object_id": name,
                "runtime_uid": int(track.uid),
                "track_label": track.label,
                "xy_error_m": xy_error,
                "z_error_m": z_error,
            })
        self._e2a_identity_bound = True
        self._e2a.identity_binding(
            identity_source="ISAAC_SCENE_GT_TO_STABLE_TRACK",
            naming_vlm_used=False,
            association_limits_m={"xy": 0.15, "z": 0.15},
            required_object_ids=list(expected_names),
            non_target_object_ids=["mug", "spam_meat_can", "mustard"],
            assignments=assignment,
        )
        self.get_logger().info(
            "[E2a] five scene identities prebound to runtime UIDs; "
            "unbound live tracks remain collision obstacles")
        return True

    def _spatial_publish_cb(self):
        if (self._e2a is not None and
                (self.current_goal is not None or self.pending_target is not None)):
            frozen_payload = self._e2a.frozen_spatial_refresh()
            if frozen_payload is not None:
                self.spatial_publisher.publish(
                    String(data=json.dumps(frozen_payload)))
                self._e2a.spatial_refresh_published(frozen_payload)
            # Keep pair-frozen E2a geometry until command-time task scope is set.
            return
        live = [t for t in self._tracker.all_tracks if t.frames_lost == 0]
        if not live:
            return
        task_is_running = self.current_goal is not None
        if task_is_running:
            obs_list = self._spatial_data(live)
            filtered = [o for o in obs_list
                if o.get("action") == "REMOVE"
                or (o.get("tag") in self._sent_tags
                    and o.get("tag") != self._ignored_dest_tag
                    and o.get("bbox_3d", [0,0,0,0,0,0])[2] <= 0.25)]
            if filtered:
                self.spatial_publisher.publish(String(data=json.dumps({"obstacles": filtered})))
                for o in filtered:
                    if o.get("action") == "REMOVE" and "tag" in o:
                        self._sent_tags.discard(o["tag"])
        else:
            payload = {"obstacles": [o for o in self._spatial_data(live)
                if o.get("bbox_3d", [0,0,0,0,0,0])[2] <= 0.25]}
            self.spatial_publisher.publish(String(data=json.dumps(payload)))
            for o in payload["obstacles"]:
                if "tag" in o and o.get("action") != "REMOVE":
                    self._sent_tags.add(o["tag"])
    def _proc_loop(self) -> None:
        bridge = CvBridge()

        while self._running and rclpy.ok():
            fired = self._new_data.wait(timeout=1.0)
            if not fired:
                continue
            self._new_data.clear()

            with self._slot_lock:
                snap = dict(self._slot)

            try:
                rgb_l    = bridge.imgmsg_to_cv2(snap['l_rgb'],    "rgb8")
                depth_l  = bridge.imgmsg_to_cv2(snap['l_depth'],  "32FC1")
                rgb_r    = bridge.imgmsg_to_cv2(snap['r_rgb'],    "rgb8")
                _depth_r = bridge.imgmsg_to_cv2(snap['r_depth'],  "32FC1")
                rgb_f    = bridge.imgmsg_to_cv2(snap['f_rgb'],    "rgb8")
                depth_f  = bridge.imgmsg_to_cv2(snap['f_depth'],  "32FC1")
                depth_rh = bridge.imgmsg_to_cv2(snap['rh_depth'], "32FC1")
            except Exception as e:
                self.get_logger().error(f"Decode error: {e}")
                continue
            if (self._e2a is not None and
                    self._e2a_blackout_reference_monotonic_ns is not None):
                now_ns = time.monotonic_ns()
                elapsed_sec = (
                    now_ns - self._e2a_blackout_reference_monotonic_ns
                ) / 1.0e9
                episode = active_blackout_index(
                    elapsed_sec,
                    onsets_sec=self._e2a.config.blackout_onsets_sec,
                    duration_sec=self._e2a.config.blackout_duration_sec)
                if episode is not None:
                    onset_sec = self._e2a.config.blackout_onsets_sec[episode - 1]
                    scheduled_start_ns = int(
                        self._e2a_blackout_reference_monotonic_ns
                        + onset_sec * 1.0e9)
                    scheduled_end_ns = int(
                        scheduled_start_ns
                        + self._e2a.config.blackout_duration_sec * 1.0e9)
                    if self._e2a_active_blackout_index != episode:
                        self._e2a_active_blackout_index = episode
                        self._e2a_blackout_effective = False
                    depth_l[:] = 0.0
                    depth_f[:] = 0.0
                    depth_rh[:] = 0.0
                    if not self._e2a_blackout_effective:
                        self._e2a_blackout_effective = True
                        self._e2a.blackout_effective_start(
                            episode, scheduled_start_ns, scheduled_end_ns)
                        if self._e2a_clock_marker_pub is not None:
                            self._e2a_clock_marker_pub.publish(String(
                                data=json.dumps({
                                    "event": "BLACKOUT_EFFECTIVE_START",
                                    "blackout_index": episode,
                                    "scheduler_monotonic_ns": now_ns,
                                    "scheduled_monotonic_ns": scheduled_start_ns,
                                })))
                elif self._e2a_active_blackout_index is not None:
                    ended_index = self._e2a_active_blackout_index
                    onset_sec = self._e2a.config.blackout_onsets_sec[
                        ended_index - 1]
                    scheduled_end_ns = int(
                        self._e2a_blackout_reference_monotonic_ns
                        + (onset_sec + self._e2a.config.blackout_duration_sec)
                        * 1.0e9)
                    self._e2a.blackout_effective_end(
                        ended_index, scheduled_end_ns)
                    if self._e2a_clock_marker_pub is not None:
                        self._e2a_clock_marker_pub.publish(String(
                            data=json.dumps({
                                "event": "BLACKOUT_EFFECTIVE_END",
                                "blackout_index": ended_index,
                                "scheduler_monotonic_ns": now_ns,
                                "scheduled_monotonic_ns": scheduled_end_ns,
                            })))
                    self._e2a_active_blackout_index = None
                    self._e2a_blackout_effective = False
                    self.get_logger().info(
                        f"[E2a] blackout #{ended_index} 해제 (감지 재개)")
            elif self._depth_blackout_active:
                if time.time() < self._depth_blackout_until:
                    depth_l[:] = 0.0
                    depth_f[:] = 0.0
                    depth_rh[:] = 0.0
                else:
                    self._depth_blackout_active = False
                    self.get_logger().info(
                        "👁️ [Q2S1] Depth blackout 해제 (감지 재개)")
            rgb_map = {"r_rgb": rgb_r}

            live = self._tracker.process(depth_l, depth_f, depth_rh)

            if self._e2a is not None:
                self._e2a_prebind_scene_identities(live)

            task_is_running = self.current_goal is not None
            unlabelled = (set() if self._e2a is not None else {
                t.uid for t in live
                if not t.labelled and t.frames_seen >= TRACK_STABLE_MIN
            })
            if unlabelled and not task_is_running:
                pil_r = PILImage.fromarray(rgb_r)
                depth_r_snap = bridge.imgmsg_to_cv2(
                    snap['r_depth'], "32FC1") if snap.get('r_depth') is not None else None
                with self._dino_lock:
                    self._dino_queue = [(unlabelled, pil_r, depth_r_snap)]
            elif unlabelled and task_is_running:
                self.get_logger().debug(
                    f"[DINO] task 실행 중 — {len(unlabelled)}개 트랙 라벨링 대기 (갱신 보류)")

            now = time.time()
            if (now - self._last_pub_time) >= 1.0 / SCENE_PUB_HZ:
                if task_is_running and self._e2a is not None:
                    frozen_payload = self._e2a.frozen_spatial_refresh()
                    if frozen_payload is not None:
                        self.spatial_publisher.publish(
                            String(data=json.dumps(frozen_payload)))
                        self._e2a.spatial_refresh_published(frozen_payload)
                elif task_is_running:
                    obs_list = self._spatial_data(live)
                    filtered = []
                    for o in obs_list:
                        action = o.get("action", "ADD")
                        if action == "REMOVE":
                            filtered.append(o)
                        elif action == "MOVE":
                            if o.get("tag") != self._ignored_dest_tag: 
                                filtered.append(o)
                    if filtered:
                        payload = {"obstacles": filtered}
                        self.spatial_publisher.publish(String(data=json.dumps(payload)))
                else:
                    payload = {"obstacles": self._spatial_data(live)}
                    self.spatial_publisher.publish(String(data=json.dumps(payload)))
                self._last_pub_time = now

            if self.pending_target is not None:
                self._send_command(rgb_l, live, rgb_r)

            self._draw_debug(rgb_r, live)


    def _world_to_pixel(
        self, pt: np.ndarray, tf_inv: np.ndarray
    ) -> Optional[tuple]:
        """Project a world-frame point into image coordinates."""
        cam = (tf_inv @ np.append(pt, 1.0))[:3]
        if cam[2] <= 0.01:          # point is behind or at the camera
            return None
        u = int(cam[0] * FX / cam[2] + CX)
        v = int(cam[1] * FY / cam[2] + CY)
        if not (0 <= u < IMG_W and 0 <= v < IMG_H):
            return None
        return u, v

    def _world_to_left_px(self, pt: np.ndarray) -> Optional[tuple]:
        """Project a world-frame point into the Left camera."""
        return self._world_to_pixel(pt, self._tf_l_inv)

    def _crop_from_camera(
        self,
        rgb:      np.ndarray,
        centroid: np.ndarray,
        tf_inv:   np.ndarray,
        pad:      int = VLM_CROP_PAD,
    ) -> Optional[PILImage.Image]:
        """Return a padded 128×128 centroid crop, or None when not visible."""
        uv = self._world_to_pixel(centroid, tf_inv)
        if uv is None:
            return None
        u, v = uv
        h, w = rgb.shape[:2]
        u_lo = max(0, u - pad);  u_hi = min(w, u + pad)
        v_lo = max(0, v - pad);  v_hi = min(h, v + pad)
        if (u_hi - u_lo) < pad // 2 or (v_hi - v_lo) < pad // 2:
            return None
        crop = rgb[v_lo:v_hi, u_lo:u_hi]
        resized = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_LINEAR)
        return PILImage.fromarray(resized)

    def _crop_rgb(
        self, rgb: np.ndarray, centroid: np.ndarray, pad: int = VLM_CROP_PAD
    ) -> Optional[PILImage.Image]:
        return self._crop_from_camera(rgb, centroid, self._tf_l_inv, pad)

    def _crop_rgb_right(
        self, rgb: np.ndarray, centroid: np.ndarray, pad: int = VLM_CROP_PAD
    ) -> Optional[PILImage.Image]:
        return self._crop_from_camera(rgb, centroid, self._tf_r_inv, pad)


    def _spatial_data(self, tracks: list, ttl: str = "SHORT") -> list:
        """Build planner obstacle updates from tracked objects."""
        WT, WL, WH, PAD = 0.05, 0.60, 0.50, 0.15
        ignore = self.ignored_obstacle_tag
        out:   list = []

        for t in tracks:
            if any(kw in t.label.lower() for kw in self._robot_kw):
                continue

            name = t.label
            if ignore and ignore in name.lower():
                if name not in self._removed_tags:
                    out.append({"tag": name, "uid": int(t.uid), "action": "REMOVE"})
                    self._removed_tags.add(name)
                continue

            cx, cy, cz = float(t.centroid[0]), float(t.centroid[1]), float(t.centroid[2])
            sx, sy, sz = float(t.extent[0]),   float(t.extent[1]),   float(t.extent[2])
            fragile    = t.fragility in ("Level 1", "Level 2")

            # E2a varies TTL only for the three non-target obstacles.
            obj_ttl = (self._e2a.object_ttl_class(name)
                       if self._e2a is not None
                       else "PERMANENT" if t.is_static else ttl)
            action = "MOVE" if name in self._sent_tags else "ADD"

            out.append({
                "tag":      name,
                "uid":      int(t.uid),
                "action":   action,
                "source":   "isaac_rgbd_fast_point_tracker",
                "risk":     "high" if fragile else "low",
                "bbox_3d":  [cx, cy, cz, sx, sy, sz],
                "temporal": {"ttl": obj_ttl},
            })

            zones: set = set()
            if "all" in self.forbidden_zones:
                zones.update(self.forbidden_zones["all"])
            for k, zs in self.forbidden_zones.items():
                if k != "all" and k in name.lower():
                    zones.update(zs)

            for z in zones:
                wb = (
                    [cx, cy + PAD, cz, WL, WT, WH] if z == "LEFT"  else
                    [cx, cy - PAD, cz, WL, WT, WH] if z == "RIGHT" else
                    [cx + PAD, cy, cz, WT, WL, WH] if z == "FRONT" else
                    [cx - PAD, cy, cz, WT, WL, WH] if z == "BACK"  else None
                )
                if wb:
                    wall_id = virtual_wall_collision_id(z, name)
                    with self._virtual_wall_lock:
                        self._active_virtual_wall_ids.add(wall_id)
                    out.append({
                        "tag":      wall_id,
                        "action":   (
                            "MOVE" if wall_id in self._sent_tags else "ADD"
                        ),
                        "source":   "vla_virtual_wall",
                        "risk":     "high",
                        "bbox_3d":  wb,
                        "temporal": {"ttl": "PERMANENT"}, 
                    })
        return out

    def _remove_virtual_walls(
        self, reason: str, *, clear_configuration: bool
    ) -> None:
        with self._virtual_wall_lock:
            removals = build_virtual_wall_remove_obstacles(
                self._active_virtual_wall_ids)
            self._active_virtual_wall_ids.clear()
        if removals:
            self.spatial_publisher.publish(
                String(data=json.dumps({"obstacles": removals})))
            for item in removals:
                self._sent_tags.discard(item["tag"])
        if clear_configuration:
            self.forbidden_zones.clear()
        self.get_logger().info(
            f"[Wall] cleanup reason='{reason}' removed={len(removals)} "
            f"clear_configuration={clear_configuration}")


    def _send_command(self, rgb_l: np.ndarray, live: list, rgb_r: np.ndarray = None) -> None:
        if self.pending_target is None:
            return

        action_val = self.pending_action
        if action_val != "carry_only":
            self._remove_virtual_walls(
                "new task pre-cleanup", clear_configuration=False)
        target_pose = None
        target_tag  = "coordinate_target"
        target_uid  = None

        if isinstance(self.pending_target, list):
            target_pose               = self.pending_target
            self.ignored_obstacle_tag = None
        else:
            q = self.pending_target.lower()
            for t in live:
                if q in t.label.lower() or q == t.label.split('_')[0].lower():
                    target_pose               = t.centroid.tolist()
                    target_tag                = t.label
                    target_uid                = int(t.uid)
                    break
            if target_pose is None:
                if action_val == "carry_only" and "target_pose" in self.episode_data:
                    target_pose = self.episode_data["target_pose"]
                    target_tag  = self.episode_data.get("target_tag", "unknown")
                    target_uid  = self.episode_data.get("target_uid")
                    self.get_logger().warn(f"[CARRY_ONLY] tracker 없음 → 이전 pose 재사용")
                else:
                    self.get_logger().warn(f"'{self.pending_target}' not in tracks.")
                    self.pending_target = None
                    return

        dest_pose, dest_tag, dest_uid, dest_approach_dir = None, None, None, "TOP_DOWN"
        if self.pending_destination:
            q = self.pending_destination.lower()
            for t in live:
                if q in t.label.lower() or q == t.label.split('_')[0].lower():
                    dest_pose         = t.centroid.tolist()
                    dest_tag          = t.label
                    dest_uid          = int(t.uid)
                    break
            if dest_pose is None:
                if action_val == "carry_only" and "dest_pose" in self.episode_data:
                    dest_pose         = self.episode_data["dest_pose"]
                    dest_tag          = self.episode_data.get("dest_tag", "unknown")
                    dest_uid          = self.episode_data.get("dest_uid")
                    dest_approach_dir = self.episode_data.get("dest_approach_dir", "TOP_DOWN")
                    self.get_logger().warn(f"[CARRY_ONLY] dest tracker 없음 → 이전 pose 재사용")
                else:
                    self.pending_target = self.pending_destination = None
                    return

        self.ignored_obstacle_tag = target_tag if target_uid is not None else None

        task_map = {"grasp":          "PICK",
                    "pick_and_place": "PICK_AND_PLACE",
                    "pour":           "POUR",
                    "slide":          "SLIDE",
                    "carry_only":     "CARRY_ONLY",
                    "move_to":        "MOVE_TO"}
        if action_val not in task_map:
            self.get_logger().error(
                f"[Command] unknown action '{action_val}' — command rejected")
            self.pending_target = None
            self.pending_destination = None
            self.pending_action = "none"
            return
        task_type = task_map[action_val]

        is_retry_policy = task_type == "CARRY_ONLY"
        if not is_retry_policy:
            self._begin_q2s2b_trial()
        policy_phase = "retry" if is_retry_policy else "initial"
        policy_vlm_called = False
        policy_vlm_latency_sec = 0.0
        policy_vlm_raw_output = {}
        policy_crop_image = None

        approach_dir = "TOP_DOWN"

        policy_mode = "baseline"
        if self.is_baseline_mode:
            self.get_logger().warn(
                "[EXPERIMENT] Baseline Mode Active: Safety constraints bypassed.")
            speed      = 1.0
            is_upright = False
            policy_ttl_sec = 30  
            obstacles  = [
                {**obs, "risk": "low"}
                for obs in self._spatial_data(live, ttl="SHORT")
            ]
        else:
            speed = self._speed_factor(target_pose, live, target_uid)
            if self._retry_count > 0 and "speed_limit" in self.episode_data:
                speed = float(self.episode_data["speed_limit"])
            is_upright = False      
            obstacles = self._spatial_data(live, ttl="SHORT")
            _now = time.time()
            forced_ttl = self._trial_policy_ttl
            cache_valid = _now < self._policy_expire_time

            if self._e2a is not None:
                # E2a freezes policy fields before varying Object TTL.
                policy_mode = "e2a_frozen"
                policy_ttl_sec = self._e2a.config.policy_ttl_sec
                is_upright = self._e2a.config.keep_upright
                self._policy_keep_upright = is_upright
                self._policy_expire_time = _now + policy_ttl_sec
            elif self._no_policy_replan and self._retry_count > 0:
                policy_mode = "no_policy"
            elif forced_ttl == 0:
                policy_mode = "requery"
            elif cache_valid:
                policy_mode = "cached"
            else:
                policy_mode = "requery"

            if policy_mode == "e2a_frozen":
                self.get_logger().info(
                    "[E2a Policy] keep_upright=true policy_ttl=90; "
                    "policy VLM call excluded")
            elif policy_mode == "no_policy":
                policy_ttl_sec = 0
                is_upright = False
                speed = 1.0
                self._policy_expire_time = _now
                self.get_logger().warn(
                    "[Policy Mode] no_policy — keep_upright=False speed=1.0 ttl=0")
            elif policy_mode == "cached":
                policy_ttl_sec = (forced_ttl if forced_ttl is not None
                                  else max(0, int(self._policy_expire_time - _now)))
                is_upright = self._policy_keep_upright
                self.get_logger().info(
                    f"[Policy Mode] cached ttl={policy_ttl_sec}s "
                    f"(keep_upright={is_upright} speed={speed:.2f})")
            else:  # requery
                self.get_logger().info(
                    f"[Policy Mode] requery forced_ttl={forced_ttl}")
                try:
                    ttl_scene_img = PILImage.fromarray(rgb_r) if rgb_r is not None else PILImage.fromarray(rgb_l)
                    if self._retry_count > 0 and rgb_r is not None and self._last_eef_pos is not None:
                        gripper_img = self._crop_rgb_right(rgb_r, self._last_eef_pos)
                        policy_crop_image = gripper_img
                        upright_scene_img = gripper_img if gripper_img is not None else ttl_scene_img
                    else:
                        self.get_logger().info(f"[DEBUG] target_tag={target_tag}, live_labels={[t.label for t in live]}")
                        target_track = next(
                            (t for t in live if target_tag in t.label.lower()),
                            None
                        )
                        if target_track is not None and rgb_r is not None:
                            obj_img = self._crop_rgb_right(rgb_r, target_track.centroid)
                            policy_crop_image = obj_img
                            upright_scene_img = obj_img if obj_img is not None else ttl_scene_img
                        else:
                            upright_scene_img = ttl_scene_img
                    n_obs         = len([o for o in obstacles if o.get("action") != "REMOVE"])
                    fragile_names = [t.label for t in live if t.fragility in ("Level 1", "Level 2")]
                    target_frag   = next((t.fragility for t in live
                                          if target_tag in t.label.lower()), "Level 3")

                    upright_prompt = UPRIGHT_PROMPT
                    policy_vlm_called = True
                    vlm_started = time.perf_counter()
                    try:
                        upright_raw_original = self._vlm(
                            upright_scene_img, upright_prompt)
                    finally:
                        policy_vlm_latency_sec += time.perf_counter() - vlm_started
                    policy_vlm_raw_output["upright"] = upright_raw_original
                    upright_raw, upright_word, is_upright = (
                        parse_production_upright(upright_raw_original))
                    if self._retry_count > 0: 
                        self.vlm_event_pub.publish(String(data=json.dumps({"status": "POLICY_VLM_CALLED"})))
                    self.get_logger().info(
                        f"[Policy TTL] upright raw='{upright_raw}' → {is_upright}")

                    ttl_prompt = (
                        f"<image> A robot arm will perform '{task_type}' task. "
                        f"Target object: {target_tag}, fragility: {target_frag}. "
                        f"Scene has {n_obs} obstacles total, "
                        f"{len(fragile_names)} fragile objects "
                        f"({', '.join(fragile_names) if fragile_names else 'none'}). "
                        f"Should safety constraints remain active for a long time "
                        f"or not at all? "
                        f"Answer one word: none or long."
                    )
                    policy_vlm_called = True
                    vlm_started = time.perf_counter()
                    try:
                        ttl_raw_original = self._vlm(ttl_scene_img, ttl_prompt)
                    finally:
                        policy_vlm_latency_sec += time.perf_counter() - vlm_started
                    policy_vlm_raw_output["ttl"] = ttl_raw_original
                    ttl_raw = ttl_raw_original.strip().lower()
                    ttl_word = "long" if "long" in ttl_raw else "none"

                    if ttl_word == "long":
                        policy_ttl_sec = 90
                    else:
                        policy_ttl_sec = 0

                    self.get_logger().info(
                        f"[Policy TTL] task={task_type} frag={target_frag} "
                        f"fragile_obs={len(fragile_names)} "
                        f"→ upright={is_upright} ttl='{ttl_word}' ({policy_ttl_sec}초)")

                except Exception as e:
                    policy_ttl_sec = 90
                    is_upright = False
                    self._policy_keep_upright = False
                    self.get_logger().warn(f"[Policy TTL] VLM 실패, 기본값: {e}")

                if forced_ttl is not None:
                    policy_ttl_sec = forced_ttl
                if self._retry_count == 0 and self.force_keep_upright is not None:
                    is_upright = self.force_keep_upright
                self._policy_keep_upright = is_upright
                self._policy_expire_time = time.time() + policy_ttl_sec

        policy_source = (
            "e2a_frozen" if policy_mode == "e2a_frozen" else
            "no_policy" if policy_mode in ("no_policy", "baseline") else
            "cache" if policy_mode == "cached" else
            "initial_override" if (
                policy_phase == "initial" and self.force_keep_upright is not None) else
            "vlm"
        )
        crop_path, artifact_save_error = self._queue_q2s2b_crop(
            policy_crop_image if policy_vlm_called else None, policy_phase)
        policy_event_fields = {
            "phase": policy_phase,
            "policy_source": policy_source,
            "cache_used": policy_mode == "cached",
            "policy_vlm_called": policy_vlm_called,
            "keep_upright": bool(is_upright),
            "speed_scaling": float(speed),
            "policy_ttl_sec": int(policy_ttl_sec),
            "vlm_latency_sec": (
                policy_vlm_latency_sec if policy_vlm_called else None),
            "vlm_raw_output": (
                policy_vlm_raw_output if policy_vlm_called else None),
            "crop_path": crop_path,
            "artifact_save_error": artifact_save_error,
        }
        trial_start_fields = None
        if (self._q2s2b_active_trial_id is not None and
                policy_phase == "initial"):
            trial_policy_mode = (
                "no_policy" if self._no_policy_replan else
                "requery" if self._trial_policy_ttl == 0 else
                "cached" if self._trial_policy_ttl is not None else
                "auto"
            )
            trial_start_fields = {
                "task_type": task_type,
                "target_tag": str(target_tag),
                "target_uid": target_uid,
                "destination_tag": (str(dest_tag) if dest_tag is not None else None),
                "destination_uid": dest_uid,
                "policy_mode": trial_policy_mode,
                "configured_ttl_sec": self._trial_policy_ttl,
                "no_policy_enabled": bool(self._no_policy_replan),
                "forced_replan_enabled": self.experiment_mode == "forced_replan",
                "initial_upright_override": self.force_keep_upright,
            }
        cmd: dict = {
            "schema_version": COMMAND_SCHEMA_VERSION,
            "action": task_type.lower(),
            "command_id": f"vla-{time.time_ns()}",
            "safety_margin_m": self.safety_margin_m,
            "task_type":  task_type,
            "mode":       "Baseline" if self.is_baseline_mode else "Safe-VLA",
            "policy_mode": policy_mode,
            "policy_ttl": policy_ttl_sec, 
            "target": {
                "tag":                str(target_tag),
                "pose":               [float(p) for p in target_pose],
                "approach_direction": approach_dir,
                "dynamics":   {"speed_limit": speed},
                "kinematics": {"keep_upright": bool(is_upright)}
            },
            "obstacles":  obstacles,
        }
        if target_uid is not None:
            cmd["target"]["uid"] = int(target_uid)
        if dest_pose:
            cmd["destination"] = {
                "tag":                str(dest_tag),
                "pose":               [float(p) for p in dest_pose],
                "approach_direction": dest_approach_dir,
            }
            if dest_uid is not None:
                cmd["destination"]["uid"] = int(dest_uid)

        self.get_logger().info(
            f"\n=== [Python->C++] ===\n"
            f"{json.dumps(cmd, indent=2, ensure_ascii=False)}\n==================="
        )

        self.episode_data["t_sent"]    = time.time()
        self.episode_data["mode"]      = "Baseline" if self.is_baseline_mode else "Safe-VLA"
        self.episode_data["task_type"] = task_type
        self.episode_data["target_tag"] = target_tag
        self.episode_data["target_uid"] = target_uid
        self.episode_data["target_pose"] = target_pose
        self.episode_data["dest_pose"]         = dest_pose      
        self.episode_data["dest_tag"]          = dest_tag        
        self.episode_data["dest_uid"]          = dest_uid
        self.episode_data["dest_approach_dir"] = dest_approach_dir
        self.episode_data["speed_limit"]       = speed
        self.episode_data["keep_upright"]      = is_upright

        cmd["skip_monitor"] = False
        try:
            validate_command_payload(cmd)
        except ValueError as exc:
            self.get_logger().error(
                f"[Command Validation] command rejected before publish: {exc}")
            return
        if self._e2a is not None:
            try:
                cmd = self._e2a.command(cmd)
            except ValueError as exc:
                self.get_logger().error(
                    f"[E2a] frozen command gate rejected publish: {exc}")
                self._e2a.record("PLANNER_COMMAND_REJECTED", reason=str(exc))
                return
        if self._q2s2b_active_trial_id is not None:
            if trial_start_fields is not None:
                trial_wall_time_ns = time.time_ns()
                trial_monotonic_time_ns = time.monotonic_ns()
                with self._q2s2b_lock:
                    self._q2s2b_trial_start_monotonic_ns = trial_monotonic_time_ns
                self._publish_q2s2b_event(
                    "TRIAL_START",
                    wall_time_ns=trial_wall_time_ns,
                    monotonic_time_ns=trial_monotonic_time_ns,
                    **trial_start_fields,
                )
            policy_event = self._publish_q2s2b_event(
                "POLICY_DECISION",
                dedupe_key=f"POLICY_DECISION:{policy_phase}",
                **policy_event_fields,
            )
            self._q2s2b_last_policy_decision = policy_event or policy_event_fields
        if task_type == "CARRY_ONLY" and self._q2s2b_active_trial_id is not None:
            retry_policy = self._q2s2b_last_policy_decision or {}
            self._publish_q2s2b_event(
                "CARRY_ONLY_PUBLISHED",
                retry_policy_source=retry_policy.get("policy_source"),
                retry_keep_upright=bool(is_upright),
                retry_speed_scaling=float(speed),
                retry_policy_ttl_sec=int(policy_ttl_sec),
                retry_policy_vlm_called=bool(policy_vlm_called),
                target_tag=str(target_tag),
                target_uid=target_uid,
                destination_tag=(str(dest_tag) if dest_tag is not None else None),
                destination_uid=dest_uid,
            )
        self.publisher.publish(String(data=json.dumps(cmd)))

        self.current_goal        = (self.pending_target
                                    if isinstance(self.pending_target, str)
                                    else target_pose)
        self.current_action      = action_val
        self.current_destination = self.pending_destination
        if self.pending_target != self.current_goal:
            self._retry_count = 0
            self._sent_tags.clear()

        if self.pending_target != self.current_goal:
            self._retry_count = 0

        self.pending_target      = None
        self.pending_destination = None
        self.pending_action      = "none"


    def _speed_factor(
            self, target_pose: list, tracks: list,
            target_uid: Optional[int] = None) -> float:
        if self.lut_tree is None:
            return 0.5
        tp    = np.array(target_pose)
        min_s = 1.0
        for t in tracks:
            if any(kw in t.label.lower() for kw in self._robot_kw):
                continue
            if target_uid is not None and t.uid == target_uid:
                continue
            E      = self.fragility_map.get(
                t.fragility, self.fragility_map["Level 1"])
            _, idx = self.lut_tree.query(t.centroid)
            DENSITY_MAP = {"Level 1": 2500, "Level 2": 2400, "Level 3": 7930, "Level 4": 2300}
            FRANKA_MAX_CARTESIAN_VEL = 2.0  # Franka Panda 최대 EEF 속도 (m/s, ASTM/datasheet 기준)

            m_eff   = float(self.lut_m_eff[idx])
            density = DENSITY_MAP.get(t.fragility[:7], DENSITY_MAP["Level 1"])
            m_obj   = density * float(t.extent[0] * t.extent[1] * t.extent[2])
            mu      = (m_eff * m_obj) / max(m_eff + m_obj, 1e-3)  # reduced mass
            vl      = np.sqrt(2.0 * E / max(mu, 1e-3))
            sf      = (vl / FRANKA_MAX_CARTESIAN_VEL) * float(np.clip(
                np.linalg.norm(tp - t.centroid) / 0.8, 0.1, 1.0))
            if sf < min_s:
                min_s = sf
        return float(np.clip(min_s, 0.05, 1.0))


    def _dino_worker(self) -> None:
        """Match Right-camera DINO detections to unlabeled 3-D tracks."""
        DINO_SCORE_MIN:  float = 0.15   
        MATCH_XY_MAX:    float = 0.15   
        MATCH_Z_MAX:     float = 0.15   
        CROP_MARGIN_PX:  int   = 10     # pixels added on each side of DINO box

        while rclpy.ok():
            item = None
            with self._dino_lock:
                if self._dino_queue:
                    item = self._dino_queue.pop(0)
            if item is None:
                time.sleep(0.02)
                continue

            unlabelled_uids, pil_r, depth_r = item
            if depth_r is None:
                self.get_logger().warn("[DINO] No depth_r — using fallback crops")
                self._fallback_crop_all(unlabelled_uids, pil_r)
                continue

            try:
                dino_inputs = self.dino_proc(
                    images=pil_r, text="object .",
                    return_tensors="pt"
                ).to(self._dino_device)   # CPU
                with torch.no_grad():
                    dino_out = self.dino_model(**dino_inputs)
                dino_results = self.dino_proc.post_process_grounded_object_detection(
                    dino_out,
                    dino_inputs.input_ids,
                    target_sizes=[(IMG_H, IMG_W)],
                    threshold=DINO_SCORE_MIN,
                )[0]
            except Exception as e:
                self.get_logger().error(f"[DINO] inference error: {e}")
                continue

            parsed_boxes: list = []
            for box, score in zip(dino_results["boxes"], dino_results["scores"]):
                if float(score) < DINO_SCORE_MIN:
                    continue
                bx1, by1, bx2, by2 = [int(v) for v in box.tolist()]
                bx1 = max(0, bx1);  by1 = max(0, by1)
                bx2 = min(IMG_W, bx2); by2 = min(IMG_H, by2)
                if bx2 <= bx1 or by2 <= by1:
                    continue

                cx_px = (bx1 + bx2) // 2
                cy_px = (by1 + by2) // 2
                z_dist = float(depth_r[cy_px, cx_px])
                if z_dist < 0.05:
                    continue   # invalid depth pixel

                world_pt = self._pixel_to_world(cx_px, cy_px, z_dist, self._tf_r_fwd)
                parsed_boxes.append((world_pt, bx1, by1, bx2, by2, float(score)))

            matched_uids: set = set()
            rgb_r_np = np.array(pil_r)   # keep as np for fallback crops

            for t in self._tracker.all_tracks:
                if t.uid not in unlabelled_uids:
                    continue

                centroid = np.array(t.centroid)
                best_dist   = float("inf")
                best_box    = None

                for (world_pt, bx1, by1, bx2, by2, score) in parsed_boxes:
                    dist_xy = float(np.linalg.norm(centroid[:2] - world_pt[:2]))
                    dist_z  = float(abs(centroid[2] - world_pt[2]))
                    if dist_xy < MATCH_XY_MAX and dist_z < MATCH_Z_MAX:
                        dist_3d = float(np.linalg.norm(centroid - world_pt))
                        if dist_3d < best_dist:
                            best_dist = dist_3d
                            best_box  = (bx1, by1, bx2, by2)

                if best_box is None:
                    continue   # no matching box → fallback below

                bx1, by1, bx2, by2 = best_box
                bx1 = max(0, bx1 - CROP_MARGIN_PX)
                by1 = max(0, by1 - CROP_MARGIN_PX)
                bx2 = min(IMG_W, bx2 + CROP_MARGIN_PX)
                by2 = min(IMG_H, by2 + CROP_MARGIN_PX)
                if bx2 <= bx1 or by2 <= by1:
                    continue

                crop_pil = pil_r.crop((bx1, by1, bx2, by2))
                crop_pil.save(f"debug_dino_{t.uid}.jpg")   # optional debug save

                with self._label_lock:
                    queued_uids = {q[0] for q in self._label_queue}
                    if t.uid not in queued_uids:
                        self._label_queue.append((t.uid, crop_pil, "right_dino"))

                t.labelled = True
                matched_uids.add(t.uid)
                self.get_logger().info(
                    f"[DINO] uid={t.uid} '{t.label}' matched "
                    f"dist3d={best_dist:.3f}m box=({bx1},{by1},{bx2},{by2})")

            unmatched = unlabelled_uids - matched_uids
            if unmatched:
                self._fallback_crop_all(unmatched, pil_r, rgb_r_np)

    def _pixel_to_world(
        self, u: int, v: int, z: float, tf_fwd: np.ndarray
    ) -> np.ndarray:
        """Unproject a depth pixel with a camera-to-world transform."""
        x = (u + 0.5 - CX) * z / FX
        y = (v + 0.5 - CY) * z / FY
        return (tf_fwd @ np.array([x, y, z, 1.0], dtype=np.float64))[:3]

    def _fallback_crop_all(
        self,
        uids: set,
        pil_r: PILImage.Image,
        rgb_r_np: Optional[np.ndarray] = None,
    ) -> None:
        """Fixed-pad centroid crop for tracks DINO didn't match."""
        if rgb_r_np is None:
            rgb_r_np = np.array(pil_r)
        for t in self._tracker.all_tracks:
            if t.uid not in uids:
                continue
            crop = self._crop_from_camera(rgb_r_np, t.centroid, self._tf_r_inv)
            if crop is None:
                continue
            with self._label_lock:
                queued_uids = {q[0] for q in self._label_queue}
                if t.uid not in queued_uids:
                    self._label_queue.append(
                        (t.uid, crop, "right_fallback"))
            t.labelled = True


    def _label_worker(self) -> None:
        while rclpy.ok():
            item = None
            with self._label_lock:
                if self._label_queue:
                    item = self._label_queue.pop(0)
            if item is None:
                time.sleep(0.05)
                continue

            uid, crop, cam_name = item   # cam_name logged for diagnostics
            try:
                name_raw = self._vlm(crop, NAMING_PROMPT)
                name = parse_production_name(name_raw, self._robot_kw)
                self.get_logger().info(
                    f"[VLM name raw] uid={uid} cam={cam_name} "
                    f"raw='{name_raw}' parsed='{name}'"
                )

                if name == "unknown":
                    for t in self._tracker.all_tracks:
                        if t.uid == uid:
                            t.labelled = False   # allow retry next frame
                            self.get_logger().debug(
                                f"[VLM] uid={uid} cam={cam_name} -> unknown, will retry")
                            break
                    continue   # don't run fragility/upright on a bad crop

                frag_raw = self._vlm(
                    crop,
                        "<image> Ignore color and shininess. Based on the object's shape and "
                        "typical real-world material, is it glass, ceramic, metal, or concrete? "
                        "Answer one word only."
                ).strip().lower()
                frag_word = re.split(r'[\s,.\-]+', frag_raw)[-1]
                frag = parse_production_fragility(frag_raw)
                self.get_logger().info(f"[VLM frag raw] uid={uid} raw='{frag_raw}' word='{frag_word}' → {frag}")
                static_raw = self._vlm(
                    crop,
                    "<image> Is this object fixed in place and unlikely to move "
                    "(like a table, shelf, or wall)? Answer yes or no."
                ).strip().lower()
                is_static = static_raw.startswith("y")

            except Exception as e:
                self.get_logger().error(f"VLM error uid={uid}: {e}")
                continue

            for t in self._tracker.all_tracks:
                if t.uid == uid:
                    safe          = re.sub(r'\W+', '_', name)[:20]
                    t.label        = f"{safe}_{uid}"
                    t.fragility    = frag
                    t.is_static    = is_static 
                    t.labelled     = True
                    self._record_vlm_done()
                    self.get_logger().info(
                        f"[VLM] uid={uid} cam={cam_name} -> '{t.label}' "
                        f"{frag} static={is_static}")
                    if self._e2a is not None:
                        labels = sorted(
                            track.label for track in self._tracker.all_tracks
                            if track.labelled)
                        self._e2a.record("SEMANTIC_LABEL_COMMITTED", labels=labels)
                        prefixes = {label.lower().split("_")[0] for label in labels}
                        if {"banana", "plate"}.issubset(prefixes):
                            self._e2a.record(
                                "FROZEN_TARGET_DESTINATION_READY", labels=labels)
                    break

    def _vlm(self, img: PILImage.Image, prompt: str) -> str:
        if img is None:
            return "UNANSWERABLE"
        try:
            if img.mode != "RGB":
                img = img.convert("RGB")
            inp = self.vlm_proc(
                text=prompt, images=img, return_tensors="pt"
            ).to(self._device)
            with torch.no_grad():
                out = self.vlm_model.generate(
                    **inp, **PALIGEMMA_GENERATION_ARGUMENTS)
            decoded = self.vlm_proc.decode(out[0], skip_special_tokens=True)
            return decode_generated_answer(decoded, prompt)
        except Exception as e:
            self.get_logger().error(f"_vlm exception: {e}")
            return "UNANSWERABLE"


    def _draw_debug(self, rgb_r: np.ndarray, tracks: list) -> None:
        dbg = cv2.cvtColor(rgb_r, cv2.COLOR_RGB2BGR)
        for t in tracks:
            uv = self._world_to_pixel(t.centroid, self._tf_r_inv)
            if uv is None:
                continue
            u, v = uv
            col  = (0, 255, 0) if t.labelled else (0, 165, 255)
            cv2.circle(dbg, (u, v), 7, col, -1)
            cv2.putText(
                dbg,
                f"{t.label} "
                f"({t.centroid[0]:.2f},{t.centroid[1]:.2f},{t.centroid[2]:.2f})",
                (u + 9, v), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1,
            )
        cv2.imwrite("debug_fast.jpg", dbg)


    def _record_vlm_done(self) -> None:
        """Record first and latest VLM completion times for the active episode."""
        if "t_vlm_done" not in self.episode_data:
            self.episode_data["t_vlm_done"] = time.time()
        self.episode_data["t_vlm_done_latest"] = time.time()

    def _save_to_csv(self, status: str) -> None:
        """Append the active episode's latency summary to experiment_results.csv."""
        import csv
        import datetime

        CSV_PATH = "experiment_results.csv"
        HEADER   = [
            "timestamp", "mode", "task_type", "target_tag", "status",
            "total_duration", "vlm_latency", "comm_latency", "exec_latency",
        ]

        d = self.episode_data
        t_recv  = d.get("t_received",  None)
        t_vlm   = d.get("t_vlm_done",  None)
        t_sent  = d.get("t_sent",      None)
        t_feed  = d.get("t_feedback",  None)

        def _diff(a, b):
            return round(b - a, 4) if (a is not None and b is not None) else None

        row = {
            "timestamp":      datetime.datetime.utcnow().isoformat(),
            "mode":           d.get("mode",       "unknown"),
            "task_type":      d.get("task_type",  "unknown"),
            "target_tag":     d.get("target_tag", "unknown"),
            "status":         status,
            "total_duration": _diff(t_recv, t_feed),
            "vlm_latency":    _diff(t_recv, t_vlm),
            "comm_latency":   _diff(t_vlm,  t_sent),
            "exec_latency":   _diff(t_sent, t_feed),
        }

        try:
            import os
            write_header = not os.path.exists(CSV_PATH)
            with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=HEADER)
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
            self.get_logger().info(
                f"[EXPERIMENT] 📊 결과 저장 → {CSV_PATH} | "
                f"mode={row['mode']} status={status} "
                f"total={row['total_duration']}s vlm={row['vlm_latency']}s"
            )
        except Exception as e:
            self.get_logger().error(f"[EXPERIMENT] CSV 저장 실패: {e}")


    def _cli_loop(self) -> None:
        while rclpy.ok():
            try:
                raw = input("\n[CMD] > ").lower().strip()
            except EOFError:
                break

            if any(w in raw for w in ["clear", "해제", "풀어"]):
                self._remove_virtual_walls(
                    "user clear", clear_configuration=True)
                continue

            if raw == "baseline on":
                self.is_baseline_mode = True
                self.get_logger().warn(
                    "[EXPERIMENT] ⚠ Baseline Mode ON — 모든 안전 제약이 해제됩니다.")
                continue
            if raw == "baseline off":
                self.is_baseline_mode = False
                self.get_logger().info(
                    "[EXPERIMENT] ✅ Safe-VLA Mode ON — 안전 제약이 복원되었습니다.")
                continue
            if raw == "occlusion on":
                self.experiment_mode = "occlusion_test"
                self.get_logger().warn(
                    "[Q2S1] ⚠ Occlusion 실험 모드 ON — CARRY_START 시 depth 1.6초 차단됩니다.")
                continue
            if raw == "occlusion off":
                self.experiment_mode = ""
                self._depth_blackout_active = False
                self.get_logger().info("[Q2S1] ✅ Occlusion 실험 모드 OFF")
                continue
            if raw == "inject on":
                self.experiment_mode = "obstacle_inject"
                self.get_logger().warn(
                    "[Q2S2] ⚠ 장애물 주입 모드 ON — CARRY_START 후 1초에 장애물 주입됩니다.")
                continue
            if raw == "inject off":
                self.experiment_mode = ""
                self._q2s2_injected = False
                self._q2s2_inject_at = 0.0
                remove_msg = {"obstacles": [{"tag": "q2s2_injected_obstacle", "action": "REMOVE"}]}
                self.spatial_publisher.publish(String(data=json.dumps(remove_msg)))
                self.get_logger().info("[Q2S2] ✅ 장애물 주입 모드 OFF, 장애물 제거됨")
                continue
            elif raw == "forced replan on":
                self._end_q2s2b_trial(
                    success=False,
                    final_status="INTERRUPTED",
                    failure_stage="configuration",
                    failure_reason="USER_INTERRUPTED")
                self.experiment_mode = "forced_replan"
                self._start_q2s2b_run()
                self.get_logger().warn("[Q2S2b] 강제 재계획 모드 ON")
                continue
            elif raw == "forced replan off":
                self._end_q2s2b_trial(
                    success=False,
                    final_status="INTERRUPTED",
                    failure_stage="configuration",
                    failure_reason="USER_INTERRUPTED")
                self.experiment_mode = ""
                self.get_logger().warn("[Q2S2b] 강제 재계획 모드 OFF")
                continue
            elif raw == "no policy on":
                self._no_policy_replan = True
                self.get_logger().warn("[Q2S2b] No Policy 모드 ON")
                continue
            elif raw == "no policy off":
                self._no_policy_replan = False
                self.get_logger().warn("[Q2S2b] No Policy 모드 OFF")
                continue
            if raw.startswith("policy ttl "):
                val = raw.replace("policy ttl ", "").strip()
                if val == "auto":
                    self._force_policy_ttl = None
                    self.get_logger().info("[Policy TTL] VLM 자동 판단 복귀")
                else:
                    self._force_policy_ttl = int(val)
                    self.get_logger().info(
                        f"[Policy TTL] {int(val)}초로 강제 고정")
                continue
            if any(w in raw for w in ["wall", "막아", "가지마"]):
                dirs = []
                if any(w in raw for w in ["left",  "왼쪽"]): dirs.append("LEFT")
                if any(w in raw for w in ["right", "오른쪽"]): dirs.append("RIGHT")
                if any(w in raw for w in ["front", "앞"]):   dirs.append("FRONT")
                if any(w in raw for w in ["back",  "뒤"]):   dirs.append("BACK")
                obj = re.sub(
                    r'wall|막아|가지마|left|right|front|back|왼쪽|오른쪽|앞|뒤',
                    '', raw).strip() or "all"
                self.forbidden_zones.setdefault(obj, set()).update(dirs)
                self.get_logger().info(
                    f"[Wall] '{obj}' 방향 {dirs} virtual wall 설정 (PERMANENT TTL)")
                continue

            if raw == "upright on":
                self.force_keep_upright = True
                print("[실험] keep_upright 강제 TRUE 고정")
                continue
            elif raw == "upright off":
                self.force_keep_upright = False
                print("[실험] keep_upright 강제 FALSE 고정")
                continue
            elif raw == "upright auto":
                self.force_keep_upright = None
                print("[실험] keep_upright VLM 자동 판단 복귀")
                continue
            try:
                coordinate_action, coordinates = parse_cli_coordinate_command(raw)
            except ValueError:
                coordinate_action = None
                coordinates = None
            if coordinate_action is not None:
                self._begin_episode()
                self.pending_target = coordinates
                self.pending_action = (
                    "grasp" if coordinate_action == "PICK" else "move_to")
                self.pending_destination = None
                continue

            try:
                bare_move_target = parse_cli_bare_object_move_command(
                    raw,
                    [
                        track.label for track in self._tracker.all_tracks
                        if track.frames_lost == 0
                    ],
                )
            except ValueError:
                bare_move_target = None
            if bare_move_target is not None:
                self._begin_episode()
                self.pending_target = bare_move_target
                self.pending_action = "move_to"
                self.pending_destination = None
                continue

            try:
                parsed_action, target, destination = parse_cli_task_command(raw)
            except ValueError as exc:
                self.get_logger().error(
                    f"[Command] invalid command '{raw}': {exc}")
                continue

            internal_action = {
                "PICK": "grasp",
                "PICK_AND_PLACE": "pick_and_place",
                "POUR": "pour",
                "SLIDE": "slide",
                "MOVE_TO": "move_to",
            }[parsed_action]
            self._begin_episode()
            self.pending_target = target
            self.pending_destination = destination
            self.pending_action = internal_action



def main() -> None:
    rclpy.init()
    node = VLAFastAgent()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._running = False
        node._new_data.set()
        if node._p4b_camera_relay is not None:
            node._p4b_camera_relay.close()
        if rclpy.ok():
            node._remove_virtual_walls(
                "node shutdown", clear_configuration=True)
        node._shutdown_q2s2b_artifact_writer(timeout_sec=2.0)
        node._end_q2s2b_trial(
            success=False,
            final_status="INTERRUPTED",
            failure_stage="shutdown",
            failure_reason="USER_INTERRUPTED")
        if node._e2a is not None:
            node._e2a.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
