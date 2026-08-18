import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


VLM_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLM_DIR))

from q4_common import (  # noqa: E402
    OBJECT_IDS,
    build_scene_plan,
    design_counts,
    initial_spawn_offset_m,
    initial_spawn_position_m,
    load_config,
)
from q4_capture_scenes import (  # noqa: E402
    AnnotatorDataNotReady,
    PLATE_MASK_MAX_AXIS_ASPECT_RATIO,
    PLATE_MASK_MAX_PCA_ELONGATION_RATIO,
    _advance_stabilization,
    _annotator_payload_readiness,
    _camera_pose_validation,
    _camera_view_tensors,
    _compare_scene_freshness,
    _configure_physx_update_to_usd,
    _capture_scene_plan,
    _extract_freshness_metadata,
    _max_scenes_argument,
    _object_placement_errors,
    _plate_mask_shape_metrics,
    _image_space_overlap_diagnostics,
    _reattach_annotator_bundle,
    _recreate_annotator_bundle,
    _restore_layout_snapshot,
    _run_startup_physics_bootstrap,
    _save_plate_geometry_diagnostics,
    _scene_geometry_signature,
    _scheduled_stabilization_sequences,
    _slot_trace_errors,
    _stabilization_checkpoint_steps,
    _stabilization_step_count,
    _wait_for_annotator_payloads,
)


CONFIG_PATH = VLM_DIR / "configs" / "q4_output_reproducibility.yaml"
CAPTURE_PATH = VLM_DIR / "q4_capture_scenes.py"


class _SequenceAnnotator:
    def __init__(self, payloads):
        self.payloads = list(payloads)
        self.calls = 0

    def get_data(self):
        payload = self.payloads[min(self.calls, len(self.payloads) - 1)]
        self.calls += 1
        return payload


class _FakeSimulation:
    def __init__(self):
        self.render_steps = 0

    def step(self, *, render):
        if render is not True:
            raise AssertionError("readiness steps must render")
        self.render_steps += 1


class _FakeTensor:
    def __init__(self, values, *, dtype, device):
        self.values = np.asarray(values)
        self.shape = self.values.shape
        self.dtype = dtype
        self.device = device


class _FakeTorch:
    float32 = "float32"

    @staticmethod
    def as_tensor(values, *, dtype, device):
        return _FakeTensor(values, dtype=dtype, device=device)

    @staticmethod
    def tensor(values, *, dtype, device):
        return _FakeTensor(values, dtype=dtype, device=device)

    @staticmethod
    def zeros(shape, *, dtype, device):
        return _FakeTensor(np.zeros(shape), dtype=dtype, device=device)


class _FakeCamera:
    device = "cuda:7"


class _FakeScene:
    def __init__(self, rigid_objects=None):
        self.updates = []
        self.rigid_objects = rigid_objects or {}

    def update(self, dt):
        self.updates.append(dt)


class _FakeRigid:
    device = "cpu"

    def __init__(self):
        self.pose_writes = []
        self.velocity_writes = []

    def write_root_pose_to_sim(self, value):
        self.pose_writes.append(value)

    def write_root_velocity_to_sim(self, value):
        self.velocity_writes.append(value)


class _BootstrapPhysxView:
    count = 1

    def __init__(self, rigid, prim_path):
        self.rigid = rigid
        self.prim_paths = [prim_path]

    def get_transforms(self):
        position = self.rigid.positions[self.rigid.step_index]
        return np.asarray([position + [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)

    def get_velocities(self):
        return np.zeros((1, 6), dtype=np.float32)


class _UnavailableBootstrapPhysxView(_BootstrapPhysxView):
    def get_transforms(self):
        raise RuntimeError("native view unavailable")


class _UnavailableVelocityPhysxView(_BootstrapPhysxView):
    def get_velocities(self):
        raise RuntimeError("velocity view unavailable")


class _NonfiniteBootstrapPhysxView(_BootstrapPhysxView):
    def get_transforms(self):
        result = super().get_transforms()
        result[0, 0] = np.nan
        return result


class _BootstrapData:
    def __init__(self, rigid):
        self.rigid = rigid

    @property
    def root_state_w(self):
        position = self.rigid.positions[self.rigid.step_index]
        return np.asarray(
            [position + [1.0, 0.0, 0.0, 0.0] + [0.0] * 6],
            dtype=np.float32,
        )


class _BootstrapRigid:
    def __init__(self, object_id, positions):
        self.positions = [list(map(float, position)) for position in positions]
        self.step_index = 0
        self.data = _BootstrapData(self)
        self.root_physx_view = _BootstrapPhysxView(
            self, f"/World/envs/env_0/{object_id}")


class _BootstrapSimulation(_FakeSimulation):
    def __init__(self, rigids):
        super().__init__()
        self.rigids = list(rigids)

    def step(self, *, render):
        super().step(render=render)
        for rigid in self.rigids:
            rigid.step_index = min(
                rigid.step_index + 1, len(rigid.positions) - 1)


class _FakePhysicsContext:
    def __init__(self, *, accepts=True):
        self.settings = [False, True, False]
        self.accepts = accepts
        self.requested = []

    def get_physx_update_transformations_settings(self):
        return tuple(self.settings)

    def set_physx_update_transformations_settings(self, *, update_to_usd):
        self.requested.append(update_to_usd)
        if self.accepts:
            self.settings[0] = bool(update_to_usd)


class _FakeSimulationWithPhysics(_FakeSimulation):
    def __init__(self, context):
        super().__init__()
        self.context = context

    def get_physics_context(self):
        return self.context


class _FakeAnnotator:
    def __init__(self):
        self.attached = []
        self.detached = []

    def attach(self, products):
        self.attached.append(list(products))

    def detach(self, products):
        self.detached.append(products)


class _FakeRenderProduct:
    def __init__(self, name):
        self.name = name
        self.destroyed = False

    def destroy(self):
        self.destroyed = True


class _FakeReplicator:
    class create:
        created = []

        @classmethod
        def render_product(cls, camera_prim_path, resolution):
            product = _FakeRenderProduct((camera_prim_path, resolution))
            cls.created.append(product)
            return product

    class AnnotatorRegistry:
        created = []

        @classmethod
        def get_annotator(cls, name, **kwargs):
            annotator = _FakeAnnotator()
            cls.created.append((name, kwargs, annotator))
            return annotator


def _valid_payloads():
    bbox_dtype = np.dtype([
        ("semanticId", np.uint32),
        ("x_min", np.int32),
        ("y_min", np.int32),
        ("x_max", np.int32),
        ("y_max", np.int32),
        ("occlusionRatio", np.float32),
    ])
    bbox_data = np.array([(1, 1, 2, 10, 20, 0.0)], dtype=bbox_dtype)
    return {
        "rgb": np.ones((2, 3, 4), dtype=np.uint8),
        "depth": np.ones((2, 3), dtype=np.float32),
        "instance": {
            "data": np.ones((2, 3), dtype=np.uint32),
            "info": {"idToLabels": {"1": {"class": "q4_object_mug"}}},
        },
        "bbox": {
            "data": bbox_data,
            "info": {"idToLabels": {"1": {"class": "q4_object_mug"}}},
        },
    }


def _annotators(payload_sequences):
    return {
        name: _SequenceAnnotator(sequence)
        for name, sequence in payload_sequences.items()
    }


class Q4CaptureRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config(CONFIG_PATH)

    def test_immediate_payloads_use_zero_additional_frames_and_one_read(self):
        payloads = _valid_payloads()
        annotators = _annotators({name: [payload] for name, payload in payloads.items()})
        sim = _FakeSimulation()

        result = _wait_for_annotator_payloads(sim, annotators)

        self.assertEqual(result["additional_readiness_frames"], 0)
        self.assertEqual(result["first_ready_additional_frame"], 0)
        self.assertTrue(result["readiness"]["all_ready"])
        self.assertEqual(sim.render_steps, 0)
        self.assertTrue(all(annotator.calls == 1 for annotator in annotators.values()))
        self.assertIs(result["payloads"]["rgb"], payloads["rgb"])

    def test_camera_view_inputs_are_batched_float32_on_camera_device(self):
        eyes, targets = _camera_view_tensors(
            _FakeCamera(), [0.5, 1.5, 1.0], [0.5, 0.0, 0.1], _FakeTorch)
        for tensor in (eyes, targets):
            self.assertEqual(tensor.shape, (1, 3))
            self.assertEqual(tensor.dtype, _FakeTorch.float32)
            self.assertEqual(tensor.device, "cuda:7")
            self.assertNotIsInstance(tensor, np.ndarray)

    def test_camera_pose_validation_checks_absolute_pose_and_view(self):
        exact = _camera_pose_validation(
            [1.0, 0.0, 0.0], [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        self.assertTrue(exact["valid"])
        shifted = _camera_pose_validation(
            [1.0, 0.0, 0.0], [0.0, 0.0, 0.0],
            [1.01, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])
        self.assertFalse(shifted["valid"])

    def test_freshness_metadata_uses_actual_keys_only(self):
        records = _extract_freshness_metadata({
            "info": {"frameNumber": 42, "timestamp": 1.25,
                     "idToLabels": {"1": "mug"}},
        })
        self.assertEqual(
            [(item["key"], item["value"]) for item in records],
            [("frameNumber", 42), ("timestamp", 1.25)])

    def test_geometry_change_rejects_identical_payload(self):
        payload = {
            "payload_geometry_signature": "same", "rgb_sha256": "rgb-a",
            "metadata": {},
        }
        previous = {
            "scene_geometry_signature": "layout-a", "light_scale": 1.0,
            "payload": payload,
        }
        current = {
            "scene_geometry_signature": "layout-b", "light_scale": 1.0,
            "payload": {**payload, "rgb_sha256": "rgb-b"},
        }
        result = _compare_scene_freshness(previous, current)
        self.assertEqual(result["status"], "FAIL")
        self.assertIn("ANNOTATOR_PAYLOAD_STALE_ACROSS_SCENES", result["errors"])

    def test_lighting_only_allows_same_geometry_payload_but_requires_rgb_change(self):
        previous = {
            "scene_geometry_signature": "same-geometry", "light_scale": 1.0,
            "payload": {
                "payload_geometry_signature": "same-payload", "rgb_sha256": "bright",
                "metadata": {},
            },
        }
        current = copy.deepcopy(previous)
        current["light_scale"] = 0.6
        current["payload"]["rgb_sha256"] = "dark"
        self.assertEqual(_compare_scene_freshness(previous, current)["status"], "PASS")
        current["payload"]["rgb_sha256"] = "bright"
        result = _compare_scene_freshness(previous, current)
        self.assertIn("LIGHTING_RGB_NOT_CHANGED", result["errors"])

    def test_annotator_reattach_and_render_product_recreation(self):
        product = _FakeRenderProduct("old")
        annotators = {name: _FakeAnnotator() for name in ("rgb", "depth")}
        _reattach_annotator_bundle(annotators, product)
        self.assertTrue(all(item.attached == [[product]] for item in annotators.values()))

        _FakeReplicator.create.created.clear()
        _FakeReplicator.AnnotatorRegistry.created.clear()
        new_product, new_annotators = _recreate_annotator_bundle(
            _FakeReplicator, annotators, product, "/World/Camera", (640, 480))
        self.assertTrue(product.destroyed)
        self.assertTrue(all(item.detached == [product] for item in annotators.values()))
        self.assertEqual(len(new_annotators), 4)
        self.assertIs(new_product, _FakeReplicator.create.created[-1])

    def test_delayed_payload_uses_only_bounded_render_frames(self):
        payloads = _valid_payloads()
        empty_rgb = np.empty((0,), dtype=np.uint8)
        annotators = _annotators({
            "rgb": [empty_rgb, empty_rgb, payloads["rgb"]],
            "depth": [payloads["depth"]],
            "instance": [payloads["instance"]],
            "bbox": [payloads["bbox"]],
        })
        sim = _FakeSimulation()

        result = _wait_for_annotator_payloads(sim, annotators)

        self.assertEqual(result["additional_readiness_frames"], 2)
        self.assertEqual(sim.render_steps, 2)
        self.assertEqual(annotators["rgb"].calls, 3)
        self.assertIs(result["payloads"]["rgb"], payloads["rgb"])

    def test_sixty_frames_without_payload_raises_explicit_error(self):
        payloads = _valid_payloads()
        annotators = _annotators({
            "rgb": [np.empty((0,), dtype=np.uint8)],
            "depth": [payloads["depth"]],
            "instance": [payloads["instance"]],
            "bbox": [payloads["bbox"]],
        })
        sim = _FakeSimulation()

        with self.assertRaisesRegex(AnnotatorDataNotReady, "ANNOTATOR_DATA_NOT_READY") as caught:
            _wait_for_annotator_payloads(sim, annotators)

        self.assertEqual(caught.exception.additional_frames, 60)
        self.assertEqual(sim.render_steps, 60)
        self.assertEqual(annotators["rgb"].calls, 61)

    def test_readiness_distinguishes_all_four_payload_contracts(self):
        valid = _valid_payloads()
        invalid_cases = {
            "rgb": {"data": valid["rgb"]},
            "depth": {"data": valid["depth"]},
            "instance": valid["instance"]["data"],
            "bbox": valid["bbox"]["data"],
        }
        for name, invalid in invalid_cases.items():
            with self.subTest(name=name):
                payloads = copy.deepcopy(valid)
                payloads[name] = invalid
                readiness = _annotator_payload_readiness(payloads)
                self.assertFalse(readiness[name])
                self.assertFalse(readiness["all_ready"])

        unparseable = copy.deepcopy(valid)
        unparseable["bbox"]["info"] = {"idToLabels": {}}
        self.assertFalse(_annotator_payload_readiness(unparseable)["bbox"])

    def test_max_scenes_is_deterministic_and_rejects_invalid_values(self):
        full_plan = _capture_scene_plan(self.config, None)
        self.assertEqual(full_plan, build_scene_plan(self.config))
        self.assertEqual(len(full_plan), 25)
        single = _capture_scene_plan(self.config, 1)
        self.assertEqual(len(single), 1)
        self.assertEqual(single[0]["layout_id"], 0)
        self.assertEqual(single[0]["visual_condition"], "baseline")
        for value in ("0", "-1", "26"):
            with self.subTest(value=value):
                    with self.assertRaises(Exception):
                        _max_scenes_argument(value)

    def test_stabilization_config_and_step_count_use_actual_physics_dt(self):
        stabilization = self.config["stabilization"]
        self.assertEqual(stabilization["duration_sec"], 3.0)
        self.assertEqual(stabilization["mode"], "fixed_duration")
        self.assertTrue(stabilization["apply_once_per_layout"])
        self.assertEqual(_stabilization_step_count(3.0, 0.02), 150)
        self.assertEqual(_stabilization_step_count(3.0, 0.016), 188)
        self.assertEqual(
            _stabilization_checkpoint_steps(150, 0.02),
            {"S1": 50, "S2": 100, "S3": 150},
        )

    def test_stabilization_steps_render_and_update_scene_at_each_step(self):
        sim = _FakeSimulation()
        scene = _FakeScene()
        checkpoints = []
        _advance_stabilization(
            sim,
            scene,
            layout_id=3,
            physics_dt_sec=0.5,
            step_count=6,
            checkpoint_callback=checkpoints.append,
        )
        self.assertEqual(sim.render_steps, 6)
        self.assertEqual(scene.updates, [0.5] * 6)
        self.assertEqual(checkpoints, ["S1", "S2", "S3"])

    def test_first_step_trace_callback_runs_after_exactly_one_render_update(self):
        sim = _FakeSimulation()
        scene = _FakeScene()
        observed = []
        _advance_stabilization(
            sim,
            scene,
            layout_id=0,
            physics_dt_sec=0.5,
            step_count=2,
            checkpoint_callback=lambda _label: None,
            first_step_callback=lambda: observed.append(
                (sim.render_steps, list(scene.updates))),
        )
        self.assertEqual(observed, [(1, [0.5])])

    def test_slot_trace_detects_first_step_production_pose_reversion(self):
        trace = {
            "config_vs_resolved_xy_error_m": 0.0,
            "resolved_vs_nominal_xy_error_m": 0.0,
            "nominal_vs_pose_write_xy_error_m": 0.0,
            "pose_write_vs_post_write_raw_physx_xy_error_m": 0.0,
            "pose_write_vs_post_write_raw_physx_position_error_m": 0.0,
            "pose_write_vs_post_write_raw_physx_orientation_error_deg": 0.0,
            "raw_physx_linear_speed_immediately_after_write": 0.0,
            "raw_physx_angular_speed_immediately_after_write": 0.0,
            "pose_write_vs_first_step_raw_physx_xy_error_m": 0.4,
            "first_step_raw_physx_vs_production_xy_error_m": 0.01,
            "pose_write_vs_production_xy_error_m": 0.4,
        }
        self.assertEqual(
            _slot_trace_errors(trace),
            ["FIRST_EXPERIMENTAL_STEP_POSE_REVERSION"],
        )
        trace["pose_write_vs_first_step_raw_physx_xy_error_m"] = 2e-4
        self.assertEqual(_slot_trace_errors(trace), [])

    def test_slot_trace_rejects_immediate_raw_physx_write_mismatch(self):
        trace = {
            "config_vs_resolved_xy_error_m": 0.0,
            "resolved_vs_nominal_xy_error_m": 0.0,
            "nominal_vs_pose_write_xy_error_m": 0.0,
            "pose_write_vs_post_write_raw_physx_xy_error_m": 2e-5,
            "pose_write_vs_post_write_raw_physx_position_error_m": 2e-5,
            "pose_write_vs_post_write_raw_physx_orientation_error_deg": 0.0,
            "raw_physx_linear_speed_immediately_after_write": 0.0,
            "raw_physx_angular_speed_immediately_after_write": 0.0,
            "pose_write_vs_first_step_raw_physx_xy_error_m": 0.0,
            "first_step_raw_physx_vs_production_xy_error_m": 0.4,
            "pose_write_vs_production_xy_error_m": 0.4,
        }
        self.assertEqual(
            _slot_trace_errors(trace), ["PHYSX_ROOT_POSE_WRITE_FAILED"])

    def test_slot_trace_requires_immediate_raw_physx_zero_velocity(self):
        trace = {
            "config_vs_resolved_xy_error_m": 0.0,
            "resolved_vs_nominal_xy_error_m": 0.0,
            "nominal_vs_pose_write_xy_error_m": 0.0,
            "pose_write_vs_post_write_raw_physx_xy_error_m": 0.0,
            "pose_write_vs_post_write_raw_physx_position_error_m": 0.0,
            "pose_write_vs_post_write_raw_physx_orientation_error_deg": 0.0,
            "raw_physx_linear_speed_immediately_after_write": 1e-9,
            "raw_physx_angular_speed_immediately_after_write": 0.0,
            "pose_write_vs_first_step_raw_physx_xy_error_m": 0.0,
            "first_step_raw_physx_vs_production_xy_error_m": 0.4,
            "pose_write_vs_production_xy_error_m": 0.4,
        }
        self.assertEqual(
            _slot_trace_errors(trace), ["PHYSX_ROOT_VELOCITY_WRITE_FAILED"])

    def test_first_step_validation_failure_stops_remaining_stabilization(self):
        sim = _FakeSimulation()
        scene = _FakeScene()

        def fail_first_step():
            raise RuntimeError("FIRST_EXPERIMENTAL_STEP_POSE_REVERSION")

        with self.assertRaisesRegex(
                RuntimeError, "FIRST_EXPERIMENTAL_STEP_POSE_REVERSION"):
            _advance_stabilization(
                sim, scene, layout_id=0, physics_dt_sec=0.5,
                step_count=6, checkpoint_callback=lambda _label: None,
                first_step_callback=fail_first_step)
        self.assertEqual(sim.render_steps, 1)
        self.assertEqual(scene.updates, [0.5])

    def test_startup_bootstrap_uses_raw_physx_and_bounded_render_updates(self):
        object_configs = {}
        rigid_objects = {}
        production_poses = {}
        for index, object_id in enumerate(OBJECT_IDS):
            scene_key = f"scene_{object_id}"
            base = [0.1 + index * 0.01, 0.2, 0.3]
            positions = [base, [base[0] + 0.02, base[1], base[2]],
                         [base[0] + 0.04, base[1], base[2]]]
            rigid_objects[scene_key] = _BootstrapRigid(object_id, positions)
            object_configs[object_id] = {"scene_key": scene_key}
            production_poses[object_id] = {
                "position": base,
                "orientation": [1.0, 0.0, 0.0, 0.0],
            }
        scene = _FakeScene(rigid_objects)
        sim = _BootstrapSimulation(rigid_objects.values())
        settings = {
            "enabled": True,
            "mode": "fixed_discarded_steps",
            "discarded_steps": 2,
            "render": True,
            "discard_outputs": True,
            "require_raw_physx_view": True,
            "require_finite_pose": True,
            "require_finite_velocity": True,
        }
        usd_result = {
            "available": True,
            "prim_path": "/fake",
            "position_xyz": [0.0, 0.0, 0.0],
            "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
            "quaternion_order": "wxyz",
            "error": None,
        }
        with tempfile.TemporaryDirectory() as temporary, patch(
                "q4_capture_scenes._read_usd_world_pose",
                return_value=usd_result):
            run_dir = Path(temporary)
            (run_dir / "logs").mkdir()
            summary = _run_startup_physics_bootstrap(
                sim=sim, scene=scene, object_configs=object_configs,
                production_poses=production_poses, settings=settings,
                physics_dt_sec=0.02, run_dir=run_dir, stage=object(),
                Usd=object(), UsdGeom=object(), Gf=object())
            trace = (run_dir / "logs" / "physics_bootstrap_trace.json").read_text()
            self.assertFalse((run_dir / "capture_manifest.jsonl").exists())
            self.assertFalse((run_dir / "frames").exists())
        self.assertTrue(summary["bootstrap_completed"])
        self.assertEqual(summary["bootstrap_mode"], "fixed_discarded_steps")
        self.assertEqual(summary["bootstrap_discarded_steps_completed"], 2)
        self.assertFalse(summary["bootstrap_stability_required"])
        self.assertTrue(summary["bootstrap_pose_finite_pass"])
        self.assertTrue(summary["bootstrap_velocity_finite_pass"])
        self.assertEqual(sim.render_steps, 2)
        self.assertEqual(scene.updates, [0.02, 0.02])
        self.assertIn("RigidObject.root_physx_view.get_transforms", trace)
        self.assertIn("RigidObject.root_physx_view.get_velocities", trace)

    def test_bootstrap_does_not_fallback_to_asset_cache_when_raw_is_unavailable(self):
        object_configs = {}
        rigid_objects = {}
        production_poses = {}
        for object_id in OBJECT_IDS:
            scene_key = f"scene_{object_id}"
            rigid = _BootstrapRigid(object_id, [[0.1, 0.2, 0.3]])
            rigid.root_physx_view = _UnavailableBootstrapPhysxView(
                rigid, f"/World/envs/env_0/{object_id}")
            rigid_objects[scene_key] = rigid
            object_configs[object_id] = {"scene_key": scene_key}
            production_poses[object_id] = {
                "position": [0.1, 0.2, 0.3],
                "orientation": [1.0, 0.0, 0.0, 0.0],
            }
        scene = _FakeScene(rigid_objects)
        sim = _BootstrapSimulation(rigid_objects.values())
        settings = {
            "enabled": True, "mode": "fixed_discarded_steps",
            "discarded_steps": 2, "render": True,
            "discard_outputs": True, "require_raw_physx_view": True,
            "require_finite_pose": True, "require_finite_velocity": True,
        }
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            (run_dir / "logs").mkdir()
            with self.assertRaisesRegex(
                    RuntimeError, "RAW_PHYSX_TRANSFORM_UNAVAILABLE"):
                _run_startup_physics_bootstrap(
                    sim=sim, scene=scene, object_configs=object_configs,
                    production_poses=production_poses, settings=settings,
                    physics_dt_sec=0.02, run_dir=run_dir, stage=object(),
                    Usd=object(), UsdGeom=object(), Gf=object())
            trace = __import__("json").loads(
                (run_dir / "logs" / "physics_bootstrap_trace.json").read_text())
        self.assertEqual(
            trace["summary"]["bootstrap_failure_code"],
            "RAW_PHYSX_TRANSFORM_UNAVAILABLE")
        self.assertEqual(sim.render_steps, 0)

    def test_bootstrap_rejects_unavailable_raw_velocity_without_cache_fallback(self):
        object_configs = {}
        rigid_objects = {}
        production_poses = {}
        for index, object_id in enumerate(OBJECT_IDS):
            scene_key = f"scene_{object_id}"
            positions = [[0.1 + index * 0.01, 0.2, 0.3]]
            rigid = _BootstrapRigid(object_id, positions)
            rigid.root_physx_view = _UnavailableVelocityPhysxView(
                rigid, f"/World/envs/env_0/{object_id}")
            rigid_objects[scene_key] = rigid
            object_configs[object_id] = {"scene_key": scene_key}
            production_poses[object_id] = {
                "position": positions[0],
                "orientation": [1.0, 0.0, 0.0, 0.0],
            }
        scene = _FakeScene(rigid_objects)
        sim = _BootstrapSimulation(rigid_objects.values())
        settings = {
            "enabled": True, "mode": "fixed_discarded_steps",
            "discarded_steps": 2, "render": True,
            "discard_outputs": True, "require_raw_physx_view": True,
            "require_finite_pose": True, "require_finite_velocity": True,
        }
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            (run_dir / "logs").mkdir()
            with self.assertRaisesRegex(
                    RuntimeError, "RAW_PHYSX_VELOCITY_UNAVAILABLE"):
                _run_startup_physics_bootstrap(
                    sim=sim, scene=scene, object_configs=object_configs,
                    production_poses=production_poses, settings=settings,
                    physics_dt_sec=0.02, run_dir=run_dir, stage=object(),
                    Usd=object(), UsdGeom=object(), Gf=object())
        self.assertEqual(sim.render_steps, 0)

    def test_bootstrap_rejects_nonfinite_raw_pose(self):
        object_configs = {}
        rigid_objects = {}
        production_poses = {}
        for object_id in OBJECT_IDS:
            scene_key = f"scene_{object_id}"
            rigid = _BootstrapRigid(object_id, [[0.1, 0.2, 0.3]])
            rigid.root_physx_view = _NonfiniteBootstrapPhysxView(
                rigid, f"/World/envs/env_0/{object_id}")
            rigid_objects[scene_key] = rigid
            object_configs[object_id] = {"scene_key": scene_key}
            production_poses[object_id] = {
                "position": [0.1, 0.2, 0.3],
                "orientation": [1.0, 0.0, 0.0, 0.0],
            }
        settings = {
            "enabled": True, "mode": "fixed_discarded_steps",
            "discarded_steps": 2, "render": True,
            "discard_outputs": True, "require_raw_physx_view": True,
            "require_finite_pose": True, "require_finite_velocity": True,
        }
        scene = _FakeScene(rigid_objects)
        sim = _BootstrapSimulation(rigid_objects.values())
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            (run_dir / "logs").mkdir()
            with self.assertRaisesRegex(
                    RuntimeError, "PHYSICS_BOOTSTRAP_NONFINITE_STATE"):
                _run_startup_physics_bootstrap(
                    sim=sim, scene=scene, object_configs=object_configs,
                    production_poses=production_poses, settings=settings,
                    physics_dt_sec=0.02, run_dir=run_dir, stage=object(),
                    Usd=object(), UsdGeom=object(), Gf=object())
        self.assertEqual(sim.render_steps, 0)

    def test_bootstrap_source_order_and_no_automatic_post_step_rewrite(self):
        source = CAPTURE_PATH.read_text(encoding="utf-8")
        runtime = source[source.index("def _run_capture"):]
        reset = runtime.index("sim.reset()")
        semantics = runtime.index("add_update_semantics(")
        bootstrap = runtime.index("_run_startup_physics_bootstrap(")
        first_layout = runtime.index("layout_snapshots[layout_id] = _stabilize_layout(")
        self.assertLess(reset, semantics)
        self.assertLess(semantics, bootstrap)
        self.assertLess(bootstrap, first_layout)
        stabilization = source[
            source.index("def _stabilize_layout("):
            source.index("def _restore_layout_snapshot(")]
        self.assertEqual(
            stabilization.count("_write_rigid_pose_and_zero_velocity("), 1)
        first_step_callback = stabilization[
            stabilization.index("def capture_first_step()"):
            stabilization.index("[Q4 Stabilization] START")]
        self.assertNotIn("write_root_pose_to_sim", first_step_callback)
        bootstrap_helper = source[
            source.index("def _run_startup_physics_bootstrap("):
            source.index("def _state_diagnostic(")]
        self.assertNotIn("PHYSICS_BOOTSTRAP_NOT_STABLE", bootstrap_helper)
        self.assertNotIn("required_stable_consecutive_steps", bootstrap_helper)

    def test_first_five_scenes_share_one_layout_stabilization(self):
        plan = _capture_scene_plan(self.config, 5)
        self.assertEqual(
            [item["scene_id"] for item in plan],
            [
                "Q4__L00__Cbaseline",
                "Q4__L00__Cyaw_plus_10",
                "Q4__L00__Cyaw_minus_10",
                "Q4__L00__Celevated_view",
                "Q4__L00__Clow_illumination",
            ],
        )
        self.assertEqual(_scheduled_stabilization_sequences(plan), 1)
        self.assertEqual(
            _scheduled_stabilization_sequences(build_scene_plan(self.config)), 5)

    def test_baseline_condition_filter_covers_all_five_layouts(self):
        plan = _capture_scene_plan(self.config, None, "baseline")
        self.assertEqual(len(plan), 5)
        self.assertEqual({item["layout_id"] for item in plan}, set(range(5)))
        self.assertEqual(
            {item["visual_condition"] for item in plan}, {"baseline"})
        self.assertEqual(_scheduled_stabilization_sequences(plan), 5)
        with self.assertRaisesRegex(ValueError, "unknown Q4 visual condition"):
            _capture_scene_plan(self.config, None, "not_configured")

    def test_initial_spawn_offset_applies_once_only(self):
        nominal = [0.2, -0.1, 0.03]
        for object_id in OBJECT_IDS:
            self.assertEqual(
                initial_spawn_offset_m(self.config, object_id), [0.0, 0.0, 0.0])
            self.assertEqual(
                initial_spawn_position_m(self.config, object_id, nominal), nominal)

    def test_plate_diagnostic_artifacts_are_separate_from_production_crop(self):
        with tempfile.TemporaryDirectory() as temporary:
            rgb = np.zeros((20, 20, 3), dtype=np.uint8)
            instance = np.zeros((20, 20), dtype=np.int32)
            instance[5:15, 5:15] = 7
            objects = [{
                "scene_object_id": "plate",
                "gt_bbox_xyxy": [5, 5, 15, 15],
                "segmentation_instance_id": 7,
                "semantic_prim_path": "/World/Plate/rigid",
                "matched_prim_path": "/World/Plate/rigid",
            }]
            result = _save_plate_geometry_diagnostics(
                Path(temporary), "Q4__L00__Cbaseline", rgb, instance,
                objects, margin_px=2)
            self.assertEqual(
                result["plate_diagnostic_crop_source"],
                "diagnostic_gt_bbox_crop")
            self.assertEqual(result["plate_diagnostic_mask_pixel_count"], 100)
            self.assertTrue(
                result["plate_mask_shape_diagnostic"]["visual_gate_pass"])
            for key, value in result.items():
                if key.endswith("_path"):
                    self.assertTrue(Path(value).is_file())

    def test_plate_mask_shape_gate_accepts_compact_single_component(self):
        self.assertEqual(PLATE_MASK_MAX_AXIS_ASPECT_RATIO, 2.0)
        self.assertEqual(PLATE_MASK_MAX_PCA_ELONGATION_RATIO, 2.0)
        mask = np.zeros((40, 60), dtype=bool)
        mask[10:30, 15:45] = True
        result = _plate_mask_shape_metrics(mask)
        self.assertEqual(result["mask_bbox_width_px"], 30)
        self.assertEqual(result["mask_bbox_height_px"], 20)
        self.assertEqual(result["mask_axis_aligned_aspect_ratio"], 1.5)
        self.assertLessEqual(result["mask_pca_elongation_ratio"], 2.0)
        self.assertEqual(result["mask_connected_component_count"], 1)
        self.assertTrue(result["visual_gate_pass"])

    def test_plate_mask_shape_gate_keeps_elongation_diagnostic_only(self):
        elongated = np.zeros((30, 100), dtype=bool)
        elongated[10:20, 5:95] = True
        first = _plate_mask_shape_metrics(elongated)
        self.assertGreater(first["mask_axis_aligned_aspect_ratio"], 2.0)
        self.assertGreater(first["mask_pca_elongation_ratio"], 2.0)
        self.assertTrue(first["axis_aspect_diagnostic_only"])
        self.assertTrue(first["pca_elongation_diagnostic_only"])
        self.assertTrue(first["visual_gate_pass"])
        self.assertEqual(first["visual_gate_errors"], [])
        disconnected = np.zeros((30, 30), dtype=bool)
        disconnected[2:8, 2:8] = True
        disconnected[20:26, 20:26] = True
        second = _plate_mask_shape_metrics(disconnected)
        self.assertEqual(second["mask_connected_component_count"], 2)
        self.assertFalse(second["visual_gate_pass"])

    def test_plate_other_image_overlap_metrics_are_diagnostic_only(self):
        objects = [
            {"scene_object_id": "mustard", "gt_bbox_xyxy": [0, 0, 10, 10]},
            {"scene_object_id": "mug", "gt_bbox_xyxy": [20, 0, 30, 10]},
            {"scene_object_id": "plate", "gt_bbox_xyxy": [40, 0, 50, 10]},
            {"scene_object_id": "spam", "gt_bbox_xyxy": [60, 0, 70, 10]},
            {"scene_object_id": "banana", "gt_bbox_xyxy": [80, 0, 90, 10]},
        ]
        clear = _image_space_overlap_diagnostics(objects)
        self.assertEqual(len(clear["all_target_pair_bbox_diagnostics"]), 10)
        self.assertEqual(len(clear["plate_other_bbox_diagnostics"]), 4)
        self.assertEqual(clear["plate_other_overlapping_bbox_count"], 0)
        self.assertEqual(clear["image_space_overlap_policy"], "diagnostic_only")
        self.assertFalse(clear["affects_capture_status"])
        self.assertFalse(clear["affects_stage_a_status"])
        objects[0]["gt_bbox_xyxy"] = [45, 2, 55, 8]
        overlap = _image_space_overlap_diagnostics(objects)
        mustard = next(row for row in overlap["plate_other_bbox_diagnostics"]
                       if row["other_object_id"] == "mustard")
        self.assertEqual(mustard["plate_other_bbox_intersection_area_px"], 30.0)
        self.assertGreater(mustard["plate_other_bbox_iou"], 0.0)
        self.assertEqual(overlap["plate_other_overlapping_bbox_count"], 1)
        self.assertEqual(overlap["image_space_overlap_policy"], "diagnostic_only")
        self.assertFalse(overlap["affects_capture_status"])
        self.assertFalse(overlap["affects_stage_a_status"])
        self.assertNotIn("plate_other_no_overlap_gate_errors", overlap)
        self.assertEqual(
            _plate_mask_shape_metrics(np.ones((10, 10), dtype=bool))[
                "connected_geometry_evaluation_method"],
            "manual_plate_instance_mask_and_contact_sheet_review")
        self.assertTrue(
            _plate_mask_shape_metrics(np.ones((10, 10), dtype=bool))[
                "connected_geometry_manual_review_required"])
        self.assertEqual(
            _plate_mask_shape_metrics(np.ones((10, 10), dtype=bool))[
                "connected_geometry_capture_status_effect"],
            "post_capture_manual_only")

    def test_physx_update_to_usd_uses_public_context_api_and_is_verified(self):
        context = _FakePhysicsContext()
        result = _configure_physx_update_to_usd(
            _FakeSimulationWithPhysics(context))
        self.assertEqual(context.requested, [True])
        self.assertFalse(result["physx_update_to_usd_before"])
        self.assertTrue(result["physx_update_to_usd_after"])
        self.assertTrue(result["physx_update_velocities_to_usd"])
        with self.assertRaisesRegex(
                RuntimeError, "PHYSX_UPDATE_TO_USD_CONFIGURATION_FAILED"):
            _configure_physx_update_to_usd(
                _FakeSimulationWithPhysics(_FakePhysicsContext(accepts=False)))

    def test_restore_snapshot_writes_pose_and_zero_velocity_for_every_object(self):
        rigid_objects = {}
        object_configs = {}
        snapshot_objects = {}
        for index, object_id in enumerate((
                "mustard", "mug", "plate", "spam", "banana")):
            scene_key = f"scene_{object_id}"
            rigid_objects[scene_key] = _FakeRigid()
            object_configs[object_id] = {"scene_key": scene_key}
            snapshot_objects[object_id] = {
                "stabilized_position_xyz": [index, 0.0, 0.1],
                "stabilized_orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
            }
        scene = _FakeScene(rigid_objects)
        _restore_layout_snapshot(
            {"objects": snapshot_objects},
            scene=scene,
            object_configs=object_configs,
            torch_module=_FakeTorch,
        )
        for rigid in rigid_objects.values():
            self.assertEqual(rigid.pose_writes[0].shape, (1, 7))
            self.assertEqual(rigid.velocity_writes[0].shape, (1, 6))
            self.assertTrue(np.all(rigid.velocity_writes[0].values == 0.0))

    def test_requested_drift_is_diagnostic_but_snapshot_drift_is_validated(self):
        item = {
            "scene_object_id": "mug",
            "world_position": [0.5, 0.0, 0.1],
            "requested_to_stabilized_position_delta_m": 0.5,
            "snapshot_to_capture_position_delta_m": 0.01,
        }
        self.assertEqual(_object_placement_errors([item], self.config), [])
        item["snapshot_to_capture_position_delta_m"] = 0.031
        self.assertIn(
            "OBJECT_SNAPSHOT_DRIFT:mug:error=0.031",
            _object_placement_errors([item], self.config),
        )

    def test_geometry_signature_uses_stabilized_pose_not_capture_drift(self):
        base = [{
            "scene_object_id": "mug",
            "world_position": [0.0, 0.0, 0.0],
            "world_orientation": [1.0, 0.0, 0.0, 0.0],
            "stabilized_position": [0.5, 0.0, 0.1],
            "stabilized_orientation": [1.0, 0.0, 0.0, 0.0],
        }]
        drifted = copy.deepcopy(base)
        drifted[0]["world_position"] = [0.01, 0.0, 0.0]
        first = _scene_geometry_signature(
            0, base, [1, 2, 3], [1, 0, 0, 0])
        second = _scene_geometry_signature(
            0, drifted, [1, 2, 3], [1, 0, 0, 0])
        self.assertEqual(first, second)
        drifted[0]["stabilized_position"] = [0.6, 0.0, 0.1]
        self.assertNotEqual(
            first,
            _scene_geometry_signature(
                0, drifted, [1, 2, 3], [1, 0, 0, 0]),
        )

    def test_camera_change_accepts_changed_geometry_payload(self):
        previous = {
            "scene_geometry_signature": "camera-a", "light_scale": 1.0,
            "payload": {
                "payload_geometry_signature": "payload-a",
                "rgb_sha256": "rgb-a", "metadata": {},
            },
        }
        current = copy.deepcopy(previous)
        current["scene_geometry_signature"] = "camera-b"
        current["payload"]["payload_geometry_signature"] = "payload-b"
        current["payload"]["rgb_sha256"] = "rgb-b"
        self.assertEqual(
            _compare_scene_freshness(previous, current)["status"], "PASS")

    def test_stabilization_source_contract_and_design_counts(self):
        source = CAPTURE_PATH.read_text(encoding="utf-8")
        self.assertIn("set_physx_update_transformations_settings", source)
        self.assertIn("update_to_usd=True", source)
        self.assertIn("write_root_pose_to_sim", source)
        self.assertIn("write_root_velocity_to_sim", source)
        self.assertIn("scene.update(physics_dt_sec)", source)
        self.assertNotIn("orchestrator.step", source)
        self.assertNotIn("footprint_collision", source)
        self.assertEqual(source.count("initial_spawn_position_m("), 1)
        self.assertIn('"stabilized_position_xyz"', source)
        self.assertIn('item["stabilized_position_xyz"]', source)
        self.assertNotIn("PLATE_ASSET_CONFIGURATION_ERROR", source)
        self.assertNotIn("min(x, 0.53)", source)
        self.assertNotIn("object_specific_slot_override", source)
        runtime_source = source[source.index("def _run_capture"):]
        annotator_attach = runtime_source.index(
            "render_product, annotators = _create_annotator_bundle")
        warmup = runtime_source.index("for _ in range(5):")
        semantics = runtime_source.index("add_update_semantics(")
        bootstrap = runtime_source.index("_run_startup_physics_bootstrap(")
        first_layout_write = runtime_source.index("_stabilize_layout(")
        self.assertLess(annotator_attach, warmup)
        self.assertLess(warmup, semantics)
        self.assertLess(semantics, bootstrap)
        self.assertLess(bootstrap, first_layout_write)
        counts = design_counts(self.config)
        self.assertEqual(counts["unique_scenes"], 25)
        self.assertEqual(counts["total_object_trials"], 225)
        self.assertEqual(counts["scheduled_total_paligemma_generations"], 450)

    def test_source_has_no_orchestrator_step_and_marker_follows_metadata_write(self):
        source = CAPTURE_PATH.read_text(encoding="utf-8")
        self.assertNotIn("orchestrator.step", source)
        metadata_write = source.index(
            'atomic_write_json(run_dir / "run_metadata.json", metadata)')
        body_marker = source.index("[Q4 Capture] BODY_COMPLETE")
        close_call = source.index("simulation_app.close()")
        self.assertLess(metadata_write, body_marker)
        self.assertLess(body_marker, close_call)


if __name__ == "__main__":
    unittest.main()
