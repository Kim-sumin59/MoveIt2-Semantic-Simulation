import copy
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PIL import Image


VLM_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLM_DIR))

from experiments_Q4 import (  # noqa: E402
    Q4_FULL_004_UPRIGHT_PROMPT,
    Q4_UPRIGHT_PROMPT_PROFILE_ENV,
    _resolve_q4_upright_prompt,
    _run_trial,
    _validate_repeat_groups,
    run_experiment,
)
from q4_production_adapter import ProductionModelAdapter, _load_local  # noqa: E402
from q4_common import (  # noqa: E402
    OBJECT_IDS,
    atomic_write_json,
    atomic_write_jsonl,
    build_scene_plan,
    dump_yaml_atomic,
    load_config,
    object_to_slot,
    normalize_q4_crop_source,
    q4_capture_input_paths,
    q4_inference_paths,
    q4_raw_outputs_read_path,
    resolve_runtime_slots,
    sha256_file,
    sha256_json,
)
from vla_policy_helpers import NAMING_PROMPT, UPRIGHT_PROMPT  # noqa: E402


CONFIG_PATH = VLM_DIR / "configs" / "q4_output_reproducibility.yaml"
EXPERIMENT_PATH = VLM_DIR / "experiments_Q4.py"


class FakeAdapter:
    def __init__(self):
        self.load_count = 0
        self.dino_calls = 0
        self.paligemma_calls = 0

    def load(self):
        self.load_count += 1
        return {
            "dino_revision_or_snapshot": "fake-dino-revision",
            "paligemma_revision_or_snapshot": "fake-paligemma-revision",
            "processor_info": {"dino": "FakeDinoProcessor", "paligemma": "FakePaliProcessor"},
            "model_load_latency_sec": 0.001,
            "local_files_only": True,
        }

    def run_dino(self, image, *, query, score_threshold, target_size):
        self.dino_calls += 1
        self.asserted_dino_input = (query, score_threshold, target_size, image.size)
        return []

    def generate_paligemma(self, image, prompt):
        self.paligemma_calls += 1
        if prompt == NAMING_PROMPT:
            return "Mug"
        if prompt == UPRIGHT_PROMPT:
            return "yes"
        raise AssertionError(f"unexpected prompt: {prompt}")


def _make_synthetic_capture(root: Path):
    config = copy.deepcopy(load_config(CONFIG_PATH))
    initial_positions = {
        "mustard": [0.25, -0.40, 0.01],
        "mug": [0.25, 0.00, 0.01],
        "plate": [0.25, 0.40, 0.01],
        "spam": [0.65, -0.25, 0.01],
        "banana": [0.65, 0.25, 0.01],
    }
    centroids = {
        "mustard": [-0.40, -0.20, 2.0],
        "mug": [-0.20, 0.00, 2.0],
        "plate": [0.00, 0.00, 2.0],
        "spam": [0.20, 0.00, 2.0],
        "banana": [0.40, 0.20, 2.0],
    }
    resolve_runtime_slots(config, {
        object_id: {"position": position, "orientation": [1.0, 0.0, 0.0, 0.0]}
        for object_id, position in initial_positions.items()
    })
    dump_yaml_atomic(root / "config_snapshot.yaml", config)

    rgb_path = root / "shared_right_rgb.png"
    depth_path = root / "shared_right_depth.npy"
    Image.new("RGB", (640, 480), (80, 100, 120)).save(rgb_path)
    np.save(depth_path, np.full((480, 640), 2.0, dtype=np.float32))
    rgb_hash, depth_hash = sha256_file(rgb_path), sha256_file(depth_path)
    intrinsics = {"fx_px": 100.0, "fy_px": 100.0, "cx_px": 320.0, "cy_px": 240.0}
    records = []
    for scene in build_scene_plan(config):
        slot_by_object = object_to_slot(config, scene["layout_id"])
        objects = []
        for object_id in OBJECT_IDS:
            x, y, z = centroids[object_id]
            u, v = int(x * 100.0 / z + 320.0), int(y * 100.0 / z + 240.0)
            objects.append({
                "scene_object_id": object_id,
                "slot_id": slot_by_object[object_id],
                "gt_centroid_world": [x, y, z],
                "gt_bbox_xyxy": [u - 8, v - 8, u + 8, v + 8],
                "visible_fraction": 1.0,
            })
        records.append({
            "run_id": "q4_synthetic",
            **scene,
            "capture_status": "valid",
            "right_rgb_path": str(rgb_path),
            "right_rgb_sha256": rgb_hash,
            "right_depth_path": str(depth_path),
            "right_depth_sha256": depth_hash,
            "camera_world_position": [0.0, 0.0, 0.0],
            "camera_projection_orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
            "camera_intrinsics": intrinsics,
            "production_pitch_correction_deg": 0.0,
            "objects": objects,
        })
    atomic_write_jsonl(root / "capture_manifest.jsonl", records)
    atomic_write_json(root / "run_metadata.json", {
        "run_id": "q4_synthetic",
        "schema_version": 2,
        "config_hash": sha256_file(root / "config_snapshot.yaml"),
    })
    atomic_write_json(root / "logs" / "capture_validation.json", {
        "execution_status": "PASS",
        "artifact_validation_status": "PASS",
        "full_capture_success": True,
        "data_usable": True,
    })
    return config


class Q4InferenceTest(unittest.TestCase):
    def test_q4_full_004_prompt_profile_matches_frozen_artifact_hash(self):
        with patch.dict(
            os.environ, {Q4_UPRIGHT_PROMPT_PROFILE_ENV: "q4_full_004"}, clear=False
        ):
            prompt = _resolve_q4_upright_prompt()
        self.assertEqual(prompt, Q4_FULL_004_UPRIGHT_PROMPT)
        self.assertEqual(
            sha256_json(prompt),
            "d85665c28475f87ec2a1c6dd0adc6b33b585ec3ea29484c8afe906c78db67042",
        )

    def test_mock_25_225_450_and_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            _make_synthetic_capture(run_dir)
            capture_metadata_before = (run_dir / "run_metadata.json").read_bytes()
            adapter = FakeAdapter()
            result = run_experiment(CONFIG_PATH, run_dir, adapter=adapter)
            self.assertEqual(adapter.load_count, 1)
            self.assertEqual(adapter.dino_calls, 25)
            self.assertEqual(adapter.paligemma_calls, 450)
            self.assertEqual(
                adapter.asserted_dino_input,
                ("object .", 0.15, (480, 640), (640, 480)),
            )
            self.assertEqual(result["invocation_call_counts"], {
                "dino_calls": 25,
                "paligemma_naming_calls": 225,
                "paligemma_upright_calls": 225,
            })
            self.assertEqual(len(result["records"]), 225)
            self.assertEqual(len({r["trial_id"] for r in result["records"]}), 225)
            self.assertTrue(all(r["trial_status"] == "complete" for r in result["records"]))
            paths = q4_inference_paths(run_dir)
            self.assertTrue(paths["metadata"].is_file())
            self.assertTrue(paths["raw_outputs"].is_file())
            self.assertFalse(paths["legacy_raw_outputs"].exists())
            self.assertEqual(
                (run_dir / "run_metadata.json").read_bytes(),
                capture_metadata_before,
            )
            inference_metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
            self.assertEqual(inference_metadata["schema_version"], 1)
            self.assertEqual(inference_metadata["artifact_type"], "q4_offline_inference")
            self.assertEqual(
                inference_metadata["input_capture"]["capture_run_metadata_sha256"],
                sha256_file(run_dir / "run_metadata.json"),
            )
            self.assertTrue(inference_metadata["completion"]["inference_complete"])
            self.assertTrue(inference_metadata["completion"]["data_usable_for_analysis"])
            self.assertEqual(inference_metadata["completion"]["raw_output_row_count"], 225)
            self.assertTrue(all(
                row["naming_crop_source"] == "centroid_fallback"
                for row in result["records"]
            ))

            for object_id in OBJECT_IDS:
                group = [r for r in result["records"] if
                         r["layout_id"] == 0 and r["visual_condition"] == "baseline" and
                         r["scene_object_id"] == object_id]
                self.assertEqual(len(group), 5)
                self.assertEqual(len({r["naming_crop_path"] for r in group}), 1)
                self.assertEqual(len({r["naming_crop_sha256"] for r in group}), 1)
                self.assertEqual(len({r["upright_crop_path"] for r in group}), 1)
                self.assertEqual(len({r["upright_crop_sha256"] for r in group}), 1)
                self.assertTrue(all(r["repeat_crop_hash_valid"] for r in group))

            resumed_adapter = FakeAdapter()
            resumed = run_experiment(
                CONFIG_PATH, run_dir, resume=True, adapter=resumed_adapter)
            self.assertEqual(resumed_adapter.load_count, 1)
            self.assertEqual(resumed_adapter.dino_calls, 0)
            self.assertEqual(resumed_adapter.paligemma_calls, 0)
            self.assertEqual(resumed["invocation_call_counts"], {
                "dino_calls": 0,
                "paligemma_naming_calls": 0,
                "paligemma_upright_calls": 0,
            })
            self.assertEqual(resumed["records"], result["records"])
            self.assertEqual(
                (run_dir / "run_metadata.json").read_bytes(),
                capture_metadata_before,
            )

    def test_resume_rejects_capture_identity_mismatch_before_model_load(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            _make_synthetic_capture(run_dir)
            run_experiment(CONFIG_PATH, run_dir, adapter=FakeAdapter())
            metadata_path = q4_inference_paths(run_dir)["metadata"]
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            metadata["input_capture"]["capture_manifest_sha256"] = "changed"
            atomic_write_json(metadata_path, metadata)
            adapter = FakeAdapter()
            with self.assertRaisesRegex(
                RuntimeError, "INFERENCE_RESUME_INPUT_IDENTITY_MISMATCH"
            ):
                run_experiment(
                    CONFIG_PATH, run_dir, resume=True, adapter=adapter)
            self.assertEqual(adapter.load_count, 0)

    def test_capture_input_inventory_excludes_inference_and_logs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = root / "payload.bin"
            payload.write_bytes(b"payload")
            atomic_write_json(root / "run_metadata.json", {"run_id": "run"})
            (root / "config_snapshot.yaml").write_text("schema: 2\n", encoding="utf-8")
            row = {"scene_id": "scene"}
            for field in (
                "right_rgb_path", "right_depth_path", "instance_segmentation_path",
                "instance_info_path", "gt_bbox_path", "bbox_info_path",
            ):
                row[field] = str(payload)
            atomic_write_jsonl(root / "capture_manifest.jsonl", [row])
            (root / "inference_artifacts").mkdir()
            (root / "inference_artifacts" / "ignored.json").write_text("{}")
            (root / "logs").mkdir()
            (root / "logs" / "inference.log").write_text("ignored")
            inventory = q4_capture_input_paths(root)
            self.assertEqual(len(inventory), 4)
            self.assertNotIn((root / "inference_artifacts" / "ignored.json").resolve(), inventory)
            self.assertNotIn((root / "logs" / "inference.log").resolve(), inventory)

    def test_canonical_paths_and_legacy_read_alias(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = q4_inference_paths(root)
            self.assertEqual(
                paths["raw_outputs"],
                root / "inference_artifacts" / "q4_raw_outputs.jsonl",
            )
            paths["legacy_raw_outputs"].write_text("{}\n", encoding="utf-8")
            self.assertEqual(q4_raw_outputs_read_path(root), paths["legacy_raw_outputs"])
            paths["raw_outputs"].parent.mkdir(parents=True)
            paths["raw_outputs"].write_text("{}\n", encoding="utf-8")
            self.assertEqual(q4_raw_outputs_read_path(root), paths["raw_outputs"])
            self.assertEqual(normalize_q4_crop_source("dino_bbox"), "dino_generic_bbox")
            self.assertEqual(
                normalize_q4_crop_source("centroid_fallback"), "centroid_fallback")

    def test_source_writes_only_inference_metadata_and_canonical_crop_source(self):
        source = EXPERIMENT_PATH.read_text(encoding="utf-8")
        run_experiment_source = source[source.index("def run_experiment("):source.index("def main()")]
        self.assertNotIn('run_dir / "run_metadata.json"', run_experiment_source)
        self.assertIn('metadata_path = paths["metadata"]', run_experiment_source)
        self.assertIn('atomic_write_json(metadata_path, inference_metadata)', run_experiment_source)
        self.assertIn('atomic_write_jsonl(paths["raw_outputs"], results)', run_experiment_source)
        self.assertIn('"naming_crop_source": "dino_generic_bbox"', source)
        self.assertNotIn('"naming_crop_source": "dino_bbox"', source)

    def test_repeat_hash_mismatch_is_rejected(self):
        group = [{
            "layout_id": 0,
            "visual_condition": "baseline",
            "scene_object_id": "mug",
            "repeat_index": index,
            "naming_crop_path": "/same/name.png",
            "naming_crop_sha256": "same",
            "upright_crop_path": "/same/upright.png",
            "upright_crop_sha256": "same" if index < 4 else "changed",
            "repeat_crop_hash_valid": True,
            "trial_status": "complete",
            "validation_errors": [],
        } for index in range(5)]
        _validate_repeat_groups(group)
        self.assertTrue(all(not row["repeat_crop_hash_valid"] for row in group))
        self.assertTrue(all(row["trial_status"] == "error" for row in group))
        self.assertTrue(all("REPEAT_CROP_HASH_MISMATCH" in row["validation_errors"]
                            for row in group))

    def test_naming_error_and_upright_invalid_are_not_merged(self):
        class PartialFailureAdapter:
            def generate_paligemma(self, image, prompt):
                if prompt == NAMING_PROMPT:
                    raise RuntimeError("synthetic naming failure")
                return "perhaps"

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            naming_path = root / "naming.png"
            upright_path = root / "upright.png"
            Image.new("RGB", (16, 16), (1, 2, 3)).save(naming_path)
            Image.new("RGB", (16, 16), (4, 5, 6)).save(upright_path)
            trial = {
                "trial_id": "synthetic", "scene_id": "scene", "layout_id": 0,
                "visual_condition": "baseline", "scene_object_id": "mug",
                "repeat_index": 0,
            }
            scene = {"right_rgb_path": "frame.png", "right_rgb_sha256": "frame-hash"}
            artifact = {"objects": {"mug": {
                "slot_id": "P0",
                "naming_crop_source": "dino_bbox",
                "naming_crop_path": str(naming_path),
                "naming_crop_sha256": sha256_file(naming_path),
                "upright_crop_source": "isaac_gt_target_centroid",
                "upright_crop_path": str(upright_path),
                "upright_crop_sha256": sha256_file(upright_path),
            }}}
            metadata = {
                "paligemma_revision_or_snapshot": "fake",
                "processor_info": {"paligemma": "Fake"},
                "model_load_latency_sec": 0.0,
            }
            config = load_config(CONFIG_PATH)
            record, calls = _run_trial(
                trial, scene, artifact, config, "run", PartialFailureAdapter(),
                metadata, "config-hash")
            self.assertEqual(calls, {
                "paligemma_naming_calls": 1,
                "paligemma_upright_calls": 1,
            })
            self.assertEqual(record["naming_call_status"], "error")
            self.assertIsNone(record["raw_name_output"])
            self.assertIn("NAMING_INFERENCE_FAILED", record["naming_inference_error"])
            self.assertEqual(record["upright_call_status"], "complete")
            self.assertEqual(record["naming_crop_source"], "dino_generic_bbox")
            self.assertEqual(record["raw_upright_output"], "perhaps")
            self.assertEqual(record["analysis_answer_class"], "invalid")
            self.assertFalse(record["answer_valid"])
            self.assertIn("UPRIGHT_INVALID_ANSWER", record["validation_errors"])

    def test_local_only_loader_and_offline_environment_guard(self):
        class Loader:
            observed = None

            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                cls.observed = (model_id, kwargs)
                return "loaded"

        self.assertEqual(_load_local(Loader, "fake/model", "/fake/cache", revision="abc"), "loaded")
        self.assertEqual(Loader.observed, (
            "fake/model", {"local_files_only": True, "revision": "abc"}))
        with patch.dict(os.environ, {
            "VLA_HF_LOCAL_ONLY": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }, clear=False):
            ProductionModelAdapter.validate_offline_environment()
        with patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "Q4_OFFLINE_ENV_REQUIRED"):
                ProductionModelAdapter.validate_offline_environment()


if __name__ == "__main__":
    unittest.main()
