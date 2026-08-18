#!/usr/bin/env python3
"""Run offline Q4 DINO crop preparation and 225 two-prompt PaliGemma trials."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from q4_common import (
    OBJECT_IDS,
    associate_dino_boxes,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_jsonl,
    bbox_area,
    bbox_intersection,
    bbox_iou,
    build_scene_plan,
    build_trial_plan,
    design_counts,
    expand_bbox,
    fixed_crop_bounds,
    load_config,
    load_jsonl,
    normalize_q4_crop_source,
    object_to_slot,
    pixel_to_world,
    print_design,
    q4_inference_paths,
    q4_raw_outputs_read_path,
    record_files_valid,
    sha256_file,
    sha256_json,
    utc_now_iso,
    world_to_pixel,
)
from q4_production_adapter import ProductionModelAdapter
from vla_policy_helpers import (
    GROUNDING_DINO_MODEL_ID,
    NAMING_PROMPT,
    PALIGEMMA_GENERATION_ARGUMENTS,
    PALIGEMMA_MODEL_ID,
    PRODUCTION_PARSER_VERSION,
    UPRIGHT_PROMPT,
    classify_upright_for_analysis,
    normalize_name_for_counting,
    parse_production_name,
    parse_production_upright,
)


SCRIPT_DIR = Path(__file__).resolve().parent
INFERENCE_METADATA_SCHEMA_VERSION = 1
Q4_UPRIGHT_PROMPT_PROFILE_ENV = "Q4_UPRIGHT_PROMPT_PROFILE"
Q4_FULL_004_UPRIGHT_PROMPT = (
    "<image> Is this a vessel designed to hold liquid?"
    "Answer one word only. yes or no."
)


def _resolve_q4_upright_prompt() -> str:
    """Select the current production prompt or the frozen Q4 final prompt."""
    profile = os.environ.get(
        Q4_UPRIGHT_PROMPT_PROFILE_ENV, "production_current").strip()
    if profile in ("", "production_current"):
        return UPRIGHT_PROMPT
    if profile == "q4_full_004":
        return Q4_FULL_004_UPRIGHT_PROMPT
    raise RuntimeError(f"Q4_UPRIGHT_PROMPT_PROFILE_INVALID:{profile}")


def _relative_to_run(path: Path, run_dir: Path) -> str:
    return str(path.resolve().relative_to(run_dir.resolve()))


def _capture_input_provenance(
    run_dir: Path, manifest: list[dict], config_source: Path,
) -> tuple[dict, dict]:
    metadata_path = run_dir / "run_metadata.json"
    validation_path = run_dir / "logs" / "capture_validation.json"
    manifest_path = run_dir / "capture_manifest.jsonl"
    required = (metadata_path, validation_path, manifest_path, config_source)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Q4_CAPTURE_PROVENANCE_MISSING:{missing}")

    capture_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    run_ids = {item.get("run_id") for item in manifest}
    if len(run_ids) != 1 or None in run_ids:
        raise RuntimeError(f"Q4_CAPTURE_RUN_ID_INVALID:{sorted(map(str, run_ids))}")
    run_id = next(iter(run_ids))
    if capture_metadata.get("run_id") != run_id:
        raise RuntimeError(
            "Q4_CAPTURE_RUN_ID_MISMATCH:"
            f"manifest={run_id} metadata={capture_metadata.get('run_id')}")

    provenance = {
        "run_id": run_id,
        "run_directory": str(run_dir.resolve()),
        "capture_schema_version": capture_metadata.get("schema_version"),
        "capture_manifest_path": _relative_to_run(manifest_path, run_dir),
        "capture_manifest_sha256": sha256_file(manifest_path),
        "capture_run_metadata_path": _relative_to_run(metadata_path, run_dir),
        "capture_run_metadata_sha256": sha256_file(metadata_path),
        "config_snapshot_path": _relative_to_run(config_source, run_dir),
        "config_snapshot_sha256": sha256_file(config_source),
        "capture_validation_path": _relative_to_run(validation_path, run_dir),
        "capture_validation_sha256": sha256_file(validation_path),
    }
    return provenance, capture_metadata


def _inference_design(counts: dict) -> dict:
    return {
        "scene_count": counts["unique_scenes"],
        "object_trial_count": counts["total_object_trials"],
        "dino_call_count": counts["scheduled_dino_calls"],
        "naming_generation_count": counts["scheduled_paligemma_naming_calls"],
        "upright_generation_count": counts["scheduled_paligemma_upright_calls"],
        "total_paligemma_generation_count": counts[
            "scheduled_total_paligemma_generations"],
    }


def _model_provenance(model_metadata: dict) -> dict:
    return {
        "dino": {
            "identifier": GROUNDING_DINO_MODEL_ID,
            "revision_or_snapshot": model_metadata.get("dino_revision_or_snapshot"),
        },
        "paligemma": {
            "identifier": PALIGEMMA_MODEL_ID,
            "revision_or_snapshot": model_metadata.get(
                "paligemma_revision_or_snapshot"),
        },
        "processor_info": model_metadata.get("processor_info"),
        "local_files_only": model_metadata.get("local_files_only", True),
        "model_load_latency_sec": model_metadata.get("model_load_latency_sec"),
    }


def _load_inference_metadata(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"INFERENCE_RESUME_METADATA_INVALID:{path}:{exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"INFERENCE_RESUME_METADATA_INVALID:{path}:not_an_object")
    return payload


def _validate_resume_metadata(
    metadata: dict, expected_input: dict, expected_design: dict,
    model_provenance: dict | None = None,
) -> None:
    mismatch = (
        metadata.get("schema_version") != INFERENCE_METADATA_SCHEMA_VERSION
        or metadata.get("artifact_type") != "q4_offline_inference"
        or metadata.get("input_capture") != expected_input
        or metadata.get("design") != expected_design
    )
    if model_provenance is not None and metadata.get("models"):
        stored = metadata["models"]
        mismatch = mismatch or any(
            stored.get(key) != model_provenance.get(key)
            for key in ("dino", "paligemma")
        )
    if mismatch:
        raise RuntimeError("INFERENCE_RESUME_INPUT_IDENTITY_MISMATCH")


def _validate_resume_raw_outputs(
    run_dir: Path, config: dict, metadata: dict,
) -> None:
    path = q4_raw_outputs_read_path(run_dir, allow_legacy=True)
    if not path.is_file():
        return
    records = load_jsonl(path)
    identifiers = [item.get("trial_id") for item in records]
    if None in identifiers or len(identifiers) != len(set(identifiers)):
        raise RuntimeError("INFERENCE_RESUME_RAW_OUTPUT_INVALID")
    expected = {item["trial_id"] for item in build_trial_plan(config)}
    if not set(identifiers).issubset(expected):
        raise RuntimeError("INFERENCE_RESUME_INPUT_IDENTITY_MISMATCH")
    completion = metadata.get("completion", {})
    if completion.get("inference_complete"):
        if set(identifiers) != expected or completion.get("raw_output_row_count") != len(records):
            raise RuntimeError("INFERENCE_RESUME_RAW_OUTPUT_LEDGER_MISMATCH")


def _save_pil_atomic(path: Path, image: Image.Image) -> None:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    atomic_write_bytes(path, buffer.getvalue())


def _crop_statistics(bounds, target_bbox, all_bboxes, object_id):
    crop_area = bbox_area(bounds)
    target_area = bbox_area(target_bbox) if target_bbox else 0.0
    target_intersection = bbox_intersection(bounds, target_bbox) if target_bbox else 0.0
    contamination = sum(
        bbox_intersection(bounds, bbox)
        for other_id, bbox in all_bboxes.items()
        if other_id != object_id and bbox
    ) / max(crop_area, 1.0)
    return {
        "gt_bbox_iou": bbox_iou(bounds, target_bbox),
        "gt_object_coverage": target_intersection / target_area if target_area > 0 else None,
        "contamination_ratio": contamination,
    }


def _fixed_centroid_crop(
    image: Image.Image, object_meta: dict, scene: dict, config: dict,
    output_path: Path, *, role: str = "upright",
) -> tuple[dict, Image.Image | None]:
    role = str(role).lower()
    if role not in ("naming", "upright"):
        raise ValueError(f"unsupported crop role: {role}")
    error_prefix = role.upper()
    camera_position = scene["camera_world_position"]
    camera_orientation = scene["camera_projection_orientation_wxyz"]
    intrinsics = scene["camera_intrinsics"]
    image_size = config["camera"]["resolution"]
    correction = float(scene.get(
        "production_pitch_correction_deg",
        config["camera"]["production_pitch_correction_deg"]))
    center = world_to_pixel(
        object_meta["gt_centroid_world"], camera_position, camera_orientation,
        intrinsics, pitch_correction_deg=correction, image_size=image_size)
    if center is None:
        return {
            "projected_center_pixel": None,
            "crop_status": "failed",
            "crop_error": f"{error_prefix}_PROJECTION_FAILED",
        }, None
    bounds_meta = fixed_crop_bounds(
        center,
        image_size,
        int(config["upright"]["crop_half_size_px"]),
        int(config["upright"]["minimum_raw_crop_size_px"]),
    )
    if not bounds_meta["valid"]:
        return {
            "projected_center_pixel": list(center),
            **bounds_meta,
            "crop_status": "failed",
            "crop_error": f"{error_prefix}_CROP_TOO_SMALL",
        }, None
    source = np.asarray(
        image.crop(tuple(bounds_meta["clipped_crop_bounds"])), dtype=np.uint8)
    output_size = int(config["upright"]["output_size_px"])
    # Production _crop_from_camera uses cv2.INTER_LINEAR before PIL conversion.
    resized_array = cv2.resize(
        source, (output_size, output_size), interpolation=cv2.INTER_LINEAR)
    resized = Image.fromarray(resized_array, mode="RGB")
    _save_pil_atomic(output_path, resized)
    return {
        f"{role}_crop_source": "isaac_gt_target_centroid",
        "target_centroid_world": object_meta["gt_centroid_world"],
        "projected_center_pixel": list(center),
        **bounds_meta,
        f"{role}_crop_path": str(output_path),
        f"{role}_crop_sha256": sha256_file(output_path),
        "crop_status": "valid",
        "crop_error": None,
    }, resized


def _scene_artifact_valid(artifact: dict, scene: dict, model_metadata: dict) -> bool:
    if artifact.get("right_rgb_sha256") != scene.get("right_rgb_sha256"):
        return False
    if artifact.get("right_depth_sha256") != scene.get("right_depth_sha256"):
        return False
    if artifact.get("dino_revision_or_snapshot") != model_metadata.get("dino_revision_or_snapshot"):
        return False
    if artifact.get("dino_call_status") != "complete":
        return False
    objects = artifact.get("objects", {})
    if set(objects) != set(OBJECT_IDS):
        return False
    for item in objects.values():
        for prefix in ("naming", "upright"):
            path = item.get(f"{prefix}_crop_path")
            digest = item.get(f"{prefix}_crop_sha256")
            if not path or not digest or not Path(path).is_file() or sha256_file(path) != digest:
                return False
    return True


def _prepare_scene_artifact(
    scene: dict, config: dict, run_dir: Path, adapter,
    model_metadata: dict, *, allow_resume: bool,
) -> tuple[dict, bool]:
    artifact_path = run_dir / "inference_artifacts" / "dino" / f"{scene['scene_id']}.json"
    if allow_resume and artifact_path.exists():
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        if _scene_artifact_valid(artifact, scene, model_metadata):
            for item in artifact.get("objects", {}).values():
                item["naming_crop_source"] = normalize_q4_crop_source(
                    item.get("naming_crop_source"))
            return artifact, False

    image = Image.open(scene["right_rgb_path"]).convert("RGB")
    depth = np.load(scene["right_depth_path"])
    width, height = image.size
    dino_call_id = f"{scene['scene_id']}::DINO::R0"
    dino_status = "complete"
    dino_error = None
    try:
        detections = adapter.run_dino(
            image,
            query=config["dino"]["query"],
            score_threshold=float(config["dino"]["score_threshold"]),
            target_size=(height, width),
        )
    except Exception as exc:
        detections = []
        dino_status = "error"
        dino_error = f"DINO_INFERENCE_FAILED:{type(exc).__name__}:{exc}"

    enriched = []
    for detection in detections:
        x1, y1, x2, y2 = detection["dino_bbox_xyxy"]
        center_x = max(0, min(width - 1, int((x1 + x2) / 2)))
        center_y = max(0, min(height - 1, int((y1 + y2) / 2)))
        depth_value = float(depth[center_y, center_x])
        valid_depth = math.isfinite(depth_value) and depth_value >= 0.05
        world = None
        if valid_depth:
            world = pixel_to_world(
                center_x,
                center_y,
                depth_value,
                scene["camera_world_position"],
                scene["camera_projection_orientation_wxyz"],
                scene["camera_intrinsics"],
                pitch_correction_deg=float(scene["production_pitch_correction_deg"]),
            )
        enriched.append({
            **detection,
            "bbox_center_pixel": [center_x, center_y],
            "bbox_center_depth": depth_value if valid_depth else None,
            "bbox_center_world": world,
            "depth_valid": valid_depth,
        })

    object_meta = {item["scene_object_id"]: item for item in scene["objects"]}
    associations = associate_dino_boxes(
        enriched,
        {key: item["gt_centroid_world"] for key, item in object_meta.items()},
        match_xy_max_m=float(config["dino"]["match_xy_max_m"]),
        match_z_max_m=float(config["dino"]["match_z_max_m"]),
    )
    all_gt_bboxes = {
        object_id: item.get("gt_bbox_xyxy") for object_id, item in object_meta.items()}
    artifact_objects = {}
    crop_dir = run_dir / "inference_artifacts" / "crops"
    for object_id in OBJECT_IDS:
        target = object_meta[object_id]
        association = associations.get(object_id)
        naming_path = crop_dir / f"{scene['scene_id']}__{object_id}__naming.png"
        upright_path = crop_dir / f"{scene['scene_id']}__{object_id}__upright.png"
        fallback_reason = None
        if dino_status == "error":
            naming_meta = {
                "naming_crop_source": "failed",
                "naming_crop_path": None,
                "naming_crop_sha256": None,
                "fallback_reason": dino_error,
                "naming_crop_error": "DINO_INFERENCE_FAILED",
            }
        elif association is not None:
            bounds = expand_bbox(
                association["dino_bbox_xyxy"],
                int(config["dino"]["bbox_margin_px"]),
                (width, height),
            )
            crop = image.crop(tuple(bounds))
            _save_pil_atomic(naming_path, crop)
            naming_meta = {
                **association,
                "naming_crop_source": "dino_generic_bbox",
                "naming_crop_bounds": bounds,
                "naming_crop_path": str(naming_path),
                "naming_crop_sha256": sha256_file(naming_path),
                "fallback_reason": None,
                "naming_crop_error": None,
                **_crop_statistics(bounds, target.get("gt_bbox_xyxy"), all_gt_bboxes, object_id),
            }
        else:
            fallback_reason = (
                "DINO_BBOX_EMPTY" if not enriched else
                "DINO_DEPTH_INVALID" if not any(item["depth_valid"] for item in enriched) else
                "DINO_TO_OBJECT_ASSOCIATION_FAILED"
            )
            fallback_meta, fallback_image = _fixed_centroid_crop(
                image, target, scene, config, naming_path, role="naming")
            if fallback_image is None:
                naming_meta = {
                    "naming_crop_source": "failed",
                    "naming_crop_path": None,
                    "naming_crop_sha256": None,
                    "fallback_reason": fallback_reason,
                    "naming_crop_error": fallback_meta.get("crop_error"),
                    **fallback_meta,
                }
            else:
                bounds = fallback_meta["clipped_crop_bounds"]
                naming_meta = {
                    **fallback_meta,
                    "naming_crop_source": "centroid_fallback",
                    "naming_crop_path": str(naming_path),
                    "naming_crop_sha256": sha256_file(naming_path),
                    "naming_crop_bounds": bounds,
                    "fallback_reason": fallback_reason,
                    "naming_crop_error": None,
                    **_crop_statistics(bounds, target.get("gt_bbox_xyxy"), all_gt_bboxes, object_id),
                }

        upright_meta, _ = _fixed_centroid_crop(
            image, target, scene, config, upright_path)
        if upright_meta.get("crop_status") == "valid":
            upright_meta.update(_crop_statistics(
                upright_meta["clipped_crop_bounds"],
                target.get("gt_bbox_xyxy"), all_gt_bboxes, object_id))
        artifact_objects[object_id] = {
            "scene_object_id": object_id,
            "slot_id": target["slot_id"],
            "gt_centroid_world": target["gt_centroid_world"],
            "dino_scene_call_id": dino_call_id,
            **naming_meta,
            **upright_meta,
        }

    artifact = {
        "scene_id": scene["scene_id"],
        "right_rgb_path": scene["right_rgb_path"],
        "right_rgb_sha256": scene["right_rgb_sha256"],
        "right_depth_path": scene["right_depth_path"],
        "right_depth_sha256": scene["right_depth_sha256"],
        "dino_scene_call_id": dino_call_id,
        "dino_call_status": dino_status,
        "dino_inference_error": dino_error,
        "dino_detected_bbox_count": len(enriched),
        "dino_detections": enriched,
        "dino_model_id": GROUNDING_DINO_MODEL_ID,
        "dino_revision_or_snapshot": model_metadata.get("dino_revision_or_snapshot"),
        "objects": artifact_objects,
        "created_at": utc_now_iso(),
    }
    atomic_write_json(artifact_path, artifact)
    return artifact, True


def _trial_resume_key(
    trial: dict, artifact_object: dict, config_hash: str,
    model_metadata: dict, upright_prompt: str = UPRIGHT_PROMPT,
) -> dict:
    return {
        "trial_id": trial["trial_id"],
        "naming_crop_sha256": artifact_object.get("naming_crop_sha256"),
        "upright_crop_sha256": artifact_object.get("upright_crop_sha256"),
        "naming_prompt_hash": sha256_json(NAMING_PROMPT),
        "upright_prompt_hash": sha256_json(upright_prompt),
        "model_revision_or_snapshot": model_metadata.get(
            "paligemma_revision_or_snapshot"),
        "generation_argument_hash": sha256_json(PALIGEMMA_GENERATION_ARGUMENTS),
        "config_hash": config_hash,
        "parser_version": PRODUCTION_PARSER_VERSION,
    }


def _run_trial(
    trial: dict, scene: dict, artifact: dict, config: dict, run_id: str,
    adapter, model_metadata: dict, config_hash: str,
    upright_prompt: str = UPRIGHT_PROMPT,
) -> tuple[dict, dict]:
    object_artifact = artifact["objects"][trial["scene_object_id"]]
    resume_key = _trial_resume_key(
        trial, object_artifact, config_hash, model_metadata, upright_prompt)
    errors = []
    repeat_hash_valid = record_files_valid(
        object_artifact,
        (("naming_crop_path", "naming_crop_sha256"),
         ("upright_crop_path", "upright_crop_sha256")),
    )
    if not repeat_hash_valid:
        errors.append("REPEAT_CROP_HASH_MISMATCH")
    naming_status = "not_called"
    upright_status = "not_called"
    raw_name = None
    raw_upright = None
    naming_latency = None
    upright_latency = None

    naming_path = object_artifact.get("naming_crop_path")
    upright_path = object_artifact.get("upright_crop_path")
    naming_image = None
    if not repeat_hash_valid:
        naming_status = "error"
    elif not naming_path or not Path(naming_path).is_file():
        naming_status = "error"
        errors.append("NAMING_CROP_FAILED")
    else:
        try:
            with Image.open(naming_path) as source:
                naming_image = source.convert("RGB")
        except Exception as exc:
            naming_status = "error"
            errors.append(f"NAMING_CROP_FAILED:{type(exc).__name__}:{exc}")
    if naming_image is not None:
        started = time.monotonic()
        try:
            raw_name = adapter.generate_paligemma(naming_image, NAMING_PROMPT)
            naming_status = "complete"
        except Exception as exc:
            naming_status = "error"
            errors.append(f"NAMING_INFERENCE_FAILED:{type(exc).__name__}:{exc}")
        finally:
            naming_latency = time.monotonic() - started

    upright_image = None
    if not repeat_hash_valid:
        upright_status = "error"
    elif not upright_path or not Path(upright_path).is_file():
        upright_status = "error"
        errors.append("UPRIGHT_CROP_FAILED")
    else:
        try:
            with Image.open(upright_path) as source:
                upright_image = source.convert("RGB")
        except Exception as exc:
            upright_status = "error"
            errors.append(f"UPRIGHT_CROP_FAILED:{type(exc).__name__}:{exc}")
    if upright_image is not None:
        started = time.monotonic()
        try:
            raw_upright = adapter.generate_paligemma(upright_image, upright_prompt)
            upright_status = "complete"
        except Exception as exc:
            upright_status = "error"
            errors.append(f"UPRIGHT_INFERENCE_FAILED:{type(exc).__name__}:{exc}")
        finally:
            upright_latency = time.monotonic() - started

    if raw_name is None:
        production_name = None
        normalized_name = None
    else:
        production_name = parse_production_name(raw_name)
        normalized_name = normalize_name_for_counting(raw_name)
        if production_name == "unknown":
            errors.append("NAMING_PARSER_RESULT_UNKNOWN")
    if raw_upright is None:
        production_upright_word = None
        production_keep_upright = None
        normalized_last_word = None
        answer_class = None
        answer_valid = False
    else:
        _, production_upright_word, production_keep_upright = parse_production_upright(raw_upright)
        normalized_last_word, answer_class, answer_valid = classify_upright_for_analysis(raw_upright)
        if answer_class == "invalid":
            errors.append("UPRIGHT_INVALID_ANSWER")

    status = "complete" if naming_status == upright_status == "complete" and repeat_hash_valid else "error"
    result = {
        "run_id": run_id,
        "schema_version": config["experiment"]["schema_version"],
        **trial,
        "slot_id": object_artifact["slot_id"],
        "right_rgb_path": scene["right_rgb_path"],
        "right_rgb_sha256": scene["right_rgb_sha256"],
        "naming_crop_source": normalize_q4_crop_source(
            object_artifact.get("naming_crop_source")),
        "naming_crop_path": naming_path,
        "naming_crop_sha256": object_artifact.get("naming_crop_sha256"),
        "upright_crop_source": object_artifact.get("upright_crop_source"),
        "upright_crop_path": upright_path,
        "upright_crop_sha256": object_artifact.get("upright_crop_sha256"),
        "dino_scene_call_id": object_artifact.get("dino_scene_call_id"),
        "dino_bbox_index": object_artifact.get("dino_bbox_index"),
        "dino_bbox_xyxy": object_artifact.get("dino_bbox_xyxy"),
        "dino_score": object_artifact.get("dino_score"),
        "association_xy_distance_m": object_artifact.get("association_xy_distance_m"),
        "association_z_distance_m": object_artifact.get("association_z_distance_m"),
        "association_3d_distance_m": object_artifact.get("association_3d_distance_m"),
        "fallback_reason": object_artifact.get("fallback_reason"),
        "naming_prompt_text": NAMING_PROMPT,
        "naming_prompt_hash": resume_key["naming_prompt_hash"],
        "raw_name_output": raw_name,
        "production_parsed_name": production_name,
        "normalized_name_for_counting": normalized_name,
        "naming_call_status": naming_status,
        "naming_inference_error": next(
            (item for item in errors if item.startswith("NAMING_INFERENCE_FAILED")), None),
        "naming_latency_sec": naming_latency,
        "upright_prompt_text": upright_prompt,
        "upright_prompt_hash": resume_key["upright_prompt_hash"],
        "raw_upright_output": raw_upright,
        "production_upright_word": production_upright_word,
        "production_parsed_keep_upright": production_keep_upright,
        "normalized_last_word": normalized_last_word,
        "analysis_answer_class": answer_class,
        "answer_valid": answer_valid,
        "upright_call_status": upright_status,
        "upright_inference_error": next(
            (item for item in errors if item.startswith("UPRIGHT_INFERENCE")), None),
        "upright_latency_sec": upright_latency,
        "dino_model_id": GROUNDING_DINO_MODEL_ID,
        "paligemma_model_id": PALIGEMMA_MODEL_ID,
        "model_revision_or_snapshot": resume_key["model_revision_or_snapshot"],
        "processor_info": model_metadata.get("processor_info"),
        "generation_arguments": dict(PALIGEMMA_GENERATION_ARGUMENTS),
        "local_files_only": True,
        "model_load_latency_sec": model_metadata.get("model_load_latency_sec"),
        "repeat_crop_hash_valid": repeat_hash_valid,
        "trial_status": status,
        "validation_errors": errors,
        "resume_key": resume_key,
        "created_at": utc_now_iso(),
    }
    calls = {
        "paligemma_naming_calls": int(naming_status in ("complete", "error") and naming_latency is not None),
        "paligemma_upright_calls": int(upright_status in ("complete", "error") and upright_latency is not None),
    }
    return result, calls


def _resumable_trial(shard_path: Path, expected_key: dict) -> dict | None:
    if not shard_path.exists():
        return None
    import json
    record = json.loads(shard_path.read_text(encoding="utf-8"))
    if record.get("trial_status") != "complete" or record.get("resume_key") != expected_key:
        return None
    return record


def _validate_repeat_groups(records: list[dict]) -> None:
    groups = {}
    for record in records:
        if record["visual_condition"] != "baseline":
            continue
        key = (record["layout_id"], record["scene_object_id"])
        groups.setdefault(key, []).append(record)
    for group in groups.values():
        signatures = {
            (
                record.get("naming_crop_path"), record.get("naming_crop_sha256"),
                record.get("upright_crop_path"), record.get("upright_crop_sha256"),
            )
            for record in group
        }
        valid = len(group) == 5 and len(signatures) == 1
        if valid:
            continue
        for record in group:
            record["repeat_crop_hash_valid"] = False
            if "REPEAT_CROP_HASH_MISMATCH" not in record["validation_errors"]:
                record["validation_errors"].append("REPEAT_CROP_HASH_MISMATCH")
            record["trial_status"] = "error"


def run_experiment(
    config_path: str | Path, run_dir: str | Path, *, resume: bool = False,
    adapter=None,
) -> dict:
    run_dir = Path(run_dir)
    upright_prompt = _resolve_q4_upright_prompt()
    snapshot = run_dir / "config_snapshot.yaml"
    config_source = snapshot if snapshot.exists() else Path(config_path)
    config = load_config(config_source)
    print_design(config)
    manifest_path = run_dir / "capture_manifest.jsonl"
    manifest = load_jsonl(manifest_path)
    valid_scenes = [item for item in manifest if item.get("capture_status") == "valid"]
    counts = design_counts(config)
    expected_scenes = counts["unique_scenes"]
    if len(valid_scenes) != expected_scenes:
        raise RuntimeError(
            f"Q4_CAPTURE_SET_INVALID: valid scenes={len(valid_scenes)} expected={expected_scenes}")
    by_scene = {item["scene_id"]: item for item in valid_scenes}
    if len(by_scene) != expected_scenes:
        raise RuntimeError("Q4_CAPTURE_SET_INVALID: duplicate scene_id")
    expected_scene_ids = {item["scene_id"] for item in build_scene_plan(config)}
    if set(by_scene) != expected_scene_ids:
        missing = sorted(expected_scene_ids - set(by_scene))
        extra = sorted(set(by_scene) - expected_scene_ids)
        raise RuntimeError(
            f"Q4_CAPTURE_SET_INVALID: missing={missing} extra={extra}")
    config_hash = sha256_file(config_source)
    input_capture, _capture_metadata = _capture_input_provenance(
        run_dir, manifest, config_source)
    design = _inference_design(counts)
    paths = q4_inference_paths(run_dir)
    metadata_path = paths["metadata"]
    artifact_files_exist = paths["artifact_dir"].is_dir() and any(
        path.is_file() for path in paths["artifact_dir"].rglob("*"))
    legacy_raw_exists = paths["legacy_raw_outputs"].is_file()

    existing_metadata = None
    if metadata_path.is_file():
        existing_metadata = _load_inference_metadata(metadata_path)
        if not resume:
            raise RuntimeError("Q4_INFERENCE_OUTPUT_EXISTS_USE_RESUME")
        _validate_resume_metadata(existing_metadata, input_capture, design)
        _validate_resume_raw_outputs(run_dir, config, existing_metadata)
    elif resume and (artifact_files_exist or legacy_raw_exists):
        raise RuntimeError("INFERENCE_RESUME_METADATA_MISSING")
    elif not resume and (artifact_files_exist or legacy_raw_exists):
        raise RuntimeError("Q4_INFERENCE_OUTPUT_EXISTS_USE_RESUME")

    run_id = input_capture["run_id"]
    if existing_metadata is None:
        inference_metadata = {
            "schema_version": INFERENCE_METADATA_SCHEMA_VERSION,
            "artifact_type": "q4_offline_inference",
            "input_capture": input_capture,
            "design": design,
            "models": {},
            "execution": {
                "started_at": utc_now_iso(),
                "resume_requested": bool(resume),
                "config_hash": config_hash,
            },
            "progress": {
                "completed_scene_count": 0,
                "represented_trial_count": 0,
                "current_invocation_call_counts": {
                    "dino_calls": 0,
                    "paligemma_naming_calls": 0,
                    "paligemma_upright_calls": 0,
                },
            },
            "completion": {
                "inference_complete": False,
                "data_usable_for_analysis": False,
            },
        }
    else:
        inference_metadata = existing_metadata
        inference_metadata.setdefault("execution", {})["resumed_at"] = utc_now_iso()
        inference_metadata["execution"]["resume_requested"] = True
    atomic_write_json(metadata_path, inference_metadata)

    adapter = adapter or ProductionModelAdapter()
    model_metadata = adapter.load()
    model_provenance = _model_provenance(model_metadata)
    if existing_metadata is not None:
        _validate_resume_metadata(
            existing_metadata, input_capture, design, model_provenance)
    inference_metadata["models"] = model_provenance
    inference_metadata["execution"]["model_loaded_at"] = utc_now_iso()
    atomic_write_json(metadata_path, inference_metadata)

    artifacts = {}
    invocation_counts = {
        "dino_calls": 0,
        "paligemma_naming_calls": 0,
        "paligemma_upright_calls": 0,
    }
    for scene_identifier in sorted(by_scene):
        artifact, invoked = _prepare_scene_artifact(
            by_scene[scene_identifier], config, run_dir, adapter, model_metadata,
            allow_resume=resume)
        artifacts[scene_identifier] = artifact
        invocation_counts["dino_calls"] += int(invoked)

    inference_metadata["progress"].update({
        "completed_scene_count": len(artifacts),
        "current_invocation_call_counts": dict(invocation_counts),
    })
    atomic_write_json(metadata_path, inference_metadata)

    trial_dir = paths["trial_dir"]
    results = []
    for trial in build_trial_plan(config):
        scene = by_scene[trial["scene_id"]]
        artifact = artifacts[trial["scene_id"]]
        object_artifact = artifact["objects"][trial["scene_object_id"]]
        expected_key = _trial_resume_key(
            trial, object_artifact, config_hash, model_metadata, upright_prompt)
        shard_path = trial_dir / f"{trial['trial_id']}.json"
        record = _resumable_trial(shard_path, expected_key) if resume else None
        if record is None:
            record, calls = _run_trial(
                trial, scene, artifact, config, run_id, adapter,
                model_metadata, config_hash, upright_prompt)
            invocation_counts["paligemma_naming_calls"] += calls["paligemma_naming_calls"]
            invocation_counts["paligemma_upright_calls"] += calls["paligemma_upright_calls"]
            atomic_write_json(shard_path, record)
        results.append(record)

    identifiers = [record["trial_id"] for record in results]
    if len(identifiers) != len(set(identifiers)):
        raise RuntimeError("Q4_DUPLICATE_TRIAL_ID")
    _validate_repeat_groups(results)
    results.sort(key=lambda item: item["trial_id"])
    atomic_write_jsonl(paths["raw_outputs"], results)

    actual_counts = {
        "attempted_dino_calls": sum(
            artifact.get("dino_call_status") in ("complete", "error")
            for artifact in artifacts.values()),
        "completed_dino_calls": sum(
            artifact.get("dino_call_status") == "complete" for artifact in artifacts.values()),
        "errored_dino_calls": sum(
            artifact.get("dino_call_status") == "error" for artifact in artifacts.values()),
        "attempted_paligemma_naming_calls": sum(
            record.get("naming_latency_sec") is not None for record in results),
        "completed_paligemma_naming_calls": sum(
            record.get("naming_call_status") == "complete" for record in results),
        "errored_paligemma_naming_calls": sum(
            record.get("naming_call_status") == "error"
            and record.get("naming_latency_sec") is not None for record in results),
        "unattempted_paligemma_naming_trials": sum(
            record.get("naming_latency_sec") is None for record in results),
        "attempted_paligemma_upright_calls": sum(
            record.get("upright_latency_sec") is not None for record in results),
        "completed_paligemma_upright_calls": sum(
            record.get("upright_call_status") == "complete" for record in results),
        "errored_paligemma_upright_calls": sum(
            record.get("upright_call_status") == "error"
            and record.get("upright_latency_sec") is not None for record in results),
        "unattempted_paligemma_upright_trials": sum(
            record.get("upright_latency_sec") is None for record in results),
        "complete_object_trials": sum(
            record.get("trial_status") == "complete" for record in results),
    }
    expected_trial_ids = {item["trial_id"] for item in build_trial_plan(config)}
    unique_trial_ids = set(identifiers)
    duplicate_trial_count = len(identifiers) - len(unique_trial_ids)
    missing_trial_count = len(expected_trial_ids - unique_trial_ids)
    data_usable = (
        len(artifacts) == design["scene_count"]
        and actual_counts["attempted_dino_calls"] == design["dino_call_count"]
        and len(results) == design["object_trial_count"]
        and len(unique_trial_ids) == design["object_trial_count"]
        and duplicate_trial_count == 0
        and missing_trial_count == 0
        and actual_counts["attempted_paligemma_naming_calls"]
        == design["naming_generation_count"]
        and actual_counts["attempted_paligemma_upright_calls"]
        == design["upright_generation_count"]
    )
    completion_timestamp = utc_now_iso()
    inference_metadata["progress"] = {
        "completed_scene_count": len(artifacts),
        "represented_trial_count": len(results),
        "actual_call_counts": actual_counts,
        "current_invocation_call_counts": invocation_counts,
    }
    inference_metadata["completion"] = {
        "inference_complete": data_usable,
        "completion_timestamp": completion_timestamp,
        "scheduled_scene_count": design["scene_count"],
        "completed_scene_count": len(artifacts),
        "scheduled_trial_count": design["object_trial_count"],
        "completed_trial_count": len(results),
        "scheduled_dino_call_count": design["dino_call_count"],
        "completed_dino_call_count": actual_counts["attempted_dino_calls"],
        "scheduled_naming_generation_count": design["naming_generation_count"],
        "completed_naming_generation_count": actual_counts[
            "attempted_paligemma_naming_calls"],
        "scheduled_upright_generation_count": design["upright_generation_count"],
        "completed_upright_generation_count": actual_counts[
            "attempted_paligemma_upright_calls"],
        "raw_output_path": _relative_to_run(paths["raw_outputs"], run_dir),
        "raw_output_sha256": sha256_file(paths["raw_outputs"]),
        "raw_output_row_count": len(results),
        "unique_trial_count": len(unique_trial_ids),
        "duplicate_trial_count": duplicate_trial_count,
        "missing_trial_count": missing_trial_count,
        "process_exit_status": "normal_completion" if data_usable else "validation_failed",
        "data_usable_for_analysis": data_usable,
    }
    atomic_write_json(metadata_path, inference_metadata)
    return {
        "records": results,
        "actual_call_counts": actual_counts,
        "invocation_call_counts": invocation_counts,
        "model_metadata": model_metadata,
        "inference_metadata_path": str(metadata_path),
        "raw_outputs_path": str(paths["raw_outputs"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default=str(SCRIPT_DIR / "configs" / "q4_output_reproducibility.yaml"))
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = run_experiment(args.config, args.run_dir, resume=args.resume)
    print("[Q4 Inference]", result["actual_call_counts"])


if __name__ == "__main__":
    main()
