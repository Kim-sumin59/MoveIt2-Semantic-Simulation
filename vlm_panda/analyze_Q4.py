#!/usr/bin/env python3
"""Analyze Q4 output distributions and reproducibility without model dependencies."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from q4_common import (
    CONDITION_IDS,
    OBJECT_IDS,
    atomic_write_json,
    atomic_write_text,
    build_trial_plan,
    design_counts,
    load_config,
    load_jsonl,
    modal_statistics,
    normalize_q4_crop_source,
    q4_inference_paths,
    sha256_file,
    utc_now_iso,
)


SPECIAL_CALL_ERROR = "__CALL_ERROR__"
SPECIAL_EMPTY_OUTPUT = "__EMPTY_OUTPUT__"


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, buffer.getvalue())


def _percentage(numerator: int, denominator: int) -> float:
    return numerator / denominator * 100.0 if denominator else math.nan


def _name_value(record: dict) -> str:
    if record.get("naming_call_status") != "complete":
        return SPECIAL_CALL_ERROR
    value = record.get("production_parsed_name")
    if value in (None, ""):
        raise ValueError(
            "ANALYSIS_REQUIRED_PRODUCTION_PARSED_NAME_MISSING: "
            f"trial_id={record.get('trial_id')}")
    return value


def _upright_class(record: dict) -> str:
    if record.get("upright_call_status") != "complete":
        return "error"
    return record.get("analysis_answer_class") or "invalid"


def _ranked_distribution(records: list[dict], group_fields: dict) -> list[dict]:
    counts = Counter(_name_value(record) for record in records)
    successful = sum(record.get("naming_call_status") == "complete" for record in records)
    maximum = max(counts.values(), default=0)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [
        {
            **group_fields,
            "generated_name": generated,
            "count": count,
            "scheduled_total": len(records),
            "successful_call_total": successful,
            "percentage_all_scheduled_trials": _percentage(count, len(records)),
            "percentage_successful_calls": (
                _percentage(count, successful)
                if generated != SPECIAL_CALL_ERROR else math.nan),
            "rank": index + 1,
            "is_modal_output": count == maximum,
        }
        for index, (generated, count) in enumerate(ranked)
    ]


def build_name_distributions(records: list[dict]) -> tuple[list[dict], list[dict], dict]:
    records = [
        {
            **record,
            "naming_crop_source": normalize_q4_crop_source(
                record.get("naming_crop_source")),
        }
        for record in records
    ]
    rows = []
    overall_by_object = {object_id: [] for object_id in OBJECT_IDS}
    for object_id in OBJECT_IDS:
        object_records = [r for r in records if r["scene_object_id"] == object_id]
        overall_by_object[object_id] = object_records
        rows.extend(_ranked_distribution(object_records, {
            "scene_object_id": object_id,
            "visual_condition": "__ALL__",
            "layout_scope": "__ALL__",
            "naming_crop_source": "__ALL__",
        }))
        for condition in CONDITION_IDS:
            subset = [r for r in object_records if r["visual_condition"] == condition]
            rows.extend(_ranked_distribution(subset, {
                "scene_object_id": object_id,
                "visual_condition": condition,
                "layout_scope": "__ALL__",
                "naming_crop_source": "__ALL__",
            }))
        for source in sorted({r.get("naming_crop_source") or "failed" for r in object_records}):
            subset = [r for r in object_records if (r.get("naming_crop_source") or "failed") == source]
            rows.extend(_ranked_distribution(subset, {
                "scene_object_id": object_id,
                "visual_condition": "__ALL__",
                "layout_scope": "__ALL__",
                "naming_crop_source": source,
            }))

    generated_names = sorted({
        _name_value(record) for record in records
    })
    wide_rows = []
    for object_id in OBJECT_IDS:
        object_records = overall_by_object[object_id]
        counts = Counter(_name_value(record) for record in object_records)
        row = {"scene_object_id": object_id, "scheduled_total": len(object_records)}
        for name in generated_names:
            row[f"{name}__count"] = counts.get(name, 0)
            row[f"{name}__percentage"] = _percentage(counts.get(name, 0), len(object_records))
        wide_rows.append(row)

    production_parser_diagnostic = {}
    for object_id in OBJECT_IDS:
        values = Counter(_name_value(record) for record in overall_by_object[object_id])
        production_parser_diagnostic[object_id] = dict(sorted(values.items()))
    return rows, wide_rows, production_parser_diagnostic


def build_upright_distribution(records: list[dict]) -> list[dict]:
    rows = []
    for object_id in OBJECT_IDS:
        object_records = [r for r in records if r["scene_object_id"] == object_id]
        for condition in ("__ALL__", *CONDITION_IDS):
            subset = object_records if condition == "__ALL__" else [
                r for r in object_records if r["visual_condition"] == condition]
            counts = Counter(_upright_class(record) for record in subset)
            successful = sum(record.get("upright_call_status") == "complete" for record in subset)
            valid_total = counts["yes"] + counts["no"]
            rows.append({
                "scene_object_id": object_id,
                "visual_condition": condition,
                "layout_scope": "__ALL__",
                "yes_count": counts["yes"],
                "no_count": counts["no"],
                "invalid_count": counts["invalid"],
                "error_count": counts["error"],
                "scheduled_total": len(subset),
                "successful_call_total": successful,
                "valid_yes_no_total": valid_total,
                "yes_percentage_all": _percentage(counts["yes"], len(subset)),
                "no_percentage_all": _percentage(counts["no"], len(subset)),
                "invalid_percentage_all": _percentage(counts["invalid"], len(subset)),
                "error_percentage_all": _percentage(counts["error"], len(subset)),
                "yes_percentage_valid": _percentage(counts["yes"], valid_total),
                "no_percentage_valid": _percentage(counts["no"], valid_total),
                "denominator_reason": None if subset else "ANALYSIS_DENOMINATOR_ZERO",
            })
    return rows


def _repeat_group_rows(group: list[dict], tie_separator: str, entropy_base: float) -> list[dict]:
    ordered = sorted(group, key=lambda item: item["repeat_index"])
    identity = {
        "layout_id": ordered[0]["layout_id"],
        "scene_object_id": ordered[0]["scene_object_id"],
        "visual_condition": "baseline",
        "scheduled_repeat_total": len(ordered),
    }
    name_values = [_name_value(record) for record in ordered]
    name_stats = modal_statistics(
        name_values, tie_separator=tie_separator, entropy_base=entropy_base)
    name_row = {**identity, "output_type": "naming", **name_stats}

    class_values = [_upright_class(record) for record in ordered]
    upright_stats = modal_statistics(
        class_values, tie_separator=tie_separator, entropy_base=entropy_base)
    class_stats = modal_statistics(
        class_values, tie_separator=tie_separator, entropy_base=entropy_base)
    class_counts = Counter(class_values)
    flip_count = 0
    eligible = 0
    for left, right in zip(class_values, class_values[1:]):
        if left in ("yes", "no") and right in ("yes", "no"):
            eligible += 1
            flip_count += int(left != right)
    upright_row = {
        **identity,
        "output_type": "upright",
        **upright_stats,
        "Exact_Output_Entropy": upright_stats["Output_Entropy"],
        "Answer_Class_Modal_Output": class_stats["Modal_Output"],
        "Answer_Class_Entropy": class_stats["Output_Entropy"],
        "Yes_Rate": _percentage(class_counts["yes"], len(ordered)),
        "No_Rate": _percentage(class_counts["no"], len(ordered)),
        "Invalid_Rate": _percentage(class_counts["invalid"], len(ordered)),
        "Error_Rate": _percentage(class_counts["error"], len(ordered)),
        "Yes_No_Flip_Count": flip_count,
        "Yes_No_Flip_Eligible_Pair_Count": eligible,
    }
    return [name_row, upright_row]


def build_repeat_reproducibility(records: list[dict], config: dict) -> list[dict]:
    groups = defaultdict(list)
    for record in records:
        if record["visual_condition"] == "baseline":
            groups[(record["layout_id"], record["scene_object_id"])].append(record)
    rows = []
    for key in sorted(groups):
        rows.extend(_repeat_group_rows(
            groups[key],
            config["analysis"]["modal_tie_separator"],
            float(config["analysis"]["entropy_base"]),
        ))
    return rows


def build_condition_reproducibility(records: list[dict]) -> list[dict]:
    r0 = {
        (record["layout_id"], record["scene_object_id"], record["visual_condition"]): record
        for record in records if int(record["repeat_index"]) == 0
    }
    rows = []
    for condition in CONDITION_IDS[1:]:
        pair_rows = []
        for layout_id in range(5):
            for object_id in OBJECT_IDS:
                baseline = r0.get((layout_id, object_id, "baseline"))
                changed = r0.get((layout_id, object_id, condition))
                if baseline is None or changed is None:
                    continue
                base_name, changed_name = _name_value(baseline), _name_value(changed)
                base_class, changed_class = _upright_class(baseline), _upright_class(changed)
                eligible = base_class in ("yes", "no") and changed_class in ("yes", "no")
                pair = {
                    "record_type": "pair",
                    "visual_condition": condition,
                    "layout_id": layout_id,
                    "scene_object_id": object_id,
                    "baseline_name": base_name,
                    "condition_name": changed_name,
                    "name_retained": base_name == changed_name,
                    "name_transition": f"{base_name}->{changed_name}",
                    "baseline_upright_class": base_class,
                    "condition_upright_class": changed_class,
                    "upright_retained": base_class == changed_class,
                    "upright_flip_eligible": eligible,
                    "upright_flipped": bool(eligible and base_class != changed_class),
                    "upright_transition": f"{base_class}->{changed_class}",
                }
                pair_rows.append(pair)
                rows.append(pair)
        name_transitions = Counter(row["name_transition"] for row in pair_rows)
        upright_transitions = Counter(row["upright_transition"] for row in pair_rows)
        eligible = sum(row["upright_flip_eligible"] for row in pair_rows)
        summary = {
            "record_type": "summary",
            "visual_condition": condition,
            "layout_id": "__ALL__",
            "scene_object_id": "__ALL__",
            "comparison_total": len(pair_rows),
            "Baseline_Name_Retention_Rate": _percentage(
                sum(row["name_retained"] for row in pair_rows), len(pair_rows)),
            "Name_Change_Rate": _percentage(
                sum(not row["name_retained"] for row in pair_rows), len(pair_rows)),
            "Name_Transition_Counts": json.dumps(name_transitions, sort_keys=True),
            "Baseline_Upright_Retention_Rate": _percentage(
                sum(row["upright_retained"] for row in pair_rows), len(pair_rows)),
            "Upright_Flip_Rate": _percentage(
                sum(row["upright_flipped"] for row in pair_rows), eligible),
            "Upright_Flip_Eligible_Count": eligible,
            "Invalid_Transition_Counts": json.dumps({
                key: count for key, count in upright_transitions.items()
                if "invalid" in key}, sort_keys=True),
            "Error_Transition_Counts": json.dumps({
                key: count for key, count in upright_transitions.items()
                if "error" in key}, sort_keys=True),
        }
        rows.append(summary)
    return rows


def _layout_pair_record(left: dict, right: dict, scope: str) -> dict:
    left_name, right_name = _name_value(left), _name_value(right)
    left_class, right_class = _upright_class(left), _upright_class(right)
    eligible = left_class in ("yes", "no") and right_class in ("yes", "no")
    return {
        "record_type": "pair",
        "comparison_scope": scope,
        "scene_object_id": left["scene_object_id"],
        "left_layout_id": left["layout_id"],
        "right_layout_id": right["layout_id"],
        "left_slot_id": left.get("slot_id"),
        "right_slot_id": right.get("slot_id"),
        "left_name": left_name,
        "right_name": right_name,
        "name_agreement": left_name == right_name,
        "name_transition": f"{left_name}->{right_name}",
        "left_upright_class": left_class,
        "right_upright_class": right_class,
        "upright_valid_pair": eligible,
        "upright_agreement": bool(eligible and left_class == right_class),
        "upright_flip": bool(eligible and left_class != right_class),
        "upright_transition": f"{left_class}->{right_class}",
    }


def build_layout_reproducibility(records: list[dict], config: dict) -> list[dict]:
    baseline = {
        (record["scene_object_id"], record["layout_id"]): record
        for record in records
        if record["visual_condition"] == "baseline" and int(record["repeat_index"]) == 0
    }
    rows = []
    for object_id in OBJECT_IDS:
        object_records = [baseline[(object_id, layout)] for layout in range(5) if (object_id, layout) in baseline]
        reference_pairs = [(object_records[0], item) for item in object_records[1:]] if object_records else []
        all_pairs = list(combinations(object_records, 2))
        for left, right in reference_pairs:
            rows.append(_layout_pair_record(left, right, "layout_00_reference"))
        all_pair_rows = [_layout_pair_record(left, right, "all_pairs") for left, right in all_pairs]
        rows.extend(all_pair_rows)
        names = [_name_value(item) for item in object_records]
        classes = [_upright_class(item) for item in object_records]
        name_stats = modal_statistics(
            names,
            tie_separator=config["analysis"]["modal_tie_separator"],
            entropy_base=float(config["analysis"]["entropy_base"]),
        )
        valid_pairs = [row for row in all_pair_rows if row["upright_valid_pair"]]
        transitions = Counter(row["name_transition"] for row in all_pair_rows)
        upright_transitions = Counter(row["upright_transition"] for row in all_pair_rows)
        rows.append({
            "record_type": "summary",
            "comparison_scope": "object_summary",
            "scene_object_id": object_id,
            "layout_count": len(object_records),
            "Reference_Name_Retention_Rate": _percentage(
                sum(_name_value(object_records[0]) == _name_value(item) for item in object_records[1:]),
                max(0, len(object_records) - 1)) if object_records else math.nan,
            "All_Pair_Name_Agreement_Rate": _percentage(
                sum(row["name_agreement"] for row in all_pair_rows), len(all_pair_rows)),
            "Name_Transition_Counts": json.dumps(transitions, sort_keys=True),
            "Unique_Name_Output_Count": len(set(names)),
            "Layout_Name_Output_Entropy": name_stats["Output_Entropy"],
            "Valid_Yes_No_Pair_Agreement_Rate": _percentage(
                sum(row["upright_agreement"] for row in valid_pairs), len(valid_pairs)),
            "Valid_Yes_No_Flip_Rate": _percentage(
                sum(row["upright_flip"] for row in valid_pairs), len(valid_pairs)),
            "Invalid_Transition_Count": sum(
                count for key, count in upright_transitions.items() if "invalid" in key),
            "Error_Transition_Count": sum(
                count for key, count in upright_transitions.items() if "error" in key),
            "Yes_Count": classes.count("yes"),
            "No_Count": classes.count("no"),
            "Invalid_Count": classes.count("invalid"),
            "Error_Count": classes.count("error"),
        })
    return rows


def _repeat_summary(rows: list[dict]) -> dict:
    result = {"group_count": len(rows) // 2, "by_output_type": {}, "by_object": {}}
    for output_type in ("naming", "upright"):
        subset = [row for row in rows if row["output_type"] == output_type]
        result["by_output_type"][output_type] = {
            "group_count": len(subset),
            "all_five_identical_count": sum(
                bool(row["Exact_All_Repeat_Agreement"]) for row in subset),
            "mean_modal_output_share": (
                sum(float(row["Modal_Output_Share"]) for row in subset) / len(subset)
                if subset else math.nan),
            "mean_pairwise_exact_agreement": (
                sum(float(row["Pairwise_Agreement_Rate"]) for row in subset) / len(subset)
                if subset else math.nan),
        }
    for object_id in OBJECT_IDS:
        result["by_object"][object_id] = {}
        for output_type in ("naming", "upright"):
            subset = [
                row for row in rows
                if row["scene_object_id"] == object_id
                and row["output_type"] == output_type
            ]
            result["by_object"][object_id][output_type] = {
                "group_count": len(subset),
                "modal_outputs": [row["Modal_Output"] for row in subset],
                "all_five_identical_count": sum(
                    bool(row["Exact_All_Repeat_Agreement"]) for row in subset),
                "mean_pairwise_exact_agreement": (
                    sum(float(row["Pairwise_Agreement_Rate"]) for row in subset)
                    / len(subset) if subset else math.nan),
            }
    return result


def _condition_summary(rows: list[dict]) -> dict:
    return {
        row["visual_condition"]: {
            key: row[key]
            for key in (
                "comparison_total", "Baseline_Name_Retention_Rate",
                "Name_Change_Rate", "Baseline_Upright_Retention_Rate",
                "Upright_Flip_Rate", "Upright_Flip_Eligible_Count",
            )
        }
        for row in rows if row["record_type"] == "summary"
    }


def _layout_summary(rows: list[dict]) -> dict:
    return {
        row["scene_object_id"]: {
            key: row[key]
            for key in (
                "layout_count", "Reference_Name_Retention_Rate",
                "All_Pair_Name_Agreement_Rate", "Unique_Name_Output_Count",
                "Valid_Yes_No_Pair_Agreement_Rate",
                "Valid_Yes_No_Flip_Rate", "Invalid_Transition_Count",
                "Error_Transition_Count",
            )
        }
        for row in rows if row["record_type"] == "summary"
    }


def analyze(config_path, manifest_path, predictions_path, output_dir) -> dict:
    config = load_config(config_path)
    manifest = load_jsonl(manifest_path)
    predictions_path = Path(predictions_path)
    records = load_jsonl(predictions_path)
    records = [
        {
            **record,
            "naming_crop_source": normalize_q4_crop_source(
                record.get("naming_crop_source")),
        }
        for record in records
    ]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    identifiers = [record["trial_id"] for record in records]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Q4_DUPLICATE_TRIAL_ID")
    expected_trial_ids = {trial["trial_id"] for trial in build_trial_plan(config)}
    if set(identifiers) != expected_trial_ids:
        raise ValueError(
            "Q4_TRIAL_SET_INVALID: "
            f"missing={sorted(expected_trial_ids - set(identifiers))} "
            f"extra={sorted(set(identifiers) - expected_trial_ids)}")

    name_rows, name_wide, parser_diagnostic = build_name_distributions(records)
    upright_rows = build_upright_distribution(records)
    repeat_rows = build_repeat_reproducibility(records, config)
    condition_rows = build_condition_reproducibility(records)
    layout_rows = build_layout_reproducibility(records, config)

    csv_outputs = {
        "q4_name_output_distribution.csv": name_rows,
        "q4_name_distribution_wide.csv": name_wide,
        "q4_upright_output_distribution.csv": upright_rows,
        "q4_repeat_reproducibility.csv": repeat_rows,
        "q4_condition_reproducibility.csv": condition_rows,
        "q4_layout_reproducibility.csv": layout_rows,
    }
    for filename, output_rows in csv_outputs.items():
        _write_csv(output_dir / filename, output_rows)

    run_id = records[0]["run_id"] if records else None
    invalid = Counter(
        error
        for record in records
        for error in record.get("validation_errors", [])
    )
    run_dir = (
        predictions_path.parent.parent
        if predictions_path.parent.name == "inference_artifacts"
        else predictions_path.parent
    )
    inference_paths = q4_inference_paths(run_dir)
    dino_artifacts = list(inference_paths["dino_dir"].glob("*.json"))
    dino_data = [json.loads(path.read_text(encoding="utf-8")) for path in dino_artifacts]
    inference_metadata_path = inference_paths["metadata"]
    inference_metadata = (
        json.loads(inference_metadata_path.read_text(encoding="utf-8"))
        if inference_metadata_path.exists() else {}
    )
    inference_environment_path = run_dir / "logs" / "inference_environment.json"
    inference_validation_path = run_dir / "logs" / "inference_validation.json"
    inference_environment = (
        json.loads(inference_environment_path.read_text(encoding="utf-8"))
        if inference_environment_path.exists() else {}
    )
    inference_validation = (
        json.loads(inference_validation_path.read_text(encoding="utf-8"))
        if inference_validation_path.exists() else {}
    )
    model_metadata = inference_metadata.get("models") or ({
        "dino_model_id": records[0].get("dino_model_id"),
        "paligemma_model_id": records[0].get("paligemma_model_id"),
        "model_revision_or_snapshot": records[0].get("model_revision_or_snapshot"),
        "processor_info": records[0].get("processor_info"),
        "generation_arguments": records[0].get("generation_arguments"),
        "local_files_only": records[0].get("local_files_only"),
        "model_load_latency_sec": records[0].get("model_load_latency_sec"),
    } if records else None)
    dino_objects = [
        object_data for item in dino_data
        for object_data in item.get("objects", {}).values()
    ]
    dino_scores = [
        float(detection["dino_score"])
        for item in dino_data for detection in item.get("dino_detections", [])
        if detection.get("dino_score") is not None
    ]
    gt_ious = [
        float(item["gt_bbox_iou"]) for item in dino_objects
        if item.get("gt_bbox_iou") is not None
    ]
    associated = sum(
        normalize_q4_crop_source(item.get("naming_crop_source"))
        == "dino_generic_bbox"
        for item in dino_objects)
    fallbacks = sum(item.get("naming_crop_source") == "centroid_fallback" for item in dino_objects)
    crop_failures = sum(item.get("naming_crop_source") == "failed" for item in dino_objects)
    generated_output_paths = {
        filename: str((output_dir / filename).resolve())
        for filename in (*csv_outputs, "q4_metrics.json")
    }
    generated_output_hashes = {
        filename: sha256_file(output_dir / filename)
        for filename in csv_outputs
    }
    naming_distribution = {
        object_id: dict(sorted(Counter(
            _name_value(record) for record in records
            if record["scene_object_id"] == object_id).items()))
        for object_id in OBJECT_IDS
    }
    upright_distribution = {
        object_id: dict(sorted(Counter(
            _upright_class(record) for record in records
            if record["scene_object_id"] == object_id).items()))
        for object_id in OBJECT_IDS
    }
    contract_warnings = list(inference_validation.get("contract_warnings", []))
    metrics = {
        "schema_version": config["experiment"]["schema_version"],
        "analysis_contract_version": 2,
        "run_id": run_id,
        "analysis_output_directory": str(output_dir.resolve()),
        "naming_source_field": "production_parsed_name",
        "upright_source_field": "analysis_answer_class",
        "design_counts": design_counts(config),
        "actual_call_counts": {
            "attempted_dino_calls": sum(
                item.get("dino_call_status") in ("complete", "error") for item in dino_data),
            "completed_dino_calls": sum(item.get("dino_call_status") == "complete" for item in dino_data),
            "errored_dino_calls": sum(item.get("dino_call_status") == "error" for item in dino_data),
            "attempted_naming_calls": sum(r.get("naming_latency_sec") is not None for r in records),
            "completed_naming_calls": sum(r.get("naming_call_status") == "complete" for r in records),
            "errored_naming_calls": sum(
                r.get("naming_call_status") == "error"
                and r.get("naming_latency_sec") is not None for r in records),
            "unattempted_naming_trials": sum(
                r.get("naming_latency_sec") is None for r in records),
            "attempted_upright_calls": sum(r.get("upright_latency_sec") is not None for r in records),
            "completed_upright_calls": sum(r.get("upright_call_status") == "complete" for r in records),
            "errored_upright_calls": sum(
                r.get("upright_call_status") == "error"
                and r.get("upright_latency_sec") is not None for r in records),
            "unattempted_upright_trials": sum(
                r.get("upright_latency_sec") is None for r in records),
            "complete_object_trials": sum(r.get("trial_status") == "complete" for r in records),
        },
        "capture_summary": {
            "manifest_records": len(manifest),
            "valid_scenes": sum(item.get("capture_status") == "valid" for item in manifest),
            "status_counts": dict(Counter(item.get("capture_status") for item in manifest)),
        },
        "dino_diagnostics": {
            "scheduled_full_frame_calls": design_counts(config)["scheduled_dino_calls"],
            "scene_artifact_count": len(dino_data),
            "completed_call_count": sum(
                item.get("dino_call_status") == "complete" for item in dino_data),
            "error_call_count": sum(
                item.get("dino_call_status") == "error" for item in dino_data),
            "detected_bbox_count": sum(item.get("dino_detected_bbox_count", 0) for item in dino_data),
            "bbox_score_count": len(dino_scores),
            "bbox_score_mean": sum(dino_scores) / len(dino_scores) if dino_scores else math.nan,
            "bbox_score_min": min(dino_scores) if dino_scores else math.nan,
            "bbox_score_max": max(dino_scores) if dino_scores else math.nan,
            "object_crop_total": len(dino_objects),
            "association_success_count": associated,
            "association_success_rate": _percentage(associated, len(dino_objects)),
            "gt_bbox_iou_count": len(gt_ious),
            "gt_bbox_iou_mean": sum(gt_ious) / len(gt_ious) if gt_ious else math.nan,
            "centroid_fallback_count": fallbacks,
            "centroid_fallback_rate": _percentage(fallbacks, len(dino_objects)),
            "naming_crop_failure_count": crop_failures,
            "naming_crop_failure_rate": _percentage(crop_failures, len(dino_objects)),
            "association_source_counts": dict(Counter(
                normalize_q4_crop_source(object_data.get("naming_crop_source"))
                for item in dino_data for object_data in item.get("objects", {}).values())),
        },
        "naming_distribution_summary": {
            "row_count": len(name_rows),
            "source_field": "production_parsed_name",
            "by_object": naming_distribution,
            "production_parsed_name_diagnostic": parser_diagnostic,
        },
        "upright_distribution_summary": {
            "row_count": len(upright_rows),
            "source_field": "analysis_answer_class",
            "by_object": upright_distribution,
            "overall_class_counts": dict(Counter(_upright_class(r) for r in records)),
        },
        "repeat_reproducibility_summary": {
            "row_count": len(repeat_rows),
            **_repeat_summary(repeat_rows),
        },
        "condition_reproducibility_summary": {
            "row_count": len(condition_rows),
            "by_condition": _condition_summary(condition_rows),
        },
        "layout_reproducibility_summary": {
            "row_count": len(layout_rows),
            "by_object": _layout_summary(layout_rows),
        },
        "invalid_trial_summary": {
            "trial_error_count": sum(r.get("trial_status") != "complete" for r in records),
            "upright_invalid_count": sum(_upright_class(r) == "invalid" for r in records),
            "upright_error_count": sum(_upright_class(r) == "error" for r in records),
            "validation_error_counts": dict(sorted(invalid.items())),
        },
        "model_metadata": model_metadata,
        "model_runtime_provenance": {
            "inference_environment_path": str(inference_environment_path.resolve()),
            "inference_environment_sha256": (
                sha256_file(inference_environment_path)
                if inference_environment_path.exists() else None),
            "inference_validation_path": str(inference_validation_path.resolve()),
            "inference_validation_sha256": (
                sha256_file(inference_validation_path)
                if inference_validation_path.exists() else None),
            "dino_device": inference_environment.get("dino_device"),
            "paligemma_device": inference_environment.get("paligemma_device"),
            "paligemma_dtype": inference_environment.get("paligemma_dtype"),
        },
        "input_provenance": {
            "raw_predictions_path": str(predictions_path.resolve()),
            "raw_predictions_sha256": sha256_file(predictions_path),
            "inference_metadata_path": str(inference_metadata_path.resolve()),
            "inference_metadata_sha256": (
                sha256_file(inference_metadata_path)
                if inference_metadata_path.exists() else None),
            "capture_manifest_path": str(Path(manifest_path).resolve()),
            "capture_manifest_sha256": sha256_file(manifest_path),
            "config_snapshot_path": str(Path(config_path).resolve()),
            "config_snapshot_sha256": sha256_file(config_path),
        },
        "trial_counts": {
            "raw_rows": len(records),
            "unique_trials": len(set(identifiers)),
            "duplicate_trials": len(identifiers) - len(set(identifiers)),
            "missing_trials": len(expected_trial_ids - set(identifiers)),
            "by_object": dict(sorted(Counter(
                record["scene_object_id"] for record in records).items())),
        },
        "generated_output_paths": generated_output_paths,
        "generated_output_sha256": generated_output_hashes,
        "q4_metrics_sha256_provenance": "recorded externally after final write",
        "contract_warnings": contract_warnings,
        "analysis_complete": True,
        "data_usable_for_reporting": True,
        "config_hash": sha256_file(config_path),
        "generated_at": utc_now_iso(),
        "raw_outputs_path": str(Path(predictions_path).resolve()),
    }
    atomic_write_json(output_dir / "q4_metrics.json", metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    metrics = analyze(args.config, args.manifest, args.predictions, args.output_dir)
    print("[Q4 Analysis]", json.dumps(metrics["actual_call_counts"], sort_keys=True))


if __name__ == "__main__":
    main()
