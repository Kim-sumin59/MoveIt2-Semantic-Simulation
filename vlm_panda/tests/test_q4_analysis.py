import json
import math
import sys
import tempfile
import unittest
from pathlib import Path


VLM_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLM_DIR))

from analyze_Q4 import (  # noqa: E402
    analyze,
    build_condition_reproducibility,
    build_layout_reproducibility,
    build_name_distributions,
    build_repeat_reproducibility,
    build_upright_distribution,
)
from q4_common import (  # noqa: E402
    OBJECT_IDS,
    atomic_write_jsonl,
    build_trial_plan,
    dump_yaml_atomic,
    load_config,
    modal_statistics,
    resolve_runtime_slots,
)


CONFIG_PATH = VLM_DIR / "configs" / "q4_output_reproducibility.yaml"


def _synthetic_records(config):
    records = []
    for trial in build_trial_plan(config):
        object_id = trial["scene_object_id"]
        repeat = int(trial["repeat_index"])
        condition = trial["visual_condition"]
        raw_name = object_id
        if condition == "yaw_plus_10" and object_id == "mug":
            raw_name = "cup"
        if condition == "baseline" and trial["layout_id"] == 0 and object_id == "mug":
            raw_name = ["mug", "cup", "mug", "cup", "mug"][repeat]
        upright_class = "yes" if object_id in ("mustard", "mug") else "no"
        if condition == "yaw_minus_10" and object_id == "mug":
            upright_class = "no"
        if condition == "elevated_view" and object_id == "plate":
            upright_class = "invalid"
        call_status = "complete"
        if condition == "low_illumination" and object_id == "banana":
            call_status = "error"
            upright_class = "error"
        records.append({
            "run_id": "q4_analysis_synthetic",
            **trial,
            "slot_id": f"P{trial['layout_id']}",
            "naming_crop_source": "dino_bbox",
            "raw_name_output": raw_name,
            "production_parsed_name": raw_name.split()[0],
            "normalized_name_for_counting": raw_name,
            "naming_call_status": "complete",
            "raw_upright_output": upright_class,
            "normalized_last_word": upright_class if upright_class != "error" else None,
            "analysis_answer_class": upright_class if upright_class != "error" else None,
            "answer_valid": upright_class in ("yes", "no"),
            "upright_call_status": call_status,
            "trial_status": "complete" if call_status == "complete" else "error",
            "validation_errors": [] if call_status == "complete" else ["UPRIGHT_INFERENCE_FAILED:mock"],
            "processor_info": {"paligemma": "Fake"},
        })
    return records


class Q4AnalysisTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config(CONFIG_PATH)
        self.records = _synthetic_records(self.config)

    def test_name_distribution_ties_and_dynamic_wide_columns(self):
        rows, wide, _ = build_name_distributions(self.records)
        mug = [row for row in rows if row["scene_object_id"] == "mug" and
               row["visual_condition"] == "baseline" and
               row["naming_crop_source"] == "__ALL__"]
        self.assertGreater(len(mug), 0)
        self.assertTrue(any(row["generated_name"] == "cup" for row in mug))
        mug_wide = next(row for row in wide if row["scene_object_id"] == "mug")
        self.assertIn("cup__count", mug_wide)
        self.assertIn("mug__percentage", mug_wide)
        tied_records = [
            {"scene_object_id": "mug", "visual_condition": "baseline",
             "naming_crop_source": "dino_bbox", "naming_call_status": "complete",
             "normalized_name_for_counting": value, "production_parsed_name": value}
            for value in ("cup", "mug")
        ]
        tied_rows, _, _ = build_name_distributions(tied_records)
        tied_overall = [row for row in tied_rows if row["scene_object_id"] == "mug" and
                        row["visual_condition"] == "__ALL__" and
                        row["naming_crop_source"] == "__ALL__"]
        self.assertEqual({row["generated_name"] for row in tied_overall}, {"cup", "mug"})
        self.assertTrue(all(row["is_modal_output"] for row in tied_overall))
        tied_stats = modal_statistics(["mug", "cup"])
        self.assertEqual(tied_stats["Modal_Output"], "cup|mug")

    def test_naming_uses_only_production_parsed_name(self):
        records = [dict(record) for record in self.records]
        mustard = next(record for record in records if
                       record["scene_object_id"] == "mustard" and
                       record["visual_condition"] == "yaw_plus_10")
        mustard["production_parsed_name"] = "water"
        mustard["normalized_name_for_counting"] = "water bottle"
        spam = next(record for record in records if
                    record["scene_object_id"] == "spam" and
                    record["visual_condition"] == "yaw_minus_10")
        spam["production_parsed_name"] = "unknown"
        spam["normalized_name_for_counting"] = "unanswerable"

        rows, wide, diagnostic = build_name_distributions(records)
        mustard_overall = {
            row["generated_name"]: row["count"] for row in rows
            if row["scene_object_id"] == "mustard" and
            row["visual_condition"] == "__ALL__" and
            row["naming_crop_source"] == "__ALL__"
        }
        spam_overall = {
            row["generated_name"]: row["count"] for row in rows
            if row["scene_object_id"] == "spam" and
            row["visual_condition"] == "__ALL__" and
            row["naming_crop_source"] == "__ALL__"
        }
        self.assertEqual(mustard_overall["water"], 1)
        self.assertNotIn("water bottle", mustard_overall)
        self.assertEqual(spam_overall["unknown"], 1)
        self.assertNotIn("unanswerable", spam_overall)
        self.assertEqual(diagnostic["mustard"]["water"], 1)
        self.assertIn("water__count", next(
            row for row in wide if row["scene_object_id"] == "mustard"))

    def test_missing_production_parsed_name_has_no_fallback(self):
        record = dict(self.records[0])
        record.pop("production_parsed_name")
        record["normalized_name_for_counting"] = "must-not-be-used"
        with self.assertRaisesRegex(
                ValueError, "ANALYSIS_REQUIRED_PRODUCTION_PARSED_NAME_MISSING"):
            build_name_distributions([record])

    def test_upright_invalid_and_error_have_separate_denominators(self):
        rows = build_upright_distribution(self.records)
        elevated_plate = next(row for row in rows if row["scene_object_id"] == "plate" and
                              row["visual_condition"] == "elevated_view")
        self.assertEqual(elevated_plate["invalid_count"], 5)
        self.assertEqual(elevated_plate["valid_yes_no_total"], 0)
        low_banana = next(row for row in rows if row["scene_object_id"] == "banana" and
                          row["visual_condition"] == "low_illumination")
        self.assertEqual(low_banana["error_count"], 5)
        self.assertEqual(low_banana["successful_call_total"], 0)

    def test_repeat_statistics_and_flip_eligibility(self):
        rows = build_repeat_reproducibility(self.records, self.config)
        mug_name = next(row for row in rows if row["layout_id"] == 0 and
                        row["scene_object_id"] == "mug" and row["output_type"] == "naming")
        self.assertEqual(mug_name["Modal_Output"], "mug")
        self.assertAlmostEqual(mug_name["Modal_Output_Share"], 3 / 5)
        self.assertEqual(mug_name["Unique_Output_Count"], 2)
        self.assertFalse(mug_name["Exact_All_Repeat_Agreement"])
        self.assertAlmostEqual(mug_name["Pairwise_Agreement_Rate"], 4 / 10)
        self.assertGreater(mug_name["Output_Entropy"], 0.0)

    def test_repeat_uses_production_name_and_upright_category(self):
        records = [dict(record) for record in self.records]
        group = [record for record in records if record["layout_id"] == 0 and
                 record["scene_object_id"] == "plate" and
                 record["visual_condition"] == "baseline"]
        for index, record in enumerate(group):
            record["production_parsed_name"] = "unknown"
            record["normalized_name_for_counting"] = (
                "unanswerable" if index % 2 else "water bottle")
            record["analysis_answer_class"] = "no"
            record["normalized_last_word"] = "yes" if index % 2 else "no"
        rows = build_repeat_reproducibility(records, self.config)
        naming = next(row for row in rows if row["layout_id"] == 0 and
                      row["scene_object_id"] == "plate" and
                      row["output_type"] == "naming")
        upright = next(row for row in rows if row["layout_id"] == 0 and
                       row["scene_object_id"] == "plate" and
                       row["output_type"] == "upright")
        self.assertEqual(naming["Modal_Output"], "unknown")
        self.assertEqual(naming["Unique_Output_Count"], 1)
        self.assertEqual(naming["Pairwise_Agreement_Rate"], 1.0)
        self.assertEqual(upright["Modal_Output"], "no")
        self.assertEqual(upright["Unique_Output_Count"], 1)
        self.assertEqual(upright["Pairwise_Agreement_Rate"], 1.0)

    def test_condition_retention_uses_r0_only(self):
        rows = build_condition_reproducibility(self.records)
        mug_pair = next(row for row in rows if row["record_type"] == "pair" and
                        row["visual_condition"] == "yaw_plus_10" and
                        row["layout_id"] == 1 and row["scene_object_id"] == "mug")
        self.assertEqual(mug_pair["name_transition"], "mug->cup")
        self.assertFalse(mug_pair["name_retained"])
        summary = next(row for row in rows if row["record_type"] == "summary" and
                       row["visual_condition"] == "yaw_plus_10")
        self.assertEqual(summary["comparison_total"], 25)
        invalid_summary = next(row for row in rows if row["record_type"] == "summary" and
                               row["visual_condition"] == "elevated_view")
        self.assertIn("no->invalid", invalid_summary["Invalid_Transition_Counts"])

    def test_condition_and_layout_use_production_parsed_name(self):
        records = [dict(record) for record in self.records]
        for record in records:
            if record["scene_object_id"] == "mug" and int(record["repeat_index"]) == 0:
                record["production_parsed_name"] = "mug"
                record["normalized_name_for_counting"] = (
                    f"normalized-{record['layout_id']}-{record['visual_condition']}")
        condition_rows = build_condition_reproducibility(records)
        pair = next(row for row in condition_rows if row["record_type"] == "pair" and
                    row["visual_condition"] == "yaw_plus_10" and
                    row["layout_id"] == 1 and row["scene_object_id"] == "mug")
        self.assertEqual(pair["name_transition"], "mug->mug")
        self.assertTrue(pair["name_retained"])

        layout_rows = build_layout_reproducibility(records, self.config)
        summary = next(row for row in layout_rows if row["record_type"] == "summary" and
                       row["scene_object_id"] == "mug")
        self.assertEqual(summary["All_Pair_Name_Agreement_Rate"], 100.0)
        self.assertEqual(summary["Unique_Name_Output_Count"], 1)

    def test_layout_reference_and_all_pairs(self):
        rows = build_layout_reproducibility(self.records, self.config)
        mug_rows = [row for row in rows if row["scene_object_id"] == "mug"]
        self.assertEqual(sum(row.get("comparison_scope") == "layout_00_reference"
                             for row in mug_rows), 4)
        self.assertEqual(sum(row.get("comparison_scope") == "all_pairs"
                             for row in mug_rows), 10)
        summary = next(row for row in mug_rows if row["record_type"] == "summary")
        self.assertEqual(summary["layout_count"], 5)

    def test_end_to_end_outputs_have_no_correctness_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = load_config(CONFIG_PATH)
            xy_positions = [(0.25, -0.40), (0.25, 0.0), (0.25, 0.40),
                            (0.65, -0.25), (0.65, 0.25)]
            resolve_runtime_slots(config, {
                object_id: {"position": [xy_positions[index][0], xy_positions[index][1], 0.2],
                            "orientation": [1.0, 0.0, 0.0, 0.0]}
                for index, object_id in enumerate(OBJECT_IDS)
            })
            config_path = root / "config.yaml"
            manifest_path = root / "capture_manifest.jsonl"
            predictions_path = root / "inference_artifacts" / "q4_raw_outputs.jsonl"
            output_dir = root / "analysis"
            dump_yaml_atomic(config_path, config)
            atomic_write_jsonl(manifest_path, [
                {"scene_id": f"scene_{index}", "capture_status": "valid"}
                for index in range(25)
            ])
            atomic_write_jsonl(predictions_path, self.records)
            metrics = analyze(config_path, manifest_path, predictions_path, output_dir)
            self.assertEqual(
                Path(metrics["raw_outputs_path"]), predictions_path.resolve())
            expected_files = {
                "q4_name_output_distribution.csv",
                "q4_name_distribution_wide.csv",
                "q4_upright_output_distribution.csv",
                "q4_repeat_reproducibility.csv",
                "q4_condition_reproducibility.csv",
                "q4_layout_reproducibility.csv",
                "q4_metrics.json",
            }
            self.assertTrue(expected_files.issubset({path.name for path in output_dir.iterdir()}))
            serialized = json.dumps(metrics)
            for forbidden in (
                "Object_Name_Accuracy", "Keep_Upright_Accuracy",
                "Critical_Omission_Rate", "Unnecessary_Constraint_Rate",
                "Semantic_Constraint_Success_Rate",
            ):
                self.assertNotIn(forbidden, serialized)
            self.assertEqual(metrics["actual_call_counts"]["completed_naming_calls"], 225)
            self.assertEqual(metrics["actual_call_counts"]["completed_upright_calls"], 220)
            self.assertEqual(metrics["naming_source_field"], "production_parsed_name")
            self.assertEqual(metrics["upright_source_field"], "analysis_answer_class")
            self.assertEqual(metrics["analysis_output_directory"], str(output_dir.resolve()))
            self.assertTrue(metrics["analysis_complete"])
            self.assertTrue(metrics["data_usable_for_reporting"])
            self.assertEqual(
                set(metrics["generated_output_sha256"]), expected_files - {"q4_metrics.json"})

    def test_analysis_output_directory_does_not_modify_previous_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            previous = root / "analysis"
            output_dir = root / "analysis_v2"
            previous.mkdir()
            sentinel = previous / "q4_metrics.json"
            sentinel.write_text('{"validation_status":"FAIL"}\n', encoding="utf-8")
            before = sentinel.read_bytes()
            config_path = root / "config.yaml"
            manifest_path = root / "capture_manifest.jsonl"
            predictions_path = root / "inference_artifacts" / "q4_raw_outputs.jsonl"
            config = load_config(CONFIG_PATH)
            xy_positions = [(0.25, -0.40), (0.25, 0.0), (0.25, 0.40),
                            (0.65, -0.25), (0.65, 0.25)]
            resolve_runtime_slots(config, {
                object_id: {
                    "position": [xy_positions[index][0], xy_positions[index][1], 0.2],
                    "orientation": [1.0, 0.0, 0.0, 0.0],
                }
                for index, object_id in enumerate(OBJECT_IDS)
            })
            dump_yaml_atomic(config_path, config)
            atomic_write_jsonl(manifest_path, [
                {"scene_id": f"scene_{index}", "capture_status": "valid"}
                for index in range(25)
            ])
            atomic_write_jsonl(predictions_path, self.records)
            analyze(config_path, manifest_path, predictions_path, output_dir)
            self.assertEqual(sentinel.read_bytes(), before)
            self.assertTrue((output_dir / "q4_metrics.json").is_file())

    def test_zero_denominator_is_nan_with_reason(self):
        result = modal_statistics([])
        self.assertTrue(math.isnan(result["Pairwise_Agreement_Rate"]))
        self.assertEqual(result["Denominator_Reason"], "ANALYSIS_DENOMINATOR_ZERO")


if __name__ == "__main__":
    unittest.main()
