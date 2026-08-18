import sys
import unittest
import copy
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path


MODULE_DIR = Path(__file__).resolve().parents[1]
MOVEIT_ROOT = Path(os.environ.get(
    "MOVEIT2_SEMANTIC_CONTRACT_MOVEIT_ROOT", MODULE_DIR.parent.parent / "ws_moveit"))
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from vla_policy_helpers import (  # noqa: E402
    MAX_JSON_NESTING_DEPTH,
    MAX_JSON_PAYLOAD_BYTES,
    MAX_SPATIAL_OBSTACLE_COUNT,
    validate_command_payload,
    validate_json_payload_bounds,
    validate_spatial_payload,
    parse_cli_bare_object_move_command,
    parse_cli_task_command,
    parse_cli_coordinate_command,
    parse_manual_collision_observation,
    parse_production_fragility,
    reduced_retry_speed_scaling,
    validate_safety_margin_m,
    build_virtual_wall_remove_obstacles,
    virtual_wall_collision_id,
    parse_whole_robot_distance_event,
    resolve_runtime_path,
)


class CommandParserTest(unittest.TestCase):
    def test_exact_actions_and_compound_aliases(self):
        self.assertEqual(parse_cli_task_command("pick mug"), ("PICK", "mug", None))
        expected = ("PICK_AND_PLACE", "mug", "plate")
        self.assertEqual(parse_cli_task_command("pick-and-place mug plate"), expected)
        self.assertEqual(parse_cli_task_command("pick_and_place mug plate"), expected)
        self.assertEqual(parse_cli_task_command("mug 놔 plate"), expected)
        self.assertEqual(parse_cli_task_command("  pick mug  "), ("PICK", "mug", None))
        self.assertEqual(
            parse_cli_task_command("move_to mug"), ("MOVE_TO", "mug", None))
        self.assertEqual(
            parse_cli_task_command("move mug"), ("MOVE_TO", "mug", None))

    def test_bare_object_name_move_requires_a_visible_exact_or_base_label(self):
        labels = ["mug_2", "plate_1"]
        self.assertEqual(
            parse_cli_bare_object_move_command("mug", labels), "mug")
        self.assertEqual(
            parse_cli_bare_object_move_command("mug_2", labels), "mug_2")
        for command in ("mustard", "mug plate", "dance"):
            with self.subTest(command=command):
                with self.assertRaises(ValueError):
                    parse_cli_bare_object_move_command(command, labels)

    def test_malformed_or_unknown_commands_are_rejected(self):
        for command in (
            "place plate",
            "놔 plate",
            "pick-and-place mug",
            "pick_and_place mug",
            "pickled mug",
            "dance mug",
            "pick",
            "move_to mug plate",
        ):
            with self.subTest(command=command):
                with self.assertRaises(ValueError):
                    parse_cli_task_command(command)

    def test_coordinate_commands_require_an_exact_action(self):
        self.assertEqual(
            parse_cli_coordinate_command("0.1 0.2 0.3"),
            ("MOVE_TO", [0.1, 0.2, 0.3]),
        )
        self.assertEqual(
            parse_cli_coordinate_command("pick 0.1 0.2 0.3"),
            ("PICK", [0.1, 0.2, 0.3]),
        )
        for command in ("pickled 0.1 0.2 0.3", "dance 0.1 0.2 0.3"):
            with self.subTest(command=command):
                with self.assertRaises(ValueError):
                    parse_cli_coordinate_command(command)


class CommandSchemaTest(unittest.TestCase):
    @staticmethod
    def command(action="pick", task_type="PICK"):
        return {
            "schema_version": 1,
            "action": action,
            "command_id": "test-command-1",
            "safety_margin_m": 0.2,
            "task_type": task_type,
            "policy_ttl": 90,
            "target": {
                "tag": "mug_1",
                "pose": [0.4, 0.1, 0.2],
                "dynamics": {"speed_limit": 0.5},
                "kinematics": {"keep_upright": True},
            },
            "obstacles": [],
        }

    def test_valid_pick_and_pick_and_place(self):
        validate_command_payload(self.command())
        compound = self.command("pick_and_place", "PICK_AND_PLACE")
        compound["destination"] = {"tag": "plate_1", "pose": [0.5, 0.2, 0.3]}
        validate_command_payload(compound)

    def test_invalid_critical_fields_are_rejected(self):
        cases = []
        missing_target = self.command()
        missing_target.pop("target")
        cases.append(missing_target)
        missing_destination = self.command("pick_and_place", "PICK_AND_PLACE")
        cases.append(missing_destination)
        unsupported_schema = self.command()
        unsupported_schema["schema_version"] = 2
        cases.append(unsupported_schema)
        unknown_action = self.command("dance", "DANCE")
        cases.append(unknown_action)
        standalone_place = self.command("place", "PLACE")
        cases.append(standalone_place)
        for speed in (0.0, -0.1, 1.1, float("nan")):
            invalid_speed = self.command()
            invalid_speed["target"]["dynamics"]["speed_limit"] = speed
            cases.append(invalid_speed)
        for payload in cases:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    validate_command_payload(payload)

    def test_legacy_q2s2b_payload_remains_compatible(self):
        legacy = self.command("carry_only", "CARRY_ONLY")
        legacy.pop("schema_version")
        legacy.pop("action")
        legacy.pop("command_id")
        legacy["destination"] = {"tag": "lid_1", "pose": [0.5, 0.2, 0.3]}
        validate_command_payload(legacy)

    def test_external_skip_monitor_can_only_be_false(self):
        omitted = self.command()
        validate_command_payload(omitted)

        disabled = self.command()
        disabled["skip_monitor"] = False
        validate_command_payload(disabled)

        bypass = self.command()
        bypass["skip_monitor"] = True
        with self.assertRaises(ValueError):
            validate_command_payload(bypass)

    def test_current_production_fields_are_known(self):
        payload = self.command("pick_and_place", "PICK_AND_PLACE")
        payload.update({"mode": "Safe-VLA", "policy_mode": "AUTO"})
        payload["target"].update({
            "uid": 4,
            "approach_direction": "TOP_DOWN",
        })
        payload["destination"] = {
            "tag": "plate_1",
            "uid": 2,
            "pose": [0.5, 0.2, 0.3],
            "approach_direction": "TOP_DOWN",
        }
        validate_command_payload(payload)

    def test_unknown_command_fields_are_rejected(self):
        cases = []
        top_level = self.command()
        top_level["unexpected"] = True
        cases.append(top_level)
        target = self.command()
        target["target"]["unexpected"] = True
        cases.append(target)
        dynamics = self.command()
        dynamics["target"]["dynamics"]["unexpected"] = True
        cases.append(dynamics)
        for payload in cases:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    validate_command_payload(payload)

    def test_unrepresentable_policy_ttl_is_rejected(self):
        payload = self.command()
        payload["policy_ttl"] = 1 << 63
        with self.assertRaises(ValueError):
            validate_command_payload(payload)

    def test_spatial_validation_preserves_existing_fallbacks(self):
        obstacles = [
            {
                "tag": "mug_1",
                "uid": 4,
                "action": "ADD",
                "source": "isaac_rgbd_fast_point_tracker",
                "risk": "high",
                "bbox_3d": [0.4, 0.1, 0.2, 0.08, 0.08, 0.12],
                "temporal": {"ttl": "SHORT"},
            },
            {
                "tag": "legacy_fallback",
                "bbox_3d": [0.5, -0.1, 0.2, 0.05, 0.05, 0.05],
            },
            {"tag": "stale_object", "action": "REMOVE"},
        ]
        validate_spatial_payload(obstacles)
        payload = self.command()
        payload["obstacles"] = obstacles
        validate_command_payload(payload)

    def test_malformed_spatial_batch_is_rejected(self):
        malformed = (
            {},
            ["not-an-object"],
            [{"tag": "x", "action": "DELETE"}],
            [{"tag": "x", "bbox_3d": [0.1, 0.2]}],
            [{"tag": "x", "bbox_3d": [0.1, 0.2, 0.1, -0.1, 0.1, 0.1]}],
            [{"tag": "x", "bbox_3d": [0.1, 0.2, 0.1, "bad", 0.1, 0.1]}],
            [{"tag": "x", "action": "REMOVE", "source": 17}],
        )
        for obstacles in malformed:
            with self.subTest(obstacles=obstacles):
                with self.assertRaises(ValueError):
                    validate_spatial_payload(obstacles)

    def test_spatial_unknown_fields_and_count_are_bounded(self):
        unknown = [{
            "tag": "x",
            "bbox_3d": [0.1, 0.2, 0.1, 0.1, 0.1, 0.1],
            "unexpected": True,
        }]
        with self.assertRaises(ValueError):
            validate_spatial_payload(unknown)

        too_many = [
            {
                "tag": f"object_{index}",
                "bbox_3d": [0.1, 0.2, 0.1, 0.1, 0.1, 0.1],
            }
            for index in range(MAX_SPATIAL_OBSTACLE_COUNT + 1)
        ]
        with self.assertRaises(ValueError):
            validate_spatial_payload(too_many)

    def test_json_payload_size_and_depth_are_bounded(self):
        with self.assertRaises(ValueError):
            validate_json_payload_bounds(
                {"value": "x" * MAX_JSON_PAYLOAD_BYTES}, "payload")

        nested = []
        cursor = nested
        for _ in range(MAX_JSON_NESTING_DEPTH):
            child = []
            cursor.append(child)
            cursor = child
        with self.assertRaises(ValueError):
            validate_json_payload_bounds(nested, "payload")


class ConservativeFallbackTest(unittest.TestCase):
    def test_known_material_levels_are_preserved(self):
        self.assertEqual(parse_production_fragility("glass"), "Level 1")
        self.assertEqual(parse_production_fragility("ceramic"), "Level 2")
        self.assertEqual(parse_production_fragility("metal"), "Level 3")
        self.assertEqual(parse_production_fragility("concrete"), "Level 4")

    def test_unknown_material_uses_existing_level_one_policy(self):
        self.assertEqual(parse_production_fragility("UNANSWERABLE"), "Level 1")
        self.assertEqual(parse_production_fragility("plastic"), "Level 1")

    def test_manual_collision_parser_preserves_boolean_output(self):
        self.assertTrue(parse_manual_collision_observation("true"))
        self.assertFalse(parse_manual_collision_observation("false"))
        with self.assertRaises(ValueError):
            parse_manual_collision_observation("not_observed")


class RetrySpeedPropagationTest(unittest.TestCase):
    def test_retry_serialization_does_not_mutate_initial_command(self):
        initial = CommandSchemaTest.command()
        initial["target"]["dynamics"]["speed_limit"] = 1.0
        retry = copy.deepcopy(initial)
        retry["command_id"] = "test-command-retry"
        retry["target"]["dynamics"]["speed_limit"] = reduced_retry_speed_scaling(1.0)
        validate_command_payload(retry)
        serialized = json.loads(json.dumps(retry))
        self.assertEqual(serialized["target"]["dynamics"]["speed_limit"], 0.5)
        self.assertEqual(initial["target"]["dynamics"]["speed_limit"], 1.0)

    def test_invalid_retry_speed_is_rejected(self):
        for speed in (0.0, -0.1, 1.1, float("nan")):
            with self.subTest(speed=speed):
                with self.assertRaises(ValueError):
                    reduced_retry_speed_scaling(speed)


class SafetyMarginTest(unittest.TestCase):
    def test_default_and_override_are_finite_nonnegative_meters(self):
        self.assertEqual(validate_safety_margin_m(0.2), 0.2)
        self.assertEqual(validate_safety_margin_m(0.1), 0.1)
        for value in (-0.1, float("nan"), float("inf"), "0.2"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_safety_margin_m(value)


class VirtualWallLifecycleTest(unittest.TestCase):
    def test_add_remove_ids_match_and_unrelated_objects_are_untouched(self):
        wall_id = virtual_wall_collision_id("LEFT", "mug_1")
        self.assertEqual(wall_id, "virtual_wall_LEFT_mug_1")
        removals = build_virtual_wall_remove_obstacles(
            {wall_id, "ordinary_obstacle", wall_id})
        self.assertEqual(removals, [{"tag": wall_id, "action": "REMOVE"}])

    def test_empty_or_repeated_cleanup_is_idempotent(self):
        self.assertEqual(build_virtual_wall_remove_obstacles(set()), [])
        wall_id = virtual_wall_collision_id("RIGHT", "plate_1")
        first = build_virtual_wall_remove_obstacles({wall_id})
        second = build_virtual_wall_remove_obstacles({wall_id})
        self.assertEqual(first, second)


class WholeRobotDistanceEventTest(unittest.TestCase):
    def test_target_specific_whole_robot_sample_is_selected(self):
        event = {
            "schema_version": 1,
            "metric": "ROBOT_MIN_DISTANCE",
            "distance_scope": "whole_robot_collision_geometry",
            "samples": [
                {
                    "obstacle_tag": "unrelated",
                    "valid": True,
                    "robot_min_distance_m": 0.01,
                    "closest_robot_link": "panda_link3",
                    "in_collision": False,
                },
                {
                    "obstacle_tag": "q1s2_obstacle",
                    "valid": True,
                    "robot_min_distance_m": 0.12,
                    "closest_robot_link": "panda_link5",
                    "in_collision": False,
                },
            ],
        }
        sample = parse_whole_robot_distance_event(event, "q1s2_obstacle")
        self.assertEqual(sample["closest_robot_link"], "panda_link5")
        self.assertEqual(sample["robot_min_distance_m"], 0.12)
        self.assertEqual(sample["metric_scope"],
                         "whole_robot_collision_geometry")

    def test_invalid_or_wrong_scope_sample_is_rejected(self):
        for event in (
            {"metric": "EEF_DISTANCE", "samples": []},
            {
                "metric": "ROBOT_MIN_DISTANCE",
                "distance_scope": "link_origin",
                "samples": [],
            },
            {
                "metric": "ROBOT_MIN_DISTANCE",
                "distance_scope": "whole_robot_collision_geometry",
                "samples": [{
                    "obstacle_tag": "q1s2_obstacle",
                    "valid": True,
                    "robot_min_distance_m": float("nan"),
                    "closest_robot_link": "panda_link5",
                    "in_collision": False,
                }],
            },
        ):
            with self.subTest(event=event):
                with self.assertRaises(ValueError):
                    parse_whole_robot_distance_event(event, "q1s2_obstacle")


class RuntimePathOverrideTest(unittest.TestCase):
    def test_explicit_override_precedes_environment_and_default(self):
        import os
        from unittest.mock import patch

        with patch.dict(os.environ, {"MOVEIT2_SEMANTIC_CONTRACT_TEST_PATH": "/tmp/from-env"}):
            self.assertEqual(
                resolve_runtime_path(
                    "/tmp/from-cli", "MOVEIT2_SEMANTIC_CONTRACT_TEST_PATH", "/tmp/default"),
                Path("/tmp/from-cli"),
            )
            self.assertEqual(
                resolve_runtime_path(
                    None, "MOVEIT2_SEMANTIC_CONTRACT_TEST_PATH", "/tmp/default"),
                Path("/tmp/from-env"),
            )

    def test_missing_required_input_is_not_silently_accepted(self):
        with self.assertRaises(FileNotFoundError):
            resolve_runtime_path(
                "/tmp/moveit2-semantic-contract-path-that-must-not-exist",
                None,
                "/tmp/default",
                must_exist=True,
            )


class RosPluginMetadataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package_dir = MOVEIT_ROOT / "src/panda_vla_adapter"

    def test_direct_cpp_dependencies_are_declared(self):
        cmake = (self.package_dir / "CMakeLists.txt").read_text()
        package_root = ET.parse(self.package_dir / "package.xml").getroot()
        dependencies = {
            node.text for node in package_root
            if node.tag in {"depend", "build_depend", "exec_depend"}
        }
        for dependency in ("moveit_msgs", "shape_msgs", "tf2"):
            with self.subTest(dependency=dependency):
                self.assertIn(f"find_package({dependency} REQUIRED)", cmake)
                self.assertIn(dependency, dependencies)

    def test_lookup_name_is_unique_and_unchanged(self):
        panda_root = ET.parse(self.package_dir / "plugins.xml").getroot()
        panda_names = [node.attrib["name"] for node in panda_root.findall("class")]
        self.assertEqual(panda_names, ["vla_moveit_adapter/VLAPlanningAdapter"])
        self.assertEqual(len(set(panda_names)), 1)


class TouchedFileDeadCodeTest(unittest.TestCase):
    def test_replaced_comment_implementations_are_removed(self):
        cpp = (MOVEIT_ROOT / "src/panda_vla_adapter/src/vla_adapter.cpp").read_text()
        for stale_marker in (
            "// void VLAPlanningAdapter::commandCallback",
            "// bool VLAPlanningAdapter::executePick(",
            "// bool VLAPlanningAdapter::executePickAndPlace(",
        ):
            self.assertNotIn(stale_marker, cpp)

        agent = (MODULE_DIR / "vla_agent.py").read_text()
        self.assertNotIn(
            "# dest_pose, dest_tag, dest_approach_dir = None", agent)
        self.assertNotIn(
            "# if target_pose is not None and isinstance", agent)


if __name__ == "__main__":
    unittest.main()
