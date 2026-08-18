import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
MOVEIT_ROOT = Path(os.environ.get(
    "MOVEIT2_SEMANTIC_CONTRACT_MOVEIT_ROOT", ROOT.parent.parent / "ws_moveit"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from e2a_analyze import (
    _adapter_event_time_ns,
    _affected_execution_window,
    _blackout_eligibility_qc,
    _classify_unintended_contact_episodes,
    _episode_overlaps,
    _identity_binding,
    _place_descend_windows,
    _primary_contact_episodes,
    _quaternion_angle_deg_wxyz,
    _recovery_qc_pass,
    _retry_summary,
    analyze,
)
from e2a_agent_recorder import (
    E2AAgentRecorder,
    _canonical_pair_body,
    _command_identity_bindings,
    _rebind_frozen_identities,
    e2a_object_ttl_class,
)
import e2a_experiment_runner as e2a_runner
from e2a_experiment_runner import (
    _role_env,
    freeze_final_protocol,
    prepare_pilot_run,
    prepare_repeat_run,
    prepare_run,
    run_frozen_schedule,
)
from e2a_protocol import (
    BLACKOUT_ONSETS_SEC,
    active_blackout_index,
    build_trial_config_document,
    generate_q2s1_obstacle_positions,
    load_trial_config,
    minimum_pairwise_center_distance,
    nearest_rank_percentile_ns,
    primary_contact_from_separations,
)
from e2a_shared_state import E2ASharedState
from vla_policy_helpers import parse_cli_task_command


class E2AProtocolTests(unittest.TestCase):
    def test_excluded_pilot_manifest_has_six_balanced_pairs(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = prepare_pilot_run(
                Path(temporary), "pilot_manifest_test", 2026081501)
            pairs = json.loads((
                run / "pair_slot_manifest.json").read_text())
            schedule = json.loads((
                run / "randomization_manifest.json").read_text())
            self.assertEqual(len(pairs["pairs"]), 6)
            self.assertEqual(len(schedule["schedule"]), 12)
            first = schedule["schedule"][::2]
            self.assertEqual(
                sorted(row["condition"] for row in first),
                ["OFF", "OFF", "OFF", "ON", "ON", "ON"])
            self.assertTrue((run / "PILOT_SCHEDULE_FROZEN").is_file())
            self.assertFalse((run / "PROTOCOL_FROZEN").exists())

    def test_repeat_manifest_reuses_three_accepted_pilot_seeds(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pilot = root / "pilot_source"
            pilot.mkdir()
            accepted = []
            for index in range(1, 7):
                accepted.append({
                    "pair_slot_id": f"pilot_{index:03d}",
                    "accepted_scene_seed": 1000 + index,
                    "condition_order": (
                        ["OFF", "ON"] if index <= 3 else ["ON", "OFF"]),
                })
            (pilot / "accepted_seed_manifest.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in accepted))
            repeat = prepare_repeat_run(
                root, "repeat_manifest_test", 2026081501, pilot)
            pairs = json.loads((
                repeat / "pair_slot_manifest.json").read_text())
            schedule = json.loads((
                repeat / "randomization_manifest.json").read_text())
            self.assertEqual(len(pairs["pairs"]), 3)
            self.assertEqual(len(schedule["schedule"]), 6)
            self.assertEqual(pairs["reserve_seeds"], [])
            self.assertEqual(
                [row["scene_seed"] for row in pairs["pairs"]],
                [1001, 1002, 1003])
            self.assertTrue((repeat / "PILOT_SCHEDULE_FROZEN").is_file())

    def test_e2a_ttl_treats_only_non_target_obstacles(self):
        self.assertEqual(e2a_object_ttl_class("banana_3"), "PERMANENT")
        self.assertEqual(e2a_object_ttl_class("plate_1"), "PERMANENT")
        for tag in ("mug_4", "spam_meat_can_5", "mustard_2"):
            self.assertEqual(e2a_object_ttl_class(tag), "SHORT")

        adapter_source = (
            MOVEIT_ROOT / "src/panda_vla_adapter/src/vla_adapter.cpp"
        ).read_text()
        self.assertIn(
            'e2a_experiment_enabled_ && temporal_class == "PERMANENT"',
            adapter_source)

    def test_nearest_rank_timing_percentile_and_strict_budget(self):
        self.assertIsNone(nearest_rank_percentile_ns([], 0.99))
        self.assertEqual(nearest_rank_percentile_ns([7], 0.99), 7)
        self.assertEqual(
            nearest_rank_percentile_ns(list(range(1, 101)), 0.99), 99)
        with self.assertRaises(ValueError):
            nearest_rank_percentile_ns([1], 0.0)
        physics_dt_ns = 100
        self.assertFalse(20 * 5 < physics_dt_ns)
        self.assertTrue(19 * 5 < physics_dt_ns)

    def test_rigid_body_rotation_metric_uses_shortest_quaternion_arc(self):
        self.assertAlmostEqual(
            _quaternion_angle_deg_wxyz(
                [1.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0]),
            0.0)
        self.assertAlmostEqual(
            _quaternion_angle_deg_wxyz(
                [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]),
            180.0)

    @staticmethod
    def _identity_command(uid_offset=0):
        rows = []
        for index, name in enumerate(
                ("banana", "plate", "mug", "spam_meat_can", "mustard"), 1):
            rows.append({
                "tag": f"{name}_{index + uid_offset}",
                "uid": index + uid_offset,
                "bbox_3d": [index, 0.0, 0.1, 0.1, 0.1, 0.1],
            })
        return {
            "command_id": f"cmd-{uid_offset}",
            "task_type": "PICK_AND_PLACE",
            "target": dict(rows[0]),
            "destination": dict(rows[1]),
            "obstacles": [dict(row) for row in rows],
        }

    def test_all_five_runtime_uids_are_required_and_pair_rebound(self):
        frozen = self._identity_command(0)
        current = self._identity_command(10)
        bindings = _command_identity_bindings(current)
        self.assertEqual(set(bindings), {
            "banana", "plate", "mug", "spam_meat_can", "mustard"})
        rebound = _rebind_frozen_identities(frozen, current)
        self.assertEqual(rebound["target"]["uid"], 11)
        self.assertEqual(rebound["destination"]["uid"], 12)
        self.assertEqual(rebound["obstacles"][4]["uid"], 15)
        self.assertEqual(
            _canonical_pair_body(frozen), _canonical_pair_body(rebound))
        self.assertEqual(
            rebound["obstacles"][2]["bbox_3d"],
            frozen["obstacles"][2]["bbox_3d"])

    def test_missing_non_target_uid_fails_closed(self):
        command = self._identity_command(0)
        command["obstacles"] = [
            row for row in command["obstacles"]
            if not row["tag"].startswith("mustard_")]
        with self.assertRaisesRegex(
                ValueError, "E2A_RUNTIME_UID_BINDING_INCOMPLETE:mustard"):
            _command_identity_bindings(command)

    def test_identity_binding_requires_five_unique_runtime_uids(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "identity_binding.json"
            document = {
                "schema_version": "e2a.identity_binding.v2.3",
                "assignments": [
                    {"object_id": name, "runtime_uid": index,
                     "track_label": f"{name}_{index}"}
                    for index, name in enumerate(
                        ("banana", "plate", "mug", "spam_meat_can", "mustard"), 1)
                ],
            }
            from e2a_protocol import canonical_sha256
            document["binding_sha256"] = canonical_sha256(document)
            path.write_text(json.dumps(document), encoding="utf-8")
            self.assertTrue(_identity_binding(path)["valid"])
            document["assignments"][-1]["runtime_uid"] = 1
            body = dict(document)
            body.pop("binding_sha256")
            document["binding_sha256"] = canonical_sha256(body)
            path.write_text(json.dumps(document), encoding="utf-8")
            self.assertFalse(_identity_binding(path)["valid"])

    def test_seeded_q2s1_placement_is_reproducible(self):
        first = generate_q2s1_obstacle_positions(123456)
        second = generate_q2s1_obstacle_positions(123456)
        self.assertEqual(first, second)
        self.assertEqual(len(first[0]), 3)
        self.assertGreaterEqual(minimum_pairwise_center_distance(first[0]), 0.15)
        self.assertTrue(all(-0.15 <= y <= 0.15 for _, y in first[0]))
        scene_source = (ROOT / "vlm_cfg_q2s1.py").read_text()
        self.assertIn("Q2S1_BANANA_POS = (0.3, -0.40)", scene_source)
        self.assertIn("Q2S1_PLATE_POS  = (0.4,  0.50)", scene_source)
        self.assertIn("random.uniform(-0.15, 0.15)", scene_source)

    def test_contact_predicate_is_finite_nonpositive(self):
        self.assertTrue(primary_contact_from_separations([0.1, 0.0]))
        self.assertTrue(primary_contact_from_separations([-0.001]))
        self.assertFalse(primary_contact_from_separations([0.001, float("nan")]))
        self.assertFalse(primary_contact_from_separations([None, "bad"]))

    def test_frozen_spatial_refresh_resumes_after_blackout(self):
        recorder = E2AAgentRecorder.__new__(E2AAgentRecorder)
        recorder._phase = "PRE_CARRY_BARRIER"
        recorder._blackout_refresh_suppressed = False
        recorder._post_blackout_refresh_active = False
        recorder._post_blackout_refresh_event_pending = False
        recorder._blackout_index = 0
        recorder._blackout_state = "ARMED"
        recorder._blackout_event_monotonic_ns = None
        recorder._post_blackout_refresh_index = 0
        recorder._frozen_spatial_refresh = [{
            "tag": "mug_1", "uid": 1, "action": "MOVE"}]
        recorder.config = SimpleNamespace(
            blackout_duration_sec=1.6,
            blackout_onsets_sec=BLACKOUT_ONSETS_SEC,
            recovery_shield_sec=2.0)
        recorder.record = lambda *args, **kwargs: None

        self.assertIsNotNone(recorder.frozen_spatial_refresh())
        recorder.status({"status": "CARRY_MOVE_START"})
        self.assertIsNone(recorder.frozen_spatial_refresh())
        recorder.blackout_effective_start(1, 123, 1_600_000_123)
        self.assertIsNone(recorder.frozen_spatial_refresh())
        recorder.blackout_effective_end(1, 1_600_000_123)
        resumed = recorder.frozen_spatial_refresh()
        self.assertEqual(resumed["obstacles"][0]["tag"], "mug_1")
        self.assertEqual(resumed["obstacles"][0]["action"], "ADD")
        self.assertEqual(
            resumed["obstacles"][0]["source"],
            "e2a_post_blackout_frozen_refresh")

    def test_frozen_spatial_refresh_stays_off_after_terminal_phase(self):
        recorder = E2AAgentRecorder.__new__(E2AAgentRecorder)
        recorder._phase = "TTL_TREATMENT_BARRIER"
        recorder._blackout_refresh_suppressed = False
        recorder._post_blackout_refresh_active = False
        recorder._post_blackout_refresh_event_pending = False
        recorder._frozen_spatial_refresh = [{
            "tag": "mug_1", "uid": 1, "action": "MOVE"}]
        recorder.record = lambda *args, **kwargs: None

        recorder.status({"status": "CARRY_END"})
        self.assertIsNone(recorder.frozen_spatial_refresh())

    def test_config_hash_and_frozen_policy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            document = build_trial_config_document(
                run_id="run", trial_id="trial", pair_slot_id="pair_001",
                condition="OFF", scene_seed=1, output_dir=root,
                shared_memory_name="e2a_test_config", frozen_command_path=None)
            path = root / "config.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            loaded = load_trial_config(path)
            self.assertTrue(loaded.ttl_disabled)
            self.assertEqual(loaded.policy_ttl_sec, 90)
            document["policy_ttl_sec"] = 0
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA256_MISMATCH"):
                load_trial_config(path)

    def test_recurrent_blackout_schedule_uses_half_open_intervals(self):
        self.assertEqual(active_blackout_index(0.0), 1)
        self.assertEqual(active_blackout_index(1.599999999), 1)
        self.assertIsNone(active_blackout_index(1.6))
        self.assertEqual(active_blackout_index(3.6), 2)
        self.assertEqual(active_blackout_index(7.2), 3)
        self.assertIsNone(active_blackout_index(8.8))

    def test_shared_state_seqlock_roundtrip(self):
        name = f"e2a_unit_{os.getpid()}"
        owner = E2ASharedState(name, create=True)
        reader = E2ASharedState(name, create=False)
        try:
            owner.write({"phase": "CARRY", "plan_id": "p1"})
            self.assertEqual(reader.read()["plan_id"], "p1")
        finally:
            reader.close()
            owner.close()
            owner.unlink()

    def test_manifest_has_30_balanced_pairs_and_10_reserves(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = prepare_run(Path(temporary), "e2a_unit", 918273)
            pairs = json.loads((run / "pair_slot_manifest.json").read_text())
            randomization = json.loads(
                (run / "randomization_manifest.json").read_text())
            self.assertEqual(len(pairs["pairs"]), 30)
            self.assertEqual(len(pairs["reserve_seeds"]), 10)
            self.assertEqual(len(pairs["excluded_pilot_seeds"]), 6)
            self.assertEqual(len(randomization["schedule"]), 60)
            assigned = [json.loads(line) for line in (
                run / "accepted_seed_manifest.jsonl").read_text().splitlines()]
            self.assertEqual(len(assigned), 30)
            self.assertTrue(all(
                row["assignment_status"] ==
                "FROZEN_BEFORE_ROBOT_EXECUTION" for row in assigned))
            self.assertTrue(all(
                row["outcome_based_replacement_allowed"] is False
                for row in assigned))
            all_seeds = [row["scene_seed"] for row in pairs["pairs"]]
            all_seeds += [row["scene_seed"] for row in pairs["reserve_seeds"]]
            all_seeds += [
                row["scene_seed"] for row in pairs["excluded_pilot_seeds"]]
            self.assertEqual(len(all_seeds), len(set(all_seeds)))
            contract = json.loads(
                (run / "contract_and_endpoint_spec.json").read_text())
            self.assertFalse(contract["task"]["naming_vlm_used"])
            self.assertEqual(
                contract["task"]["recognized_uid_resolution"],
                "E2A_ISAAC_GT_TO_STABLE_TRACK_PREBIND")
            self.assertEqual(set(contract["task"]["required_uid_objects"]), {
                "banana", "plate", "mug", "spam_meat_can", "mustard"})
            self.assertEqual(
                contract["task"]["uid_pair_contract"],
                "TRIAL_LOCAL_RUNTIME_UID_REBOUND_BY_SCENE_OBJECT_ID")
            for batch in range(5):
                rows = randomization["schedule"][batch * 12:(batch + 1) * 12]
                first = rows[::2]
                self.assertEqual(sum(row["condition"] == "OFF" for row in first), 3)

    def test_runner_restores_verified_component_environments(self):
        config_path = Path("/tmp/e2a_role_env_test.json")
        isaac = _role_env("terminal1", 231, config_path)
        bridge = _role_env("terminal2", 231, config_path)
        agent = _role_env("terminal4", 231, config_path)
        self.assertEqual(isaac["CONDA_DEFAULT_ENV"], "isaacsim_51")
        self.assertIn("/envs/isaacsim_51/bin", isaac["PATH"])
        self.assertEqual(isaac["TERM"], "xterm-256color")
        self.assertNotIn("CONDA_DEFAULT_ENV", bridge)
        self.assertEqual(bridge["ROS_DISTRO"], "humble")
        self.assertEqual(agent["CONDA_DEFAULT_ENV"], "env_isaaclab")
        self.assertIn("/envs/env_isaaclab/bin", agent["PATH"])
        for environment in (isaac, bridge, agent):
            self.assertEqual(environment["ROS_DOMAIN_ID"], "231")
            self.assertEqual(
                environment["MOVEIT2_SEMANTIC_CONTRACT_E2A_CONFIG"], str(config_path))

    def test_source_gates_do_not_launch_legacy_recorder(self):
        runner_source = (ROOT / "e2a_experiment_runner.py").read_text()
        # The file name may appear in SOURCE_FILES for hash protection, but it
        # must never appear as a launched relative command.
        self.assertNotIn('"vlm_panda/experiments_Q2.py"', runner_source)
        self.assertIn("MOVEIT2_SEMANTIC_CONTRACT_E2A_SHOW_MOVEIT", runner_source)
        adapter_source = (
            MOVEIT_ROOT / "src/panda_vla_adapter/src/vla_adapter.cpp"
        ).read_text()
        self.assertIn("e2a_post_blackout_frozen_refresh", adapter_source)
        launch_source = (
            MOVEIT_ROOT / "src/panda_vla_adapter/launch/panda_moveit.launch.py"
        ).read_text()
        self.assertIn("'e2a_experiment_enabled', default_value='false'", launch_source)

    def test_retry_limit_has_e2a_terminal_handshake(self):
        agent_source = (ROOT / "vla_agent.py").read_text(encoding="utf-8")
        recorder_source = (ROOT / "e2a_ros_recorder.py").read_text(
            encoding="utf-8")
        helper_source = (ROOT / "e2a_agent_recorder.py").read_text(
            encoding="utf-8")
        self.assertIn("self._e2a.terminal_failure(", agent_source)
        self.assertIn("E2A_AGENT_TERMINAL_HANDSHAKE", helper_source)
        self.assertIn("consume_agent_terminal", recorder_source)

    def test_isaac_observer_uses_fixed_hand_origin_for_link8(self):
        observer_source = (ROOT / "e2a_isaac_observer.py").read_text()
        simulator_source = (ROOT / "vlm_stereo_sim.py").read_text()
        self.assertIn("_PANDA_HAND_BODY_INDEX = 8", observer_source)
        self.assertIn("_PANDA_HAND_PRIM_PATH", observer_source)
        self.assertIn("panda_hand_joint has zero translation", observer_source)
        self.assertNotIn('find_bodies("panda_link8")', observer_source)
        self.assertIn("if e2a_observer is not None:\n        sim.reset()", simulator_source)
        self.assertIn("e2a_observer.activate_after_reset()", simulator_source)
        self.assertIn("_e2a_activate_contact_reporters_preserve_sleep", simulator_source)
        self.assertIn("spawn.activate_contact_sensors = True", simulator_source)
        self.assertNotIn("CreateSleepThresholdAttr", simulator_source)
        self.assertIn("scene.update(sim_dt_s)", simulator_source)
        self.assertIn('"rigid_body_state.jsonl"', observer_source)
        self.assertIn('"robot_target_positive_control_observed"', observer_source)
        self.assertIn(
            '"/physics/disableContactProcessing"', observer_source)
        self.assertIn("E2A_CONTACT_PROCESSING_ENABLE_FAILED", observer_source)
        self.assertIn(
            "PHYSX_CONTACT_REPORT_CALLBACK_WITH_DIRECT_POLL",
            observer_source)
        self.assertIn('for object_id, rigid in sorted(self._scene.rigid_objects.items())', observer_source)

    def test_ros_recorder_clock_callback_does_not_shadow_node_clock(self):
        recorder_source = (ROOT / "e2a_ros_recorder.py").read_text()
        self.assertIn("def _clock_callback(self, message: Clock)", recorder_source)
        self.assertIn('"/clock", self._clock_callback', recorder_source)
        self.assertNotIn("def _clock(self, message: Clock)", recorder_source)

    def test_affected_execution_window_uses_first_matching_lineage(self):
        rows = [
            {"monotonic_time_ns": 10, "payload": {
                "event": "AFFECTED_CARRY_EXECUTION_START",
                "execution_index": 7}},
            {"monotonic_time_ns": 20, "payload": {
                "event": "AFFECTED_CARRY_EXECUTION_END",
                "execution_index": 8}},
            {"monotonic_time_ns": 30, "payload": {
                "event": "AFFECTED_CARRY_EXECUTION_END",
                "execution_index": 7}},
        ]
        self.assertEqual(_affected_execution_window(rows), (10, 30, 7))

    def test_retry_summary_keeps_first_execution_and_reports_recovery(self):
        adapter = [
            {"payload": {"event": "AFFECTED_CARRY_EXECUTION_START",
                         "execution_index": 1}},
            {"payload": {"event": "AFFECTED_CARRY_EXECUTION_END",
                         "execution_index": 1, "monitor_stop": True}},
            {"payload": {"event": "APPROACH_RECOVERY_TRIGGERED",
                         "blocked_step": "Place Approach (Direct Move to Dest)"}},
        ]
        status = [{"payload": {"status": "CARRY_RETRY"}}]
        agent = [{"event": "RETRY_COMMAND_VALIDATED"}]
        result = _retry_summary(adapter, status, agent, "SUCCESS")
        self.assertEqual(result["Affected_Execution_Attempt_Count"], 1)
        self.assertTrue(
            result["Monitor_Stop_During_First_Affected_Execution"])
        self.assertFalse(result["Target_Approach_Recovery_Triggered"])
        self.assertTrue(result["Place_Approach_Recovery_Triggered"])
        self.assertTrue(result["Carry_Retry_Triggered"])
        self.assertEqual(result["Carry_Retry_Count"], 1)
        self.assertEqual(result["Retry_Command_Validated_Count"], 1)
        self.assertEqual(
            result["Retry_Type"], "PLACE_APPROACH_RECOVERY+CARRY_RETRY")
        self.assertTrue(result["Retry_Succeeded"])

    def test_target_approach_recovery_is_observable_in_analysis(self):
        result = _retry_summary([{"payload": {
            "event": "APPROACH_RECOVERY_TRIGGERED",
            "blocked_step": "Approach"}}], [], [], "ABORTED")
        self.assertTrue(result["Target_Approach_Recovery_Triggered"])
        self.assertEqual(result["Retry_Type"], "TARGET_APPROACH_RECOVERY")
        self.assertFalse(result["Retry_Succeeded"])

    def test_schedule_retains_assigned_seed_after_execution_outcome(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / "PROTOCOL_FROZEN").touch()
            (run / "trials").mkdir()
            (run / "randomization_manifest.json").write_text(json.dumps({
                "schedule": [
                    {"sequence": 1, "pair_slot_id": "pair_001",
                     "condition": "OFF", "scene_seed": 101},
                    {"sequence": 2, "pair_slot_id": "pair_001",
                     "condition": "ON", "scene_seed": 101},
                ]}), encoding="utf-8")
            (run / "pair_slot_manifest.json").write_text(json.dumps({
                "reserve_seeds": [
                    {"reserve_id": "reserve_01", "scene_seed": 202}]
            }), encoding="utf-8")
            (run / "accepted_seed_manifest.jsonl").write_text(json.dumps({
                "pair_slot_id": "pair_001",
                "assigned_scene_seed": 101,
                "accepted_scene_seed": 101,
                "outcome_based_replacement_allowed": False,
            }) + "\n", encoding="utf-8")
            calls = []

            def fake_trial(run_dir, pair_id, condition, domain_id, **kwargs):
                calls.append((condition, kwargs["scene_seed_override"]))
                trial_dir = run_dir / "trials" / (
                    f"{pair_id}_{condition.lower()}")
                trial_dir.mkdir(parents=True)
                (trial_dir / "raw.txt").write_text("preserved")
                return 0

            with patch.object(e2a_runner, "_verify_source_manifest"), \
                    patch.object(e2a_runner, "run_trial", fake_trial):
                self.assertEqual(run_frozen_schedule(run, 229, 1, 2), 0)
            self.assertEqual(calls, [("OFF", 101), ("ON", 101)])
            self.assertTrue((run / "trials/pair_001_off").is_dir())
            self.assertTrue((run / "trials/pair_001_on").is_dir())
            self.assertFalse((run / "seed_replacement_manifest.jsonl").exists())
            accepted = json.loads((
                run / "accepted_seed_manifest.jsonl").read_text().splitlines()[0])
            self.assertEqual(accepted["accepted_scene_seed"], 101)

    def test_schedule_retries_exact_llvm_oom_with_same_seed(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / "PROTOCOL_FROZEN").touch()
            (run / "trials").mkdir()
            (run / "randomization_manifest.json").write_text(json.dumps({
                "schedule": [
                    {"sequence": 1, "pair_slot_id": "pair_001",
                     "condition": "OFF", "scene_seed": 101},
                    {"sequence": 2, "pair_slot_id": "pair_001",
                     "condition": "ON", "scene_seed": 101},
                ]}), encoding="utf-8")
            (run / "pair_slot_manifest.json").write_text(json.dumps({
                "reserve_seeds": []}), encoding="utf-8")
            (run / "accepted_seed_manifest.jsonl").write_text(json.dumps({
                "pair_slot_id": "pair_001",
                "assigned_scene_seed": 101,
                "accepted_scene_seed": 101,
                "outcome_based_replacement_allowed": False,
            }) + "\n", encoding="utf-8")
            calls = []

            def fake_trial(run_dir, pair_id, condition, domain_id, **kwargs):
                calls.append((condition, kwargs["scene_seed_override"]))
                trial_dir = run_dir / "trials" / (
                    f"{pair_id}_{condition.lower()}")
                trial_dir.mkdir(parents=True)
                if len(calls) == 1:
                    (trial_dir / "logs").mkdir()
                    (trial_dir / "logs/isaac.log").write_text(
                        "LLVM ERROR: out of memory\n", encoding="utf-8")
                    raise RuntimeError("Isaac exited")
                return 0

            with patch.object(e2a_runner, "_verify_source_manifest"), \
                    patch.object(e2a_runner, "run_trial", fake_trial), \
                    patch.object(
                        e2a_runner, "_wait_for_oom_stabilization") as stable:
                self.assertEqual(run_frozen_schedule(run, 229, 1, 2), 0)
            self.assertEqual(
                calls, [("OFF", 101), ("OFF", 101), ("ON", 101)])
            stable.assert_called_once()
            self.assertTrue((
                run / "infrastructure_retries/pair_001/"
                "candidate_00_seed_101/off/oom_retry_01/logs/isaac.log"
            ).is_file())
            attempts = [json.loads(line) for line in (
                run / "attempts.jsonl").read_text().splitlines()]
            oom = [row for row in attempts
                   if row["status"] == "INFRASTRUCTURE_LLVM_OOM_RETRY"]
            self.assertEqual(len(oom), 1)
            self.assertFalse(oom[0]["assigned_outcome_counted"])
            accepted = json.loads((
                run / "accepted_seed_manifest.jsonl").read_text().splitlines()[0])
            self.assertEqual(accepted["accepted_scene_seed"], 101)

    def test_schedule_retries_preterminal_moveit_sigsegv_with_same_seed(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / "PROTOCOL_FROZEN").touch()
            (run / "trials").mkdir()
            (run / "randomization_manifest.json").write_text(json.dumps({
                "schedule": [
                    {"sequence": 1, "pair_slot_id": "pair_001",
                     "condition": "OFF", "scene_seed": 101},
                    {"sequence": 2, "pair_slot_id": "pair_001",
                     "condition": "ON", "scene_seed": 101},
                ]}), encoding="utf-8")
            (run / "accepted_seed_manifest.jsonl").write_text(json.dumps({
                "pair_slot_id": "pair_001",
                "assigned_scene_seed": 101,
                "accepted_scene_seed": 101,
                "outcome_based_replacement_allowed": False,
            }) + "\n", encoding="utf-8")
            calls = []

            def fake_trial(run_dir, pair_id, condition, domain_id, **kwargs):
                calls.append((condition, kwargs["scene_seed_override"]))
                trial_dir = run_dir / "trials" / (
                    f"{pair_id}_{condition.lower()}")
                trial_dir.mkdir(parents=True)
                if len(calls) == 1:
                    (trial_dir / "logs").mkdir()
                    (trial_dir / "logs/moveit.log").write_text(
                        "process has died [pid 1, exit code -11]\n",
                        encoding="utf-8")
                    (trial_dir / "execution_status.jsonl").write_text(
                        json.dumps({"payload": {
                            "status": "CARRY_MOVE_START"}}) + "\n",
                        encoding="utf-8")
                    raise TimeoutError("observer was not finalized")
                return 0

            with patch.object(e2a_runner, "_verify_source_manifest"), \
                    patch.object(e2a_runner, "run_trial", fake_trial), \
                    patch.object(e2a_runner.time, "sleep") as pause:
                self.assertEqual(run_frozen_schedule(run, 229, 1, 2), 0)
            self.assertEqual(
                calls, [("OFF", 101), ("OFF", 101), ("ON", 101)])
            pause.assert_called_once_with(3.0)
            self.assertTrue((
                run / "infrastructure_retries/pair_001/"
                "candidate_00_seed_101/off/"
                "moveit_sigsegv_retry_01/logs/moveit.log"
            ).is_file())
            attempts = [json.loads(line) for line in (
                run / "attempts.jsonl").read_text().splitlines()]
            retries = [row for row in attempts if row["status"] ==
                       "INFRASTRUCTURE_MOVEIT_SIGSEGV_RETRY"]
            self.assertEqual(len(retries), 1)
            self.assertFalse(retries[0]["assigned_outcome_counted"])
            self.assertFalse(retries[0]["replacement_seed_used"])

    def test_schedule_retries_preterminal_moveit_stall_with_same_seed(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            (run / "PROTOCOL_FROZEN").touch()
            (run / "trials").mkdir()
            (run / "randomization_manifest.json").write_text(json.dumps({
                "schedule": [
                    {"sequence": 1, "pair_slot_id": "pair_001",
                     "condition": "OFF", "scene_seed": 101},
                    {"sequence": 2, "pair_slot_id": "pair_001",
                     "condition": "ON", "scene_seed": 101},
                ]}), encoding="utf-8")
            (run / "accepted_seed_manifest.jsonl").write_text(json.dumps({
                "pair_slot_id": "pair_001",
                "assigned_scene_seed": 101,
                "accepted_scene_seed": 101,
                "outcome_based_replacement_allowed": False,
            }) + "\n", encoding="utf-8")
            calls = []

            def fake_trial(run_dir, pair_id, condition, domain_id, **kwargs):
                calls.append((condition, kwargs["scene_seed_override"]))
                trial_dir = run_dir / "trials" / (
                    f"{pair_id}_{condition.lower()}")
                trial_dir.mkdir(parents=True)
                if len(calls) == 1:
                    (trial_dir / "logs").mkdir()
                    (trial_dir / "logs/moveit.log").write_text(
                        "Carry Only Place Approach Endpoint Stabilization (OMPL)\n"
                        "Calling Planner 'OMPL'\nStack trace\n",
                        encoding="utf-8")
                    (trial_dir / "execution_status.jsonl").write_text(
                        json.dumps({"payload": {
                            "status": "CARRY_MOVE_START"}}) + "\n" +
                        json.dumps({"payload": {
                            "status": "RECORDER_TIMEOUT"}}) + "\n",
                        encoding="utf-8")
                    raise TimeoutError("observer was not finalized")
                return 0

            with patch.object(e2a_runner, "_verify_source_manifest"), \
                    patch.object(e2a_runner, "run_trial", fake_trial), \
                    patch.object(e2a_runner.time, "sleep") as pause:
                self.assertEqual(run_frozen_schedule(run, 229, 1, 2), 0)
            self.assertEqual(
                calls, [("OFF", 101), ("OFF", 101), ("ON", 101)])
            pause.assert_called_once_with(3.0)
            self.assertTrue((
                run / "infrastructure_retries/pair_001/"
                "candidate_00_seed_101/off/"
                "moveit_stall_retry_01/logs/moveit.log"
            ).is_file())
            attempts = [json.loads(line) for line in (
                run / "attempts.jsonl").read_text().splitlines()]
            retries = [row for row in attempts if row["status"] ==
                       "INFRASTRUCTURE_MOVEIT_STALL_RETRY"]
            self.assertEqual(len(retries), 1)
            self.assertFalse(retries[0]["assigned_outcome_counted"])
            self.assertFalse(retries[0]["replacement_seed_used"])

    def test_final_freeze_requires_pilot_recovery_and_clock_gates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            final = root / "final"
            pilot = root / "pilot"
            repeat = root / "repeat"
            for directory, pairs in ((final, 30), (pilot, 6), (repeat, 3)):
                directory.mkdir()
                (directory / "contract_and_endpoint_spec.json").write_text(
                    json.dumps({"analysis": {"scheduled_pairs": pairs}}),
                    encoding="utf-8")
                (directory / "source_manifest.json").write_text(
                    json.dumps({"sha256": {"source": "same"}}),
                    encoding="utf-8")
            (final / "accepted_seed_manifest.jsonl").write_text(
                "{}\n", encoding="utf-8")

            def write_summary(directory, pairs, *, recovery=True):
                trials = pairs * 2
                (directory / "analysis_summary_v2_5.json").write_text(
                    json.dumps({
                        "scheduled_pairs": pairs,
                        "observed_trials": trials,
                        "complete_pairs": pairs,
                        "full_three_blackout_exposure_trials": trials,
                        "clock_crosswalk_complete_trials": trials,
                        "recovery_chain_complete_trials": (
                            trials if recovery else trials - 1),
                        "recovery_before_next_blackout_trials": trials,
                        "final_run_complete": True,
                    }), encoding="utf-8")

            write_summary(pilot, 6, recovery=False)
            write_summary(repeat, 3)
            with self.assertRaisesRegex(
                    RuntimeError, "E2A_PROTOCOL_FREEZE_GATE_FAILED"):
                freeze_final_protocol(final, pilot, repeat)
            self.assertFalse((final / "PROTOCOL_FROZEN").exists())
            write_summary(pilot, 6, recovery=True)
            freeze = freeze_final_protocol(final, pilot, repeat)
            self.assertTrue(freeze.is_file())

    def test_adapter_event_time_prefers_cpp_steady_timestamp(self):
        self.assertEqual(_adapter_event_time_ns({
            "monotonic_time_ns": 10,
            "payload": {"steady_time_ns": 9},
        }), 9)

    def test_blackout_qc_preserves_pre_carry_terminal_outcomes(self):
        self.assertTrue(_blackout_eligibility_qc(
            True, "SUCCESS", 3, 3, 3, True))
        self.assertFalse(_blackout_eligibility_qc(
            True, "SUCCESS", 0, 0, 0, True))
        self.assertTrue(_blackout_eligibility_qc(
            False, "ABORTED", 0, 0, 0, None))
        self.assertFalse(_blackout_eligibility_qc(
            False, "ABORTED", 1, 1, 1, True))

    def test_recovery_qc_requires_b1_b2_only_after_carry_start(self):
        rows = [
            {"recovery_required": True, "recovery_qc_pass": True},
            {"recovery_required": True, "recovery_qc_pass": True},
            {"recovery_required": False, "recovery_qc_pass": False},
        ]
        self.assertTrue(_recovery_qc_pass(True, rows))
        self.assertIsNone(_recovery_qc_pass(False, rows))
        rows[1]["recovery_qc_pass"] = False
        self.assertFalse(_recovery_qc_pass(True, rows))

    def test_destination_contacts_are_intended_only_after_place_start(self):
        episodes = [
            {"pair_class": "TARGET_DESTINATION", "start_monotonic_ns": 9},
            {"pair_class": "TARGET_DESTINATION", "start_monotonic_ns": 10},
            {"pair_class": "TARGET_OBSTACLE", "start_monotonic_ns": 11},
            {"pair_class": "TARGET_DESTINATION", "start_monotonic_ns": 21},
            {"pair_class": "ROBOT_DESTINATION", "start_monotonic_ns": 9},
            {"pair_class": "ROBOT_DESTINATION", "start_monotonic_ns": 10},
            {"pair_class": "ROBOT_DESTINATION", "start_monotonic_ns": 21},
        ]
        unintended, intended, valid = _classify_unintended_contact_episodes(
            episodes, [(10, 20)], True, True, "SUCCESS")
        self.assertTrue(valid)
        self.assertEqual([row["start_monotonic_ns"] for row in intended], [10, 10])
        self.assertEqual(
            [row["start_monotonic_ns"] for row in unintended], [9, 11, 21, 9, 21])
        unintended, intended, valid = _classify_unintended_contact_episodes(
            episodes, [], False, False, "SUCCESS")
        self.assertFalse(valid)
        self.assertEqual(len(intended), 0)
        self.assertEqual(len(unintended), 7)

    def test_place_descend_windows_cover_normal_and_retry_attempts(self):
        rows = [
            {"payload": {"event": "PLACE_DESCEND_EXECUTION_START",
                         "steady_time_ns": 10}},
            {"payload": {"event": "PLACE_DESCEND_EXECUTION_END",
                         "steady_time_ns": 20, "success": False}},
            {"payload": {"event": "PLACE_DESCEND_EXECUTION_START",
                         "steady_time_ns": 30}},
            {"payload": {"event": "PLACE_DESCEND_EXECUTION_END",
                         "steady_time_ns": 40, "success": True}},
            {"payload": {"event": "TARGET_DETACH_COMPLETE",
                         "steady_time_ns": 50}},
        ]
        windows, start, detach, valid = _place_descend_windows(rows)
        self.assertEqual(windows, [(10, 20), (30, 50)])
        self.assertTrue(start)
        self.assertTrue(detach)
        self.assertTrue(valid)

    def test_place_descend_window_fails_closed_without_detach(self):
        rows = [
            {"payload": {"event": "PLACE_DESCEND_EXECUTION_START",
                         "steady_time_ns": 10}},
            {"payload": {"event": "PLACE_DESCEND_EXECUTION_END",
                         "steady_time_ns": 20, "success": True}},
        ]
        windows, start, detach, valid = _place_descend_windows(rows)
        self.assertEqual(windows, [])
        self.assertTrue(start)
        self.assertFalse(detach)
        self.assertFalse(valid)

    def test_final_schedule_refuses_unfrozen_protocol(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(
                    RuntimeError, "REQUIRES_PROTOCOL_FROZEN"):
                run_frozen_schedule(Path(temporary), 229, 1, 1)

    def test_runner_command_is_exact_pick_and_place(self):
        self.assertEqual(
            parse_cli_task_command("banana 놔 plate"),
            ("PICK_AND_PLACE", "banana", "plate"))
        with self.assertRaises(ValueError):
            parse_cli_task_command("banana 잡아 plate")
        runner_source = (ROOT / "e2a_experiment_runner.py").read_text()
        self.assertIn('agent.send("banana 놔 plate")', runner_source)
        self.assertIn("setup_conda_env.sh", runner_source)
        self.assertIn("pre_stop_command", runner_source)
        self.assertIn("pkill -INT -P", runner_source)
        self.assertIn(
            '"E2A_PREBOUND_TARGET_DESTINATION_READY", 180.0',
            runner_source)
        self.assertIn(
            "additional_processes=(sim, bridge, moveit, recorder)",
            runner_source)

    def test_e2a_excludes_vlm_from_identity_and_policy_only_when_gated(self):
        source = (ROOT / "vla_agent.py").read_text()
        self.assertIn("def _e2a_prebind_scene_identities", source)
        self.assertIn('policy_mode = "e2a_frozen"', source)
        self.assertIn("set() if self._e2a is not None", source)
        self.assertNotIn("_e2a_bound_uids", source)
        self.assertIn(
            "unbound live tracks remain collision obstacles", source)

    def test_contact_episode_overlap_includes_preexisting_active_contact(self):
        rows = [
            {"callback_monotonic_ns": 10, "event": "FOUND",
             "collider0": "/Robot/link", "collider1": "/Mug/body",
             "pair_class": "ROBOT_OBSTACLE",
             "primary_nonpositive_contact": True},
            {"callback_monotonic_ns": 40, "event": "LOST",
             "collider0": "/Robot/link", "collider1": "/Mug/body",
             "pair_class": "ROBOT_OBSTACLE",
             "primary_nonpositive_contact": False},
        ]
        episodes = _primary_contact_episodes(rows, 50)
        self.assertEqual(len(episodes), 1)
        self.assertTrue(_episode_overlaps(episodes[0], 20, 30))
        self.assertFalse(20 <= episodes[0]["start_monotonic_ns"] <= 30)

    def test_adapter_contains_exact_place_contact_window_markers(self):
        source = (
            MOVEIT_ROOT / "src/panda_vla_adapter/src/vla_adapter.cpp"
        ).read_text()
        start = source.index(
            'publishE2aEvent("PLACE_DESCEND_EXECUTION_START")')
        execute = source.index(
            "const bool descend_ok = executeContactCartesian", start)
        detach = source.index(
            'publishE2aEvent("TARGET_DETACH_COMPLETE")', execute)
        self.assertLess(start, execute)
        self.assertLess(execute, detach)
        self.assertEqual(
            source.count(
                'publishE2aEvent("PLACE_DESCEND_EXECUTION_START")'), 2)
        self.assertEqual(
            source.count(
                'publishE2aEvent("PLACE_DESCEND_EXECUTION_END", {'), 2)
        self.assertEqual(
            source.count('publishE2aEvent("TARGET_DETACH_COMPLETE")'), 2)
        self.assertIn(
            'publishE2aEvent("APPROACH_RECOVERY_TRIGGERED"', source)
        self.assertIn(
            'publishE2aEvent("APPROACH_RECOVERY_RESULT"', source)
        self.assertIn("carry_retry_obstacle_snapshots_ =", source)
        self.assertIn(
            'trusted_snapshot_source = "preserved_initial_task"', source)
        self.assertIn(
            "carry_retry_obstacle_snapshots_.clear();", source)


if __name__ == "__main__":
    unittest.main()
