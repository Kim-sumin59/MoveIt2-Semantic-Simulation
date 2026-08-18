import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path


VLM_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLM_DIR))

from q4_runner import (  # noqa: E402
    Q4RunnerError,
    RuntimePaths,
    StageSpec,
    _run_and_tee,
    _selected_stages,
    _validate_run_id,
    build_stage_specs,
    main,
)


class Q4RunnerTest(unittest.TestCase):
    def _runtime_paths(self, root: Path) -> RuntimePaths:
        repository = root / "repo"
        config = repository / "vlm_panda" / "configs" / "q4.yaml"
        config.parent.mkdir(parents=True)
        config.write_text("experiment: {}\n", encoding="utf-8")
        output_root = repository / "q4_data"
        isaac_prefix = root / "isaacsim_51"
        inference_prefix = root / "env_isaaclab"
        isaac_python = isaac_prefix / "bin" / "python"
        inference_python = inference_prefix / "bin" / "python"
        isaac_python.parent.mkdir(parents=True)
        inference_python.parent.mkdir(parents=True)
        isaac_python.touch()
        inference_python.touch()
        nvjitlink = (
            isaac_prefix / "lib" / "python3.11" / "site-packages" / "nvidia" /
            "nvjitlink" / "lib" / "libnvJitLink.so.12"
        )
        nvjitlink.parent.mkdir(parents=True)
        nvjitlink.touch()
        return RuntimePaths(
            repository_root=repository,
            config=config,
            output_root=output_root,
            run_id="q4_full_005",
            run_dir=output_root / "q4_full_005",
            conda_executable=root / "conda",
            isaac_prefix=isaac_prefix,
            inference_prefix=inference_prefix,
            isaac_python=isaac_python,
            inference_python=inference_python,
            nvjitlink_preload=nvjitlink,
        )

    def test_stage_commands_preserve_validated_q4_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            paths = self._runtime_paths(Path(temporary))
            specs = build_stage_specs(paths)
            self.assertEqual(tuple(specs), ("capture", "inference", "analysis"))
            capture = specs["capture"]
            self.assertIn(
                str(paths.repository_root / "vlm_panda/q4_capture_scenes.py"),
                capture.command,
            )
            self.assertIn("--headless", capture.command)
            self.assertIn("--enable_cameras", capture.command)
            self.assertIn("--resume", capture.command)
            self.assertEqual(capture.environment["PYTHONUNBUFFERED"], "1")
            self.assertEqual(
                capture.environment["LD_PRELOAD"], str(paths.nvjitlink_preload)
            )
            inference = specs["inference"]
            self.assertEqual(inference.command[0], str(paths.inference_python))
            self.assertIn("vlm_panda/experiments_Q4.py", inference.command)
            self.assertIn("--resume", inference.command)
            self.assertEqual(inference.environment["VLA_HF_LOCAL_ONLY"], "1")
            self.assertEqual(inference.environment["HF_HUB_OFFLINE"], "1")
            self.assertEqual(inference.environment["TRANSFORMERS_OFFLINE"], "1")
            self.assertEqual(
                inference.environment["Q4_UPRIGHT_PROMPT_PROFILE"], "q4_full_004"
            )
            analysis = specs["analysis"]
            self.assertIn("vlm_panda/analyze_Q4.py", analysis.command)
            self.assertIn(str(paths.run_dir / "config_snapshot.yaml"), analysis.command)
            self.assertIn(
                str(paths.run_dir / "inference_artifacts" / "q4_raw_outputs.jsonl"),
                analysis.command,
            )
            self.assertEqual(capture.log_path.name, "capture.log")
            self.assertEqual(inference.log_path.name, "inference.log")
            self.assertEqual(analysis.log_path.name, "analysis.log")

    def test_runner_does_not_add_ros_or_experiment_schema_commands(self):
        with tempfile.TemporaryDirectory() as temporary:
            specs = build_stage_specs(self._runtime_paths(Path(temporary)))
            flattened = " ".join(
                argument for spec in specs.values() for argument in spec.command
            )
            self.assertNotIn("panda_bridge.py", flattened)
            self.assertNotIn("vla_agent.py", flattened)
            self.assertNotIn("ros2", flattened)
            self.assertNotIn("run_metadata", flattened)

    def test_run_id_and_stage_contract(self):
        self.assertEqual(_validate_run_id("q4_full_005"), "q4_full_005")
        for invalid in ("", "/tmp/run", "../run", "run name"):
            with self.assertRaises(Q4RunnerError):
                _validate_run_id(invalid)
        self.assertEqual(_selected_stages("all"), ("capture", "inference", "analysis"))
        self.assertEqual(_selected_stages("inference"), ("inference",))

    def test_tee_log_contains_only_child_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            log_path = root / "logs" / "stage.log"
            spec = StageSpec(
                name="test",
                command=(sys.executable, "-c", "print('child-output')"),
                environment={},
                log_path=log_path,
            )
            with contextlib.redirect_stdout(io.StringIO()):
                _run_and_tee(spec, root)
            self.assertEqual(log_path.read_text(encoding="utf-8"), "child-output\n")

    def test_dry_run_creates_no_run_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = self._runtime_paths(root)
            repository = paths.repository_root
            (repository / "isaaclab.sh").touch()
            for relative in (
                "vlm_panda/q4_capture_scenes.py",
                "vlm_panda/experiments_Q4.py",
                "vlm_panda/analyze_Q4.py",
            ):
                path = repository / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            paths.conda_executable.touch()
            argv = [
                "--run-id", paths.run_id,
                "--dry-run",
                "--repository-root", str(repository),
                "--config", str(paths.config),
                "--output-root", str(paths.output_root),
                "--conda-executable", str(paths.conda_executable),
                "--isaac-prefix", str(paths.isaac_prefix),
                "--inference-prefix", str(paths.inference_prefix),
            ]
            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = main(argv)
            self.assertEqual(exit_code, 0)
            self.assertFalse(paths.run_dir.exists())

    def test_source_has_no_machine_specific_home_path(self):
        source = (VLM_DIR / "q4_runner.py").read_text(encoding="utf-8")
        self.assertNotIn("/home/csilab", source)


if __name__ == "__main__":
    unittest.main()
