#!/usr/bin/env python3
"""Run the Q4 capture, offline inference, and analysis pipeline."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent
DEFAULT_CONFIG = SCRIPT_DIR / "configs" / "q4_output_reproducibility.yaml"
DEFAULT_OUTPUT_ROOT = Path(os.environ.get(
    "Q4_OUTPUT_ROOT",
    Path(os.environ.get("MOVEIT2_SEMANTIC_CONTRACT_RUNTIME_ROOT", REPOSITORY_ROOT))
    / "q4_data")).expanduser()
DEFAULT_ISAAC_ENV = os.environ.get("MOVEIT2_SEMANTIC_CONTRACT_ISAAC_CONDA_ENV", "isaacsim_51")
DEFAULT_INFERENCE_ENV = os.environ.get("MOVEIT2_SEMANTIC_CONTRACT_AGENT_CONDA_ENV", "env_isaaclab")
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
STAGE_ORDER = ("capture", "inference", "analysis")


class Q4RunnerError(RuntimeError):
    """Raised when the pipeline contract or one of its stages fails."""


@dataclass(frozen=True)
class RuntimePaths:
    repository_root: Path
    config: Path
    output_root: Path
    run_id: str
    run_dir: Path
    conda_executable: Path
    isaac_prefix: Path
    inference_prefix: Path
    isaac_python: Path
    inference_python: Path
    nvjitlink_preload: Path
    isaaclab_launcher: Path | None = None


@dataclass(frozen=True)
class StageSpec:
    name: str
    command: tuple[str, ...]
    environment: Mapping[str, str]
    log_path: Path


def _existing_file(path: Path, description: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise Q4RunnerError(f"{description} not found: {resolved}")
    return resolved


def _validate_run_id(run_id: str) -> str:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise Q4RunnerError(
            "--run-id must contain only letters, numbers, '.', '_' or '-' "
            "and must start with a letter or number"
        )
    return run_id


def _discover_conda_executable(explicit: str | None) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("CONDA_EXE"):
        candidates.append(Path(os.environ["CONDA_EXE"]))
    if os.environ.get("MOVEIT2_SEMANTIC_CONTRACT_CONDA_ROOT"):
        candidates.append(Path(os.environ["MOVEIT2_SEMANTIC_CONTRACT_CONDA_ROOT"]) / "bin" / "conda")
    discovered = shutil.which("conda")
    if discovered:
        candidates.append(Path(discovered))
    candidates.extend([
        Path.home() / "miniconda3" / "bin" / "conda",
        Path.home() / "anaconda3" / "bin" / "conda",
        Path.home() / "miniforge3" / "bin" / "conda",
    ])
    for candidate in candidates:
        if candidate.expanduser().is_file():
            return candidate.expanduser().resolve()
    raise Q4RunnerError(
        "Conda executable was not found; pass --conda-executable explicitly"
    )


def _conda_environment_prefix(
    conda_executable: Path,
    environment_name: str,
    explicit_prefix: str | None,
) -> Path:
    if explicit_prefix:
        prefix = Path(explicit_prefix).expanduser().resolve()
        if not prefix.is_dir():
            raise Q4RunnerError(f"Conda environment prefix not found: {prefix}")
        return prefix

    conventional = conda_executable.parent.parent / "envs" / environment_name
    if conventional.is_dir():
        return conventional.resolve()

    completed = subprocess.run(
        [str(conda_executable), "env", "list", "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise Q4RunnerError(
            f"Unable to query Conda environments: {completed.stderr.strip()}"
        )
    try:
        prefixes = json.loads(completed.stdout)["envs"]
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise Q4RunnerError("Invalid output from 'conda env list --json'") from exc
    matches = [Path(prefix) for prefix in prefixes if Path(prefix).name == environment_name]
    if len(matches) != 1:
        raise Q4RunnerError(
            f"Expected one Conda environment named {environment_name!r}, found {len(matches)}"
        )
    return matches[0].resolve()


def _discover_nvjitlink_preload(isaac_prefix: Path) -> Path:
    matches = sorted({
        path.resolve() for path in isaac_prefix.glob(
            "lib/python*/site-packages/nvidia/nvjitlink/lib/libnvJitLink.so.12"
        )
    })
    if len(matches) != 1:
        raise Q4RunnerError(
            "Expected exactly one libnvJitLink.so.12 in the Isaac Sim Conda "
            f"environment, found {len(matches)} under {isaac_prefix}"
        )
    return matches[0].resolve()


def resolve_runtime_paths(args: argparse.Namespace) -> RuntimePaths:
    repository_root = Path(args.repository_root).expanduser().resolve()
    launcher_value = (
        getattr(args, "isaaclab_launcher", None)
        or os.environ.get("MOVEIT2_SEMANTIC_CONTRACT_ISAACLAB_LAUNCHER")
        or str(repository_root / "isaaclab.sh")
    )
    isaaclab_launcher = _existing_file(
        Path(launcher_value), "external Isaac Lab launcher")
    config = _existing_file(Path(args.config), "Q4 config")
    output_root = Path(args.output_root).expanduser().resolve()
    run_id = _validate_run_id(args.run_id)
    run_dir = output_root / run_id
    try:
        run_dir.relative_to(output_root)
    except ValueError as exc:
        raise Q4RunnerError(f"Run directory escapes output root: {run_dir}") from exc

    conda_executable = _discover_conda_executable(args.conda_executable)
    isaac_prefix = _conda_environment_prefix(
        conda_executable, args.isaac_env, args.isaac_prefix
    )
    inference_prefix = _conda_environment_prefix(
        conda_executable, args.inference_env, args.inference_prefix
    )
    isaac_python = _existing_file(isaac_prefix / "bin" / "python", "Isaac Python")
    inference_python = _existing_file(
        inference_prefix / "bin" / "python", "Inference Python"
    )
    nvjitlink_preload = _discover_nvjitlink_preload(isaac_prefix)
    for relative in (
        "vlm_panda/q4_capture_scenes.py",
        "vlm_panda/experiments_Q4.py",
        "vlm_panda/analyze_Q4.py",
    ):
        _existing_file(repository_root / relative, "Q4 stage script")
    return RuntimePaths(
        repository_root=repository_root,
        config=config,
        output_root=output_root,
        run_id=run_id,
        run_dir=run_dir,
        conda_executable=conda_executable,
        isaac_prefix=isaac_prefix,
        inference_prefix=inference_prefix,
        isaac_python=isaac_python,
        inference_python=inference_python,
        nvjitlink_preload=nvjitlink_preload,
        isaaclab_launcher=isaaclab_launcher,
    )


def _argument_path(path: Path, repository_root: Path) -> str:
    """Use the historical repository-relative spelling whenever possible."""
    try:
        return str(path.resolve().relative_to(repository_root.resolve()))
    except ValueError:
        return str(path.resolve())


def build_stage_specs(paths: RuntimePaths) -> dict[str, StageSpec]:
    config_argument = _argument_path(paths.config, paths.repository_root)
    log_dir = paths.run_dir / "logs"
    capture_environment = {
        "TERM": "xterm-256color",
        "PYTHONUNBUFFERED": "1",
        "LD_PRELOAD": str(paths.nvjitlink_preload),
    }
    offline_environment = {
        "PYTHONUNBUFFERED": "1",
        "VLA_HF_LOCAL_ONLY": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "Q4_UPRIGHT_PROMPT_PROFILE": "q4_full_004",
    }
    return {
        "capture": StageSpec(
            name="capture",
            command=(
                str(paths.conda_executable),
                "run",
                "--no-capture-output",
                "-p",
                str(paths.isaac_prefix),
                str(paths.isaaclab_launcher or paths.repository_root / "isaaclab.sh"),
                "-p",
                str(paths.repository_root / "vlm_panda/q4_capture_scenes.py"),
                "--config",
                config_argument,
                "--output-root",
                str(paths.output_root),
                "--run-id",
                paths.run_id,
                "--headless",
                "--enable_cameras",
                "--resume",
            ),
            environment=capture_environment,
            log_path=log_dir / "capture.log",
        ),
        "inference": StageSpec(
            name="inference",
            command=(
                str(paths.inference_python),
                "vlm_panda/experiments_Q4.py",
                "--config",
                config_argument,
                "--run-dir",
                str(paths.run_dir),
                "--resume",
            ),
            environment=offline_environment,
            log_path=log_dir / "inference.log",
        ),
        "analysis": StageSpec(
            name="analysis",
            command=(
                str(paths.inference_python),
                "vlm_panda/analyze_Q4.py",
                "--config",
                str(paths.run_dir / "config_snapshot.yaml"),
                "--manifest",
                str(paths.run_dir / "capture_manifest.jsonl"),
                "--predictions",
                str(paths.run_dir / "inference_artifacts" / "q4_raw_outputs.jsonl"),
                "--output-dir",
                str(paths.run_dir / "analysis"),
            ),
            environment={},
            log_path=log_dir / "analysis.log",
        ),
    }


def _selected_stages(stage: str) -> tuple[str, ...]:
    return STAGE_ORDER if stage == "all" else (stage,)


def _validate_stage_inputs(stage: str, paths: RuntimePaths) -> None:
    required_by_stage = {
        "inference": (
            paths.run_dir / "config_snapshot.yaml",
            paths.run_dir / "capture_manifest.jsonl",
            paths.run_dir / "run_metadata.json",
            paths.run_dir / "logs" / "capture_validation.json",
        ),
        "analysis": (
            paths.run_dir / "config_snapshot.yaml",
            paths.run_dir / "capture_manifest.jsonl",
            paths.run_dir / "inference_artifacts" / "q4_raw_outputs.jsonl",
        ),
    }
    missing = [str(path) for path in required_by_stage.get(stage, ()) if not path.is_file()]
    if missing:
        raise Q4RunnerError(f"{stage} prerequisites are missing: {missing}")


def _format_stage(spec: StageSpec) -> str:
    environment = " ".join(
        f"{key}={shlex.quote(value)}" for key, value in spec.environment.items()
    )
    command = shlex.join(spec.command)
    return f"{environment} {command}".strip()


def _run_and_tee(spec: StageSpec, repository_root: Path) -> None:
    spec.log_path.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(spec.environment)
    print(f"[Q4 Runner] START stage={spec.name}", flush=True)
    print(f"[Q4 Runner] command={_format_stage(spec)}", flush=True)
    with spec.log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            spec.command,
            cwd=str(repository_root),
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        try:
            with process.stdout:
                for line in process.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log_file.write(line)
                    log_file.flush()
        except KeyboardInterrupt:
            process.send_signal(2)
            process.wait()
            raise
        return_code = process.wait()
    if return_code != 0:
        raise Q4RunnerError(
            f"Q4 stage {spec.name!r} failed with exit code {return_code}; "
            f"see {spec.log_path}"
        )
    print(f"[Q4 Runner] COMPLETE stage={spec.name}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--stage", choices=("all",) + STAGE_ORDER, default="all",
        help="run all three stages or one independently restartable stage",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--repository-root", default=str(REPOSITORY_ROOT))
    parser.add_argument("--isaaclab-launcher")
    parser.add_argument("--isaac-env", default=DEFAULT_ISAAC_ENV)
    parser.add_argument("--inference-env", default=DEFAULT_INFERENCE_ENV)
    parser.add_argument("--conda-executable")
    parser.add_argument("--isaac-prefix")
    parser.add_argument("--inference-prefix")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="validate environments and print commands without creating output",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        paths = resolve_runtime_paths(args)
        specs = build_stage_specs(paths)
        stages = _selected_stages(args.stage)
        if args.dry_run:
            print(f"[Q4 Runner] run_dir={paths.run_dir}")
            for stage in stages:
                print(f"[Q4 Runner] {stage}: {_format_stage(specs[stage])}")
            return 0
        for stage in stages:
            _validate_stage_inputs(stage, paths)
            if stage == "analysis":
                (paths.run_dir / "analysis").mkdir(parents=True, exist_ok=True)
            _run_and_tee(specs[stage], paths.repository_root)
        print(
            f"[Q4 Runner] PIPELINE_COMPLETE stages={','.join(stages)} "
            f"run_dir={paths.run_dir}",
            flush=True,
        )
        return 0
    except Q4RunnerError as exc:
        print(f"[Q4 Runner] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
