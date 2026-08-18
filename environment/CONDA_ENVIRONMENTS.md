# Conda environments for integrated reproduction

The environment names are part of the public launch contract, not assumptions about
the reviewer's local machine. Terminal 1 and Terminal 4 use different Python
environments and must not be substituted for one another.

| Role | Conda environment | Portable export | Evaluated Python |
| --- | --- | --- | --- |
| Terminal 1: Isaac Sim | `isaacsim_51` | `conda/isaacsim_51.yml` | 3.11.14 |
| Terminal 4: VLA agent | `env_isaaclab` | `conda/env_isaaclab.yml` | 3.10.19 |

Both exports were derived from the evaluated Linux environments with `conda env
export --no-builds`. They omit the machine-specific Conda `prefix`; the pip sections
include the PyTorch CUDA 12.8 index, and the agent export also includes the matching
PyG wheel index. They target Ubuntu 22.04-class Linux hosts and do not replace the
NVIDIA driver or Isaac Sim installation.

## External runtime

Install NVIDIA Isaac Sim `5.1.0-rc.19+release.26219.9c81211b.gl` under a path
permitted by NVIDIA's license. It is not redistributed by these repositories. The
evaluated Isaac Lab source revision is `3d27fbc1ca1e154cbf01a6fc706f2a76d813998c`.
The authors must publish a cloneable immutable source location or an archived source
snapshot for that revision before claiming fresh integrated-runtime reproduction; the
NVIDIA official Isaac Lab upstream does not contain this exact commit.

The released checkout must expose `IsaacLab/isaaclab.sh` and its Isaac Sim
installation must be discoverable by that launcher. Record a different driver or GPU
with each new run; the evaluated hardware and dependency revisions are listed in
`DEPENDENCY_LOCK.md`.

## Create and initialize Terminal 1

```bash
conda env create --file environment/conda/isaacsim_51.yml
conda activate isaacsim_51
cd /path/to/IsaacLab
./isaaclab.sh -i
python -c 'import torch, torchgen; from isaaclab.app import AppLauncher; print(torch.__version__)'
```

Set the following local values in
`MoveIt2-Semantic-Contract/.moveit2_semantic_contract.env`:

```bash
MOVEIT2_SEMANTIC_CONTRACT_ISAAC_SIM_ROOT=/path/to/IsaacLab/_isaac_sim
MOVEIT2_SEMANTIC_CONTRACT_ISAACLAB_LAUNCHER=/path/to/IsaacLab/isaaclab.sh
MOVEIT2_SEMANTIC_CONTRACT_ISAAC_SETUP_ENV=/path/to/IsaacLab/_isaac_sim/setup_conda_env.sh
MOVEIT2_SEMANTIC_CONTRACT_ISAAC_CONDA_ENV=isaacsim_51
```

`FIVE_TERMINAL_RUNBOOK.md` activates this environment before the Terminal 1 launcher.

## Create and initialize Terminal 4

```bash
conda env create --file environment/conda/env_isaaclab.yml
conda activate env_isaaclab
python -c 'import torch, transformers; print(torch.__version__)'
```

Set `MOVEIT2_SEMANTIC_CONTRACT_AGENT_CONDA_ENV=env_isaaclab`; the bootstrap derives
`MOVEIT2_SEMANTIC_CONTRACT_AGENT_PYTHON` from that environment. The Terminal 4
runbook activates it before starting `vla_agent.py`.

## Boundary

The two exports recreate the evaluated Python package selections. They do not
redistribute NVIDIA binaries, model weights, or private local paths. Frozen paper
results can be reanalyzed without either environment; a new full simulator run also
requires the external Isaac Sim, Isaac Lab, model revisions, Docker image, and ROS
versions recorded in `DEPENDENCY_LOCK.md`.
