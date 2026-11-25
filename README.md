# MoveIt2 Semantic Contract IsaacLab overlay

This repository contains the MoveIt2 Semantic Contract `vlm_panda` code, configs, tests, and USD
assets. It intentionally does **not** redistribute `isaaclab.sh`, Isaac Sim,
or the upstream Isaac Lab source. Install the compatible upstream runtime and
set `MOVEIT2_SEMANTIC_CONTRACT_ISAACLAB_LAUNCHER` to its `isaaclab.sh`.
Create the required `isaacsim_51` (Terminal 1) and `env_isaaclab` (Terminal 4)
Conda environments using [environment/CONDA_ENVIRONMENTS.md](environment/CONDA_ENVIRONMENTS.md).

## Related repositories

- [MoveIt2-Semantic-Contract](https://github.com/Kim-sumin59/MoveIt2-Semantic-Contract): MoveIt2 planner adapter and launch stack.
- [MoveIt2-Semantic-Artifact](https://github.com/Kim-sumin59/MoveIt2-Semantic-Artifact): frozen evidence, analysis, and reproduction material.

Run the following commands from the `MoveIt2-Semantic-Simulation` checkout to launch the Q3 scenario.

```bash
cd ../MoveIt2-Semantic-Contract
source ./setup_moveit2_semantic_contract.bash
test -f "$MOVEIT2_SEMANTIC_CONTRACT_ISAACLAB_LAUNCHER"

"$MOVEIT2_SEMANTIC_CONTRACT_ISAACLAB_LAUNCHER" -p   "$MOVEIT2_SEMANTIC_CONTRACT_ISAACLAB_ROOT/vlm_panda/vlm_stereo_sim.py"   --enable_cameras --scenario Q3
```

The launcher/runtime and this overlay are separate roots. `q4_runner.py` and
the E2a runner read `MOVEIT2_SEMANTIC_CONTRACT_ISAACLAB_LAUNCHER`, so neither requires a copied
launcher inside this repository. Runtime outputs must be written below
`MOVEIT2_SEMANTIC_CONTRACT_RUNTIME_ROOT`, not into this checkout.
