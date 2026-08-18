`isaaclab.sh`, Isaac Sim, and the upstream Isaac Lab source are external runtime
dependencies and are not redistributed here. The evaluated Isaac Lab checkout was
commit `3d27fbc1ca1e154cbf01a6fc706f2a76d813998c` of the authors' Isaac Lab source.
Before a release claims fresh integrated-runtime reproduction, the authors must
publish an immutable, publicly cloneable source location for that exact revision or
an equivalent archived source snapshot. The NVIDIA official Isaac Lab upstream does
not contain this evaluated commit.

After obtaining that released source, set
`MOVEIT2_SEMANTIC_CONTRACT_ISAACLAB_LAUNCHER` to its launcher's absolute path.
Create the `isaacsim_51` and `env_isaaclab` Conda environments before running the
simulation or VLA agent. The full installation order and portable environment exports
are in `environment/CONDA_ENVIRONMENTS.md`.
