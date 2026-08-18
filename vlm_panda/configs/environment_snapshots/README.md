# Environment snapshot evidence

`convey_env_bootstrap_test_20260815/` contains sanitized reference evidence
captured from the five evaluated terminal roles. It is not a portable
configuration and must not be copied into a new machine's shell environment.

The directory name and the placeholders in its JSON records are retained exactly
as historical identifiers.

Machine-specific user paths and secret-like environment values were removed or
replaced during publication staging. Container-internal `/root/ws_moveit/...`
paths remain historical evidence of the evaluated container layout; they are
not host checkout requirements.

For a new machine, copy `MoveIt2-Semantic-Contract/.moveit2_semantic_contract.env.example` to
`MoveIt2-Semantic-Contract/.moveit2_semantic_contract.env`, set the local dependency roots, and source
`MoveIt2-Semantic-Contract/setup_moveit2_semantic_contract.bash`. The evaluated versions and immutable
revisions are listed in `MoveIt2-Semantic-Artifact/environment/DEPENDENCY_LOCK.md`.

The public repositories intentionally do not include the laboratory-only
environment capture utilities. Reproductions should record their own ROS
domain/RMW settings, Python and native-library versions, GPU driver, container
image digest, and source hashes next to the new run artifact.
