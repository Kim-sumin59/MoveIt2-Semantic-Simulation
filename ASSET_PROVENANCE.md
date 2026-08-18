# Asset provenance and publication gate

The evaluated scenes require the USD assets recorded below. `Included` means
the file is part of this public source checkout. `Withheld` means the evaluated
file is deliberately absent: its fingerprint and reconstruction location are
recorded, but the file is not redistributed here.

| Asset | Public status | Detected lineage | SHA-256 |
| --- | --- | --- | --- |
| `banana.usd` | Included | YCB-derived | `6e9d38b4b22e8bf9b9173a39638d4d762f3bc453a35657fdad55d411c0c5860a` |
| `blue_cup.usd` | Included | YCB-derived | `7921e6c6e25ba2ebe5a6293b581ad96f8a59a2394ea6fbccaa4e1536d5c6023d` |
| `mug.usd` | Included | YCB-derived | `a0b59f3bad208eae2ff94552048908aca4560bfb9f1f14910b750d7ae06624fd` |
| `mustard_bottle.usd` | Included | YCB-derived | `181529b71ef495ec14026b831bd32448db99fde90a4be909532f7d749cda73a6` |
| `red_plate.usd` | Included | YCB-derived | `480ff82bcb56a8bf2d1ca3f4da3e49258c770d4d315c6936c8cc3fb13d6f7bba` |
| `spam_meat_can.usd` | Included | YCB-derived | `0f7e0ce92bc72976c74d0063c801b80de86849beba0964d709a9002e2beadc40` |
| `wood_block.usd` | Included | YCB-derived | `421104515a8b9a1c9ba5a68170debad4d48fb32d0d3f9e4cdfbf10b0b4e25309` |
| `plate.usd` | Withheld | Repackaged NVIDIA Isaac `beaker_500ml` mesh; instantiated as the destination tag `plate` with scale `(2.2, 2.2, 0.2)` | `300f6d06351dcc24bce1c60de163994e5316e56554264efb43f4ef09eb1b774f` |
| `franka.usd` | Withheld | Legacy root-level NVIDIA/Franka asset; not used by Q1/Q3 configs | `aa480a0c26cfacedd223259bd82b0825a44f857a27769db8be1d34c3f82c6d0f` |
| `franka/World1.usd` | Withheld | Q1/Q3 Franka scene wrapper; references `SubUSDs/franka.usd` | `96c02b31455d65d874b86e01565ab7325f591e52f7f62fb34e14010eae7e8bd0` |
| `franka/SubUSDs/franka.usd` | Withheld | NVIDIA Isaac 5.1 Franka/Robotiq payload | `76591bcad31d57af43338dadde608fa2ae5f4282dc4af1ae77601273db01b9bc` |
| `franka/.collect.mapping.json` | Included | Source-URL and target-hash map for the 30 Franka bundle files | `84f9b59ad92e84894e610c0a56132346dbbc3e2a4c9c36b8a16530f9c5893728` |

## Review status — 2026-08-18

- The official YCB public-data registry identifies the YCB Object and Model Set
  as CC BY 4.0. The accompanying `THIRD_PARTY_ASSET_NOTICES.md` supplies the
  required attribution and license link for the seven YCB-derived USD files.
- The active Q1/Q3 configuration references `assets/franka/World1.usd`, not
  the root-level `assets/franka.usd`. `World1.usd` references
  `SubUSDs/franka.usd`; the retained `.collect.mapping.json` records official
  Isaac 5.1 source URLs and source/target hashes for all 30 collected files.
- The file named `plate.usd` has default prim `/Root` and internal geometry
  `/Root/beaker_500ml/beaker/mesh`. Its 525 mesh vertices, 884 face counts,
  2,652 face indices, normals, and extent exactly match the NVIDIA Isaac 5.1
  [`beaker_500ml.usd`](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Props/Beaker/beaker_500ml.usd) payload. The evaluated
  layer is not byte-identical (`300f6d06351dcc24bce1c60de163994e5316e56554264efb43f4ef09eb1b774f` versus official
  `ac659bf9ac22a88adec74970f629b2d23d8a050655e19de5b3cb0eaebed05915`) because it is locally repackaged under
  `/Root`; it is therefore NVIDIA-derived, not YCB-derived. The evaluated
  configuration applies scale `(2.2, 2.2, 0.2)` and the task tag `plate`.

**Publication gate:** all NVIDIA/locally sourced Franka payloads and the
locally repackaged `beaker_500ml` layer are withheld. A reproducer must supply
only an authorized local copy that satisfies the exact fingerprints and paths
in `ASSET_ACQUISITION.md`. Do not substitute a different geometry for an
evaluated scene without declaring a new, non-evaluated configuration.

- YCB registry: https://registry.opendata.aws/ycb-benchmarks/
- Isaac Sim 5.1 licensing: https://docs.isaacsim.omniverse.nvidia.com/5.1.0/common/licenses-isaac-sim.html
- NVIDIA Additional Software and Materials License: https://docs.isaacsim.omniverse.nvidia.com/5.0.0/common/license-isaac-sim-additional.html
