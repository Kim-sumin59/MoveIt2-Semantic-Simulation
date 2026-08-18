# Third-party asset notices

## YCB Object and Model Set

The following evaluated USD assets are derived from the Yale-CMU-Berkeley
(YCB) Object and Model Set: `banana.usd`, `blue_cup.usd`, `mug.usd`,
`mustard_bottle.usd`, `red_plate.usd`, `spam_meat_can.usd`, and
`wood_block.usd`. The source dataset is licensed under Creative Commons
Attribution 4.0 International (CC BY 4.0). This repository retains this
attribution and links to the license and source registry. Conversion to USD
and experiment-specific scene configuration were performed for MoveIt2 Semantic Contract; the
YCB authors and providers do not endorse this work.

- Source registry: https://registry.opendata.aws/ycb-benchmarks/
- License: https://creativecommons.org/licenses/by/4.0/

## Assets not cleared for public redistribution

The NVIDIA/Franka payloads and the evaluated `plate.usd` are **not included**
in this public repository. The active Q1/Q3 robot scene is
`assets/franka/World1.usd`, which references NVIDIA/Franka/Robotiq payloads.
The file named `plate.usd` is a locally repackaged NVIDIA Isaac
`beaker_500ml` mesh, scaled by the experiment configuration. These assets are
governed by their respective source terms and are withheld pending an explicit
redistribution grant.

`ASSET_ACQUISITION.md` records the exact expected paths and SHA-256 values for
an authorized local installation. It does not authorize redistribution or
substitution of an asset with a different checksum.
