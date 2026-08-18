# Authorized local asset acquisition

This public repository intentionally excludes the evaluated NVIDIA/Franka
payloads and the locally repackaged `beaker_500ml` file. The experiment code is
unchanged: it resolves assets from `${VLA_ASSET_DIR}`, which defaults to this
repository's `assets/` directory. Set `VLA_ASSET_DIR` to an authorized local
asset directory before launching an Isaac experiment.

## Required evaluated paths

| Path below `${VLA_ASSET_DIR}` | Purpose | Required SHA-256 |
| --- | --- | --- |
| `plate.usd` | Repackaged NVIDIA `beaker_500ml` destination, tagged `plate`; scene scale is `(2.2, 2.2, 0.2)` | `300f6d06351dcc24bce1c60de163994e5316e56554264efb43f4ef09eb1b774f` |
| `franka/World1.usd` | Q1/Q3 Franka scene wrapper | `96c02b31455d65d874b86e01565ab7325f591e52f7f62fb34e14010eae7e8bd0` |
| `franka/SubUSDs/franka.usd` | Franka/Robotiq root payload | `76591bcad31d57af43338dadde608fa2ae5f4282dc4af1ae77601273db01b9bc` |

## Procedure

1. Obtain the assets through a licensed Isaac Sim installation or another
   source that expressly permits your use. This repository grants no asset
   license.
2. For Franka, use `franka/.collect.mapping.json` as the exact 30-file source
   URL and target-hash manifest. Preserve its relative directory layout under
   `${VLA_ASSET_DIR}/franka/`.
3. The NVIDIA Isaac 5.1 source geometry is
   [`Isaac/Props/Beaker/beaker_500ml.usd`](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/Props/Beaker/beaker_500ml.usd)
   with SHA-256 `ac659bf9ac22a88adec74970f629b2d23d8a050655e19de5b3cb0eaebed05915`. Its mesh geometry matches
   the evaluated layer exactly, but its full USD file differs from the locally
   repackaged evaluated `plate.usd`. Use the evaluated `plate.usd` fingerprint
   above for an exact reproduction; do not report the vendor file alone as a
   bit-identical reproduction.
4. Verify each required file before a run:

   ```bash
   export VLA_ASSET_DIR=/absolute/path/to/authorized/assets
   sha256sum "$VLA_ASSET_DIR/plate.usd" \
     "$VLA_ASSET_DIR/franka/World1.usd" \
     "$VLA_ASSET_DIR/franka/SubUSDs/franka.usd"
   ```

   The output must equal the table above. A mismatch defines a different scene
   and must not be reported as a reproduction of the evaluated experiment.
