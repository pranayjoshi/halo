# Muse Glimmer chat template

`muse-glimmer-reasoning-effort.jinja` is copied unchanged (sha256
`d3b1ddb2ded615b720b6d853099747af76e6a141a5f5797856b905bb0e51bc56`) from Halo,
`jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja` at Halo's `competition` branch, base commit
`2edfc96f20515d17341b90bbee25ac3186076df2`. The judges' checkout has no `third_party/`, so the eval ships its own copy.

Provenance: it is the chat template of the release `meta-models/Muse-Glimmer-30B` at revision
`1297fd7dfeac4598948a5d15886968435c81c2b7` (model licence Apache-2.0), with the two changes Halo made and states in the
file's own header: no render-day date, and a `reasoning_effort` variable that sets the line
`Reasoning strength: <level>.`. Halo's recipes train with this file, so the eval renders with it too, not with the
Hub's copy (which writes the current date into the system block).

Licence: Apache-2.0 for the Hub template; the copy comes from Halo, whose files are under the Halo License
(Apache-2.0 plus Supplemental Terms, `third_party/halo/LICENSE`). The public fork is a fork of Halo and keeps Halo's
`LICENSE` at its root, which is the copy of the Halo License the Supplemental Terms ask to travel with it.

`tests/eval/test_glimmer.py` checks the hash above and, where `third_party/halo` exists, that this copy equals
Halo's file.
