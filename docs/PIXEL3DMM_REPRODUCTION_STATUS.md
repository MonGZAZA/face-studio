# Pixel3DMM reproduction status

## Executed locally

The official Pixel3DMM repository, UV checkpoint, and normals checkpoint are
present under `research-data/pixel3dmm`. `research/run_pixel3dmm_prior_smoke.py`
loads the released UV checkpoint and produces the expected `[1, 1, 2, 512,
512]` output for a Face Studio image. `research/run_pixel3dmm_normals_smoke.py`
loads the released normals checkpoint and produces `[1, 1, 3, 512, 512]` on
the same Face Studio-rendered crop. The normals checkpoint SHA-256 is checked
against the upstream published hash by the runner. This is not real-photo
generalization. See `docs/PIXEL3DMM_NORMALS_PILOT.md` for the setup and limits.

The generated UV field was compared with the frozen UVFaceFusion output for
the identical image after converting Pixel3DMM's `[-1, 1]` encoding to
`[0, 1]`:

- mean absolute difference: **0.0092748**
- median absolute difference: **0.0066317**
- p95 absolute difference: **0.0369463**
- flattened correlation: **0.9972058**

This verifies that the dense UV benchmark uses the official Pixel3DMM prior.

## Not claimed as reproduced

The full paper pipeline still requires a licensed FLAME model, official face
preprocessing, camera initialization, and differentiable normal/silhouette
tracking. The official repository requires a FLAME account. Although a local
`research-data/MICA/data/FLAME2020` folder exists, inspection found only the
public masks, landmark embedding, and template helper assets there; it does
not contain `generic_model.pkl`. There is no `FLAME2023/flame2023_no_jaw.pkl`
either. Thus neither FLAME version required by the tracking code is available
locally. Substituting an incomplete model or claiming exact reproduction would
be invalid. Normal-checkpoint inference remains a predictor smoke test only;
it is not the full tracking pipeline and has no ground-truth geometric score.

The attempted direct UV-to-AST-landmark inversion is retained only as an
invalid diagnostic: AST's 468-point topology is not registered to Pixel3DMM's
FLAME UV anchors, so its 39.60-pixel error is excluded from accuracy tables.

Reproduction commands:

```text
python research/run_pixel3dmm_prior_smoke.py
python research/run_pixel3dmm_normals_smoke.py
python research/verify_pixel3dmm_uv_replay.py
python research/score_pixel3dmm_uv_ast_correspondence.py  # diagnostic only
```
