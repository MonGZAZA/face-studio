# W160 — UVFaceFusion five-view compatibility

## Result

The frozen compatibility gate **passed** on the Colab Pro NVIDIA L4. All ten prespecified RDF-232 development subjects completed inference from exactly five W156-selected RGB photos each. Every output was finite and had valid face indices. All meshes shared the fixed topology **6,986 vertices / 13,632 triangles**. Peak observed GPU memory was **10,810 MiB**; measured pilot runtime was **280.35 seconds** (310.11 seconds through the bridge). This establishes technical five-view compatibility only.

No scan metric was calculated. No scan data, RDF-11, external cohorts, or production files were used. Five-view transfer is not a paper-reported configuration: UVFaceFusion's main published setting uses 16 views, and a five-view result cannot inherit its reported accuracy.

## Frozen assets and code

| Asset | Bytes | SHA-256 | Terms |
|---|---:|---|---|
| UVFaceFusion `fusion_net.pth` | 1,430,579,542 | `8ee865aa105045a30164edca9cf4edd1f1c973659b45de68ccbe9f037ca4288d` | Public author-hosted share; no separate checkpoint license text found |
| VGGT `model.pt` | 5,026,874,952 | `d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0` | Hugging Face card: CC-BY-NC-4.0 |
| Pixel3DMM `uv.ckpt` | 2,246,794,577 | `dff9d73feec47914b704759f57ebffb8c58d2aef550b426013fe31eae21707b8` | Hugging Face card: CC-BY-NC-4.0 |

The inference environment used the Colab base PyTorch `2.14.1+cu130` and an isolated system-site venv. Facer source was pinned at `ddd35c76ff840174b8a5403ad1c1255e37b8782b`; `nvdiffrast 0.4.0` compiled against Colab CUDA and the base PyTorch. `facer`, `kornia`, `nvdiffrast.torch`, `igl`, and Pixel3DMM's model module all imported successfully. An initial inference attempt stopped at a missing `igl` dependency; that was fixed inside the isolated venv, then the unchanged pilot inputs completed 10/10.

The fusion checkpoint was publicly served from the official repository's Tsinghua share and passed exact-size and SHA-256 checks. Since no separate checkpoint terms were found, this work remains noncommercial research; no commercial-use rights are inferred from the UVFaceFusion code's GPL-3.0 license.

## Execution evidence

- Successful pilot bridge job: `20261229_080416_agent2_w160_uvfacefusion_fiveview_pilot_libigl_retry1`, exit 0.
- First import-only failure: `20261229_075844_agent2_w160_uvfacefusion_fiveview_pilot`; all ten failures were `ModuleNotFoundError: igl`. No mesh was produced on that attempt.
- Asset integrity jobs: `20261229_073311_agent2_w160_checkpoint_fetch_verify` and `20261229_073913_agent2_w160_remaining_assets_audit`.
- Successful compact result: [`agent2_w160_uvfacefusion_fiveview_pilot.json`](../agent2_colab_explorer/agent2_w160_uvfacefusion_fiveview_pilot.json). Supporting asset and environment audits are also in `agent2_colab_explorer/`.
- The checkpoints, 50 source photos, per-view maps, and ten meshes stayed on Colab. Only compact JSON reports were collected.

## Next experiment

W161 evaluates all 232 development identities under a separately frozen similarity-registration and symmetric point-to-triangle diagnostic. It uses only the `tr_*` scan arrays and makes no held-out or improvement claim. See [`W161_PROTOCOL.md`](W161_PROTOCOL.md).
