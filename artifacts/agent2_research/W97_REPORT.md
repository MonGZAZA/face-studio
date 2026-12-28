# W97 report: external photometric-transfer asset audit

## Result

The L4 inventory confirmed the W3 photometric cache is available on the Drive bridge, not in the workspace artifact folder. It contains RDF-232 `tr_features` with shape 232×468×18 and locked RDF-11 `va_features` with shape 11×468×18. W3 OOF and locked prediction caches are also staged there.

The staged external benchmark tree contains only the 13-subject RealDenseFace-Ava256 validation slice: 18,635 RGB observations and fitted FLAME registrations. The registrations contain no triangle faces and are not independent physical scans. The workspace has no matching external W3 feature cache or aligned baseline-prediction bundle. Other local metadata (CAFCA mini and 3dMDLab synthetic preflights) does not provide a remote five-view external surface/prediction bundle.

The first inventory implementation looked only for the workspace copy of the W3 feature cache and incorrectly reported it absent. Retry `20261228_212922_agent2_w97_photometric_external_asset_audit_retry1` inspected the authorized 3.58 MB Drive cache and corrected that field. No images, scan bytes, or model weights were read or transferred.

## Decision

External zero-shot photometric transfer is not presently scoreable under the exact continuous-surface protocol. Keep external targets out of fitting and do not substitute the RealDenseFace fitted-vertex point set for triangle-surface RMS. W98 therefore tests the feature-matching claim on RDF-232 OOF only.

## Evidence

- [`W97_PROTOCOL.md`](W97_PROTOCOL.md)
- [`agent2_w97_photometric_external_asset_audit_result.json`](../agent2_colab_explorer/agent2_w97_photometric_external_asset_audit_result.json)
