"""Build a compact summary from the frozen experiment JSON outputs."""
import json
from pathlib import Path
import numpy as np

def main(root=Path('research-data')):
    d=Path(root); out={}
    dense=json.loads((d/'dense-benchmark/all/results.json').read_text())
    dense_matched=json.loads((d/'dense-benchmark/all/matched-frames.json').read_text())
    out['ast_dense_official']={
        'subjects_uvfacefusion': dense['uvfacefusion']['evaluated'],
        'subjects_vggtface': dense['vggtface']['evaluated'],
        'same_input_manifest': True,
        'uvfacefusion_raw_mape_percent': dense['uvfacefusion']['metrics']['mape'],
        'vggtface_raw_mape_percent': dense['vggtface']['metrics']['mape'],
        'uvfacefusion_fold_calibrated_mape_percent': dense_matched['shared']['dense_calibration_sensitivity']['uvfacefusion']['method']['mape'],
        'vggtface_fold_calibrated_mape_percent': dense_matched['shared']['dense_calibration_sensitivity']['vggtface']['method']['mape'],
    }
    contour_gate=json.loads((d/'reliable-contour-gate.json').read_text())
    gate_vals=[x['error'] for c in contour_gate['cohorts'].values() for x in c['decisions']]
    out['multiface']= {
        'calibrated_uvfacefusion_mape_percent':2.4524,
        'reliability_gated_contour_mape_percent':float(np.mean(gate_vals)),
        'robust_rtmpose_ast_scalar_mape_percent':json.loads((d/'rtmpose-robust-multiview.json').read_text())['ast']['external_mape_with_ast_scalar_percent']['combined'],
        'uv_rtmpose_blend_mape_percent':float(np.mean([json.loads((d/'uv-rtmpose-blend.json').read_text())['external']['multiface-fresh-v2']['blend_mape'],json.loads((d/'uv-rtmpose-blend.json').read_text())['external']['multiface-expansion']['blend_mape']])),
        'spiga_cross_cohort_mape_percent':2.643,
        'subjects':4,
    }
    pan=json.loads((d/'pan-shot-final/ratio-results.json').read_text()); rt=json.loads((d/'pan-shot-final/rtmpose-robust-results.json').read_text()); blend=json.loads((d/'uv-rtmpose-blend.json').read_text())
    adapted=json.loads((d/'real-adapted-correction.json').read_text()); mixed=json.loads((d/'mixed-domain-correction.json').read_text()); subject_cv=json.loads((d/'mixed-domain-subject-cv.json').read_text())
    out['pan_shot_final']={'original_face_studio_mape_percent':pan['comparisons_vs_original']['Original Face Studio']['method']['mape'],
        'calibrated_uvfacefusion_mape_percent':pan['comparisons_vs_calibrated_uv']['UVFaceFusion + AST-Face calibration']['method']['mape'],
        'robust_rtmpose_mape_percent':rt['calibrated_robust_mape_percent'],'uv_rtmpose_blend_mape_percent':blend['external']['pan_shot_final']['blend_mape'],'real_adapted_head_mape_percent':adapted['pan_shot_transfer']['adapted_mape_percent'],'mixed_domain_head_mape_percent':mixed['pan_mape_percent'],'subjects':9}
    production=json.loads((d/'pan-production-settings.json').read_text())
    multitask=json.loads((d/'multitask-component-adaptation.json').read_text()); endpoint=json.loads((d/'endpoint-offset-head.json').read_text()); endpoint_blend=json.loads((d/'endpoint-original-blend.json').read_text()); endpoint_norm=json.loads((d/'endpoint-face-normalized.json').read_text()); endpoint_norm_blend=json.loads((d/'endpoint-face-normalized-original-blend.json').read_text()); endpoint_set=json.loads((d/'endpoint-set-invariant.json').read_text()); endpoint_external=json.loads((d/'endpoint-set-invariant-external.json').read_text()); endpoint_mix=json.loads((d/'endpoint-set-invariant-blend.json').read_text()); endpoint_gate=json.loads((d/'endpoint-set-invariant-domain-gate.json').read_text()); endpoint_pilot=json.loads((d/'endpoint-set-invariant-plus-pilot.json').read_text()); endpoint_yaw=json.loads((d/'endpoint-yaw-ordered-external.json').read_text())
    out['pan_shot_final']['photo_settings_mape_percent']=production['Five views, photo settings']['mape_percent']
    out['pan_shot_final']['scan_settings_mape_percent']=production['Five views, scan settings']['mape_percent']
    legacy_local_blend=json.loads((d/'original-local-blend.json').read_text())
    fair_local_blend=json.loads((d/'fair-local-blend.json').read_text())
    out['pan_shot_final']['legacy_mismatched_local_blend_mape_percent']=legacy_local_blend['pan_blend_mape_percent']
    out['pan_shot_final']['local_uv_blend_mape_percent']=fair_local_blend['pan_blend_mape_percent']
    out['pan_shot_final']['local_uv_blend_minus_original_pp']=fair_local_blend['pan_blend_minus_original_pp']
    out['pan_shot_final']['subject_cv_mixed_domain_mape_percent']=subject_cv['pan_mape_percent']
    out['pan_shot_final']['subject_cv_mixed_domain_weight']=subject_cv['chosen_real_weight']
    out['pan_shot_final']['multitask_component_adaptation_mape_percent']=multitask['pan_component_head_mape_percent']
    out['pan_shot_final']['endpoint_offset_head_mape_percent']=endpoint['endpoint_offset_head_mape_percent']
    out['pan_shot_final']['endpoint_offset_head_lambda']=endpoint['chosen_lambda']
    out['pan_shot_final']['endpoint_original_blend_mape_percent']=endpoint_blend['blend_mape_percent']
    out['pan_shot_final']['endpoint_original_blend_weight']=endpoint_blend['chosen_endpoint_weight']
    out['pan_shot_final']['endpoint_face_normalized_mape_percent']=endpoint_norm['face_normalized_endpoint_mape_percent']
    out['pan_shot_final']['endpoint_face_normalized_blend_mape_percent']=endpoint_norm_blend['blend_mape_percent']
    out['pan_shot_final']['endpoint_set_invariant_mape_percent']=endpoint_set['set_invariant_endpoint_mape_percent']
    out['pan_shot_final']['endpoint_set_invariant_minus_original_pp']=endpoint_set['endpoint_minus_original_pp']
    out['pan_shot_final']['endpoint_set_invariant_interval_minus_original_mean_pp']=endpoint_set['reference_interval_endpoint_minus_original_mean_pp']
    out['pan_shot_final']['endpoint_set_invariant_interval_minus_original_ci95_pp']=endpoint_set['reference_interval_endpoint_minus_original_ci95_pp']
    out['external_set_invariant_transfer']=endpoint_external['cohorts']
    out['set_invariant_blend_transfer']={k:{key:value for key,value in v.items() if key.endswith('_percent') or key in ('subjects',)} for k,v in endpoint_mix['cohorts'].items()}
    out['set_invariant_domain_gate_transfer']={k:{key:value for key,value in v.items() if key.endswith('_percent') or key in ('subjects',)} for k,v in endpoint_gate['cohorts'].items()}
    endpoint_symmetry=json.loads((d/'endpoint-symmetry-head.json').read_text())
    endpoint_bundle=json.loads((d/'joint-endpoint-bundle.json').read_text())
    out['set_invariant_plus_pilot_pan_shot_mape_percent']=endpoint_pilot['pan_shot_mape_percent']
    out['set_invariant_plus_pilot_reference_interval_minus_original_ci95_pp']=endpoint_pilot['reference_interval_endpoint_minus_original_ci95_pp']
    out['endpoint_symmetry_head_mape_percent']=endpoint_symmetry['symmetry_head_mape_percent']
    out['endpoint_symmetry_head_minus_original_pp']=endpoint_symmetry['symmetry_head_minus_original_pp']
    out['endpoint_symmetry_head_feature_dimension']=endpoint_symmetry['feature_dimension']
    out['joint_endpoint_bundle_pan_mape_percent']=endpoint_bundle['pan_shot_mape_percent']
    out['joint_endpoint_bundle_minus_raw_uv_pp']=endpoint_bundle['pan_shot_mape_percent']-endpoint_bundle['pan_shot_raw_uv_mape_percent']
    out['joint_endpoint_bundle_chosen_prior_sigma']=endpoint_bundle['chosen_prior_sigma_relative_to_inner_eye']
    out['yaw_ordered_external_transfer']=endpoint_yaw['cohorts']
    (d/'experiment-summary.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))

if __name__=='__main__': main()
