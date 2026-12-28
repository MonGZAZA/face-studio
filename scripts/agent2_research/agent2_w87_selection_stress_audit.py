"""W87: audit whether image-only selectors avoid synthetic quality stress.

Consumes only W86's frozen per-subject selection audit. No re-selection,
reconstruction target, or weight fitting is performed.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/content/workspace')
OUT = ROOT / 'artifacts/agent2_colab_explorer'
SOURCE = OUT / 'agent2_w86_image_only_score_component_ablation_result.json'
RESULT = OUT / 'agent2_w87_selection_stress_audit_result.json'
PROGRESS = OUT / 'agent2_w87_selection_stress_audit_progress.json'
SEED = 20261287
ARMS = ('sharpnessOnly', 'eyeOpennessOnly', 'combined')
STRESS = {
    'globalBlur': {5, 6, 17, 18, 26},
    'eyeRegionBlur': {10, 11, 24},
    'anyInjectedBlur': {5, 6, 10, 11, 17, 18, 24, 26},
}

def require_l4():
    if not torch.cuda.is_available() or 'L4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('W87 requires the Colab Pro NVIDIA L4 worker.')
    p = torch.cuda.get_device_properties(0)
    return {'gpuName': torch.cuda.get_device_name(0), 'vramGiB': round(p.total_memory/1024**3, 2)}

def mean_ci(diff, alpha=.05, seed=SEED):
    x=np.asarray(diff,dtype=np.float64)
    rng=np.random.default_rng(seed)
    means=np.empty(10000,dtype=np.float64)
    for b in range(10000):
        means[b]=x[rng.integers(0,len(x),size=len(x))].mean()
    return {'meanReductionInSelectedStressFramesPerSubject':float(x.mean()),
            'ci': [float(np.quantile(means,alpha/2)),float(np.quantile(means,1-alpha/2))],
            'subjects':int(len(x)),'bootstrapResamples':10000}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    PROGRESS.write_text(json.dumps({'status':'IN_PROGRESS','stage':'audit W86 selection indices'}))
    gpu=require_l4()
    if not SOURCE.exists(): raise FileNotFoundError(f'missing frozen input {SOURCE}')
    data=json.loads(SOURCE.read_text())
    if data.get('experiment')!='agent2_w86_image_only_score_component_ablation':
        raise RuntimeError('W87 input is not the expected W86 result.')
    rows=data.get('perSubjectMetrics',[])
    if len(rows)!=232 or len({r['subject'] for r in rows})!=232:
        raise RuntimeError(f'expected 232 unique subjects; found {len(rows)}')
    per_arm={a:{k:[] for k in STRESS} for a in ARMS}
    baseline={k:[] for k in STRESS}
    per_subject=[]
    for row in rows:
        support=row['support']
        if not support.get('sameFiveSourceIds') or support.get('sequenceSelectorDistinctSourceCount')!=5:
            raise RuntimeError(f"subject {row['subject']} violated fixed five-source support")
        base_t=support['sequenceSelectorTForAuditOnly']
        audit=support['qualitySelectionAudit']
        if len(base_t)!=5 or len(audit)!=5: raise RuntimeError('expected five choices per arm')
        rec={'subject':int(row['subject'])}
        for label,stress_t in STRESS.items():
            base_n=sum(int(t) in stress_t for t in base_t)
            baseline[label].append(base_n)
            rec[label]={'baselineCount':base_n,'arms':{}}
            for arm in ARMS:
                ts=[int(item['arms'][arm]['selectedTForAuditOnly']) for item in audit]
                n=sum(t in stress_t for t in ts)
                per_arm[arm][label].append(n)
                rec[label]['arms'][arm]={'selectedCount':n,'selectedTimes':ts}
        per_subject.append(rec)
    summaries={}
    for label in STRESS:
        b=np.asarray(baseline[label],dtype=np.float64)
        summaries[label]={'baseline':{'selectedStressFrames':int(b.sum()),'totalSelectedFrames':int(len(b)*5),
                                      'rate':float(b.sum()/(len(b)*5))},'arms':{}}
        for ai,arm in enumerate(ARMS):
            a=np.asarray(per_arm[arm][label],dtype=np.float64)
            # Positive means the image-only arm selected fewer injected stress frames.
            reduction=b-a
            summaries[label]['arms'][arm]={
                'selectedStressFrames':int(a.sum()),'totalSelectedFrames':int(len(a)*5),
                'rate':float(a.sum()/(len(a)*5)),
                'baselineMinusArm':mean_ci(reduction,alpha=(.05/3 if label=='anyInjectedBlur' else .05),seed=SEED+ai+100*(list(STRESS).index(label)+1))}
    result={'campaign':'agent2_face_studio_3d_accuracy','experiment':'agent2_w87_selection_stress_audit',
       'status':'complete','gpu':gpu,'subjects':232,'sourceExperiment':'agent2_w86_image_only_score_component_ablation',
       'estimand':'per-subject count reduction in selected frames whose known synthetic trajectory slot received injected blur; positive means fewer corrupted selections than W86 sequence-aware baseline',
       'primary':'anyInjectedBlur; three arm contrasts use Bonferroni-adjusted percentile bootstrap intervals at familywise 95% (two-sided alpha 0.05/3)',
       'secondary':'globalBlur and eyeRegionBlur intervals are marginal 95% descriptive intervals',
       'stressSlotDefinition':{k:sorted(v) for k,v in STRESS.items()},
       'sourceIntegrity':{'sameFiveDistinctSourceIds':True,'all232Audited':True,'noModelRerun':True,'noReconstructionTargetsUsed':True},
       'summaries':summaries,'perSubject':per_subject,
       'claimBoundary':'Synthetic blur and eye-region blur labels on the existing fixed-photo trajectory only. This does not validate real capture quality, camera-angle safety, or reconstruction improvement.'}
    RESULT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    PROGRESS.write_text(json.dumps({'status':'COMPLETE','subjectsProcessed':232,'resultStatus':'complete'})+'\n')
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)
if __name__=='__main__': main()
