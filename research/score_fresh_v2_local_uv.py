"""Score local-UV anchors on the existing fresh-v2 held-out-camera cohort."""
import json
from pathlib import Path
from score_cross_dataset_ratios import development, uv_assets, assess_capture
from multiface_holdout_reference import heldout_cases


def main(root=Path('research-data')):
    data=Path(root); assets=uv_assets(data); developed=development(data,assets); capture=data/'multiface-fresh-v2'; run=data/'dense-benchmark/uvfacefusion/multiface-fresh-v2-all'; cases=heldout_cases(capture); samples=assess_capture(data,capture,run,cases,assets,developed['frozen_calibration_for_external'],developed['surface_readout']['indices_from_all_ast']); out={'samples':samples}; (data/'multiface-fresh-v2-local-uv.json').write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps({'subjects':len(samples),'methods':sorted(next(iter(samples.values()))['ratio_results'])},indent=2))


if __name__=='__main__': main()
