"""Build the W124 L4 entry point from the audited W78 implementation.

Historical campaign scripts were stored with escaped newlines. This builder
decodes that checked-in source, applies only the preregistered W124 changes,
and fails closed if an expected source fragment changes.
"""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "scripts/agent2_research/agent2_w78_ratio_anchor_holdout.py"
OUTPUT = ROOT / "research/agent2_w124_soft_ratio_anchor_sweep.py"

source = re.sub(r"(?<!\\)\\n", "\n", SOURCE.read_text(encoding="utf-8"))
source = source.replace(" + '\n'", " + '\\n'")

def replace_once(old: str, new: str) -> None:
    global source
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"expected one source match; found {count}: {old[:100]!r}")
    source = source.replace(old, new, 1)

source = source.replace("W78", "W124").replace("w78", "w124")
source = source.replace("SEED = 20261233", "SEED = 20261324")
source = source.replace("agent2_w70_local_burst_fuse_input.json", "agent2_w124_soft_ratio_anchor_fuse_input.json")
source = source.replace("agent2_w70_local_burst_fuse_output.json", "agent2_w124_soft_ratio_anchor_fuse_output.json")
source = source.replace("agent2_w70_local_burst_fuse_runner.mjs", "agent2_w124_soft_ratio_anchor_fuse_runner.mjs")

old = """        ratio_anchors = np.asarray([129, 358, 133, 362], dtype=np.int64)
        ratio_anchored = [row.copy() for row in local]
        for slot in range(5):
            ratio_anchored[slot][ratio_anchors, :2] = raw_rows[slot][ratio_anchors, :2]
        payload.append({'subject': sid, 'raw': views(raw_rows), 'w70': views(w70_local),
                        'w71': views(w71_local), 'w72': views(w72_local), 'w73': views(w73_local), 'w74': views(w74_local),
                        'local': views(local), 'ratioAnchored': views(ratio_anchored), 'nonlocal': views(nonlocal_rows)})"""
new = """        ratio_anchors = np.asarray([129, 358, 133, 362], dtype=np.int64)
        ratio_anchored = [row.copy() for row in local]
        blends = {}
        for strength in (0.25, 0.50, 0.75):
            rows = [row.copy() for row in local]
            for slot in range(5):
                rows[slot][ratio_anchors, :2] = ((1.0 - strength) * local[slot][ratio_anchors, :2]
                                                   + strength * raw_rows[slot][ratio_anchors, :2])
            blends[f'ratioBlend{int(strength * 100):02d}'] = views(rows)
        for slot in range(5):
            ratio_anchored[slot][ratio_anchors, :2] = raw_rows[slot][ratio_anchors, :2]
        payload.append({'subject': sid, 'raw': views(raw_rows), 'w70': views(w70_local),
                        'w71': views(w71_local), 'w72': views(w72_local), 'w73': views(w73_local), 'w74': views(w74_local),
                        'local': views(local), **blends, 'ratioAnchored': views(ratio_anchored), 'nonlocal': views(nonlocal_rows)})"""
replace_once(old, new)

old_tuple = "('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'ratioAnchored', 'nonlocal', 'shuffled')"
new_tuple = "('raw', 'w70', 'w71', 'w72', 'w73', 'w74', 'local', 'ratioBlend25', 'ratioBlend50', 'ratioBlend75', 'ratioAnchored', 'nonlocal', 'shuffled')"
if source.count(old_tuple) != 4:
    raise RuntimeError(f"expected four method tuples; found {source.count(old_tuple)}")
source = source.replace(old_tuple, new_tuple)
old_js = "'local','ratioAnchored','nonlocal','shuffled'"
new_js = "'local','ratioBlend25','ratioBlend50','ratioBlend75','ratioAnchored','nonlocal','shuffled'"
replace_once(old_js, new_js)
source = source.replace("(232, 10, 468, 3)", "(232, 13, 468, 3)")
source = source.replace("np.repeat(base[:, None], 10, axis=1)", "np.repeat(base[:, None], 13, axis=1)")
source = source.replace("reshape(232, 10, 468, 3)", "reshape(232, 13, 468, 3)")
source = source.replace("reshape(232, 10)", "reshape(232, 13)")
source = source.replace("'all2320MeshesChecked': True", "'all3016MeshesChecked': True")
old_candidates = "for candidate in ('w70', 'w71', 'w72', 'w73', 'w74', 'local', 'ratioAnchored', 'nonlocal', 'shuffled'):"
new_candidates = "for candidate in ('w70', 'w71', 'w72', 'w73', 'w74', 'local', 'ratioBlend25', 'ratioBlend50', 'ratioBlend75', 'ratioAnchored', 'nonlocal', 'shuffled'):"
replace_once(old_candidates, new_candidates)

marker = """    comparisons['ratioAnchoredMinusShuffled'] = {
        key: boot_delta(metrics['ratioAnchored'][key], metrics['shuffled'][key], SEED + 100 + j)
        for j, key in enumerate(metrics['raw'])}
"""
insert = marker + """    for candidate in ('ratioBlend25', 'ratioBlend50', 'ratioBlend75'):
        for baseline in ('local', 'ratioAnchored', 'shuffled'):
            baseline_key = baseline[0].upper() + baseline[1:]
            comparisons[f'{candidate}Minus{baseline_key}'] = {
                key: boot_delta(metrics[candidate][key], metrics[baseline][key],
                                SEED + 200 + 10 * int(candidate[-2:]) + j + (50 if baseline == 'ratioAnchored' else 0))
                for j, key in enumerate(metrics['raw'])}
"""
replace_once(marker, insert)

old_status = "    result_status = 'research_gate_passed' if all(gates.values()) else 'research_gate_failed'\n"
new_status = """    soft_gates = {}
    for candidate in ('ratioBlend25', 'ratioBlend50', 'ratioBlend75'):
        vs_raw = comparisons[f'{candidate}MinusRaw']
        vs_local = comparisons[f'{candidate}MinusLocal']
        vs_shuffled = comparisons[f'{candidate}MinusShuffled']
        soft_gates[candidate] = {
            'scanGainOverRaw': vs_raw['scanRmsMm']['ci95'][1] < 0,
            'scanNoninferiorToLocalWithin0p05mm': vs_local['scanRmsMm']['ci95'][1] <= 0.05,
            'wholeNoninferiorToRawWithin0p05mm': vs_raw['wholeMm']['ci95'][1] <= 0.05,
            'noseNoninferiorToRawWithin0p05mm': vs_raw['noseMm']['ci95'][1] <= 0.05,
            'refRatioNoClearRegression': vs_raw['refRatioApePct']['ci95'][1] <= 0,
            'baryRefNoClearRegression': vs_raw['baryRefApePct']['ci95'][1] <= 0,
            'scanGainOverShuffledNull': vs_shuffled['scanRmsMm']['ci95'][1] < 0,
            'localSupportAtLeast90Percent': local_support / denominator >= 0.90,
            'zeroRetainedTriangleFlips': retained_flip_count == 0,
        }
        soft_gates[candidate]['allPass'] = all(soft_gates[candidate].values())
    result_status = 'research_gate_passed' if any(x['allPass'] for x in soft_gates.values()) else 'research_gate_failed'
"""
replace_once(old_status, new_status)
source = source.replace("'decisionGates': gates,", "'decisionGates': {'fullAnchorW78': gates, 'softAnchorBlends': soft_gates},")

OUTPUT.write_text(source, encoding="utf-8", newline="\n")
print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")
