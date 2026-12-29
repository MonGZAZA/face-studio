"""Extract compact traceback signatures from the failed W160 inference pilot."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

ROOT = Path('/content/workspace')
WORK = ROOT / 'research-data/dense-benchmark/uvfacefusion/w160-pilot-capture-pilot-1-2-3-4-5-6-7-8-9-10'
OUT = ROOT / 'artifacts/agent2_colab_explorer/agent2_w160_inference_failure_audit.json'


def main():
    rows = []
    for path in sorted(WORK.glob('infer-*.log')):
        content = path.read_text(errors='replace')
        lines = content.splitlines()
        trace = [i for i, line in enumerate(lines) if line.startswith('Traceback (most recent call last)')]
        excerpt = '\n'.join(lines[trace[-1]:][-18:]) if trace else '\n'.join(lines[-18:])
        rows.append({'log': path.name, 'sha256': hashlib.sha256(content.encode()).hexdigest(),
                     'traceback': excerpt[-3000:]})
    groups = {}
    for row in rows:
        exc = next((line.strip() for line in reversed(row['traceback'].splitlines())
                    if re.search(r'\b(?:Error|Exception|failed|not found)\b', line)), 'No exception signature')
        groups[exc] = groups.get(exc, 0) + 1
    result = {'experiment': 'agent2_w160_inference_failure_audit', 'logCount': len(rows),
              'signatureCounts': groups, 'logs': rows,
              'boundary': 'failure tracebacks only; no scan arrays or scan metrics accessed'}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
