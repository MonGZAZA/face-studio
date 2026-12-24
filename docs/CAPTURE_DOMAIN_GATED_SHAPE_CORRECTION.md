# Capture-domain gate for scan-trained shape correction

## Question

Can a lightweight capture-style classifier prevent a scan-trained shape
correction from being applied to phone captures where that correction regresses?

## Method and split

The candidate is the existing RealDenseFace-trained mesh correction. A
24-feature logistic classifier summarizes image dimensions, grayscale and
saturation statistics, sharpness, and edge fraction across five views. A
probability threshold of 0.5 routes phone-like captures to raw Face Studio and
studio-like captures to the correction.

Each phone evaluation trains the classifier on all 243 RealDenseFace training
captures and one complete Pan Shot cohort. It then tests on the other Pan Shot
cohort and on the 11 previously reused RealDenseFace validation identities.
The labels used to train the gate identify capture domains; no phone ratio
references are used to fit the classifier. The scan-trained correction itself
was selected on the RealDenseFace training split.

## Results

| Held-out group | Raw Face Studio | Ungated correction | Routed result |
|---|---:|---:|---:|
| Pan Shot fresh, 6 ratio-labelled subjects | 13.226% ratio MAPE | 17.070% | 13.226% |
| Pan Shot final, 9 ratio-labelled subjects | 15.355% ratio MAPE | 21.148% | 15.355% |
| RealDenseFace validation, 11 subjects | 44.392 mm whole-mesh error; 14.950% ratio MAPE | 43.027 mm; 11.752% | 43.027 mm; 11.752% |

The cross-cohort classifier flagged all 6/6 fresh and 9/9 final phone cases
as phone-like, and all 11 RealDenseFace validation cases as studio-like in
both directions. The router therefore avoided the measured phone regressions
and retained the same-domain correction gain. It did not improve phone
accuracy over raw Face Studio.

A separate support-domain gate accepted the correction for 13/13 RealDenseFace
validation identities and 0/8 held-out Pan Shot fresh identities. It accepted
0/4 3dMDLab, 0/1 4DMaja, and 0/5 CaFCA identities in every applicable fold.
For 3DWF, no identity was accepted in every fold, although 4/92 were accepted
in at least one fold; that instability is a reason to keep the fallback. The
small Multiface cohorts were accepted in most, but not all, cases. This
supports a conservative fallback for unknown capture domains, not a universal
classifier.

The simpler phone-versus-studio appearance classifier also has clear failure
cases outside its intended cohorts: with all features it routed all five
CaFCA synthetic cases as phone and routed 41/92 or 29/92 3DWF captures as
phone depending on the Pan Shot training cohort. Removing image dimensions
fixed the 3DWF routes but then routed the single 4DMaja case as phone. Keep
the support-distance condition when considering this approach.

## Decision

This is a **selective-use improvement**, not a new reconstruction-accuracy
win. It provides evidence that a scan-trained correction can be retained for
the supported studio domain while raw Face Studio remains the fallback for
the tested phone domain. The evidence is limited by 15 labelled Pan Shot
subjects, a reused 11-person RealDenseFace validation set, and known
cross-dataset routing errors. No production path was changed.

## Reproduction

```powershell
python research/evaluate_capture_gate_shape_correction.py
python research/evaluate_capture_gate_crossdataset.py
python research/evaluate_supported_domain_capture_gate.py
```

Outputs are under ignored `research-data/`:

- `realdenseface-shape-correction-domain-gate.json`
- `realdenseface-shape-correction-crossdataset-gate.json`
- `realdenseface-multiface-supported-domain-gate.json`
