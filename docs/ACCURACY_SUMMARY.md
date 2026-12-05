# How accurate is the scan? A one-page summary (2026-12-05)

Short version: the **heights and lengths** of the face follow the real person reasonably well, the **widths** only partly, and the **front-to-back shape (nose projection, lower lip, chin)** is mostly a typical profile, not a measurement. The app says so in the Analysis tab, in the A4 report and in the Balance tooltips. Details and numbers: `docs/RESEARCH_NOTES.md` notes 108-115; experiments: branch `research/accuracy-noncommercial` (never merge it: it was run with data that forbids commercial use).

## What was measured

All of this used 98 real East Asian face shapes (research scans, not Thai, kept out of the repo), drawn as shaded meshes and fed to the app's own MediaPipe tracker and fusion. The pictures are synthetic (no skin texture); two public photographs gave the same nose value, which is the only real-photo check so far.

| What | Result |
|---|---|
| Tracker nose depth against the real nose | almost constant (slope 0.01); two real photographs: 0.334 and 0.330 against 0.340 +- 0.004 |
| Tracker widths (share of the real differences between people kept) | nose width 30%, face width 48%, mouth width 58%, jaw 75% |
| Tracker heights and lengths | 80-90% |
| Fusion of frontal + two 35 degree views | nose slope 0.02, mean vertex error about 3.9 mm (not the 0.6 mm of the earlier perfect-landmark simulation) |
| Side-outline fit | neutral at best; with perfect outlines it scatters by about 2.6 mm |
| Depth Anything V2 Small (permissive single-image depth model) | no information about nose or chin projection (correlation -0.05 / -0.09) |
| A correction trained on the tracker's output | helps on the picture style it was trained on, almost nothing on a new style (within 5% of the average face) |
| Wide scan (frontal, +-35 and +-60 degrees) against three views | mean vertex error 3.87 against 4.09 mm: extra turned views add little with this tracker |
| Thai profile start on a wide scan | no gain (nose 1.76 -> 1.9 mm), so wide scans keep the generic start |

## What was changed in the app because of it

- Analysis tab: says profile values lean on the average face; width proportions are also pulled toward average; four reference ranges are mostly from non-Asian studies.
- A4 report footnote and the Balance buttons' tooltips: same caution.
- Photo uploads and captures without a wide head turn start from a **typical Thai profile** (nose projection 13.1 mm and lower-lip depth +1.4 mm from the subnasale, Khon Kaen 2020, 200 Thai adults) instead of the generic face; on the 98 shapes this cut the front-only lower-lip error from 5.0 to 2.4 mm and the nose error from 4.2 to 2.9 mm, and giving that start more weight (priorDepth 1) took the nose to 2.05 mm and the chin from 4.0 to 3.5 mm. The profile metrics are calibrated to the same starting face.
- The E-line reference range is the Thai adult one (-0.5 to +3.5 mm; lower lip about 1.7 +- 2 mm ahead of the line in Thai adults) instead of the Caucasian on-or-behind range, which called 81% of the 98 East Asian faces "above typical".
- The reliability note in the Analysis tab is a collapsible row with a one-line summary so it does not push the metrics down a phone screen.

## What would settle it (needs people or a device)

1. A few people with both phone captures and a 3D scan (TrueDepth export or clinic scan): measure the real error of the nose, lips and chin and re-check the findings above on real photographs.
2. A second Thai population norm that includes lip and chin depth, to replace the single treated-sample source.
3. A depth sensor (iPhone TrueDepth through a small native app) or a clinic 3D scan import, the only route to a measured nose.
4. A Thai reader for the new wording; the clinic's DPO for the privacy notes. Both are on `docs/REAL_DEVICE_CHECKLIST.md`.
