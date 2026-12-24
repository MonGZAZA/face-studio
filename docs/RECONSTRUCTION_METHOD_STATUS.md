# Face Studio reconstruction method status

Checked 28 Dec 2026. This note separates the app's current reconstruction
from methods tested only in research.

## What the app currently does

Face Studio starts from MediaPipe's 468 face landmarks for each usable view.
For geometry, it converts those observations to a common coordinate frame,
aligns each view to the current 468-point face, and solves a robust
per-vertex weighted fit. The view weights account for face-surface visibility,
view quality, detector residuals, and landmark-specific weights. It smooths
the displacement from the canonical face between mesh neighbors. When a wide
yaw range supplies parallax, it reduces trust in MediaPipe's regressed depth;
with a narrow view range it leans more on a profile prior. Metric scale comes
from iris measurements when they are plausible, otherwise from face width.
The app then bakes texture separately using a sharp, pose-diverse subset of
views. The output geometry is the canonical 468-vertex template; it is not a
dense scan reconstruction. See [`fusion.ts`](../src/reconstruct/fusion.ts) and
[`reconstruct.ts`](../src/reconstruct/reconstruct.ts).

## What the scan-trained research added

The strongest internally validated candidate adds a subject-held-out,
scan-trained correction to the reconstructed shape and a small local warp for
alar width. On 11 previously reused RealDenseFace validation identities, the
three-view version reduced whole-mesh correspondence error from 5.727 to
3.806 mm and 12-point nose error from 3.337 to 2.142 mm. Width/IOD ratio MAPE
fell from 14.950% to 8.483%. Against the matched Face Studio output, paired
subject-bootstrap intervals favored the candidate for whole and nose error
and ratio MAPE. This is strong evidence on that controlled, registered-scan
split, not a new phone-domain result. The complete cohort table is in the
[`research scorecard`](RESEARCH_SCORECARD.md).

External evidence is mixed. On 90 3DWF identities with low-resolution Kinect
sensor clouds, a nested 3DWF/RealDenseFace composition reduced symmetric
surface error from 9.823% to 9.655% IOD and opposite-mouth error from 12.772%
to 11.772%. On four independent 3dMDLab subjects, several learned shape
corrections worsened nasal surface error, even when length or ratio improved.
On one public Pixel-Face subject, a frozen RealDenseFace correction improved
Face Studio's nose surface score but did not beat UVFaceFusion. These results
do not establish a general cross-capture win.

## Recent-model comparison

Google's released GNM shared-identity two-photo fit was run on the same eight
3dMDLab scan references as Face Studio. It scored 25.67% IWD nasal surface
error, 36.70% central-face error, and 8.55% ratio MAPE; Face Studio scored
8.75%, 20.79%, and 6.82%. A fold-trained 2D landmark bias correction lowered
some GNM landmark errors but raised its nasal surface and ratio errors after
3D fitting. Do not blend this GNM result into the app. Details and exact
commands are in the [GNM evaluation](GNM_MULTI_VIEW_RECONSTRUCTION_EVALUATION.md).

MOCHI is a strong current multi-view method lead, but its official runner
requires licensed FLAME 2023 assets and calibrated cameras; those assets are
not in this workspace. 3DDFA-V3 code is public, but its BFM-derived face model
asset has unclear terms, so its checkpoint has not been downloaded or run.
Texas 3DFRD is excluded by project instruction. Florence Superface may offer
a non-profit research surface-transfer cohort through a download form, but
its Kinect capture is not an ordinary phone-photo benchmark. The live access
review is in [`open scan-data options`](OPEN_FACE_SCAN_DATA_OPTIONS.md).

## Current decision

Research did improve mesh and ratio metrics on selected internal cohorts, but
no candidate has demonstrated a reliable overall improvement on independent
ordinary-phone photos paired with metric scans. None of these scan-trained
corrections is called by the production reconstruction path. Keep them
research-only until a larger, authorized, subject-held-out phone/scan cohort
confirms their surface and measurement outcomes together.
