# What only a real phone, a real face or a real person can settle

Everything in `docs/RESEARCH_NOTES.md` was measured with the public sample faces, rendered heads, a virtual camera and the dev browser. The items below could not be checked that way. Each one says what to try and what a good answer looks like; the note number holds the background. Tick them off after a session with a real phone.

## Live mirror (camera)

- [ ] **Turned head, both sides, slowly to about 55 degrees.** The band past the nose and lips should move with the nose (note 89). Look for a pinched or doubled profile. Also try with glasses on: thin frames bend with the cheek at large turns (note 87).
- [ ] **Real lighting.** Window light from one side, a dim room, a lamp behind you: the edit should not flicker in brightness; the shading is a physical model fitted to the room (notes 76, 83).
- [ ] **Motion.** Nod, talk, turn fast: no tearing, no edit left behind the face. Measured on rendered motion only (notes 21, 32, 87).
- [ ] **Strength switch.** Real, Clear x1.6, Strong x2.2 on a real face: does the default feel right, and is the "shown stronger" label clear (note 90)?
- [ ] **Frame rate on an older phone** (the mirror shows its per-frame cost with the debug flag, README "Real-device testing"). Target: no visible stutter at 720p.
- [ ] **Camera field of view.** After a scan, the measured field of view is kept per camera (note 84). Compare with the phone's known front-camera field of view (usually 70-85 degrees vertical for wide lenses).

## Scan

- [ ] **Neutral-face tip** (note 104): do people start with a relaxed face, and do "mouth" rejections drop?
- [ ] **Glasses, beard, hair over the forehead** on the real tracker: only crude drawn overlays were tested (notes 77, 87).
- [ ] **Different skin tones and ages**: only two AI-generated public faces exist in the repo.
- [ ] **A scan on a weak phone**: time to build the 3D face (about 0.7 s of it is the field-of-view estimate on a PC, note 84).

## Sharing and install

- [ ] **Share sheet** from the consultation summary and the A4 report on iPhone and Android, into LINE and mail (note 101). Safari may drop the tap and fall back to a download.
- [ ] **Install to the home screen** on iOS and Android (manifest, icons, offline after the first visit, notes 54, 58, 93).
- [ ] **A tab left open across a release** should reload once and recover (note 99).
- [ ] **Offline**: after one online visit, airplane mode: the app, the fonts (note 106) and the sample face should open.

## Wording, law and clinic data (needs people, not devices)

- [ ] **A Thai reader** for every Thai string, especially the consultation questions (note 103), the delete-data text (note 94), the "cannot show" list (note 98) and the plan notes.
- [ ] **The clinic's data-protection officer and lawyer**: the consent text and version (`chom/consent.ts`), the "your face never leaves your phone" claim (true as built, note 59), and the font change (note 106; the Munich ruling cited there was written from memory and should be checked).
- [ ] **CHOM web catalogue**: chin augmentation downtime is 7 days here (note 97); the web catalogue should carry the same figure. Prices come from the catalogue and were not changed.
- [ ] **Thai norm tables** for the nose-lip angle and a vertical-alar-line measure (note 99b): read the Khon Kaen and Chulalongkorn papers and add sex-specific ranges if they exist.

## Known small items

- [ ] **Hair fringe**: the sample face shows a dark patch where the fringe meets the forehead in "Full head / My hair" (notes 104b-104d); check whether real scans with fringes show anything worse.
- [ ] **Half-size mask model**: the occluder model is 16 MB (15 MB over the wire); converting it to half precision would roughly halve the first live-mirror download, but needs the TFLite tools and a re-measure of the mask (note 96).
- [ ] **Longer soak test** of the studio and the mirror (10+ open / close cycles with a camera) to watch graphics memory, which the dev browser cannot show (note 103b).
- [ ] **Tablet landscape**, scan and mirror screens at tablet size (note 107).
- [ ] **Nose and profile accuracy on real faces** (note 108): compare the scan's nose projection and nose-lip angle with a side photo or a clinician's measurement for several people; try the credit-card scale idea; check the side-outline fit with hair and glasses.
- [ ] **Nasofrontal reference range for Thai adults** (note 110): read the 2025 Mahidol Vectra study (mean about 137 degrees men, 142.6 women, n=40) and the Thai norms; if confirmed, make the 115-140 range in `analysis/metrics.ts` sex- and population-specific.
- [ ] **A real-scan validation set**: 5-20 consenting people with a TrueDepth or clinic 3D scan (or paired side photos), registered to the 468-point mesh, to measure nose/chin/lip depth error and fit a small learned correction (note 110).

## Added by the accuracy research (notes 108-115)

- [ ] **Does the tracker really give the same nose depth for everyone on real phone photos?** Measured on 98 real face shapes drawn as shaded meshes plus two public photographs (note 114). Check on 5-10 real people who also have a 3D scan (TrueDepth export or a clinic scan): compare the app's nose depth with the scan's.
- [ ] **The Thai profile prior** (note 115, `reconstruct/populationPrior.ts`): compare a front-only capture of a real Thai person with a side photo or scan; check the nose and lower-lip depth moved the right way, and that a clearly more projecting nose is not flattened too much.
- [ ] **Thai profile numbers from more than one paper:** the prior uses a single treated, pleasing-profile sample (Khon Kaen 2020, 200 adults). Add a 3D or photographic population norm for Thai adults (lower lip and chin depth too) and re-run the comparison on the research branch.
- [ ] **The wording of the new notes** (Analysis tab, A4 report footnote, Balance tooltips) by a Thai reader.
- [ ] **The side-outline fit on real photographs** (note 114 and the research branch): with perfect outlines on real shapes it scatters by about 2.6 mm; check what it does with real segmentation masks and a pose that does not come from the face landmarks.
