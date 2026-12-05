# MASTER wildfire classifier: angry-customer test, 2026-12-05

**Verdict: NOT READY.** A non-expert can finish one run on the default flow, but the picture shows only about a fifth of the result, a picked upload is silently ignored, and bad files give raw Python errors.

- Repo: acheronx0577/master-wildfire, PR #2, branch `cursor/master-gradio-app-3d8b`
- **Head SHA tested: `4967a9cc7622fe8dc288274b0f187ace063e9280`**
  - Re-checked with `git ls-remote` right before this verdict: unchanged.
  - The head moved from `424b0ce` to `4967a9c` ("Polish compare preview images and mobile downloads") mid-test.
  - Proof from the older SHA is in `superseded-424b0ce/`.
- App note: it is a FastAPI + static page, not Gradio. `python app.py` serves on a hard-coded port 7860 (free on this box).
- Nothing was pushed, committed or commented. Server stopped at the end.

## What was real and what was not
- **Data:** real. All 19 Sand Creek L1B granules were found at `/workspace/master-fire/data/inspyre_all/`. They are symlinked in my local clone as `l1b/` (gitignored).
- **Model:** real. `python code/selflearn.py` trained fine and wrote `out/selflearn/model.pkl`.
  - It took **18 min 52 s wall time** (82 min CPU), not "about 5 min".
  - Another job was using the box's CPU at the same time, so a quiet machine may be faster. I did not re-time it.
- **Real runs:** track 01 (about 25 to 31 s), "All tracks" (19 tracks, 620 s), and a real granule upload.
- **Missing-model path:** exercised before training. Banner, error and API 400 all behave.
- **Missing-data path:** exercised by hiding `l1b/`.
- **Bad inputs:** exercised with an empty .hdf, a text file renamed .hdf, a .txt, a non-HDF path and a garbage model file.
- **Not exercised:**
  - GPU (the app ignores it).
  - Any other flight than Sand Creek.
  - Real slow-network behaviour.
  - Screen reader audio (only DOM and aria were checked).
- **Retest scope:**
  - Re-run on 4967a9c: results, slider drag (mouse 1440 and 768, touch 390), side by side, the 5 downloads, phone and tablet layout, 200% zoom, the phone Download menu, and the crop measurement.
  - Carried from 424b0ce: the no-model, no-data, error, upload, drop zone, double-click, refresh, Back, keyboard and All-tracks tests. The diff (index.html, css, `renderDownloads`, preview PNG code) does not touch those paths.
  - Not re-timed on 4967a9c: the 10 min All-tracks run.

## Already fixed since Arthur's reference screenshots (checked live on 4967a9c)
- Phone header chips now fit. Chips were 84, 78 and 90 px wide at 390.
- "SIDE BY SIDE" is no longer clipped.
- The 5 icons at 390 and 768 collapse into one "Download" menu.
- The compare images are now frameless. The white border, black bands and the merged "true class mask" title are gone.

## Ranked problems (worst first)
Persona: a first-time, impatient, non-expert user. Screenshots are under `screenshots/` unless a path says `superseded-424b0ce/`.

| # | Sev | Problem | Proof | Viewport | Repro | Console | Caused by |
|---|---|---|---|---|---|---|---|
| 1 | major | **The compare view silently crops the track.** The track is a 358×1519 strip, but the image is forced into a 780×729 box with `object-fit: cover`. Only **22%** of the track is visible in the slider view. Fire is mostly out of frame while the legend says "Fire 0.6%". Side by side shows 46% at 1440 and about 10% on phone. Each mode shows a different region, with no scroll or zoom to see the rest. | `W-slider-crops-track.png` (full track with the visible box), `C-results-1440.png`, `F-sidebyside-1440.png`, `N-sidebyside-390.png` | 1440, 390 | Run track 01, look at the slider, then switch to Side by side. | none | build (the 4967a9c "polish" commit; before it the image was stretched instead) |
| 2 | major | **A picked upload is silently ignored.** The drop zone is always visible, even in sample mode, because `hidden` is overridden by `display:flex`. Picking a file leaves the radio on "Sand Creek sample", and Run processes the sample while the zone still says "1 file selected". | `superseded-424b0ce/screenshots/U-dropzone-sample-mode-1440.png`, `U-dropzone-ran-sample-1440.png`, `superseded-424b0ce/logs/dropzone.json` | 1440 | With the sample radio on, click the drop zone and pick a granule. Press Run. Chip shows TRACKS: 01 (the sample). | none | build (CSS vs `hidden`; no auto-switch) |
| 3 | major | **Bad files give raw Python errors.** An empty or fake .hdf shows `list index out of range`. A garbage model file shows `invalid literal for int() with base 10: 'arbage\n'`. The status line under the error still says "Loading your imagery". | `superseded-424b0ce/screenshots/H-err-upload-fakehdf-1440.png`, `H-err-upload-empty-1440.png`, `H-err-model-garbage-1440.png`; `logs/errors1440.json` | 1440 | Upload mode, pick fake.hdf or empty.hdf, Run. | none | build (exception text passed straight to the UI) |
| 4 | major | **The Run button is hidden below the fold on tablet, phone and 200% zoom.** The sidebar is a small nested scroller (430, 354 and 189 px tall) and the results panel sits on top of Run. `elementFromPoint` at the Run button returns the compare panel. There is no scroll cue. | `superseded-424b0ce/screenshots/A-nomodel-idle-768.png`, `A-nomodel-idle-390.png`; `Q-zoom200-idle-1440.png` (4967a9c); `O-phone-idle-390.png` (older SHA) | 768, 390, 1440 at 200% | Open the page, look for Run without scrolling inside the sidebar. | none | design/build |
| 5 | major | **A vertical swipe on the image does not scroll the page.** The compare frame has `touch-action: none`. The swipe moves the slider instead (85 → 30), and page `scrollY` moved 0. On a phone the image is a scroll trap. | `M-slider-after-drag-390.png`, `L-results-view-390.png`, `logs/flow390.json` | 390 touch | After a run, swipe up with a finger on the image. | none | build |
| 6 | major | **The compare slider cannot be used by keyboard.** The divider has no tabindex, no label, and the arrow keys do nothing. Only the Side by side button works, and it works by Enter. | `logs/inter1440.json` (`divider_focusable` false); `superseded-424b0ce/logs/kbd1440.json` (slider keys 50 → 50) | 1440 | Tab through the page, then press arrow keys. | none | build |
| 7 | major | **The progress text lies.** The ETA is hard-coded to 30 s. "All tracks" took **620 s** while the screen said "About 29 … 23 … 5 seconds remaining" for 10 minutes. On a single run the bar sits at 35% for about 8 s. "Done / Finished — explore the compare slider" appears about 3.6 s **before** anything shows, with the Run button still disabled. | `logs/run1440.json` (Done at 27.2 s, results at 30.8 s), `superseded-424b0ce/logs/alltracks.json`, `superseded-424b0ce/screenshots/R-all-running-2-1440.png`, `C-running-2-1440.png` | 1440 | Run, or Run with "All tracks (slower)". | none | build |
| 8 | major | **After you build the model, the open page keeps saying "model not set up".** Run shows the setup error until you reload. | `superseded-424b0ce/screenshots/B-stale-before-1440.png`, `B-stale-after-model-trained-1440.png`, `logs/stale.json` | 1440 | Open the page, train the model in a terminal, click Run without reloading. | none | build |
| 9 | major | **The results are hard to read as a non-expert.** There is no one-line summary and no accuracy caveat (the README says hidden-pass lidar agreement is 68% and thin cloud about 45%). There is no orientation, scale, date or place. The picture is raw sensor geometry, not a map. The same track in its own GeoTIFF is a tilted 3080×1180 strip. "Photo + labels" and "Color map" are never explained. The downloaded PNGs are still the old framed, stretched 1190×790 versions, so they do not match the screen. | `superseded-424b0ce/screenshots/T-distortion-compare.png`, `C-results-1440.png`; `downloads/t01_overlay.png` | all | Run track 01, then open a downloaded PNG next to the screen. | none | content/Research, with design |
| 10 | minor | **First run needs a terminal and 19 minutes.** The in-app banner says "a few minutes on CPU". There is no in-app way to build the model. The 19 min was partly CPU contention (see above). | `superseded-424b0ce/logs/train.log` | n/a | Follow the README. | n/a | content/Research |
| 11 | minor | **Refresh and Back lose everything.** Refreshing mid-run drops the job (the server keeps burning CPU on an orphan). Refreshing after results drops them. Back leaves the app (`about:blank`). A double-click on Run is safely ignored. | `superseded-424b0ce/screenshots/I-after-refresh-1440.png`, `J-after-back-1440.png`; `logs/dbl1440.json` | 1440 | Run, press F5 mid-run. After results, press Back. | none | build |
| 12 | minor | **Step 3 promises water but there is never any water.** Water was 0 for tracks 01, 09 and 18 (381 water training samples). The legend silently drops water. Also, the button still reads "Run classification" after "Done". | `C-results-1440.png`, `logs/inter1440.json` (`share` has water 0) | 1440 | Run, compare the Step 3 copy with the legend. | none | content/Research |
| 13 | minor | **Jargon is shown to a customer.** Chips read `DEVICE: CPU`, `TRACKS: 01`, `SELFLEARN/MODEL.PKL`. The page also uses "MASTER", "L1B", "granules", "swath" and "interim mask", and says "Tap or drop" on desktop. On phone the model chip becomes "MODEL LOADED". | `C-results-1440.png`, `L-results-view-390.png` | 1440 | Look at the header and Step 1 to 3. | none | content |
| 14 | minor | **The 5 download icons have no labels at 1440.** Tooltips and the phone menu show raw filenames (`t01_classes.npz`, `t01_conf.tif`) with no explanation. Menu rows are 28 px high. Files do download and open: npz, 2 PNGs and 2 valid GeoTIFFs. | `E-download-icons-1440.png`, `V-phone-download-menu-390.png`, `downloads/` | 1440, 390 | Hover or tap each icon. | none | design/content |
| 15 | minor | **Advanced options mislead.** Choosing GPU is accepted but ignored (the chip still says "Device: CPU", with no warning). A bad custom model path says "could not find model.pkl … needs Sand Creek L1B". | `superseded-424b0ce/screenshots/H-gpu-chose-1440-1440.png`, `H-err-model-bogus-1440.png`; `G-advanced-1440.png` | 1440 | Advanced, choose GPU, Run. | none | build |
| 16 | minor | **The no-data path is unhelpful.** Nothing on load says the data is missing. The track list shows 19 invented tracks. Run says "No MASTER L1B .hdf inputs found. Set a path or upload granules" although the user chose no path. | `superseded-424b0ce/screenshots/S-nodata-idle-1440.png`, `S-nodata-run-1440.png` | 1440 | Hide `l1b/`, open the page, Run. | none | build |
| 17 | minor | **Upload results are labelled badly.** The file list says "1 file selected" with no name. A renamed granule gives the chip `TRACKS: RENAMED.HDF` and (old SHA) a title "Track renamed.hdf: hdf". Step 2 "Pick a track" stays active in upload mode. | `superseded-424b0ce/screenshots/K-upload-selected-1440.png`, `K-upload-result-1440.png` | 1440 | Upload a real granule with a custom name. | none | build |
| 18 | minor | **All-tracks results are awkward.** The chip `TRACKS: 01, 02, 03 …` is truncated. "View another processed track" sits below Advanced options, far from the image. There is no download-all. | `superseded-424b0ce/screenshots/R-all-done-1440.png` | 1440 | Run All tracks. | none | design |
| 19 | minor | **Focus and screen-reader gaps.** Focus drops to BODY when Run disables, and stays there after the run. The progress block is not in an aria-live region (`statChips` is polite, `errorBox` is alert). Text inputs show no focus ring (`outline: none`, border only). | `superseded-424b0ce/logs/kbd1440.json`, `superseded-424b0ce/screenshots/P-kbd-focus-input-1440.png` | 1440 | Tab to Run, press Enter. | none | build |
| 20 | nit | **Idle state looks empty.** "Ready when you are", an empty "What we found" panel with an empty bar, and "Your map will appear here". | `C-idle-1440.png` | 1440 | Open the page. | none | design |
| 21 | nit | **Housekeeping.** Every run leaves a folder in `out/app_runs` (376 MB after about 14 runs). `app.py` hard-codes port 7860. | `logs/server-4967a9c.log` | n/a | n/a | n/a | build |

Console errors: none on any happy path. The only error seen was the expected `400` on the missing-model API call.

## Checked, no bug
- The class shares sum to 100.00%. The panel rounds to 100.1% (rounding only).
- Mouse drag works at 1440 and 768, and touch drag works at 390. The slider clamps to 5–95%, and releasing outside the frame does not stick.
- Double-click on Run sends one POST.
- No horizontal overflow at 390 or 768. Phone header chips and the toggle are fine on 4967a9c.
- The Fire note "interim mask, not the official fire product" is shown.
- Memory in the 19-track run peaked at about 3.9 GB.

## Top 3 fixes that would calm this customer
1. Show the whole track (no crop, correct proportions) in both views. Make the downloads match what is shown.
2. Make Run and the upload path obvious and honest: reachable without a hidden scroller, the drop zone only in upload mode, human error messages.
3. Make progress true (real ETA, "Done" only when the result is shown), and add a plain-English result summary with accuracy caveat.

## Mistake-ledger
- Backup: `/workspace/Lessons.backup-2026-12-05-master.md`
- Rules added to `/workspace/squad/Lessons.md`: see the 2026-12-05 entries in Test, Build, Research and Design plus five log entries.
