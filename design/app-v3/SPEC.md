# Smoke & Fire Map (MASTER classifier app) — v3 design spec

Mockups only. Mock source: `mock/` (index.html, styles.css, app.js). Open `mock/index.html?state=idle|running|done|error-file|error-model`
(extra URL options: `source=file`, `view=grid`, `left=` / `right=` `true|ir|heat|labels`, `zoom=4`, `menu=download|layers`, `panel=data`).
Example values (not real run output): elapsed "0:14", "Stage 4 of 5", file name "notes-renamed.hdf", picked file "MASTERL1B_2668100_11_…".

## Direction in two lines
The map is the page: an Oreana-style hero of the real Sand Creek photo with one amber "Classify Sand Creek" block.
When the run finishes, the camera pulls back to the whole north-up track, the labels wipe in, and you compare any two of the 4 real layers (or see all four).

## References and what was taken
| Mock screen | Based on (Mobbin) | Taken |
|---|---|---|
| Idle 1440 + phone | Leonardo AI hero section `f0466583-705c-43c5-8009-40521d8b8af6` | full-bleed image, one headline, one button |
| Running | Air "Removing background…" `5bb1e64b-a8e9-4f89-b78a-0edbe1638c2e` | status over the dimmed image; Download split button |
| Results 1440 | Leonardo AI Universal Upscaler compare `47b549a4-9c26-488e-a885-b275effe1e3f` | full-width before/after with a centre handle |
| Results 390 | Photoroom iOS before/after `c81968f1-67c1-4652-bd13-bf8595e8605c` | image first, fixed bottom bar with the one action |
| Layer switcher | Apple Map and Directions picker `11007784-71b5-4635-b2da-180125a4d0be` | small popover of real thumbnails + names, current one ringed |
| Any-two compare | Air version compare `efe31c3e-a86b-4880-bb81-0bdcc3d210d3` | one picker per side + a view toggle |
| 4-up | Midjourney Create 2×2 `f25c8669-5994-495c-bf10-d06deb4bd7eb` | equal tiles, thin gutters, captions outside the image area |

Images: `references/` (README.md has links). Oreana template shots: `research/oreana/`.

**Oreana lifts (exact effects):**
- Home hero: full-bleed image, 20% black overlay, 6-col grid, h1 bottom-left, aside col 5–6 with h5 + button, two mono corner labels.
- Navbar: logo left, one mono link right (our "Use your own data").
- Preloader: amber top bar `scaleX`, here driven by the real pipeline fraction.
- Menu: charcoal full-screen panel, huge links bottom-left → our "Use your own data" panel.
- Minimap: thumbnail + amber box → shown only when zoomed in.
- Btn: underline wipe 750 ms `cubic-bezier(0.8,0,0.2,1)` on hover.
- Copy: line rise `power4.out` (`cubic-bezier(0.16,1,0.3,1)`).

**Codegrid lift:** "Website intro animation | clip path animation" (2023-06-25), from `/workspace/squad/design-library/codegrid`: the clip-path wipe is used for the photo → labels reveal.

## Composition and grid
- **Wide** (≥1000×620): one screen, no page scroll.
  - Idle, running and error use a 6-col grid with `--pad clamp(1.25rem, 2.2vw + .3rem, 3.5rem)` and `--gap clamp(1rem, 1.6vw + .2rem, 2.5rem)`.
  - Results stack top to bottom:
    - nav (black);
    - stage = whole track fit to width;
    - map frame row: north + 10 km bar + flight direction | Left ▾ · Compare/All four · Right ▾ | − Whole track +;
    - band `clamp(10.5rem, 20.5svh, 15rem)` on a 12-col grid: stat cols 1–3, legend 4–9, Download + caveat 10–12.
- **Compact** (phone, tablet portrait, 200% zoom): a normal scrolling page.
  - Order: nav, map, frame row (orientation, Compare/All four, Left ▾ Right ▾), summary and legend.
  - A fixed bottom dock holds the one action (Classify, or Download).

## Type scale (clamp) and tokens
| Role | Size |
|---|---|
| h1 | `clamp(2.25rem, 5.6vw, 7rem)`; phone `clamp(2.1rem, 8vw, 3.5rem)` |
| Elapsed numeral | `clamp(5.5rem, 15vw, 18rem)` |
| Stat | `clamp(3.25rem, 5.4vw, 7.5rem)` |
| Error heading | `clamp(2.25rem, 5vw, 6rem)` |
| Own-data options | `clamp(2.25rem, 4.6vw, 6rem)` |
| h5 / body | `clamp(1.05rem, .5vw + .85rem, 1.5rem)` |
| Button label | `clamp(1.1rem, .5vw + .9rem, 1.45rem)` |
| Mono labels (GT America Mono, uppercase) | `clamp(.72rem, .2vw + .5rem, .85rem)` |

- Text face: Neue Montreal 400/500.
- Colours: amber `#ffc32a`, black `#080808`, charcoal `#171717`, grey `#242424`, soft `#c8c8c8`, off-white `#fdfdf9`.
- Radius: 7px.
- Focus ring: `0 0 0 3px #080808, 0 0 0 5px #fdfdf9` (off-white over a black gap, never amber on amber).
- Eases: hop `cubic-bezier(0.75,0,0.1,1)`, power4 `cubic-bezier(0.16,1,0.3,1)`.

## Motion
| What | Trigger | Duration / ease |
|---|---|---|
| Progress bar | each real stage callback | `scaleX` 600 ms hop |
| Camera pull-back (cover → whole track) | state → done | 1.25 s hop on `.track` transform |
| Labels wipe in (`clip-path` inset 100% → split) | state → done | 1.25 s hop, 450 ms delay |
| Divider, handle, frame row fade in | state → done | 600 ms power4, 1.3 s delay |
| Layer swap | pick in the menu | instant (no wipe, so the comparison stays honest) |
| All four ↔ Compare | toggle | instant re-layout; same zoom and centre |
| Menus (Download, layers) | open / close | 300 ms power4 fade + 8 px rise |
| Hero copy | load | line rise 1 s power4 |

`prefers-reduced-motion`: every transition and animation is turned off.

## States
- **Idle:** cover view of the real photo, centred on the fire and plume.
  - Headline: "Where does the smoke end and the fire begin?"
  - Button: "Classify Sand Creek · About 30 s".
- **Running:** image dimmed to 66%.
  - Big "Time so far" numeral.
  - "Stage x of 5 · Track x of y".
  - The 5 real stages (✓ done, → now).
  - Note: one track takes about half a minute; all 19 take about 10 minutes.
  - No ETA countdown.
- **Done:** the results described above.
- **Error, bad file:** "We can't read that file."
  - Names the file, says nothing was changed.
  - Buttons: "Choose another file" and "Use the Sand Creek sample".
- **Error, missing model:** "The map maker isn't set up on this computer yet."
  - Says setup takes about 20 minutes.
  - Buttons: "Check again" (no reload) and "Show me how to set it up".

## Own-data path ("Use your own data")
- One small nav link opens the Oreana menu panel.
- Two big choices: "Sand Creek sample" and "Your own file" (NASA MASTER .hdf). The current one is tagged "Using".
- Picking a file switches the source. The nav then reads "Using: your file · Change", and the button reads "Classify your file".
- "Sand Creek sample" switches back.
- Sample only: "Which part of the flight" (Track 01, about 30 s / All 19 tracks, about 10 min).
- "More settings" (closed by default, plain words):
  - GIS map on/off;
  - which map-maker file;
  - runs on this computer's processor.
- Behaviour: main and nav become inert, focus is trapped, Escape closes, and focus returns to the link.

## Download menu
- One amber "Download ▾" button; the phone has the same button in the dock.
- Formats:
  - Photo · PNG
  - Labelled map · PNG
  - Map for GIS apps · GeoTIFF
  - How sure, per pixel · GeoTIFF
  - Raw numbers · NPZ
- Closed menu is `inert`. Escape closes and returns focus. On phone it opens as a sheet above the dock.

## Legend (smoke rule)
- Four groups, with a share bar over them:
  - **Smoke 45.3%** — haze 44.8 · column 0.5.
  - **Fire 0.6%** — hot spots.
  - **Cloud 0.7%** — thin 0.2 · broken off 0.5.
  - **Land 53.5%** — water: none here.
- The whole bright column joined to the plume is smoke. Cloud is only what has broken off (detached) or a thin high veil.
- Source: live Track 01 re-run (fire 0.59, veil 0.20, smoke 44.76, land 53.49, column 0.51, detached 0.45, water 0). `results/flight_summary.json` is within 0.2 points.
- **Science flag (keep):** the main detached-cloud blob on Track 01 looks like a model error under the rule that the whole bright column tied to the plume is smoke.
  - Size and place: 9,778 px, bbox x 255–404, y 1,348–1,450 on the 716×3,037 swath.
  - It 8-connects to column smoke (62 px) and smoke (442 px).
  - The repo's 5 Dec per-pixel column rule (README: within 200 px ≈ 6.6 km of fire) may relabel part of it. The mock rasters come from the earlier run; re-render before ship.
- Caveat under Download (README figures):
  - "On flights it never saw, it matched NASA's laser check 68% of the time — 45% for thin cloud."
  - "This track was used to teach it."
  - Exact figures: 68.3% on hidden passes, thin cloud 44.6%; flight_summary `held_out: false`.

## Layers (new)
Each track has 4 real layers. All are rendered for Track 01 at native 716×3,037 and regridded with the same method as the other assets (see Registration).

| On screen | What this shows (one line on screen) | Source / formula in the repo | File |
|---|---|---|---|
| **True colour** | What your eye would see from the plane. | `code/app_pipeline.py:161`: R,G,B = bands 5,3,1 (0.65/0.54/0.46 µm reflectance) ÷ own 98th percentile, clip 0–1, ^0.8. Matches the app's own photo exactly (mean abs diff 0.0). | `mock/img/map-photo.*` |
| **Infrared** | Sees through thin smoke. Cloud stays white, plants look green. | `code/make_click_tool.py` "SWIR false colour": R,G,B = bands 21,9,5 (2.16/0.87/0.65 µm), each 2–98% stretch. | `map-swir.*` |
| **Heat** | Ground temperature. Cold cloud tops look dark, hot ground bright. | `code/make_click_tool.py` "11 µm thermal": band 48 brightness temperature (11.22 µm, Planck from `selflearn.load`), 1–99% stretch, grey. | `map-thermal.*` |
| **Labels** | What the app decided for each pixel. | Class codes from the run, colours from `CLASS_INFO` in `app_pipeline.py`. | `map-classes.png` |

- Why these four: the repo's own viewer (`make_click_tool.py`) defines the three image views (true colour, SWIR false colour, 11 µm thermal). The labels are the fourth.
- Other candidates in code/, not used:
  - `make_labeler.py`: 1.93 µm reflectance and physics-mask outlines;
  - `fig_overview.py`: 3.9 µm temperature.
  - See open questions.
- The `figures/v2/*_contact.png` sheets show only 2 rows (true colour over labels).
- Band wavelengths were read from the file (`Central100%ResponseWavelength`).
- Script: `verification/make_layers.py`. It reads the L1B with pyhdf and uses the same load, Planck and stretch as the repo.
- No layer was faked, and none was missing.

### Registration
- All layers share one grid. It is built like `code/write_geotiff.py` / `write_geotiff_track`:
  - KD-tree on (lat, lon·cos lat0) from the file's own PixelLatitude/Longitude;
  - nearest neighbour, cut at 1.5 px;
  - north-up grid 3,080×1,180 at 34.56 m;
  - transparent outside the strip.
- Check: re-gridding the class raster and the app photo through this grid reproduces the existing `map-classes.png` and `map-photo.png` **pixel-for-pixel** (100.0% identical).
- The npz lat/lon equals the HDF lat/lon (max diff 0.0).
- Every layer stacks exactly, so the slider and grid never mis-align.
- Phone: the same rasters turned 90° clockwise (`*-v`). The arrow reads "N →".
- Nothing is stretched. The display scale is uniform: `scale = min(stageW/3080, stageH/1180)`.
- Crops happen only in idle and running (cover). Both layers use the same transform there.

### Interactions
- **Pick sides:** "Left ▾" / "Right ▾" in the frame row each open the layer menu.
  - The menu shows thumbnail, name and one line for each layer.
  - The layer already on the other side is marked "(on the other side)" and can't be picked.
  - Picking swaps that side at once. The handle reads e.g. "Infrared ‹ › Labels".
- **Compare / All four:** a two-button toggle.
  - All four = 2×2 tiles (True colour, Infrared, Heat, Labels), each with its caption.
  - Every tile uses the **same transform**, so zoom, pan and the minimap move all four together (measured: identical transforms at 400%).
  - The handle and the side pickers hide in this view.
- **Zoom and pan** (wide): − / + buttons, Ctrl or pinch wheel to zoom, wheel to pan when zoomed, click or arrow keys on the minimap.
- **Keyboard:**
  | Key | Action |
  |---|---|
  | Handle (role=slider): ← → ↑ ↓ | 2% |
  | Shift + arrow | 10% |
  | PageUp / PageDown | 10% |
  | Home / End | 0 / 100% |
  | Layer menu: ↑ ↓ Home End | move between layers |
  | Layer menu: Enter | pick |
  | Layer menu: Esc or Tab | close, focus returns to the picker |
  | 1–4 (results) | put True colour, Infrared, Heat or Labels on the right side |
  | G | toggle All four |
  | Download menu: Esc | close |
- **Phone:**
  - pickers sit under the map, in two columns with the side name above the layer name;
  - the menu is a sheet above the dock;
  - the 4-up uses the vertical rasters in a 2×2 grid, and the page scrolls.

## Responsive behaviour
- Wide if `innerWidth ≥ 1000 && innerHeight ≥ 620`, else compact.
- Compact uses the vertical maps when portrait and the horizontal maps when landscape. 1280×800 at 200% (= 640×400) is compact with horizontal maps.
- Results on phone: the image comes first, with the whole track at full width (390×1,018). The fire is in the first screen (y 270–433).
- The dock is always on screen. The page bottom padding equals the dock height, so nothing ends up under it.

## SOTD check (honest)
**Verdict: strong Honorable Mention, not yet SOTD.**

What holds up:
- the idle hero (real fire photo, huge question, one amber block, mono corners — true to Oreana);
- the pull-back + clip-path reveal;
- the 4-up of real infrared and heat pictures, which is a genuine "wow" with science behind it.

What keeps it below SOTD:
- results at 2.6:1 leave black bands above and below the strip on 16:10 screens;
- the band still reads a little like a data panel;
- there is no signature interaction beyond the slider, and the static mocks can't show the motion craft judges reward.

Changes the critique caused:
- **Pass 1:** the swath was cropped and rotated. Replaced with ground-true north-up maps and a whole-track fit (Cerberus #1).
- **Pass 1:** contrast failed over bright smoke. Added measured scrims; worst text is now 6.58:1.
- **Pass 2:** UI floated over imagery when zoomed. The nav and frame row are now solid black once results show.
- **Pass 2:** the phone dock had 3 rows (picker, slider, Download). Cut to Download only; pickers moved under the map, and the handle is the slider.
- **Pass 2:** layers. Rejected a sidebar layer list (dashboard creep). Kept two side pickers + one toggle in the existing frame row, so nothing new was added to the layout.
- **Pass 2:** the 4-up first ran under the nav. Tiles now start below the nav and end above the frame row.

Next, to reach SOTD:
- a scroll- or drag-linked "flight" intro along the strip (Oreana minimap as the scrubber);
- the legend numbers counting up on reveal;
- a custom cursor that becomes the handle over the map.

## Cerberus test (Report.md) — the 9 points and how v3 solves them
| # | Problem | Fix in v3 | Evidence |
|---|---|---|---|
| 1 | Cover-crop showed 22%, fire out of frame | Results open at "Whole track": the whole north-up strip fits the stage (zoom to look closer, minimap when zoomed). The default split (30%) puts the divider inside the fire band. | 100.0% of the track inside the stage at 1440, 1280, 1920, 640×400, 390, 320. Fire band x 302–533 of 1440; phone y 270–433 of an 844 first screen. `shots/results-*.png`, `verification/evidence.txt` |
| 2 | Upload vs sample unclear | Source switch in one panel. "Using" tag, "Using: your file · Change" in the nav, "Classify your file" button. One tap back to the sample. | `shots/extra-own-data-your-file-1440x900.png`, `extra-idle-your-file-1440x900.png`. Evidence: switch back → nav reads "Use your own data", focus returns to the link |
| 3 | Run hidden at some sizes / zoom | Wide: the hero button. Compact: a fixed dock. No nested scroll anywhere. | Button topmost and fully on screen at 640×400 (=1280×800 @200%) [20,332,600,56], 390 [20,776,350,56], 320 [20,500,280,56], 1440, 1280. Audit: nested scroll areas = none in all 45 cases |
| 4 | Phone swipe stuck on slider | `touch-action: pan-y` on the stage, `none` only on the handle. Drag starts only from the handle. | Measured: stage pan-y, handle none; a scroll over the map moves the page 0 → 400 px |
| 5 | Slider not keyboard-accessible | Handle is `role=slider` with value text, arrows, Shift, PageUp/Down, Home/End, and the off-white ring. | 30 → 32 → 42 → 0 → 100. Text "30% True colour, 70% Labels". Ring `#080808 3px + #fdfdf9 5px` |
| 6 | Fake 30 s ETA | Real stages from `app_pipeline.tick` (Loading model 0.05 · Reading 0.15 · Building features 0.35 · Predict 0.55 · Done 1.0), shown in plain words. Then track x/y, then elapsed time. Times quoted from the report: 25–31 s per track, 620 s for all. | `shots/running-1440x900.png`, `extra-running-390x844.png` |
| 7 | No plain summary, no caveat, no orientation | "45.3% of this 104 km strip is smoke. Fire covers 0.6%, in the western third." + the README caveat. Map frame shows "↑ N", a 10 km bar and the flight direction. | 10 km = 135.4 px at 1440 (10,000 m ÷ 34.56 m × scale). `shots/results-1440x900.png` |
| 8 | Jargon on screen | L1B, swath, granule, model.pkl and device appear nowhere. The settings panel uses plain words ("map maker", "this computer's processor"). | Scan of visible text in 8 states: none of those words. Only file-format tags (PNG, GeoTIFF, NPZ) in the Download menu |
| 9 | No friendly errors | Two error screens with a clear next step. | `shots/error-bad-file-1440x900.png`, `shots/error-no-model-1440x900.png` |

The report's other items (refresh/back, model training) are out of design scope.

## Open questions
1. **Layers.** The repo has two "4-layer" sets:
   - the click tool: true colour, SWIR false colour, thermal — used here, with labels as the 4th;
   - `make_labeler.py`: true colour, 11 µm, 1.93 µm, mask outlines.
   Confirm which set Hades means.
2. **Idle view.** It crops (cover) as a preview; results always open on the whole track. OK?
3. **Phone map.** It is turned 90° (north to the right) to keep the 2.6:1 strip big. OK, or keep north-up and smaller?
4. **Wording.** Is "map maker" OK in plain words for the model?
5. **Brand.** "Smoke & Fire Map" replaces "MASTER" on screen.
6. **Science flag.** Re-render with the 5 Dec per-pixel column rule before ship (the 9,778 px blob).
7. **Downloads.** They should match the layers on screen. Add Infrared and Heat PNGs to the Download menu?
