"""Build the project record: one chronological story of everything done on the MASTER Sand Creek rebuild,
with every decision, the numbers, and the pictures, so there is something to talk from (Hades, 2026-12-04).

Writes RECORD.md (project root) and pictures/RECORD.html (a gallery that opens in any browser).
Pictures come from the no-loss archive (pictures/), never from out/, so the record never breaks when a figure
is redrawn. "rec:NNN" = image recovered from the working session (the exact version looked at that moment);
"disk:path" = the archived copy of that file (newest version). Times are UTC.
Run:  python -I code/build_record.py   (after archive_pictures.py)
"""
import csv, glob, html, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REC = sorted(glob.glob(os.path.join(ROOT, "pictures", "recovered_from_session", "[0-9]*")))
MAN = list(csv.DictReader(open(os.path.join(ROOT, "pictures", "MANIFEST.csv"), encoding="utf-8")))

def pic(ref):
    """Return path relative to pictures/ for a 'rec:NNN' or 'disk:path' reference."""
    kind, key = ref.split(":", 1)
    if kind == "rec":
        f = next(p for p in REC if os.path.basename(p).startswith(key + "_"))
        return "recovered_from_session/" + os.path.basename(f)
    rows = [r for r in MAN if r["source"] == key]
    if not rows: raise SystemExit(f"not archived: {key} (run archive_pictures.py)")
    return max(rows, key=lambda r: r["archived_at"])["archived_as"]

# (when UTC, title, what we did / found, decision (or ""), [(picture ref, caption)])
E = [
("2026-12-03 ~21:00", "Started over from the raw data",
 "The handoff's numbers could not be checked, so everything was rebuilt from the 19 raw MASTER L1B granules of flight "
 "26-681-00. All 19 SHA-256 hashes matched the repo inventory. The SIT-FUSE weights were loaded with a restricted "
 "unpickler because they were downloaded files. Flight 26-691-00 was never downloaded or touched.",
 "Hades: work on the D: disk.",
 [("rec:001", "Track 09 overview: true colour and the first look at the plume.")]),
("2026-12-03 ~21:20", "SIT-FUSE clusters cannot draw the cloud edges",
 "We ran the original SIT-FUSE DBN and checked, for track 09, the best any naming of its clusters could do against "
 "the 11 µm cold mask. The best-case IoU is 0.36 with parent clusters and 0.55 with fine clusters. Even perfect "
 "naming cannot hold the edges, so cluster naming was dropped as the edge method.",
 "",
 [("rec:002", "Track 09 zoom (lines 1700–2950): cluster edges against the real cloud edges, first view."),
  ("rec:003", "The same zoom, redrawn.")]),
("2026-12-03 ~21:21", "The instrument separates the targets directly",
 "Three channels split the scene. Each target was checked by BT 11.2 µm, 1.93 µm reflectance and BT11−BT12:\n\n"
 "| target | BT 11.2 µm | 1.93 µm | BT11−BT12 |\n|---|---|---|---|\n"
 "| column top | 252 K | 0.107 | 0.3 |\n| detached puff | 264 K | 0.06 | 2.0 |\n"
 "| veil | 285 K | 0.021 | 1.8 |\n| smoke | 298 K | 0.011 | |\n\n"
 "B31 (3.9 µm) is clipped at 299.92 K on 24 % of track 09, so it is used only for fire.",
 "Hades: the fire-connected column, turret tops included, is SMOKE. The track 09 physics outlines are accepted. "
 "The 8 CLOUD clicks on the column are relabelled SMOKE in labels v2. The thermal work continues.",
 [("rec:004", "Physics-only mask on track 09, first version."), ("rec:005", "Physics-only mask on track 09, revised."),
  ("rec:006", "Physics-only mask on track 13."), ("rec:007", "Track 18 overview."), ("rec:008", "Physics-only mask on track 18.")]),
("2026-12-03 ~22:00", "The old clicks could not be used",
 "Hades's 52 clicks were made on the old class4 grid, whose georeference is lost. Three different ways of mapping "
 "them to the swath all failed, so they cannot score anything.",
 "Hades: build a model that learns by itself, with no hand labels.", []),
("2026-12-03 ~22:55", "A self-learning model, taught by physics",
 "Physics tests label only the pixels where independent tests agree (cold top, veil, smoke, land). Edges and "
 "ambiguous pixels are left for the model. A gradient-boosting model then learns from 68 features per pixel. "
 "Tracks 05, 09, 13 and 18 are held out and never trained on. A physics gate stops the model calling cloud or veil "
 "on warm, dry pixels.",
 "",
 [("rec:009", "Track 09 teacher: the physics auto-labels (dark = left for the model)."), ("rec:010", "Track 18 teacher."),
  ("rec:011", "Track 09, held out: the first model map (zoom from line 1600).")]),
("2026-12-03 ~23:10", "Self-training rejected",
 "We let the model label pixels it was confident about and retrain on them. It drifted: veil grew to about 20 %, then "
 "thin smoke turned into land. Only the round-0 model ships.",
 "",
 [("rec:012", "Track 09: round 0 against round 2. The drift is visible.")]),
("2026-12-03 ~23:15", "Thin smoke over land",
 "Thin haze was being called land. We added a dark-target 'blue excess' test: thin smoke adds blue light over ground "
 "that 2.16 µm still sees clearly. A view-angle 'smile' of 0.03–0.05 across the swath was found and corrected.",
 "Hades: thin haze over land counts as SMOKE.",
 [("rec:013", "Track 05, held out: before the thin-smoke fix."), ("rec:014", "Track 18, held out: before the fix."),
  ("rec:015", "Track 18, held out: after the fix."), ("rec:016", "Track 05, held out: after the fix.")]),
("2026-12-03 ~23:30", "Track 18: is the dark bluish area smoke?",
 "Repeat-pass test: the blue excess at the same ground rises and falls with fire activity across the passes. "
 "Ground does not do that; smoke does.",
 "Hades: it is thin smoke (accepted after the test).",
 [("disk:out/final/repeat_pass_test.png", "Repeat-pass test: blue excess over the same ground, pass by pass.")]),
("2026-12-03 ~23:46", "Interim fire layer",
 "The official v0 fire rasters cannot be used because their grid's georeference is lost. A MODIS-style hot-pixel mask "
 "stands in: BT3.9 > 360 K, or BT11 > 320 K, or a contextual hot pixel. Fire overrides every other class.",
 "Hades: use the physics hot-pixel mask as the INTERIM fire layer, and swap in v0 when its GeoTIFFs turn up.",
 [("rec:017", "Track 09 with the interim fire layer.")]),
("2026-12-03 evening", "Checkpoint and pull request",
 "We wrote a full local checkpoint with SHA256SUMS and pushed the code, figures and results to PR #2 "
 "(acheronx0577/master-wildfire). L1B data, weights, labels and maps stay out of git.",
 "Hades approved each push.", []),
("2026-12-04 ~00:10", "Finishing pass: water, veil, GeoTIFFs, click tool",
 "WATER: the v3 lake rule was ported. It finds one lake at 45.54 N 113.62 W on tracks 02–08 and is allowed only next "
 "to a physics-confirmed body.\n\n"
 "VEIL: widening its teacher sprayed speckle and was reverted. We kept a 25 px despeckle step.\n\n"
 "GeoTIFFs: EPSG:4326, about 33 m, written for all 19 tracks.\n\n"
 "Click tool: a blind labeller on the swath grid. It never shows the model, and clicks are saved in the model's own "
 "pixel grid.",
 "Hades: finish it all.",
 [("rec:018", "Track 09, held out: widened veil (speckle; rejected)."), ("rec:019", "Track 09, held out: reverted plus despeckle (kept)."),
  ("rec:020", "The blind click labeller (SWIR view) during testing.")]),
("2026-12-04 ~03:35", "First check against Hades's clicks",
 "55 clicks on track 01, then 67. Thick smoke: 88 %. Thin smoke: 59 %; 16 misses were called land at 100 % "
 "confidence. The misses are faint smoke over bright ground, and no colour test separates them from land.",
 "Hades: the missed pixels ARE smoke (thick and thin); the land is only what lies beneath.",
 [("rec:021", "Track 01: Hades's clicks. Green = model agrees, red = model says land.")]),
("2026-12-04 ~03:40", "Column rule: 15 px → 200 px",
 "12 thermal-view clicks on the cold pyrocumulus tops were called detached cloud. They sat 82–188 px from the nearest "
 "hot pixel. Linking tops to the fire through the plume was rejected: it swallowed track 09's accepted puffs. "
 "A 200 px (about 6.6 km) radius fixes track 01 (11/12 column clicks) and leaves track 09 unchanged, because its "
 "nearest puff is 236 px away. The margin is thin.",
 "Hades: the 12 clicks are COLUMN_SMOKE (the wrong key was selected); apply 200 px.",
 [("rec:022", "Radius test, first draw (diamond distance bug: 188 px counted as more than 200)."),
  ("rec:023", "Radius test, true distance. Magenta = becomes column at 200 px.")]),
("2026-12-04 ~04:20", "Option A: Hades's clicks train the model",
 "Clicks alone did not generalise: 9–10/15 on unseen clicks. The physics teacher labelled look-alike pixels near "
 "plumes as land.\n\n"
 "Fix 1: no physics land within 30 px of a plume. That gave 12/15 thin smoke on unseen clicks.\n\n"
 "Then the model overreached and turned the clear bright valley on track 01 into smoke.\n\n"
 "Fix 2: a plume guard. Smoke more than 100 px from any plume, with no smoke signal of its own, falls back. "
 "Its first version wrongly turned a patch inside track 13's plume into land, and was fixed.\n\n"
 "Final result: on held-out tracks, land → smoke 1.4–2.3 % and smoke → land 0 %.",
 "Hades: A, use my clicks.",
 [("rec:024", "Change map, first try: 12 % of track 01 flipped, including the clear valley (rejected)."),
  ("rec:025", "With the plume guard, first version: the track 13 in-plume patch (green) wrongly turned to land."),
  ("rec:026", "Final: guard plus own-signal test. Changes only along plume edges.")]),
("2026-12-04 ~05:00", "Fire mask flagged hot ground: fixed",
 "Track 01's interim fire share (2 %) is mostly the BT11 > 320 K test alone. Those pixels show only about 4.6 K of "
 "3.9 µm excess, against about 32 K for real fire. They are sun-heated ground or burn scar. Requiring BT3.9 − BT11 > 10 K "
 "for that test takes track 01 from 1.99 % to 0.61 % and track 02 from 1.22 % to 0.48 %, and leaves track 09 unchanged.",
 "Hades: apply the fix. Applied: fire is now 0.48–0.80 % on every track.",
 [("disk:out/final/fire_mask_fix_test.png", "Red = still fire, cyan = removed (hot ground with no 3.9 µm excess).")]),
("2026-12-04", "Every picture kept",
 "A no-loss archive was built: append-only and content-addressed, holding every image on disk, every version in git "
 "history, and every image viewed during the session (recovered from the transcript). It now runs automatically "
 "before any script redraws a picture.",
 "Hades: do not lose a single picture; track everything so we have something to talk about.", []),
("2026-12-04", "Is it stable enough to scale up?",
 "Retrained with 3 other random seeds: 99.0–99.3 % of held-out pixels stay the same (IoU 0.95–0.99 for the big classes). "
 "Detached cloud on track 09 is the least stable (IoU 0.80–0.91). Moving each hand-set rule by about 25 % changes at most "
 "0.16 % of pixels. So the model is stable, but stable is not the same as right: the open question is accuracy, not noise.",
 "Hades asked whether to rent a GPU now. Answer: not yet; the limit is the teacher and the referee, not compute.", []),
("2026-12-04", "First autonomous loop (clicks as referee): stopped",
 "A loop was built that changes one setting at a time, retrains, and keeps the change only if more held-back clicks come "
 "out right. It crashed at its baseline on a Windows file lock. More importantly, its only referee was Hades's clicks.",
 "Hades: clicking every round defeats the point of self-training, and I am not an expert grader. "
 "Decision: stop it; grade against instruments instead; clicks become one reviewer's opinion.", []),
("2026-12-04", "CPL lidar as an independent referee",
 "The lidar on the same aircraft records which layer is on top at nadir. Its public quicklook image was decoded into about "
 "3000 columns, time-matched to MASTER (position check within 0.06–0.46 km). The shipped model agrees 59 % (63 % balanced). "
 "Clear: 90 %. Smoke aerosol: 72 % (misses a 4.5–5.6 km haze on tracks 01–07, which confirms Hades's thin-smoke clicks). "
 "Cloud: 27 % (thin water/ice cloud above the smoke is called smoke: VEIL is the weakest class).",
 "Even-numbered passes may steer changes; odd-numbered passes are kept as the hidden test.",
 [("disk:out/cpl/cpl_vs_master.png", "Top: lidar's top layer at nadir. Bottom: the model at the same spots.")]),
("2026-12-04", "Multi-pass background: did not work for the haze",
 "Idea: the ground stays and smoke moves across 19 passes, so each spot's clearest pass gives its own background. "
 "Result: it catches 1 of Hades's 16 haze misses. The haze is a persistent layer that never leaves, so it is in the "
 "background too. A pre-fire clear-day image (Sentinel-2) would be needed.",
 "Kept as a clear-ground check, not used in training. Sentinel-2 needs Hades's OK.", []),
("2026-12-04", "GOES-18 satellite as a second referee",
 "NOAA's operational smoke, cloud and fire products (public, no login) for the scan nearest each pass, compared per 3 km "
 "GOES pixel. Where GOES says smoke, the model has smoke 98.6 % of the time. Where the model is clear, GOES says smoke "
 "only 0.2 %. Model cloud confirmed by GOES 83 %. Fire agrees about 55 % both ways (3 km pixels vs 33 m; GOES misses "
 "small fires and the thick plume is often called cloudy by GOES). GOES is conservative: it flags only 14 % of what the "
 "model calls smoke, so it serves as a guardrail, not a target.",
 "Used as guardrails in the new loop.",
 [("disk:out/goes/goes_vs_master.png", "Top: the model per GOES pixel. Bottom: GOES-18 (red fire, cyan cloud, tan smoke, yellow probably cloudy, green clear).")]),
("2026-12-04", "New autonomous loop, graded by instruments",
 "Each round it changes one setting (model settings or a physics-teacher threshold), retrains, maps all 19 tracks and "
 "scores itself against the lidar on even passes. It keeps a change only if that score improves by more than 0.5 points "
 "and the guardrails hold: GOES smoke/clear/cloud not worse, lidar clear not worse, no class collapses, confidence high, "
 "and the model still matches its physics teacher. The odd passes are a hidden test that warns of overfitting. "
 "Its first move is to try training without Hades's clicks. It never touches the shipped maps.",
 "Hades approved the plan. The champion becomes the shipped model only after Hades says so.", []),
("2026-12-04", "Sentinel-2 clear-day background",
 "Smoke-free dates were picked by Sentinel-2's own aerosol band: 11 July was the cleanest (0.087); 10 August, the day "
 "before the flight, was already smoky (0.35). A by-product: MASTER and Sentinel-2 line up within 20 m, so the "
 "geolocation is good. The test itself: Hades's 17 haze misses stand out about 0.03 above clear land with ANY background, "
 "with or without Sentinel-2 (16 of 17 caught either way). So the background was never the problem; the teacher's "
 "thin-smoke cut (0.045) was too high for this haze.",
 "Hades approved the download. Result: the loop now tries lower thin-smoke cuts, judged by the lidar and GOES.",
 [("disk:out/s2bg/t01_s2excess.png", "Track 01: old single-pass excess vs excess over the Sentinel-2 clear day. Cyan + = haze clicks the old model missed.")]),
("2026-12-04", "Lowering the haze cut: the lidar says no",
 "Following the Sentinel-2 result, the loop tried calling fainter haze smoke (cut 0.03, then 0.025). Both made the lidar "
 "score worse on the steering and the hidden passes, mostly by calling smoke where the lidar sees clear air. The cut stays at 0.045.",
 "Decided by the instruments, not by hand.", []),
("2026-12-04", "Thin cloud over smoke: found and fixed",
 "Where the lidar sees cloud on top (tops 6-9.5 km), MASTER's 1.88 µm water-vapour band lights up (only high things "
 "reflect there) and the 5.26 µm band reads colder than clear sky. The old cloud rule used a weaker band and excluded "
 "clouds warmer than 290 K, which is half of them. A new rule was fitted on the even passes and checked on the odd ones. "
 "The loop accepted its stricter version: lidar agreement 66.4 -> 73.3 % on the steering passes and 61.4 -> 67.1 % on "
 "the hidden ones; thin cloud found 29 -> 56 %. The looser version scored higher but took too much real smoke "
 "(GOES check failed), so it was rejected.",
 "Hades: 'whatever best'. Shipped: no clicks in training + the thin-cloud rule. Old maps backed up.",
 [("disk:out/instloop/iter06_vs_iter01.png", "Change from the new rule. Blue = became thin cloud/veil (over the plume sheets of tracks 05, 09, 13); magenta = became smoke (track 01 east, where Hades clicked haze).")]),
("2026-12-04", "Better than SIT-FUSE?",
 "SIT-FUSE was run on all 19 tracks and given the most generous naming possible: the lidar itself named its clusters (even passes). "
 "On the hidden odd passes: overall 62.6 % (SIT-FUSE) vs 64.4 % (ours); balanced 54.1 % vs 67.1 %. Ours is far better at clear "
 "ground (88 vs 32 %); SIT-FUSE is better at thin cloud (57 vs 45 %) and slightly at smoke (73 vs 69 %).",
 "Ours is better overall. SIT-FUSE's clusters hold thin-cloud information worth fusing in.",
 [("disk:out/sitfuse_compare/compare.png", "Same 1571 lidar columns (odd passes): SIT-FUSE named by the lidar vs our model.")]),
("2026-12-04 ~14:00", "Fusing SIT-FUSE into our model: close, not adopted",
 "SIT-FUSE's clusters were given meanings from the lidar (steering passes only) and fed into our model, first as an extra "
 "input (no change), then also as a thin-cloud hint for the teacher. The hint traded smoke for thin cloud about one for one "
 "on the steering passes (73.3 -> 73.5 %, below the 0.5-point bar), but lifted the hidden passes 67.1 -> 70.1 %. A looser "
 "version took too much smoke (GOES check failed).",
 "Rule kept: the hidden passes never decide. Champion unchanged; fusion stays available, switched off.", []),
("2026-12-04 ~15:00", "Left-edge thin-cloud specks: real cloud",
 "The VEIL specks at the left edge of tracks 05 and 09 were checked against the 1.88 µm band and the 5.26 µm depression. "
 "They sit where both signals say thin high cloud, so they are real cloud, not an edge artefact.",
 "No change: the specks stay.", []),
("2026-12-04 ~15:30", "Lidar faint-layer filter (1064 nm)",
 "The lidar sees layers too faint for any passive imager. Backscatter strength was read from the public CPL 1064 nm "
 "quicklook. Leaving out top layers weaker than 0.003 /sr/km: overall 64.9 -> 73.6 %, smoke on top 67.9 -> 85.2 %, "
 "balanced 69.9 -> 76.2 %. Thin cloud stays at 52 %: those misses are genuine.",
 "Many apparent misses are invisible to MASTER; the real gap is thin cloud.",
 [("disk:out/cpl/strength.png", "Agreement per lidar class as faint top layers are left out.")]),
("2026-12-04 ~16:00", "Third referee: GOES-18 cloud-top height (ACHA)",
 "ACHA was never used for tuning. With a parallax correction for 7.5 km cloud tops: GOES high cloud called cloud by the "
 "model went 17 -> 32 of 63 pixels (27 -> 51 %) with the thin-cloud rule, and 0 of 142 no-cloud pixels were called cloud. "
 "Fusion scored 33 of 63: one pixel, a tie.",
 "The thin-cloud rule is independently confirmed. Fusion is undecidable and stays off.", []),
("2026-12-04 ~16:30", "Fire check against GOES-18",
 "87.7 % of GOES fire pixels have MASTER fire within one ABI pixel. The rest are GOES detections kept by its time filter, "
 "with no MASTER heat under them.",
 "Fire mask is consistent with GOES.", []),
("2026-12-04 ~22:15", "AGU slide deck",
 "A 12-slide deck built from this record: the problem, the referees, the results, the SIT-FUSE comparison, the negatives.",
 "", []),
("2026-12-04 ~23:30", "One-time test on another flight: 26-691-00 (8 Sep)",
 "Hades: 'Yes, run it'. The shipped model ran frozen on the 9 tracks of 26-691-00 (public L1B; nothing learned from it). "
 "The scene is different: the CPL lidar sees aged smoke at 11-12 km over 81 % of the flight, and no fire. Lidar agreement "
 "20.6 % (balanced 49.9 %): the model calls 75 % of that high smoke clear. GOES smoke found 11.6 % (was 96.7 %). A solar "
 "hot spot on tracks 06/07 is called thin cloud: GOES cloud-top height false alarms 28 % (was 0). What carries: clear ground "
 "98 %, cumulus on track 01, GOES-confirmed cloud 87.5 %, no false fire.",
 "The model is specific to plume smoke over an active fire. Nothing is tuned on this flight: it stays the honest test.",
 [("disk:out/f691/flight_contact_sheet.png", "26-691-00, shipped model applied frozen. Top: true colour; bottom: classes."),
  ("disk:out/f691/cpl/cpl_vs_master.png", "26-691-00 lidar top layer (gold = the high smoke layer) vs the model at nadir.")]),
("2026-12-05 ~01:00", "Fixes, and two fresh flights (28 Aug, 10 Sep)",
 "Hades: 'fix it so we can merge'. The 8 Sep false cloud was low sun (76-91 deg from zenith; training saw 32-75), not a hot "
 "spot. New sun-angle guard: such pixels are 'not classified' (0 Sand Creek pixels change). New flag for tracks unlike the "
 "training. On 8 Sep (re-run, not blind) false cloud vs GOES cloud height falls 28 -> 11 %. Fresh fire flight 28 Aug: GOES "
 "smoke found 80 %, high cloud 94 % with no false alarms. Fresh smoke-free flight 10 Sep: clear 91 %, no false smoke; but open "
 "ocean and marine haze off California are called land.",
 "Guard and flag shipped. Left for Hades: the column rule turns cumulus near small hot spots into column smoke (28 Aug); "
 "ocean; aged high smoke.",
 [("disk:out/f0828/flight_contact_sheet.png", "28 Aug (fresh): plumes on tracks 12-20 mapped as smoke; orange cumulus on 05-10 is the open column-rule question."),
  ("disk:out/f0910/flight_contact_sheet.png", "10 Sep (fresh test): ocean and marine haze on tracks 06-09 called land.")]),
("2026-12-05 ~03:00", "Model v2: VIIRS fire referee, three physics fixes, blind test on two new flights",
 "Hades: 'merge and start steps 1 and 2'. PRs #1/#2 merged. New referee: VIIRS 375 m fire (NOAA public). It confirms 96 % of "
 "Sand Creek fire, and showed the 28 Aug false fires were sunlit hot ground. Fixes: the warm-ground fire test must stand out from "
 "its surroundings; the column rule keys on the fire mask, not on any ground above 320 K; an open-sea water branch. "
 "Multi-flight training failed a lidar guardrail and was rejected. Sand Creek: lidar 73.2 / 68.3 % (was 73.3 / 67.1), odd-pass "
 "clear 88 -> 92 %. Fire precision on 28 Aug 72 -> 95 % with the same recall. 10 Sep: ocean is water, lidar clear 91 -> 99 %. "
 "Blind flights (once): 20 Aug lidar 46 %, GOES smoke 77 %; 26 Aug lidar 71 %, GOES cloud height 92 %; fire VIIRS-confirmed "
 "85 -> 88 % and 63 -> 86 %.",
 "v2 shipped (v1 kept). Left for Hades: column rule per connected cloud body; high cloud on 20 Aug; aged high smoke.",
 [("disk:out/blind/f0820_v2/flight_contact_sheet.png", "20 Aug (blind), v2: smoky flight; GOES finds 77 % of its smoke in MASTER."),
  ("disk:out/blind/f0826_v2/flight_contact_sheet.png", "26 Aug (blind), v2: cloudy flight; lidar 71 %, GOES cloud height 92 %."),
  ("disk:out/v2f0910/flight_contact_sheet.png", "10 Sep with v2: the ocean is now water.")]),
("2026-12-05 ~05:30", "Column rule per pixel",
 "Hades: 'per-pixel'. Before, a whole connected cloud body became column smoke if any edge was within 200 px of fire. Now only "
 "the cold-top pixels within 200 px are column smoke; the rest of the same body is detached cloud. Post-processing only: the "
 "trained model is unchanged. Column smoke with a VIIRS fire within the radius, pixel by pixel: 20 Aug 23 -> 40 %, 26 Aug "
 "5 -> 32 %, 28 Aug 16 -> 65 %. 26 Aug: MASTER smoke where GOES says cloudy 1222 -> 229 ABI pixels; GOES-confirmed detached "
 "cloud 91.6 -> 93.3 % (20 Aug 26.3 -> 25.0 %). Lidar unchanged (it scores column and detached alike). Sand Creek: all "
 "guardrails pass; 47 % of column pixels become detached cloud, including the downwind tails of the track 01 and 06 columns.",
 "Shipped as the default (switch column_per_pixel; v2 per-body kept in out/final_v2_2026-12-05). Open for Hades: tails of "
 "drifting column tops past 200 px are now detached cloud.",
 [("disk:out/colpp/column_pp_compare.png", "Top: per cloud body (v2). Bottom: per pixel. Sand Creek 01, 06, 09; 26 Aug t10; 28 Aug t06.")]),
("2026-12-05 ~08:45", "AGU deck updated",
 "Hades: 'update deck'. New slide 'Column smoke now stays near the fire' (after the v2 blind test) with the before/after maps "
 "and VIIRS numbers; the flight slide now shows the v2 per-pixel maps; 'still open' notes and the Next takeaway now name "
 "high cloud on 20 Aug, aged high smoke and drifting column tops.",
 "", []),
]

STATE = [
("Current model", "v2 (2026-12-05): VIIRS-checked fire mask with a context test, column rule keyed on the fire mask and applied per pixel, open-sea water. Physics teacher only (clicks dropped: they are one reviewer's opinion), gradient boosting on 65 "
 "features, plus the thin-cloud-over-smoke rule (1.88 µm and 5.26 µm, tuned by the lidar). Column radius 200 px, "
 "30 px no-land gap, 100 px plume guard, interim fire mask."),
("Held-out shares (%)", "05: column 2.2 / cloud 6.1 / veil 8.8 / smoke 40.3 / land 42.1. "
 "09: 1.6 / 3.1 / 19.7 / 31.1 / 43.8. 13: 1.2 / 2.9 / 15.3 / 47.9 / 32.0. 18: 0.2 / 0.2 / 0.3 / 78.9 / 19.9 (v2, per-pixel column rule)."),
("Honest score so far", "Lidar (CPL) hidden passes: 67 % (was 61 %); thin cloud 45 %, smoke 69 %, clear 88 %. "
 "GOES-18: finds 96.7 % of GOES smoke; 0.2 % of clear calls are GOES smoke. Knob tuning has stalled at this level."),
("Checks done", "26-691-00 one-time test: lidar 20.6 % (balanced 49.9 %), GOES smoke found 11.6 %. Left-edge specks are real cloud. Faint-layer filter: 74 % overall, 85 % smoke. ACHA confirms the "
 "thin-cloud rule (27 -> 51 %, no false alarms). Fire: 87.7 % of GOES fire within one ABI pixel."),
("Open", "Thin-cloud misses (52 %) need new information. Still open (Hades): column-top tails past 200 px (now detached cloud), high cloud on 20 Aug, aged high smoke. Repo visibility. PRs #1/#2 merged."),
]

def md():
    out = ["# MASTER Sand Creek rebuild: the record", "",
           "Flight 26-681-00 (19 tracks). Every step, every decision by Hades, every number, every picture. Times are UTC.",
           "The full gallery is `pictures/RECORD.html`; the decision log with detail is `FINDINGS.md`.", "",
           "## Where we are now", ""]
    out += [f"- **{k}:** {v}" for k, v in STATE] + ["", "## Timeline", ""]
    for when, title, what, dec, pics in E:
        out += [f"### {when}: {title}", "", what, ""]
        if dec: out += [f"**Decision:** {dec}", ""]
        for ref, cap in pics: out += [f"![{cap}](pictures/{pic(ref)})", f"*{cap}*", ""]
    return "\n".join(out)

def page():
    css = ("body{font:15px/1.55 system-ui,sans-serif;max-width:1100px;margin:auto;padding:24px;background:#fafaf8;color:#1b1b1b}"
           "h1{margin-bottom:4px}.e{background:#fff;border:1px solid #e3e1da;border-radius:10px;padding:16px 20px;margin:18px 0}"
           ".w{color:#777;font-size:13px}.d{background:#fff6dd;border-left:4px solid #e0a800;padding:8px 12px;margin:10px 0}"
           "figure{margin:12px 0}img{max-width:100%;border:1px solid #ddd;border-radius:6px}figcaption{font-size:13px;color:#555}"
           "table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:3px 8px}")
    def para(t):
        out = []
        for block in t.split("\n\n"):
            if block.startswith("|"):
                rows = [r.strip("|").split("|") for r in block.splitlines() if not set(r) <= set("|-")]
                out.append("<table>" + "".join("<tr>" + "".join(f"<td>{html.escape(c.strip())}</td>" for c in r) + "</tr>" for r in rows) + "</table>")
            else: out.append(f"<p>{html.escape(block)}</p>")
        return "".join(out)
    h = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>MASTER Sand Creek rebuild: record</title><style>{css}</style></head><body>",
         "<h1>MASTER Sand Creek rebuild: the record</h1><p class='w'>Flight 26-681-00, 19 tracks. Times UTC. Click a picture to open it full size.</p>",
         "<div class='e'><h2>Where we are now</h2>" + "".join(f"<p><b>{html.escape(k)}:</b> {html.escape(v)}</p>" for k, v in STATE) + "</div>"]
    for when, title, what, dec, pics in E:
        h.append(f"<div class='e'><div class='w'>{html.escape(when)}</div><h2>{html.escape(title)}</h2>{para(what)}")
        if dec: h.append(f"<div class='d'><b>Decision:</b> {html.escape(dec)}</div>")
        for ref, cap in pics:
            p = pic(ref); h.append(f"<figure><a href='{p}'><img src='{p}' loading='lazy'></a><figcaption>{html.escape(cap)}</figcaption></figure>")
        h.append("</div>")
    h.append("<p class='w'>Every picture ever made in this project, with all versions: pictures/MANIFEST.csv.</p></body></html>")
    return "".join(h)

open(os.path.join(ROOT, "RECORD.md"), "w", encoding="utf-8").write(md())
open(os.path.join(ROOT, "pictures", "RECORD.html"), "w", encoding="utf-8").write(page())
print("wrote RECORD.md and pictures/RECORD.html:", len(E), "entries,", sum(len(e[4]) for e in E), "pictures")
