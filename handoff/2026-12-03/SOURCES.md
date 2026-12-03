# Sources

Every paper, dataset, product, repository, and URL that the existing report files on disk actually used or cited. Written 3 December 2026 (America/Los_Angeles). **No URL was invented.** If a report cites a work but does not record a URL, that row is marked **no verified URL in the report files**.

On-disk reports used to build this list (under the working tree `/workspace/master-fire/`):

- `research/self_supervised_smoke.md` (main literature note, 2 Dec 2026)
- `research/real_figs/captions.md` (published tomography figure sources)
- `tomography/REPORT.md`
- `v4_plan/DATA_INVENTORY.md`
- `v4_plan/FEASIBILITY_3D.md`
- `v4_plan/referee_trust.md`
- `zeroshot/RESULTS.md`
- `vast_run_26-681-00/v8/RESULTS_v8.md` and the other version RESULTS / README files
- repository `README.md` (SIT-FUSE and weight pins)

**About “ART-65..70” reports:** no files named ART-65, ART-66, ART-67, ART-68, ART-69, or ART-70 were found on disk in this working tree. The sources below are taken from the research and inventory reports that *do* exist, which is where those research tasks wrote their citations.

Contact names and emails are omitted from this list. Documentation URLs are copied exactly as they appear in the report files.

---

## 1. This project and the base model

| Source | URL or pin (as recorded) | Where cited / used |
|---|---|---|
| Private project repo | https://github.com/acheronx0577/master-wildfire | this repository (kept separate from the public showcase site) |
| SIT-FUSE code | https://github.com/nlahaye/SIT_FUSE @ `e961d28fb0cade78b5d577c2d7750a53d7a459d4` | repo `README.md` |
| FIREX-AQ 2019 MASTER DBN weights | https://huggingface.co/njlahaye/FIREX_AQ_2019_Fire_Smoke @ `da6b863aa994a3cf5b2c6692f3deb7698a5459c4` (`MASTER/` folder only) | repo `README.md`; `research/self_supervised_smoke.md` |
| LaHaye et al., *Remote Sensing* 17, 1267 (2025) — SIT-FUSE paper | https://www.mdpi.com/2072-4292/17/7/1267 and https://arxiv.org/html/2501.15343 | `research/self_supervised_smoke.md` |
| SIT-FUSE project page | https://ml.jpl.nasa.gov/autonomies/sitfuse.html | `research/self_supervised_smoke.md` |
| SIT-FUSE post-processing docs (context assignment) | https://nicks-personal-organization-2.gitbook.io/sit-fuse/user-guide/post-processing/what-is-context-assignment | `research/self_supervised_smoke.md` (documentation URL as recorded) |
| SIT-FUSE GeoTiff generation notes | https://nicks-personal-organization-2.gitbook.io/sit-fuse/user-guide/post-processing/wildfire-example/geotiff-generation | same |
| SIT-FUSE zonal histogram notes | https://nicks-personal-organization-2.gitbook.io/sit-fuse/user-guide/post-processing/wildfire-example/zonal-histogram | same |
| FIRE-D labels (generated with SIT-FUSE; not independent smoke truth) | https://github.com/Fire-D-Dataset/FIRE-D | `research/self_supervised_smoke.md`; `v4_plan/DATA_INVENTORY.md` |

---

## 2. MASTER / INSPYRE flight data

| Source | URL (as recorded) | Where cited / used |
|---|---|---|
| MASTER flight 26-681-00 page (19 tracks, 11 Aug 2026) | https://asapdata.arc.nasa.gov/sensors/master/data/flt_html/2668100.html | `research/self_supervised_smoke.md`; `v4_plan/DATA_INVENTORY.md` |
| MASTER L1B tarball used on the box | https://asapdata.arc.nasa.gov/share/INSPYRE/MASTERL1BV01_20260811.tgz | `tomography/REPORT.md` |
| MASTER missions index | https://asapdata.arc.nasa.gov/sensors/master/missions.html | `v4_plan/DATA_INVENTORY.md` (also lists 26-682-00; L1B for that flight was not used) |
| NASA Earthdata MASTER instrument page | https://www.earthdata.nasa.gov/data/instruments/master-spectrometer | `research/self_supervised_smoke.md` |
| ORNL DAAC MASTER RSL guide (August 2001) | https://daac.ornl.gov/MASTER/guides/MASTER_RSL_August_2001.html | `research/self_supervised_smoke.md` |
| NASA Earth Observatory, Sand Creek fire cloud with a pileus, 29 Sep 2026 | https://science.nasa.gov/earth/earth-observatory/fire-cloud-with-a-pileus-on-top | `research/self_supervised_smoke.md`; `v4_plan/FEASIBILITY_3D.md` |
| FIREX-AQ campaign page | https://www.earthdata.nasa.gov/data/projects/firex-aq | `v4_plan/DATA_INVENTORY.md` |
| FIREX-AQ campaign user guide (PDF) | https://asdc.larc.nasa.gov/wagdocuments/520/FIREX-AQ_Campaign_User_Guide.pdf | `v4_plan/DATA_INVENTORY.md` |
| eMAS FIREX-AQ 2019 home (request-only; not used) | https://asapdata.arc.nasa.gov/emas/data/deploy_html/firex-aq_home.html | `v4_plan/DATA_INVENTORY.md` |

Band centres used in this project come from the track 09 L1B manifest on the box, not from a second published table.

---

## 3. Smoke / cloud physics and operational products

| Source | URL (as recorded) | Where cited / used |
|---|---|---|
| MOD35 Collection 6.1 ATBD | https://modis-atmosphere.gsfc.nasa.gov/sites/default/files/ModAtmo/MOD35_ATBD_Collection6_1.pdf | `research/self_supervised_smoke.md` |
| GOES ABI Enterprise ADP ATBD | https://www.star.nesdis.noaa.gov/atmospheric-composition-training/documents/ABI_ADP_ATBD_Enterprise.pdf | `research/self_supervised_smoke.md` |
| GOES-18 ABI L2 ADP Provisional ReadMe | https://www.ncei.noaa.gov/sites/default/files/2022-12/GOES-18_ABI_L2_ADP_Provisional_ReadMe.pdf | `research/self_supervised_smoke.md` |
| Sorenson et al., *Atmos. Chem. Phys.* 24, 1231–1248 (2024) — dense smoke, 2.1 µm, 11 µm cooling 21–25 K | https://acp.copernicus.org/articles/24/1231/2024/acp-24-1231-2024.pdf | `research/self_supervised_smoke.md`; `notes/RESULTS_v8.md` |
| Hook et al. 2001 — 1.9 µm as vapour / height, not a phase split | **No verified URL in the report files.** Cited by name in `vast_run_26-681-00/v8/RESULTS_v8.md`. Do not invent a DOI or landing page. | `notes/RESULTS_v8.md` |
| NOAA HMS product page | https://www.ospo.noaa.gov/products/land/hms.html | `research/self_supervised_smoke.md` |
| HMS public file root (polygons used as a referee) | https://satepsanone.nesdis.noaa.gov/pub/FIRE/web/HMS/ | `v4_plan/DATA_INVENTORY.md` |
| Brey et al., *Atmos. Chem. Phys.* 18, 1745 (2018) — HMS methods, ~2–3 km location | https://acp.copernicus.org/articles/18/1745/2018 | `research/self_supervised_smoke.md` |
| Liu et al., *Int. J. Wildland Fire* (2024) — HMS edges, parallax, within-polygon limits | https://www.publish.csiro.au/WF/fulltext/WF23148 | `research/self_supervised_smoke.md` |
| Koki et al., SmokeViz, NeurIPS 2025 | https://papers.nips.cc/paper_files/paper/2025/file/3b2116b636f64553d7fe33d87a701b06-Paper-Datasets_and_Benchmarks_Track.pdf | `research/self_supervised_smoke.md` |
| GOES-18 ABI L2 ADPC / ACMC / ACHAC (public S3; used as referee) | example prefix https://noaa-goes18.s3.amazonaws.com/ABI-L2-ADPC/2026/223/22/ | `v4_plan/DATA_INVENTORY.md` |
| UN-SPIDER Normalized Burn Ratio practice | https://un-spider.org/advisory-support/recommended-practices/recommended-practice-burn-severity/in-detail/normalized-burn-ratio | `research/self_supervised_smoke.md` |
| NASA NTRS NBR notes | https://ntrs.nasa.gov/api/citations/20190030825/downloads/20190030825.pdf | `research/self_supervised_smoke.md` |
| van Gerrevink & Veraverbeke, *Remote Sensing* 13, 695 (2021) — NBR/dNBR with MASTER | https://www.mdpi.com/2072-4292/13/4/695 | `research/self_supervised_smoke.md` |

---

## 4. Tomography, lidar, and multi-angle instruments

| Source | URL (as recorded) | Where cited / used |
|---|---|---|
| Garay, Davis, and Diner (2016), *Geophys. Res. Lett.* 43, 12,590–12,596 — MISR plume tomography | https://doi.org/10.1002/2016GL071479 ; paper page https://agupubs.onlinelibrary.wiley.com/doi/full/10.1002/2016GL071479 | `research/real_figs/captions.md`; `tomography/REPORT.md` |
| Garay 2016 Fig. 2 asset (used in handoff figures) | https://agupubs.onlinelibrary.wiley.com/cms/asset/9790da22-7cc9-40fc-bb6f-cdd4079b4376/grl55304-fig-0002-m.jpg | `research/real_figs/captions.md` |
| Other official Garay 2016 figure assets | same Wiley `cms/asset/…/grl55304-fig-0001-m.jpg` through `fig-0006-m.jpg` pattern, listed in `research/real_figs/captions.md` | same |
| Forster et al. (2026), HybridCT, arXiv:2611.16255 (synthetic LES clouds, not real satellite photos) | https://arxiv.org/abs/2611.16255 , https://arxiv.org/pdf/2611.16255 , https://arxiv.org/html/2611.16255v1 | `research/real_figs/captions.md` |
| Loveridge et al. (2023), AT3D Part 1, *Atmos. Meas. Tech.* 16, 1803–1847 | https://doi.org/10.5194/amt-16-1803-2023 ; https://amt.copernicus.org/articles/16/1803/2023/ | `research/real_figs/captions.md` |
| Loveridge et al. (2023), AT3D Part 2, *Atmos. Meas. Tech.* 16, 3931–3957 | https://doi.org/10.5194/amt-16-3931-2023 ; https://amt.copernicus.org/articles/16/3931/2023/ | `research/real_figs/captions.md` |
| **CloudCT** (likely meaning of the “Cepheus” name used in project discussion) | **No CloudCT paper or product URL was found in the report files.** Closest CT papers on disk are Garay 2016, HybridCT (Forster et al. 2026), and AT3D (Loveridge et al. 2023). | `MASTER_PROJECT_SUMMARY.md` |
| CPL INSPYRE 11 Aug 2026 quicklooks (processed data not posted) | https://s-lidar00.ecn.uiowa.edu/CPL/INSPYRE-26/inspyre26_08_11_26.htm | `tomography/REPORT.md` |
| **AirHARP-2** (listed on the ASAP flight page; no public INSPYRE L1B found) | **No product URL in the report files** — `tomography/REPORT.md` records that no listing was found at ASDC, the ASAP share, or the CPL/UMBC pages. | `tomography/REPORT.md`; `notes/RESULTS_v8.md` |
| AirMSPI FIREX-AQ 2019 (not 2026) | https://data.nasa.gov/dataset/airmspi-version-6-terrain-projected-georegistered-radiance-product-acquired-during-the-fir-43287 | `v4_plan/DATA_INVENTORY.md`; `v4_plan/FEASIBILITY_3D.md` |
| DC-8 HSRL-2 / DIAL, FIREX-AQ 2019 (not 2026) | https://www.earthdata.nasa.gov/data/catalog/larc-cloud-firexaq-hsrl-aircraftremotesensing-dc8-data-1 | `v4_plan/DATA_INVENTORY.md` |
| MINX (MISR plume heights) | https://www.earthdata.nasa.gov/data/tools/minx | `v4_plan/DATA_INVENTORY.md`; `v4_plan/FEASIBILITY_3D.md` |
| MPLNET site list (Bozeman mentioned; 11 Aug 2026 not confirmed) | https://mplnet.gsfc.nasa.gov/operations/sites.cgi | `v4_plan/DATA_INVENTORY.md` |
| CALIPSO science-mission end (not usable for 2026) | https://www.earthdata.nasa.gov/news/official-end-calipso-science-mission | `v4_plan/DATA_INVENTORY.md` |
| Terra mission end / public MISR Plume Height Project coverage | **No full URL recorded.** `v4_plan/FEASIBILITY_3D.md` mentions a 17 Nov 2026 science.nasa.gov Terra story and `misr.jpl.nasa.gov MinxPlumes2` only as short names. | `v4_plan/FEASIBILITY_3D.md` |

A Garay 2016 PDF mirror at `https://onlinelibrary.wiley.com/doi/pdfdirect/10.1002/2016GL071479` is noted in `research/real_figs/captions.md` as Cloudflare-blocked (HTTP 403) from this environment; figures were taken from Wiley’s public figure-asset URLs instead.

---

## 5. Other datasets and products checked or used

| Source | URL (as recorded) | Where cited / used |
|---|---|---|
| JRC Global Surface Water occurrence (tile 120W_50N) | https://global-surface-water.appspot.com/download | `v4_plan/DATA_INVENTORY.md` (used as a water check on train tracks) |
| Pekel et al. 2016 (required citation for JRC water) | **No URL in the report files** (only “cite Pekel et al. 2016, Source: EC JRC/Google”). | `v4_plan/DATA_INVENTORY.md` |
| FIRMS / VIIRS active fire API | https://firms.modaps.eosdis.nasa.gov/api/data_availability/ | `v4_plan/DATA_INVENTORY.md` (not used; no key) |
| Sentinel-5P / TROPOMI (not fetched) | https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-5p | `v4_plan/DATA_INVENTORY.md` |
| Ba et al., SmokeNet / USTC_SmokeRS (2019) | https://www.mdpi.com/2072-4292/11/14/1702 and HF mirror https://huggingface.co/datasets/jonathan-roberts1/USTC_SmokeRS | `research/self_supervised_smoke.md` |
| Dewangan et al., FIgLib / SmokeyNet (2022) | https://www.mdpi.com/2072-4292/14/4/1007 | `research/self_supervised_smoke.md` |

---

## 6. Zero-shot models (used; failed on this plume)

| Source | Identifier (as recorded) | Where cited / used |
|---|---|---|
| open_clip ViT-B/32, OpenAI weights (`ViT-B-32-quickgelu` if available) | Model id recorded in `zeroshot/RESULTS.md` and `zeroshot/run_zeroshot.py`. **No paper or model-card URL in the report files.** | `notes/RESULTS_zeroshot.md` — accuracy **0.154 (8/52)** |
| CLIPSeg `CIDAS/clipseg-rd64-refined` | Hugging Face model id as recorded. **No `https://…` landing-page URL in the report files.** | `notes/RESULTS_zeroshot.md` — accuracy **0.365 (19/52)**, smoke recall 0/22 |

---

## 7. Other literature read in the research note (not used as labels or as the map)

These were opened or cited in `research/self_supervised_smoke.md` while checking whether a foundation model or public smoke dataset could replace labelling. They were **not** used to train the Sand Creek maps.

| Source | URL (as recorded) |
|---|---|
| Prithvi-EO-2.0 model card and Szwarcman / Jakubik et al. arXiv:2412.02732 | https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL ; https://arxiv.org/html/2412.02732v3 |
| Hong et al., SpectralGPT, arXiv:2311.07113 | https://arxiv.org/html/2311.07113v3 |
| Cong et al., SatMAE, arXiv:2207.08051 | https://arxiv.org/abs/2207.08051 |
| SAMST, arXiv:2507.11994 | https://arxiv.org/html/2507.11994v1 |
| SSCDnet, *Remote Sensing* 14, 2641 (2022) | https://www.mdpi.com/2072-4292/14/11/2641 |
| MUCA, arXiv:2501.10736 | https://arxiv.org/html/2501.10736v1 |
| RAPST, *Remote Sensing* 18, 3257 (2026) | https://www.mdpi.com/2072-4292/18/18/3257 |
| Bai et al., *Sensors* 24, 6647 (2024) | https://pmc.ncbi.nlm.nih.gov/articles/PMC11511204/ |
| Möllenbrok & Demir, arXiv:2306.06908 | https://arxiv.org/abs/2306.06908 |
| Gupte et al. 2024, active learning + foundation models, arXiv:2401.14555 | https://arxiv.org/abs/2401.14555 |
| HSSAL, arXiv:2511.18058 | https://arxiv.org/html/2511.18058v1 |

---

## 8. Items discussed but not sourced with a URL

- **Hook et al. 2001** — cited; no URL on disk (see §3).
- **CloudCT / “Cepheus”** — identified in discussion; no URL on disk (see §4).
- **AirHARP-2 INSPYRE L1B** — no listing / no URL found (see §4).
- **CLIP / CLIPSeg papers** — models used; paper URLs not recorded (see §6).
- **Pekel et al. 2016** — required citation for JRC water; no URL on disk (see §5).
- **Terra end-of-mission story and MISR MinxPlumes2 archive** — named in `FEASIBILITY_3D.md` without a full URL (see §4).
