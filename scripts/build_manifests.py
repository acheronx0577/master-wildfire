#!/usr/bin/env python3
"""Builds manifests/{sandcreek_26-681-00_granule_inventory,scene_manifest,model_assets}.json from logged inventories."""
import json, re, hashlib, os, subprocess, yaml
inv = json.load(open('inventory/MASTERL1BV01_20260811.inventory.json'))
tracks = []
for m in inv['members']:
    g = re.match(r'MASTERL1B_(\d{7})_(\d{2})_(\d{8})_(\d{4})_(\d{4})_V(\d+)\.hdf', m['name'])
    if not g: continue
    tracks.append({'granule_id': m['name'], 'flight': '26-681-00', 'track': int(g[2]), 'file_date': g[3], 'start_hhmm_utc': g[4], 'end_hhmm_utc': g[5],
                   'version': 'V' + g[6], 'bytes': m['size'], 'sha256': m['sha256'], 'archive_member_mtime_utc': m['mtime_utc'],
                   'split': 'dev', 'kept_on_disk': m['name'].startswith('MASTERL1B_2668100_11_')})
sand = {'source_archive': inv['url'], 'archive_bytes': inv['archive_bytes'], 'archive_sha256': inv['archive_sha256'],
        'http_last_modified': 'Fri, 20 Nov 2026 16:46:14 GMT', 'http_etag': '"ed4edda7e79dd1:0"',
        'also_available': 'Field1B/MASTERField1b_20260811.tgz (3843180135 bytes, field-quality, posted 8/11/2026) per inventory/asap_field1b.html; not used',
        'note': 'ASAP publishes no checksums; sha256 computed while streaming (logs/stream_20260811.log). Flight page: "Campaign complete, Level-1B processing underway" (inventory/flight_2668100.html).',
        'flight_index': 'Sand Creek (MT) 08/11/2026 tracks 01-19; track 11 overpass 23:13-23:15 UTC (inventory/inspyre_2026_flight_index.html); track 11 span 23:10-23:20, 3781 scanlines',
        'tracks': tracks}
json.dump(sand, open('manifests/sandcreek_26-681-00_granule_inventory.json', 'w'), indent=1)
ing = json.load(open('ingest/sandcreek_2668100_11/MASTERL1B_2668100_11_20260811_2310_2320_V01.manifest.json'))
fi = json.load(open('inventory/fired_MASTER_Radiances.inventory.json'))
zf = {f['key']: f for f in json.load(open('inventory/zenodo_15428368.json'))['files']}
fsha = [m['sha256'] for m in fi['members'] if m['name'] == 'MASTER/MASTERL1B_1981725_02_20190817_0025_0026_V01.tif'][0]
scenes = {'schema': 'master-fire/scene-manifest/v1',
 'split_policy': 'Fixed before any tile extraction. Sept 8 2026 flight 26-691-00 LOCKED (not downloaded; ingest refuses it unless --split locked). Fire-D MASTER = engineering/reference only (labels credit SIT-FUSE, not independent). Repeated Sand Creek passes (26-679/680/681/682/686) stay grouped in one split.',
 'scenes': [
  {'scene_id': 'FIRED_MASTER_1981725_02', 'granule_id': 'MASTERL1B_1981725_02_20190817_0025_0026_V01', 'sensor': 'MASTER', 'campaign': 'FIREX-AQ 2019', 'track': 2,
   'scan_time_utc': '2019-08-17 00:25-00:26', 'split': 'reference', 'source': 'zenodo 10.5281/zenodo.15428368 MASTER_Radiances.tgz',
   'archive_md5_zenodo': zf['MASTER_Radiances.tgz']['checksum'], 'archive_md5_measured': fi['archive_md5'], 'archive_sha256_measured': fi['archive_sha256'], 'file_sha256': fsha,
   'grid': {'crs': 'EPSG:4326', 'size': [634, 538], 'geotransform': [-112.980209350585938, 0.000269820637507, 0, 34.815792083740234, 0, -0.000269943010408]},
   'bands': '50 float32, NoData -9999, 53.8% valid (logs/gdalinfo_fired_1981725_02.txt, logs/inspect_fired_1981725_02.log)',
   'labels': {'smoke': 'data/fired/MASTER/Smoke/MASTERL1B_1981725_02_20190817_0025_0026_V01.smoke.tif', 'fire': 'data/fired/MASTER/Fire/MASTERL1B_1981725_02_20190817_0025_0026_V01.fire.tif',
              'encoding': 'uint8 0/1, no NoData tag, same grid as radiance; outside-swath = 0 (negative vs NoData ambiguous)', 'labels_archive_md5_zenodo': zf['MASTER_Labels.tgz']['checksum'], 'labels_md5_check': 'logs/md5_master_labels.txt OK'},
   'lineage': 'Not in upstream model files_train/files_test nor firex mapping gtiff_data; IS in upstream rasterize_master_labels.yaml (shapefiles MASTER11). Fire-D credits SIT-FUSE in label production.'},
  {'scene_id': 'INSPYRE_26-681-00_T11', 'granule_id': ing['granule_id'], 'sensor': 'MASTER', 'campaign': ing['campaign'], 'flight': ing['flight'], 'track': ing['track'],
   'incident': 'Sand Creek (MT)', 'incident_group': 'SandCreek_2026', 'scan_time_utc': ing['scan_time_utc'], 'split': 'dev', 'source_sha256': ing['source_sha256'], 'product': ing['product'],
   'grid': {'native': 'swath 3781 lines x 716 px, per-pixel WGS84 lat/lon', 'utm': {k: ing['crs'].get(k) for k in ['utm_epsg', 'utm_geotransform', 'utm_size']}},
   'geolocation_quality': {'invalid_frac': ing['crs']['geoloc_invalid_frac'], 'process': ing['crs']['geolocation_process'], 'nav': ing['crs']['nav_source'], 'residual_offset_px': 'NOT MEASURED YET'},
   'radiance': {'units': ing['radiance']['units'], 'nodata_frac': ing['radiance']['nodata_frac']}, 'annotation_provenance': None,
   'ingest_manifest': 'ingest/sandcreek_2668100_11/MASTERL1B_2668100_11_20260811_2310_2320_V01.manifest.json'},
  {'scene_id': 'INSPYRE_26-691-00', 'flight': '26-691-00', 'date': '2026-09-08', 'split': 'locked_test', 'downloaded': False,
   'source_archive': 'https://asapdata.arc.nasa.gov/share/INSPYRE/MASTERL1BV01_20260908.tgz (2872457560 bytes per listing)', 'note': 'Transported-smoke challenge; case confirmation pending.'}]}
json.dump(scenes, open('manifests/scene_manifest.json', 'w'), indent=1)
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
U = 'upstream/SIT_FUSE/src/sit_fuse/config/'
cfgs = ['model/master_dbn_multi_layer_pl.yaml', 'postprocess/geotiff_gen/fire/master_geotiff_gen_precise_annotation_firex.yaml', 'postprocess/geotiff_gen/fire/master_geotiff_gen_precise_annotation_sheridan.yaml',
        'postprocess/generate_zonal_histogram_master_batch.yaml', 'postprocess/master_contour_smoke.yaml', 'postprocess/master_contour.yaml', 'postprocess/class_compare_dbf_master_final.yaml']
mp = yaml.safe_load(open(U + cfgs[1]))['context']
assets = {'sitfuse': {'repo': 'https://github.com/nlahaye/SIT_FUSE', 'commit': subprocess.check_output(['git', '-C', 'upstream/SIT_FUSE', 'rev-parse', 'HEAD']).decode().strip(),
   'configs_sha256': {c: sha(U + c) for c in cfgs if os.path.exists(U + c)},
   'compat_patch': {'path': 'patches/sitfuse_e961d28_multiprototypes_batchnorm_compat.diff', 'sha256': sha('patches/sitfuse_e961d28_multiprototypes_batchnorm_compat.diff'),
     'worktree': 'upstream/SIT_FUSE_e961d28_bncompat', 'enable': 'SITFUSE_MP_NORM=batch',
     'why': 'e961d28 MultiPrototypes uses LayerNorm (changed in 04658c7, 2024-09-10); HF checkpoint has BatchNorm1d running stats -> strict load_state_dict fails unpatched'}},
 'hf_model': {'repo': 'njlahaye/FIREX_AQ_2019_Fire_Smoke', 'revision': 'da6b863aa994a3cf5b2c6692f3deb7698a5459c4', 'folder': 'MASTER',
   'files': [{'path': l.split()[1], 'sha256': l.split()[0], 'bytes': os.path.getsize('models/hf_da6b863/' + l.split()[1])} for l in open('logs/sha256_hf_master.txt')],
   'integrity': 'all 4 LFS files sha256 == HF lfs.oid (inventory/hf_master_tree.json); yaml git-blob sha1 3e53d688 matches; yaml byte-identical to SIT_FUSE@e961d28 config/model/master_dbn_multi_layer_pl.yaml',
   'architecture': {'encoder': 'DBN gaussian_selu x2: 450->2000->1000', 'input': '50 bands x 3x3 neighbourhood (pixel_padding 1) = 450', 
     'scaler': 'sklearn StandardScaler (pickled with sklearn 1.2.2; loaded with 1.9.1 with InconsistentVersionWarning), n_features_in_=50, n_samples_seen_=10290165',
     'deep_cluster_head': 'BatchNorm1d(1000)+Linear 1000->800+softmax; PL 2.2.1, epoch 29, step 54000',
     'heir_heads': '38 child heads BatchNorm1d(1000)+Linear 1000->100; parents 4,55,58,64,121,137,145,160,213,232,273,278,317,326,341,357,396,417,424,432,438,493,507,509,536,566,580,594,605,606,625,663,709,713,725,782,790,791',
     'details_log': 'logs/inspect_hf_assets.log'},
   'band_list': 'All 50 bands in file order (number_channels 50, delete_chans []). Release has no wavelength table -> band order assumed = Fire-D GeoTIFF order = L1B CalibratedData channel order (open item).',
   'cluster_id_encoding': 'heir id = parent*100+child stored as float id/1000 (60.573 = parent 605 child 73); consistent with 38 heads and upstream "79199clusters" names',
   'class_mapping': {'source': cfgs[1], 'classes': mp['name'], 'n_ids': [len(c) for c in mp['clusters']], 'overlap': 'background&smoke 743 ids, background&burnscar 29, burnscar&smoke 28, fire&smoke 8, background&fire 7, burnscar&fire 3 (qa/overlays/*.json)'}}}
json.dump(assets, open('manifests/model_assets.json', 'w'), indent=1)
print('ok tracks', len(tracks))
