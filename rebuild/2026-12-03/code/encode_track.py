"""Run the published SIT-FUSE MASTER chain (FIREX-AQ 2019 weights) on one raw L1B granule, CPU only.

Chain (verified against SIT_FUSE@e961d28 + nlahaye/learnergy source):
  L1B int16 * scale_factor  (utils.read_emas_master_hdf)
  -> per-pixel StandardScaler on 50 bands (encoder_scaler.pkl)
  -> 3x3 window flattened as (dy, dx, band) = 450   (scene_sampling.extract_windows)
  -> DBN: selu(x W0 + b0) -> selu(h W1 + b1) = 1000  (learnergy GaussianSeluRBM.hidden_sampling)
  -> BatchNorm1d(1000) + Linear(1000->800) + SELU + softmax -> parent = argmax
  -> if parent has a child head: BatchNorm1d + Linear(1000->100) + SELU + softmax -> child
  heir id = parent*100 + child  (parents without a head: child = -1)
Also writes physics rasters straight from L1B: TOA reflectance (B1,B3,B5,B9,B18,B21) and BT (B31,B48,B49).
Usage: python code/encode_track.py l1b/GRANULE.hdf out/NAME
"""
import sys, os, time, json
import numpy as np
import torch, torch.nn.functional as F
from pyhdf import SD
from numpy.lib.stride_tricks import sliding_window_view
sys.path.insert(0, os.path.dirname(__file__))
from safe_load import load_ckpt, load_pkl

W = "weights/MASTER"
torch.set_num_threads(os.cpu_count())

def planck_bt(L, lam_um):
    # L in W m-2 sr-1 um-1 -> brightness temperature K
    c1, c2 = 1.191042e8, 1.4387752e4
    with np.errstate(invalid="ignore", divide="ignore"):
        return c2 / (lam_um * np.log1p(c1 / (lam_um ** 5 * L)))

def main(granule, out):
    if "2669100" in os.path.basename(granule) or "26-691" in granule:
        sys.exit("REFUSED: flight 26-691-00 is locked")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    t0 = time.time()
    sd = SD.SD(granule)
    assert str(sd.attributes().get("FlightNumber", "")).strip() != "26-691-00"
    r = sd.select("CalibratedData"); at = r.attributes(full=1)
    scale = np.asarray(at["scale_factor"][0], np.float32); fill = at["_FillValue"][0]
    raw = r.get()                                             # (L, 50, P)
    bad = (raw == fill).any(axis=1)                           # (L, P)
    rad = raw.astype(np.float32) * scale[None, :, None]
    rad = np.transpose(rad, (0, 2, 1)).copy()                 # (L, P, 50)
    del raw
    L_, P_, C = rad.shape
    print("shape", rad.shape, "bad", bad.mean(), f"{time.time()-t0:.1f}s")

    # ---- physics rasters (independent of the model)
    sza = sd.select("SolarZenithAngle").get().astype(np.float32)
    if sza.max() > 1000: sza = sza / 100.0
    esun = np.asarray(sd.select("SolarSpectralIrradiance").get(), np.float32)
    lamIR = np.asarray(sd.select("EffectiveCentralWavelength_IR_bands").get(), np.float32)
    mu = np.cos(np.deg2rad(sza)).clip(0.05)
    phys = {}
    for b in [1, 3, 5, 9, 18, 21]:
        phys[f"refl_B{b:02d}"] = np.pi * rad[..., b - 1] / (esun[b - 1] * mu)   # d^2 ~1 in Aug, ignored
    for b in [31, 48, 49]:
        phys[f"bt_B{b:02d}"] = planck_bt(rad[..., b - 1].clip(1e-6), lamIR[b - 1])
    phys["sza"] = sza
    phys["lat"] = sd.select("PixelLatitude").get().astype(np.float32)
    phys["lon"] = sd.select("PixelLongitude").get().astype(np.float32)
    np.savez_compressed(out + "_phys.npz", bad=bad, **phys)

    # ---- SIT-FUSE chain
    sc = load_pkl(f"{W}/encoder_scaler.pkl")
    x = (rad - sc.mean_.astype(np.float32)) / sc.scale_.astype(np.float32)
    x[bad] = 0
    enc = load_ckpt(f"{W}/model_weights/wandb_dbn/encoder/dbn.ckpt")
    enc = enc.get("state_dict", enc)
    W0, b0, W1, b1 = (enc[k].float() for k in ["models.0.W", "models.0.b", "models.1.W", "models.1.b"])
    dc = load_ckpt(f"{W}/model_weights/wandb_dbn/full_model/deep_cluster.ckpt")["state_dict"]
    def head(sdict, pre, z):
        z = F.batch_norm(z, sdict[pre + "batch_norm0.running_mean"].float(), sdict[pre + "batch_norm0.running_var"].float(),
                         sdict[pre + "batch_norm0.weight"].float(), sdict[pre + "batch_norm0.bias"].float(), False, 0.0, 1e-5)
        z = F.selu(F.linear(z, sdict[pre + "prototypes0_0.weight"].float(), sdict[pre + "prototypes0_0.bias"].float()))
        return torch.softmax(z, 1)
    heir = load_ckpt(f"{W}/model_weights/wandb_dbn/full_model_heir/heir_fc.ckpt")["1"]
    heir = {int(k): v["model"] for k, v in heir.items()}

    # valid window centres: no bad pixel in 3x3 (pixel_padding 1) -> output grid (L-2, P-2)
    badw = sliding_window_view(bad, (3, 3)).any(axis=(2, 3))
    win = sliding_window_view(x, (3, 3, C))[:, :, 0]          # (L-2, P-2, 3, 3, C) view, (dy,dx,band)
    parent = np.full(badw.shape, -1, np.int16); child = np.full(badw.shape, -1, np.int16)
    pmax = np.zeros(badw.shape, np.float16)
    rows = np.arange(badw.shape[0]); CH = 64
    with torch.inference_mode():
        for r0 in range(0, len(rows), CH):
            blk = np.ascontiguousarray(win[r0:r0 + CH]).reshape(-1, 9 * C)
            z = torch.from_numpy(blk)
            h = F.selu(z @ W0 + b0); h = F.selu(h @ W1 + b1)
            pr = head(dc, "mlp_head.", h)
            pv, pi = pr.max(1)
            pi = pi.numpy().astype(np.int16)
            ch = np.full_like(pi, -1)
            for p in np.unique(pi):
                if int(p) in heir:
                    m = pi == p
                    ch[m] = head(heir[int(p)], "", h[torch.from_numpy(m)]).argmax(1).numpy()
            n = min(CH, len(rows) - r0)
            parent[r0:r0 + n] = pi.reshape(n, -1); child[r0:r0 + n] = ch.reshape(n, -1)
            pmax[r0:r0 + n] = pv.numpy().reshape(n, -1)
            if r0 % (CH * 10) == 0: print(f"row {r0}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
    parent[badw] = -1; child[badw] = -1
    # pad back to full swath grid (centre offset 1)
    pad = lambda a, v: np.pad(a, 1, constant_values=v)
    np.savez_compressed(out + "_clusters.npz", parent=pad(parent, -1), child=pad(child, -1), pmax=pad(pmax, 0))
    summ = {"granule": os.path.basename(granule), "shape": [L_, P_], "seconds": round(time.time() - t0, 1),
            "n_parent_used": int(len(np.unique(parent[parent >= 0]))),
            "frac_pixels_with_child": float((child >= 0).sum() / max((parent >= 0).sum(), 1)),
            "n_heir_used": int(len(np.unique((parent.astype(np.int32) * 100 + child)[child >= 0])))}
    json.dump(summ, open(out + "_summary.json", "w"), indent=1); print(summ)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
