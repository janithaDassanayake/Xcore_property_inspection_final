"""HD photo textures for the flat surfaces of the full 3D model.

The walls, floor and ceiling of the room model (01_clean_model/structure_only.glb) are exact planes, so the HD
video frames can be projected straight onto them. Every texel takes its colour from the frames that really see
that point of the surface (the measured depth of the frame must agree, so furniture in front of a wall is not
painted onto it), closest and most frontal frame first. Texels no frame saw keep the room model's own texture.

Written next to the splat of a walkthrough:
  structure_hd.glb    the same surfaces with HD textures (the viewer shows them as real meshes)
  scene_objects.ply   the splat without the Gaussians that lie on those surfaces (furniture and the rest)
  hd.json             tells the viewer to use the two files

    python bake_hd.py --run data/slam/<name> --out <walkthrough>/slam/splat   (needs <out>/frames from export_frames.py)
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image

from finish_splat import select, thin_axis
from train_splat import load_ply, save_ply
from finish_splat import sh_degree_of


def log(m):
    print(m, flush=True)


def surfaces(glb):
    """Each flat part of the room model: mesh, the affine map texture uv -> world, size in metres, normal."""
    out = []
    for name, g in trimesh.load(glb).geometry.items():
        uv = np.asarray(g.visual.uv, np.float64)
        V = np.asarray(g.vertices, np.float64)
        A, *_ = np.linalg.lstsq(np.c_[uv, np.ones(len(uv))], V, rcond=None)      # [3,3]: rows du, dv, origin
        n = np.asarray(g.face_normals).mean(0)
        n /= np.linalg.norm(n) + 1e-9
        old = np.asarray(g.visual.material.baseColorTexture.convert("RGB"))
        out.append({"name": name, "mesh": g, "A": A, "n": n, "old": old,
                    "len": (float(np.linalg.norm(A[0])), float(np.linalg.norm(A[1])))})
    return out


def load_views(run, frames_dir, dev):
    j = json.loads((Path(run) / "05_trajectory" / "cameras.json").read_text(encoding="utf-8"))
    W0, H0 = j["image_size"]
    d = np.load(Path(run) / "06_depth" / "depth_maps.npz")
    filt, raw = d["depth_filtered_m"].astype(np.float32), d["depth_raw_m"].astype(np.float32)
    views = []
    for i, c in enumerate(j["frames"]):
        p = Path(frames_dir) / f"{i:04d}.jpg"
        if not p.exists() or i >= len(filt):
            continue
        dep = np.where(filt[i] > 0, filt[i], raw[i])
        # no colour next to a depth jump: the edge of furniture must not bleed onto the wall behind it
        k = np.ones((5, 5), np.uint8)
        jump = (cv2.dilate(dep, k) - cv2.erode(dep, k)) > 0.08 * dep + 0.05
        dep = np.where(jump | (dep <= 0), 0, dep)
        K = np.array(c["K"], np.float32)
        views.append({"i": i, "path": str(p), "depth": torch.from_numpy(dep).to(dev),
                      "w2c": torch.from_numpy(np.linalg.inv(np.array(c["c2w"], np.float64)).astype(np.float32)).to(dev),
                      "f": (K[0, 0] / W0, K[1, 1] / H0), "c": (K[0, 2] / W0, K[1, 2] / H0)})
    return views


def see(P, n, v, with_img):
    """Which points P the view sees on the surface, their weight and (optionally) colour."""
    pc = P @ v["w2c"][:3, :3].T + v["w2c"][:3, 3]
    z = pc[:, 2]
    zs = z.clamp_min(1e-3)
    u = v["f"][0] * pc[:, 0] / zs + v["c"][0]            # 0..1 across the image
    w = v["f"][1] * pc[:, 1] / zs + v["c"][1]
    ok = (z > 0.25) & (u > 0.01) & (u < 0.99) & (w > 0.01) & (w < 0.99)
    if not ok.any():
        return None
    idx = ok.nonzero()[:, 0]
    g = torch.stack([u[idx] * 2 - 1, w[idx] * 2 - 1], 1)[None, None]
    D = F.grid_sample(v["depth"][None, None], g, mode="nearest", align_corners=False)[0, 0, 0]
    zi = z[idx]
    cam = -v["w2c"][:3, :3].T @ v["w2c"][:3, 3]
    ray = P[idx] - cam
    cos = -(ray @ n) / ray.norm(dim=1).clamp_min(1e-6)
    good = (D > 0) & ((zi - D).abs() < 0.035 + 0.02 * zi) & (cos > 0.3)
    if not good.any():
        return None
    idx, g, zi, cos = idx[good], g[:, :, good], zi[good], cos[good]
    edge = torch.minimum(torch.minimum(u[idx], 1 - u[idx]), torch.minimum(w[idx], 1 - w[idx]))
    wt = (cos ** 2 / zi ** 2) * (edge / 0.08).clamp(0.05, 1)
    col = None
    if with_img:
        col = F.grid_sample(v["img"][None], g, mode="bilinear", align_corners=False)[0, :, 0].T
    return idx, wt, col


def bake(run, out, res=400, power=3.0):
    dev = "cuda"
    run, out = Path(run), Path(out)
    surf = surfaces(run / "01_clean_model" / "structure_only.glb")
    views = load_views(run, out / "frames", dev)
    if not views:
        raise RuntimeError("no HD frames in %s (run export_frames.py first)" % (out / "frames"))
    log(f"[hd] {len(surf)} flat surfaces, {len(views)} HD frames, {res} texels per metre")
    for s in surf:
        r = res // 2 if "ceiling" in s["name"] else res
        tw, th = [int(min(4096, max(8, round(l * r)))) for l in s["len"]]
        jj, ii = np.meshgrid((np.arange(tw) + 0.5) / tw, 1 - (np.arange(th) + 0.5) / th)
        P = np.c_[jj.ravel(), ii.ravel(), np.ones(jj.size)] @ s["A"]
        s.update(tw=tw, th=th, P=torch.from_numpy(P.astype(np.float32)).to(dev),
                 nt=torch.from_numpy(s["n"].astype(np.float32)).to(dev),
                 ref=torch.zeros(tw * th, 3, device=dev), refw=torch.zeros(tw * th, device=dev),
                 acc=torch.zeros(tw * th, 3, device=dev), accw=torch.zeros(tw * th, device=dev))
    # two passes over the frames: 1. plain weighted mean (the reference each frame's exposure is matched to),
    # 2. the sharp blend, closest / most frontal frame first
    for step in (1, 2):
        for v in views:
            img = cv2.cvtColor(cv2.imread(v["path"]), cv2.COLOR_BGR2RGB)
            v["img"] = torch.from_numpy(img).to(dev).permute(2, 0, 1).float() / 255
            hits = [(s, see(s["P"], s["nt"], v, True)) for s in surf]
            hits = [(s, h) for s, h in hits if h is not None]
            if step == 1:
                for s, (idx, wt, col) in hits:
                    s["ref"].index_add_(0, idx, col * wt[:, None])
                    s["refw"].index_add_(0, idx, wt)
            elif hits:
                a = torch.cat([col for _, (_, _, col) in hits])
                b = torch.cat([s["ref"][idx] / s["refw"][idx, None].clamp_min(1e-9) for s, (idx, _, _) in hits])
                step_ = max(1, len(a) // 200000)
                gain = (b[::step_].median(0).values / a[::step_].median(0).values.clamp_min(0.02)).clamp(0.7, 1.4)
                for s, (idx, wt, col) in hits:
                    wp = (wt / wt.max()) ** power * wt.max()
                    s["acc"].index_add_(0, idx, col * gain * wp[:, None])
                    s["accw"].index_add_(0, idx, wp)
            del v["img"]
    scene = trimesh.Scene()
    stats = {}
    for s in surf:
        tw, th = s["tw"], s["th"]
        seen = (s["accw"] > 0).reshape(th, tw).cpu().numpy()
        new = (s["acc"] / s["accw"][:, None].clamp_min(1e-9)).clamp(0, 1).reshape(th, tw, 3).cpu().numpy()
        old = cv2.resize(s["old"], (tw, th), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
        dark = old.max(2) < 0.06                              # never textured in the room model either
        if seen.any():
            old[dark] = np.median(new[seen], 0)
        # the old texture where no frame saw the surface, a soft step between the two
        a = cv2.GaussianBlur(seen.astype(np.float32), (0, 0), 3)
        a = np.where(seen, np.clip(a * 2 - 1, 0, 1), 0)[..., None]
        img = (np.clip(new * a + old * (1 - a), 0, 1) * 255).astype(np.uint8)
        stats[s["name"]] = {"size": [tw, th], "seen_share": round(float(seen.mean()), 3)}
        g = s["mesh"]
        mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(img), metallicFactor=0.0, roughnessFactor=1.0)
        scene.add_geometry(trimesh.Trimesh(g.vertices, g.faces, process=False,
                                           visual=trimesh.visual.TextureVisuals(uv=g.visual.uv, material=mat)), geom_name=s["name"])
        log(f"[hd]   {s['name']}: {tw} x {th} px, {100 * seen.mean():.0f}% from HD frames")
    scene.export(str(out / "structure_hd.glb"))

    # the splat without what lies on those surfaces
    P = load_ply(str(out / "scene.ply"), dev)
    xyz = P["means"]
    nz = thin_axis(F.normalize(P["quats"], dim=1))
    flat = torch.exp(P["scales"]).min(1).values < 0.35 * torch.exp(P["scales"]).max(1).values
    drop = torch.zeros(len(xyz), dtype=torch.bool, device=dev)
    for s in surf:
        A = torch.from_numpy(s["A"].astype(np.float32)).to(dev)
        rel = xyz - A[2]
        d = rel @ s["nt"]
        uu = (rel @ A[0]) / (A[0] @ A[0])
        vv = (rel @ A[1]) / (A[1] @ A[1])
        pad_u, pad_v = 0.05 / s["len"][0], 0.05 / s["len"][1]
        inside = (uu > -pad_u) & (uu < 1 + pad_u) & (vv > -pad_v) & (vv < 1 + pad_v)
        aligned = (nz @ s["nt"]).abs() > 0.7
        drop |= inside & ((d.abs() < 0.025) | ((d.abs() < 0.06) & aligned & flat))
        if "wall" not in s["name"]:                           # nothing is shown under the floor / above the ceiling
            drop |= inside & (d < 0) & (d > -0.6)
    # the plain box that closed the splat around the room is not needed next to real surfaces
    V = np.concatenate([np.asarray(s["mesh"].vertices) for s in surf])
    lo = torch.from_numpy(V.min(0).astype(np.float32)).to(dev) - 0.05
    hi = torch.from_numpy(V.max(0).astype(np.float32)).to(dev) + 0.05
    drop |= ((xyz < lo) | (xyz > hi))[:, [0, 2]].any(1)
    save_ply(str(out / "scene_objects.ply"), select(P, ~drop), sh_degree_of(P))
    info = {"mesh": "structure_hd.glb", "ply": "scene_objects.ply", "texels_per_m": res,
            "surface_gaussians_removed": int(drop.sum()), "gaussians": int((~drop).sum()), "surfaces": stats}
    (out / "hd.json").write_text(json.dumps(info), encoding="utf-8")
    log(f"[hd] {int(drop.sum()):,} Gaussians on the flat surfaces replaced by HD textures, {int((~drop).sum()):,} kept")
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=400, help="texels per metre")
    a = ap.parse_args()
    bake(a.run, a.out, a.res)
