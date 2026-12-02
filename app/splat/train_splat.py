"""Photoreal 3D: 3D Gaussian Splatting (gsplat) trained on a finished 3D-engine run.

    splat\\venv\\Scripts\\python.exe splat\\train_splat.py --run data\\slam\\<name> [--iters 15000]

Uses what the engine already measured, so no COLMAP / SfM step is needed:
  05_trajectory/cameras.json      camera poses (model frame, OpenCV camera) + intrinsics per sampled frame
  06_depth/depth_maps.npz         Depth Anything 3 depth per frame (metres) -> depth supervision, so blank
                                  walls / floor stay flat instead of turning into floaters
  04_geometry/point_cloud_dense.ply  coloured dense points -> initial Gaussians
  the video                       the frames themselves (same sampling + resize as the engine)

Training: L1 + SSIM photometric loss, DA3 depth loss (decays), per-frame exposure (phone auto-exposure),
small per-frame pose refinement, gsplat DefaultStrategy densification with a Gaussian cap for a 6 GB GPU.
Every 8th frame is held out: test PSNR / SSIM on frames the splat never trained on (exposure-matched, the
same way the engine's evaluation.md scores the mesh).

Outputs in <run>/10_splat/: scene.ply (standard 3DGS PLY: SuperSplat, Spark, ...), eval.json, a side-by-side
fly-through along the walked path (flythrough.mp4), and test_views.jpg.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as Fn
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from finish_splat import finish, load_planes, look_dir_c2w, on_plane, quat_z_to, thin_axis  # noqa: E402


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- data
def load_run(run, scale=1.0):
    """scale > 1 reads the video frames larger than the engine did (sharper detail), never above the video's
    own size; the intrinsics are scaled with them."""
    cams = json.load(open(f"{run}/05_trajectory/cameras.json"))
    cfg = json.load(open(f"{run}/run_config.json"))
    W0, H0 = cams["image_size"]
    fr = cams["frames"]
    W, H = W0, H0
    want = {f["video_frame"]: i for i, f in enumerate(fr)}
    if not os.path.isabs(cfg["video"]):         # relative paths are relative to engine3d/ (its working dir)
        cfg["video"] = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "engine3d", cfg["video"]))
    cap = cv2.VideoCapture(cfg["video"])
    if not cap.isOpened():
        sys.exit(f"cannot open the video {cfg['video']}")
    if scale != 1.0:
        vw, vh = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if (vw > vh) != (W0 > H0):
            vw, vh = vh, vw
        scale = max(1.0, min(scale, vw / W0, vh / H0))
        W, H = int(round(W0 * scale / 2)) * 2, int(round(H0 * scale / 2)) * 2
    imgs = [None] * len(fr)
    idx = 0
    while len(want):
        ok, f = cap.read()
        if not ok:
            break
        if idx in want:
            if f.shape[:2] != (H, W):
                if (f.shape[1] > f.shape[0]) != (W > H):
                    sys.exit(f"video frame is {f.shape[1]}x{f.shape[0]} but the engine used {W0}x{H0} "
                             "(rotation metadata read differently) - cannot match the cameras")
                f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
            imgs[want.pop(idx)] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        idx += 1
    cap.release()
    if any(im is None for im in imgs):
        sys.exit("some engine frames are missing from the video")
    K = np.array([f["K"] for f in fr], np.float32)
    K[:, 0] *= W / W0
    K[:, 1] *= H / H0
    c2w = np.array([f["c2w"] for f in fr], np.float32)
    dz = np.load(f"{run}/06_depth/depth_maps.npz")
    d_raw = dz["depth_raw_m"].astype(np.float32)          # same per-frame scale as the final poses
    d_ok = dz["depth_filtered_m"].astype(np.float32) > 0  # confidence + flying-pixel filtered
    depth = np.where(d_ok, d_raw, 0)
    states = [f.get("pose_state", "VALID") for f in fr]
    return np.stack(imgs), K, c2w, depth, states, cfg


def load_surfels(run, n_max, seed=0):
    """Vertices of the fused mesh with their normals -> the first Gaussians are flat discs lying on the
    measured surface (xyz, rgb, normal). None when the mesh is missing."""
    path = f"{run}/04_geometry/mesh_fused_regularised.ply"
    if not os.path.exists(path):
        return None
    p = PlyData.read(path)["vertex"]
    if "nx" not in p.data.dtype.names or "red" not in p.data.dtype.names:
        return None
    sel = slice(None)
    if p.count > n_max:
        sel = np.sort(np.random.default_rng(seed).choice(p.count, n_max, replace=False))
    xyz = np.stack([p["x"][sel], p["y"][sel], p["z"][sel]], 1).astype(np.float32)
    nrm = np.stack([p["nx"][sel], p["ny"][sel], p["nz"][sel]], 1).astype(np.float32)
    rgb = np.stack([p["red"][sel], p["green"][sel], p["blue"][sel]], 1).astype(np.float32)
    rgb = rgb / 255.0 if rgb.max() > 1.5 else rgb
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(ln > 1e-6, nrm / np.maximum(ln, 1e-6), np.array([[0, 1.0, 0]], np.float32)).astype(np.float32)
    return xyz, rgb, nrm


def load_points(run, n_max, seed=0):
    p = PlyData.read(f"{run}/04_geometry/point_cloud_dense.ply")["vertex"]
    xyz = np.stack([p["x"], p["y"], p["z"]], 1).astype(np.float32)
    if "red" in p.data.dtype.names:
        rgb = np.stack([p["red"], p["green"], p["blue"]], 1).astype(np.float32)
        rgb = rgb / 255.0 if rgb.max() > 1.5 else rgb
    else:
        rgb = np.full_like(xyz, 0.5)
    if len(xyz) > n_max:
        sel = np.random.default_rng(seed).choice(len(xyz), n_max, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]
    return xyz, rgb


# ---------------------------------------------------------------- math
SH_C0 = 0.28209479177387814


def rgb_to_sh(c):
    return (c - 0.5) / SH_C0


def so3_exp(w):
    th = w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = w / th
    Kx = torch.zeros(w.shape[0], 3, 3, device=w.device)
    Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    Kx = Kx - Kx.transpose(1, 2)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, device=w.device) + s * Kx + (1 - c) * (Kx @ Kx)


def ssim(a, b, win=11):
    """a, b: [B,3,H,W] in [0,1]."""
    g = torch.exp(-((torch.arange(win, device=a.device) - win // 2) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())
    w = (g[:, None] @ g[None, :]).expand(3, 1, win, win).contiguous()
    f = lambda x: Fn.conv2d(x, w, padding=win // 2, groups=3)
    mu_a, mu_b = f(a), f(b)
    va, vb, cov = f(a * a) - mu_a ** 2, f(b * b) - mu_b ** 2, f(a * b) - mu_a * mu_b
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + C1) * (2 * cov + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (va + vb + C2))).mean()


def exposure_matched(pred, gt):
    """Per-channel affine fit of pred to gt (removes auto-exposure differences), like evaluation.md."""
    out = np.empty_like(pred)
    for c in range(3):
        A = np.stack([pred[..., c].ravel(), np.ones(pred[..., c].size)], 1)
        s, b = np.linalg.lstsq(A, gt[..., c].ravel(), rcond=None)[0]
        out[..., c] = pred[..., c] * s + b
    return np.clip(out, 0, 1)


def psnr(a, b):
    return float(-10 * np.log10(max(np.mean((a - b) ** 2), 1e-10)))


# ---------------------------------------------------------------- export
def save_ply(path, params, sh_degree):
    m = params["means"].detach().cpu().numpy()
    sh0 = params["sh0"].detach().cpu().numpy().reshape(len(m), -1)                # [N,3]
    shN = params["shN"].detach().cpu().numpy()                                     # [N,K-1,3]
    shN = shN.transpose(0, 2, 1).reshape(len(m), -1)                               # channel-major (3DGS)
    op = params["opacities"].detach().cpu().numpy()[:, None]
    sc = params["scales"].detach().cpu().numpy()
    q = Fn.normalize(params["quats"].detach(), dim=-1).cpu().numpy()               # wxyz
    names = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
             + [f"f_rest_{i}" for i in range(shN.shape[1])] + ["opacity"]
             + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    arr = np.concatenate([m, np.zeros_like(m), sh0, shN, op, sc, q], 1).astype(np.float32)
    el = np.empty(len(m), dtype=[(n, "f4") for n in names])
    el[:] = list(map(tuple, arr))
    PlyData([PlyElement.describe(el, "vertex")], text=False).write(path)


def load_ply(path, dev):
    v = PlyData.read(path)["vertex"].data
    col = lambda pre: sorted((n for n in v.dtype.names if n.startswith(pre)), key=lambda n: int(n.rsplit("_", 1)[1]))
    g = lambda names: torch.from_numpy(np.stack([v[n] for n in names], 1).astype(np.float32)).to(dev)
    rest = g(col("f_rest_")) if col("f_rest_") else torch.zeros(len(v), 0, device=dev)
    return {"means": g(["x", "y", "z"]), "sh0": g(col("f_dc_"))[:, None, :],
            "shN": rest.reshape(len(v), 3, -1).transpose(1, 2), "opacities": g(["opacity"])[:, 0],
            "scales": g(col("scale_")), "quats": g(col("rot_"))}


def write_flythrough(path, imgs, render_rgb, fps):
    wr = imageio.get_writer(path, fps=fps, codec="libx264", quality=7, macro_block_size=2, pixelformat="yuv420p")
    for i in range(len(imgs)):
        fr = (render_rgb(i).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        wr.append_data(np.hstack([imgs[i], fr]))
    wr.close()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="3D engine output folder (data/slam/<name>)")
    ap.add_argument("--iters", type=int, default=15000)
    ap.add_argument("--max-gaussians", type=int, default=1_000_000, help="cap (6 GB GPU, browser-sized PLY)")
    ap.add_argument("--init-points", type=int, default=400_000)
    ap.add_argument("--novel-weight", type=float, default=0.3,
                    help="weight of the all-direction geometry prior (0 = train on the video views only)")
    ap.add_argument("--train-scale", type=float, default=1.5,
                    help="train on frames this much larger than the engine's (sharper; limited by the video size)")
    ap.add_argument("--plane-weight", type=float, default=2.0,
                    help="keeps the Gaussians of walls / floor / ceiling on the flat planes of the room model")
    ap.add_argument("--no-finish", action="store_true", help="skip the clean + fill step (finish_splat.py)")
    ap.add_argument("--sh-degree", type=int, default=1, help="1 = small file; 3 = more view-dependent shine")
    ap.add_argument("--depth-weight", type=float, default=0.1)
    ap.add_argument("--test-every", type=int, default=8)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--render-only", action="store_true", help="only (re)make flythrough.mp4 from 10_splat/scene.ply")
    a = ap.parse_args()

    run = os.path.abspath(a.run)
    out = f"{run}/10_splat"
    os.makedirs(out, exist_ok=True)
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.8)       # keep clear of the 6 GB limit (driver spill -> BSOD)
    t0 = time.time()

    imgs, K, c2w, depth, states, cfg = load_run(run, 1.0 if a.render_only else a.train_scale)
    N, H, W = imgs.shape[:3]
    if a.render_only:
        P = load_ply(f"{out}/scene.ply", dev)
        deg = int(round(math.sqrt(P["shN"].shape[1] + 1))) - 1
        c2w_r, K_r = torch.from_numpy(c2w).to(dev), torch.from_numpy(K).to(dev)

        @torch.no_grad()
        def rr(i):
            r, _, _ = rasterization(P["means"], Fn.normalize(P["quats"], dim=-1), torch.exp(P["scales"]),
                                    torch.sigmoid(P["opacities"]), torch.cat([P["sh0"], P["shN"]], 1),
                                    torch.linalg.inv(c2w_r[i:i + 1]), K_r[i:i + 1], W, H, sh_degree=deg)
            return r[0]
        write_flythrough(f"{out}/flythrough.mp4", imgs, rr, max(1.0, cfg.get("fps", 10.0)))
        log(f"[splat] flythrough.mp4 written in {(time.time() - t0) / 60:.1f} min")
        return
    test = list(range(a.test_every // 2, N, a.test_every))
    train = [i for i in range(N) if i not in set(test)]
    log(f"[splat] {N} frames {W}x{H} | train {len(train)} | held-out test {len(test)}")
    dh, dw = depth.shape[1:]
    depth_t = torch.from_numpy(depth)                                             # [N,h,w] metres, 0 = none

    surf = load_surfels(run, a.init_points)
    if surf is not None:
        xyz, rgb, nrm = surf
    else:
        xyz, rgb = load_points(run, a.init_points)
        nrm = None
    # walls, floor and ceiling are flat in the room model; the fused mesh is bumpy by a few centimetres there.
    # Surfels that lie along such a plane start exactly on it and are kept there by a loss during training.
    planes = load_planes(run) if nrm is not None and a.plane_weight > 0 else []
    n_flat = 0
    for p in planes:
        m, _ = on_plane(xyz, p, 0.03)
        m &= np.abs(nrm[:, p["axis"]]) > 0.7
        xyz[m, p["axis"]] = p["offset"]
        sgn = np.sign(nrm[m, p["axis"]])
        nrm[m] = 0
        nrm[m, p["axis"]] = np.where(sgn == 0, 1, sgn)
        n_flat += int(m.sum())
    if planes:
        log(f"[splat] {n_flat:,} surfels put on the {len(planes)} flat surfaces of the room model")
    d3, _ = cKDTree(xyz).query(xyz, k=4)
    dist = np.clip(d3[:, 1:].mean(1), 1e-3, 0.1)
    log(f"[splat] {len(xyz):,} initial Gaussians from the "
        f"{'fused mesh (flat discs on the surface)' if nrm is not None else 'dense point cloud'}")
    centres = c2w[:, :3, 3]
    scene_scale = float(max(1.0, 1.1 * np.linalg.norm(centres - centres.mean(0), axis=1).max()))

    n0 = len(xyz)
    K_sh = (a.sh_degree + 1) ** 2
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.from_numpy(xyz)),
        "scales": torch.nn.Parameter(torch.log(torch.from_numpy(dist).float())[:, None].repeat(1, 3)
                                     + (torch.tensor([0.0, 0.0, math.log(0.2)]) if nrm is not None else 0.0)),
        "quats": torch.nn.Parameter(torch.from_numpy(quat_z_to(nrm)) if nrm is not None
                                    else torch.tensor([[1.0, 0, 0, 0]]).repeat(n0, 1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((n0,), 0.5 if nrm is not None else 0.1))),
        "sh0": torch.nn.Parameter(torch.from_numpy(rgb_to_sh(rgb)).float()[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(n0, K_sh - 1, 3)),
    }).to(dev)
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3,
           "shN": 2.5e-3 / 20}
    opt = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}
    mean_sched = torch.optim.lr_scheduler.ExponentialLR(opt["means"], gamma=0.01 ** (1.0 / a.iters))

    # per-frame exposure (affine colour) and pose refinement (train frames only)
    expo = torch.nn.Parameter(torch.zeros(N, 6, device=dev))                     # 3 log-gains + 3 biases
    dpose = torch.nn.Parameter(torch.zeros(N, 6, device=dev))                    # axis-angle + translation
    opt_x = torch.optim.Adam([{"params": [expo], "lr": 1e-3}, {"params": [dpose], "lr": 1e-4}])

    # no opacity reset when the Gaussians start on the measured surface: a reset lets them leave it again
    strategy = DefaultStrategy(refine_start_iter=500, refine_stop_iter=int(a.iters * 0.6),
                               reset_every=3000 if nrm is None else 10 ** 9, refine_every=100, verbose=False)
    strategy.check_sanity(params, opt)
    sstate = strategy.initialize_state(scene_scale=scene_scale)

    c2w_t = torch.from_numpy(c2w).to(dev)
    K_t = torch.from_numpy(K).to(dev)
    gt_all = torch.from_numpy(imgs)                                               # uint8 on CPU

    def viewmat(i, refine=True):
        T = c2w_t[i:i + 1].clone()
        if refine:
            R = so3_exp(dpose[i:i + 1, :3])
            T = torch.cat([torch.cat([T[:, :3, :3] @ R, T[:, :3, 3:] + dpose[i:i + 1, 3:, None]], 2), T[:, 3:]], 1)
        return torch.linalg.inv(T)

    def render(i, sh_deg, refine=True):
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        r, alpha, info = rasterization(
            params["means"], Fn.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
            torch.sigmoid(params["opacities"]), colors, viewmat(i, refine), K_t[i:i + 1], W, H,
            sh_degree=sh_deg, render_mode="RGB+ED", packed=False)
        return r[0, ..., :3], r[0, ..., 3], alpha[0, ..., 0], info

    rng = np.random.default_rng(0)

    # ---- all-direction geometry prior. The video shows every surface from few directions only, so a splat
    # trained on it alone looks right from the walked path and smears / leaves holes as soon as the viewer
    # turns. The fused mesh (the first Gaussians) is consistent from every direction: its depth, seen from
    # random places near the path in random directions, is kept as a target for the whole training.
    novel = []
    if nrm is not None and a.novel_weight > 0:
        nW, nH, nf = 320, 256, 0.5 * 320 / math.tan(math.radians(85) / 2)
        nK = torch.tensor([[nf, 0, nW / 2], [0, nf, nH / 2], [0, 0, 1]], device=dev)
        with torch.no_grad():
            solid = torch.full_like(params["opacities"], 0.95)
            for _ in range(160):
                c = centres[int(rng.integers(len(centres)))] + rng.normal(0, [0.25, 0.12, 0.25])
                T = torch.from_numpy(look_dir_c2w(c, rng.uniform(0, 2 * math.pi), rng.uniform(-0.7, 0.7))).to(dev)
                r, al, _ = rasterization(params["means"], Fn.normalize(params["quats"], dim=-1),
                                         torch.exp(params["scales"]), solid, torch.cat([params["sh0"], params["shN"]], 1),
                                         torch.linalg.inv(T[None]), nK[None], nW, nH, sh_degree=0, render_mode="RGB+ED")
                novel.append((T, r[0, ..., 3].half().cpu(), al[0, ..., 0].half().cpu(),
                              Fn.avg_pool2d(r[0, ..., :3].permute(2, 0, 1)[None], 8)[0].half().cpu()))
        log(f"[splat] geometry prior: {len(novel)} views in all directions around the walked path")

    t_train = time.time()
    for step in range(a.iters):
        i = int(rng.choice(train))
        sh_deg = min(a.sh_degree, step // 1000)
        rgb_r, d_r, alpha, info = render(i, sh_deg, refine=step >= 1000)
        e = expo[i]
        rgb_r = rgb_r * torch.exp(e[:3]) + e[3:]
        gt = gt_all[i].to(dev).float() / 255.0
        l1 = (rgb_r - gt).abs().mean()
        ss = ssim(rgb_r.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        loss = 0.8 * l1 + 0.2 * (1 - ss)
        dg = Fn.interpolate(depth_t[i][None, None].to(dev), size=(H, W), mode="nearest")[0, 0]
        m = (dg > 0) & (alpha > 0.5)
        lam = a.depth_weight * max(0.1, 1 - step / a.iters)
        if m.any():
            loss = loss + lam * ((d_r[m] - dg[m]).abs() / dg[m]).mean()
        loss = loss + 1e-3 * (expo ** 2).mean()                                    # exposure stays near identity
        if nrm is not None:
            # flat, compact Gaussians: needles and big blobs are what smears when the viewer turns
            sc = torch.exp(params["scales"]).sort(dim=1).values
            loss = loss + 2.0 * Fn.relu(sc[:, 0] - 0.004).mean() \
                + 0.02 * Fn.relu(sc[:, 2] / sc[:, 1].clamp_min(1e-5) - 3.0).mean() \
                + 1.0 * Fn.relu(sc[:, 2] - 0.15).mean()
        if planes and step % 2 == 0:
            nz = thin_axis(Fn.normalize(params["quats"], dim=-1))
            for p in planes:
                m, d = on_plane(params["means"], p, 0.025)
                m = m & (nz[:, p["axis"]].abs() > 0.7)
                if m.any():
                    loss = loss + a.plane_weight * (d[m].abs().mean() + 0.1 * (1 - nz[m, p["axis"]].abs()).mean())
        if novel and step % 3 == 0:
            T, d0, a0, c0 = novel[int(rng.integers(len(novel)))]
            d0, a0, c0 = d0.to(dev).float(), a0.to(dev).float(), c0.to(dev).float()
            r, al, _ = rasterization(params["means"], Fn.normalize(params["quats"], dim=-1),
                                     torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
                                     torch.cat([params["sh0"], params["shN"]], 1), torch.linalg.inv(T[None]),
                                     nK[None], nW, nH, sh_degree=sh_deg, render_mode="RGB+ED")
            mk = a0 > 0.9
            if mk.any():
                dn, an = r[0, ..., 3], al[0, ..., 0]
                cn = Fn.avg_pool2d(r[0, ..., :3].permute(2, 0, 1)[None], 8)[0]
                mk8 = Fn.avg_pool2d(mk.float()[None, None], 8)[0, 0] > 0.99
                loss = loss + a.novel_weight * (((dn[mk] - d0[mk]).abs() / d0[mk].clamp_min(0.1)).clamp(max=1).mean()
                                                + 0.5 * (1 - an[mk]).mean())
                if mk8.any():
                    loss = loss + 0.3 * a.novel_weight * (cn[:, mk8] - c0[:, mk8]).abs().mean()
        strategy.step_pre_backward(params, opt, sstate, step, info)
        loss.backward()
        for o in opt.values():
            o.step()
            o.zero_grad(set_to_none=True)
        opt_x.step()
        opt_x.zero_grad(set_to_none=True)
        mean_sched.step()
        strategy.step_post_backward(params, opt, sstate, step, info, packed=False)
        n_g = len(params["means"])
        if n_g > a.max_gaussians:                       # slow growth down instead of running out of VRAM
            strategy.grow_grad2d *= 1.3
        if step % 500 == 0 or step == a.iters - 1:
            el = time.time() - t_train
            log(f"[splat] step {step:>6}/{a.iters} | loss {loss.item():.4f} | {n_g:,} Gaussians | "
                f"{el / 60:.1f} min, ~{el / max(step, 1) * (a.iters - step) / 60:.1f} min left")

    # ---------------------------------------------------------------- evaluation on held-out frames
    log("[splat] evaluating on held-out frames ...")
    res, tiles = [], []
    with torch.no_grad():
        for i in test:
            rgb_r, _, _, _ = render(i, a.sh_degree, refine=False)
            p = rgb_r.clamp(0, 1).cpu().numpy()
            g = imgs[i].astype(np.float32) / 255.0
            pm = exposure_matched(p, g)
            s = float(ssim(torch.from_numpy(pm).permute(2, 0, 1)[None].to(dev),
                           torch.from_numpy(g).permute(2, 0, 1)[None].to(dev)))
            res.append({"frame": i, "psnr": psnr(p, g), "psnr_exposure_matched": psnr(pm, g), "ssim": s})
            if len(tiles) < 4:
                tiles.append(np.hstack([imgs[i], (pm * 255).astype(np.uint8)]))
    ev = {"held_out_frames": len(test), "train_frames": len(train), "gaussians": int(len(params["means"])),
          "iters": a.iters, "sh_degree": a.sh_degree,
          "psnr": round(float(np.mean([r["psnr"] for r in res])), 2),
          "psnr_exposure_matched": round(float(np.mean([r["psnr_exposure_matched"] for r in res])), 2),
          "ssim": round(float(np.mean([r["ssim"] for r in res])), 3),
          "train_minutes": round((time.time() - t_train) / 60, 1), "per_frame": res,
          "note": "held-out frames were never trained on (novel views); PSNR / SSIM exposure-matched like evaluation.md"}
    json.dump(ev, open(f"{out}/eval.json", "w"), indent=2)
    if tiles:
        sheet = np.vstack([cv2.resize(t, (t.shape[1] * 360 // t.shape[0], 360)) for t in tiles])
        cv2.imwrite(f"{out}/test_views.jpg", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    log(f"[splat] held-out: PSNR {ev['psnr_exposure_matched']} dB (exposure-matched), SSIM {ev['ssim']} | "
        f"{ev['gaussians']:,} Gaussians")

    final = {k: v.detach() for k, v in params.items()}
    save_ply(f"{out}/scene_trained.ply", final, a.sh_degree)
    if not a.no_finish:
        try:
            final, ev["finish"] = finish(final, run, c2w_t, K_t, W, H, torch.from_numpy(depth), out)
            json.dump(ev, open(f"{out}/eval.json", "w"), indent=2)
        except Exception as e:  # noqa: BLE001 - the trained splat is still usable
            log(f"[splat] clean + fill step failed ({e}); keeping the splat as trained")
    save_ply(f"{out}/scene.ply", final, a.sh_degree)
    log(f"[splat] scene.ply {os.path.getsize(f'{out}/scene.ply') / 1e6:.0f} MB")

    if not a.no_video:
        log("[splat] fly-through video (video | splat) ...")
        @torch.no_grad()
        def rr(i):
            rgb_r, _, _, _ = render(i, a.sh_degree, refine=i not in set(test))
            if i not in set(test):
                e = expo[i]
                rgb_r = rgb_r * torch.exp(e[:3]) + e[3:]
            return rgb_r
        try:
            write_flythrough(f"{out}/flythrough.mp4", imgs, rr, max(1.0, cfg.get("fps", 10.0)))
        except Exception as e:  # noqa: BLE001 - the splat itself is already saved
            log(f"[splat] fly-through video skipped: {e}")
    log(f"[splat] done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
