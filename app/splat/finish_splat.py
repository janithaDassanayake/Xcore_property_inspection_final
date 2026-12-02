"""Finishing step for the photoreal splat: no floating artefacts, no empty places.

    splat\\venv\\Scripts\\python.exe splat\\finish_splat.py --run data\\slam\\<name>

train_splat.py calls `finish()` after training; this file can also be run alone on an existing
10_splat/scene_trained.ply (or scene.ply of an older run).

1. Clean   - Gaussians that float in the free space between the camera and the measured surface (they lie
             clearly in front of the Depth Anything 3 depth in several frames and agree with it in fewer) are
             removed, as are almost transparent ones, oversized ones and ones far outside the room.
2. Fill    - the splat only has Gaussians where the video looked. Everywhere else (floor under and behind
             furniture, wall parts and ceiling the camera never turned to) the clean room model of the engine
             (01_clean_model/structure_only.glb: straight walls, floor, ceiling with their textures) is sampled
             and added as flat Gaussians - but only where no training camera sees a trained surface at or behind
             that place, so the measured content is never covered. These Gaussians are inferred, not measured;
             their number is written to eval.json.
3. Preview - look_around.jpg: the finished splat seen from inside the room in directions the video camera
             did not necessarily look (the 360 degree check).
"""
from __future__ import annotations

import argparse
import json
import math
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as Fn

from gsplat import rasterization

SH_C0 = 0.28209479177387814


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- rendering helpers
def sh_degree_of(P):
    return int(round(math.sqrt(P["shN"].shape[1] + 1))) - 1


@torch.no_grad()
def render(P, c2w, K, W, H, mode="RGB+ED"):
    """c2w [4,4], K [3,3] tensors -> rgb [H,W,3], depth [H,W], alpha [H,W]."""
    r, alpha, _ = rasterization(P["means"], Fn.normalize(P["quats"], dim=-1), torch.exp(P["scales"]),
                                torch.sigmoid(P["opacities"]), torch.cat([P["sh0"], P["shN"]], 1),
                                torch.linalg.inv(c2w[None]), K[None], W, H, sh_degree=sh_degree_of(P),
                                render_mode=mode)
    return r[0, ..., :3], r[0, ..., 3], alpha[0, ..., 0]


def select(P, keep):
    return {k: v[keep] for k, v in P.items()}


def project(xyz, c2w, K):
    """World points [N,3] -> pixel u, v and camera depth z (tensors)."""
    w2c = torch.linalg.inv(c2w)
    pc = xyz @ w2c[:3, :3].T + w2c[:3, 3]
    z = pc[:, 2]
    zs = z.clamp_min(1e-6)
    return K[0, 0] * pc[:, 0] / zs + K[0, 2], K[1, 1] * pc[:, 1] / zs + K[1, 2], z


# ---------------------------------------------------------------- flat surfaces of the room model
def load_planes(run):
    """Walls, floor and ceiling of the room model (03_floor_plan/layout.json; all axis-aligned in the model
    frame): axis (0 x, 1 y, 2 z), offset on it, sign of the normal that points into the room, the box spanned."""
    path = f"{run}/03_floor_plan/layout.json"
    if not os.path.exists(path):
        return []
    L = json.load(open(path))
    h = float(L.get("ceiling_height_m") or 2.6)
    planes = []
    for w in L.get("walls", []):
        ax = 0 if w["axis"] == "x" else 2
        lo, hi = [0.0, 0.0, 0.0], [0.0, h, 0.0]
        lo[ax] = hi[ax] = float(w["offset"])
        lo[2 - ax], hi[2 - ax] = float(min(w["t0"], w["t1"])), float(max(w["t0"], w["t1"]))
        planes.append({"kind": "wall", "axis": ax, "offset": float(w["offset"]), "sign": int(w.get("sign", 1)),
                       "lo": lo, "hi": hi})
    if planes:
        lo = [min(p["lo"][k] for p in planes) for k in range(3)]
        hi = [max(p["hi"][k] for p in planes) for k in range(3)]
        for y, s, kind in ((0.0, 1, "floor"), (h, -1, "ceiling")):
            planes.append({"kind": kind, "axis": 1, "offset": y, "sign": s,
                           "lo": [lo[0], y, lo[2]], "hi": [hi[0], y, hi[2]]})
    return planes


def on_plane(xyz, p, tol, pad=0.05):
    """Mask of the points within tol of plane p (inside its extent) and their signed distance. numpy or torch."""
    ax = p["axis"]
    d = xyz[:, ax] - p["offset"]
    m = (d < tol) & (d > -tol)
    for k in range(3):
        if k != ax:
            m = m & (xyz[:, k] > p["lo"][k] - pad) & (xyz[:, k] < p["hi"][k] + pad)
    return m, d


def thin_axis(quats):
    """World direction of the local z axis (the thin axis of a surface Gaussian). quats wxyz, normalised."""
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)


# ---------------------------------------------------------------- 1. clean
@torch.no_grad()
def clean(P, c2w, K, depth, bounds, min_free=3, margin=3.0, min_seen=5):
    """depth: [N,h,w] DA3 depth in metres (0 = no value), any resolution. bounds: (lo, hi) of the room model."""
    dev = P["means"].device
    xyz = P["means"]
    n = len(xyz)
    h, w = depth.shape[1:]
    free = torch.zeros(n, device=dev, dtype=torch.int16)
    agree = torch.zeros(n, device=dev, dtype=torch.int16)
    seen = torch.zeros(n, device=dev, dtype=torch.int16)
    for i in range(len(c2w)):
        Ki = K[i].clone()
        Ki[0] *= w / (2 * K[i, 0, 2])
        Ki[1] *= h / (2 * K[i, 1, 2])
        u, v, z = project(xyz, c2w[i], Ki)
        ok = (z > 0.15) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        idx = ok.nonzero()[:, 0]
        d = depth[i].to(dev)[v[idx].long(), u[idx].long()]
        zi = z[idx]
        has = d > 0
        fr = has & (zi < 0.8 * d - 0.10)                   # well in front of the measured surface
        ag = has & ((zi - d).abs() < 0.05 * d + 0.06)
        free[idx[fr]] += 1
        agree[idx[ag]] += 1
        seen[idx[~has | (zi < 1.05 * d + 0.06)]] += 1
    op = torch.sigmoid(P["opacities"])
    big = torch.exp(P["scales"]).max(1).values
    lo = torch.tensor(bounds[0], device=dev, dtype=torch.float32) - margin
    hi = torch.tensor(bounds[1], device=dev, dtype=torch.float32) + margin
    out = ((xyz < lo) | (xyz > hi)).any(1)
    # under the floor or above the ceiling of the room model: kept only where the measured depth confirms
    # it in several frames (the real ceiling can sit a little higher than the model's)
    beyond = (xyz[:, 1] < float(bounds[0][1]) - 0.10) | (xyz[:, 1] > float(bounds[1][1]) + 0.10)
    out = out | (beyond & (agree < 3))
    floater = (free >= min_free) & (free > 2 * agree)
    # what only a handful of frames saw (a glimpse through a doorway, the edge of a pan) is too rough to
    # show; the fill step puts the plain room model there instead
    rare = seen < min(min_seen, max(2, len(c2w) // 10))
    drop = floater | (op < 0.02) | (big > 1.5) | out | rare
    stats = {"floaters_removed": int(floater.sum()), "transparent_removed": int((op < 0.02).sum()),
             "oversized_removed": int((big > 1.5).sum()), "outside_removed": int(out.sum()),
             "barely_seen_removed": int((rare & ~floater & ~out & (op >= 0.02)).sum())}
    return select(P, ~drop), stats


# ---------------------------------------------------------------- 2. fill
def sample_shell(glb_path, spacing=0.03, seed=0):
    """Evenly spread points on the clean room model -> xyz, normal, rgb (0..1), part id per point."""
    import trimesh
    sc = trimesh.load(glb_path)
    geoms = sc.dump() if hasattr(sc, "dump") else [sc]      # world transforms applied
    rng = np.random.default_rng(seed)
    X, Nn, C = [], [], []
    for g in geoms:
        if len(g.faces) == 0:
            continue
        tri = g.triangles
        area = g.area_faces
        n_pts = 5 * int(area.sum() / (spacing * spacing))
        if n_pts == 0:
            continue
        f = rng.choice(len(area), n_pts, p=area / area.sum())
        r1, r2 = rng.random(n_pts), rng.random(n_pts)
        s1 = np.sqrt(r1)
        b = np.stack([1 - s1, s1 * (1 - r2), s1 * r2], 1)
        # one point per spacing-sized cell: evenly spread, so the discs leave no holes between them
        cell = np.floor((tri[f] * b[:, :, None]).sum(1) / spacing).astype(np.int64)
        first = np.unique(cell, axis=0, return_index=True)[1]
        f, b, n_pts = f[first], b[first], len(first)
        X.append((tri[f] * b[:, :, None]).sum(1))
        Nn.append(g.face_normals[f])
        col = np.full((n_pts, 3), 0.75)
        vis = g.visual
        try:
            if getattr(vis, "uv", None) is not None and vis.material is not None:
                img = getattr(vis.material, "baseColorTexture", None) or getattr(vis.material, "image", None)
                if img is not None:
                    im = np.asarray(img.convert("RGB"), np.float32) / 255.0
                    uv = (vis.uv[g.faces[f]] * b[:, :, None]).sum(1)
                    px = np.clip((uv[:, 0] % 1.0) * (im.shape[1] - 1), 0, im.shape[1] - 1).astype(int)
                    py = np.clip((1 - uv[:, 1] % 1.0) * (im.shape[0] - 1), 0, im.shape[0] - 1).astype(int)
                    col = im[py, px]
            elif hasattr(vis, "vertex_colors"):
                col = (vis.vertex_colors[g.faces[f]][:, :, :3].astype(np.float32) * b[:, :, None]).sum(1) / 255.0
        except Exception:  # noqa: BLE001 - a part without a usable texture keeps the neutral colour
            pass
        # texels the video never coloured are black in the model's texture: these points are only used where
        # nothing was seen, so they take the usual colour of their wall / floor / ceiling instead
        col = np.array(col, np.float32)
        lum = col.mean(1)
        if (lum > 0.12).any():
            med = np.median(col[lum > 0.12], 0)
            col[lum < 0.6 * med.mean()] = med
        C.append(col)
    return (np.concatenate(X).astype(np.float32), np.concatenate(Nn).astype(np.float32),
            np.concatenate(C).astype(np.float32))


def closing_box(xyz, nrm, rgb, spacing, margin=0.3):
    """Plain backdrop around the room model: four walls on its bounding box and the floor / ceiling planes
    continued up to them, in the median colours of the model. Where the model has no wall (a part of the
    house the video did not enter) the view then ends on a plain surface instead of on nothing."""
    hor, mid = np.abs(nrm[:, 1]) > 0.5, 0.5 * float(xyz[:, 1].max())
    wall, flo, cei = ~hor, hor & (xyz[:, 1] < mid), hor & (xyz[:, 1] >= mid)
    med = lambda m, d: np.median(rgb[m], 0) if m.any() else np.array(d, np.float32)
    c_wall, c_flo, c_cei = med(wall, [.8, .8, .78]), med(flo, [.7, .68, .62]), med(cei, [.85, .85, .85])
    x0, z0 = xyz[:, 0].min() - margin, xyz[:, 2].min() - margin
    x1, z1 = xyz[:, 0].max() + margin, xyz[:, 2].max() + margin
    y1 = float(xyz[:, 1].max())
    gx, gz, gy = np.arange(x0, x1, spacing), np.arange(z0, z1, spacing), np.arange(0, y1, spacing)
    X, Nn, C = [], [], []

    def add(p, n, c):
        X.append(p.reshape(-1, 3))
        Nn.append(np.tile(np.array(n, np.float32), (p.size // 3, 1)))
        C.append(np.tile(c, (p.size // 3, 1)))
    for xw, nx in ((x0, 1), (x1, -1)):
        zz, yy = np.meshgrid(gz, gy)
        add(np.stack([np.full_like(zz, xw), yy, zz], -1), [nx, 0, 0], c_wall)
    for zw, nz in ((z0, 1), (z1, -1)):
        xx, yy = np.meshgrid(gx, gy)
        add(np.stack([xx, yy, np.full_like(xx, zw)], -1), [0, 0, nz], c_wall)
    # floor / ceiling only outside the footprint the model already has
    cell = 2 * spacing
    occ = np.zeros((int((x1 - x0) / cell) + 2, int((z1 - z0) / cell) + 2), bool)
    f = xyz[flo]
    occ[((f[:, 0] - x0) / cell).astype(int), ((f[:, 2] - z0) / cell).astype(int)] = True
    occ = cv2.dilate(occ.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    xx, zz = np.meshgrid(gx, gz)
    free = ~occ[((xx - x0) / cell).astype(int), ((zz - z0) / cell).astype(int)]
    for y, ny, c in ((0.0, 1, c_flo), (y1, -1, c_cei)):
        add(np.stack([xx[free], np.full(int(free.sum()), y), zz[free]], -1), [0, ny, 0], c)
    return (np.concatenate(X).astype(np.float32), np.concatenate(Nn).astype(np.float32),
            np.concatenate(C).astype(np.float32))


def quat_z_to(n):
    """Unit quaternions (wxyz) that rotate the z axis onto the unit vectors n [N,3]."""
    z = np.array([0, 0, 1.0], np.float32)
    c = n @ z
    ax = np.cross(np.broadcast_to(z, n.shape), n)
    q = np.concatenate([(1 + c)[:, None], ax], 1)
    flip = c < -0.9999
    q[flip] = [0, 1, 0, 0]
    return (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)


@torch.no_grad()
def fill(P, glb_path, c2w, K, W, H, spacing=0.03, view_step=1, scale_down=2):
    """Adds flat Gaussians of the clean room model where no training camera sees a trained surface there."""
    dev = P["means"].device
    xyz, nrm, rgb = sample_shell(glb_path, spacing)
    bx, bn, bc = closing_box(xyz, nrm, rgb, spacing * 1.5)
    n_shell = len(xyz)
    xyz, nrm, rgb = np.concatenate([xyz, bx]), np.concatenate([nrm, bn]), np.concatenate([rgb, bc])
    sp = np.concatenate([np.full(n_shell, spacing, np.float32), np.full(len(bx), spacing * 1.5, np.float32)])
    X = torch.from_numpy(xyz).to(dev)
    n = len(X)
    shown = torch.zeros(n, dtype=torch.int16, device=dev)     # a trained surface is at this point
    through = torch.zeros(n, dtype=torch.int16, device=dev)   # trained content is seen behind this point
    w, h = W // scale_down, H // scale_down
    for i in range(0, len(c2w), view_step):
        Ki = K[i].clone()
        Ki[:2] /= scale_down
        _, d, a = render(P, c2w[i], Ki, w, h)
        u, v, z = project(X, c2w[i], Ki)
        ok = (z > 0.1) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        idx = ok.nonzero()[:, 0]
        dd, aa, zi = d[v[idx].long(), u[idx].long()], a[v[idx].long(), u[idx].long()], z[idx]
        tol = 0.05 * zi + 0.10
        solid = aa > 0.6
        shown[idx[solid & ((dd - zi).abs() <= tol)]] += 1
        through[idx[solid & (dd > zi + tol)]] += 1            # e.g. the next room through a doorway
    horizontal = torch.from_numpy(np.abs(nrm[:, 1]) > 0.5).to(dev)
    covered = (shown >= 1) | (through >= 2)
    k_sh = P["shN"].shape[1]

    def gaussians(sel):
        m = int(sel.sum())
        sk = np.log(sp[sel])
        return {"means": torch.from_numpy(xyz[sel]),
                "sh0": torch.from_numpy((rgb[sel] - 0.5) / SH_C0)[:, None, :],
                "shN": torch.zeros(m, k_sh, 3),
                "opacities": torch.full((m,), float(np.log(0.97 / 0.03))),
                "scales": torch.from_numpy(np.stack([sk, sk, sk + math.log(0.15)], 1).astype(np.float32)),
                "quats": torch.from_numpy(quat_z_to(nrm[sel]))}

    keep = ~covered
    out = {k: torch.cat([P[k], v.to(dev).float()]) for k, v in gaussians(keep.cpu().numpy()).items()}

    # second pass: stand on the walked path and look in every direction. A point that was left out above but
    # lies where the view is still empty is put back (floor / ceiling always; wall points only when hardly
    # any camera saw something behind them, so doorways and windows stay open).
    can = ~keep & (shown == 0) & (horizontal | (through <= 3))
    back = torch.zeros(n, dtype=torch.bool, device=dev)
    lw, lh = 240, 200
    lf = 0.5 * lw / math.tan(math.radians(80) / 2)
    LK = torch.tensor([[lf, 0, lw / 2], [0, lf, lh / 2], [0, 0, 1]], device=dev)
    centres = c2w[:, :3, 3].cpu().numpy()
    for k in np.linspace(0, len(centres) - 1, 14)[1:-1].astype(int):
        for j in range(8):
            for pitch in (-0.9, -0.45, 0.0, 0.45, 0.9):
                T = torch.from_numpy(look_dir_c2w(centres[k], 2 * math.pi * j / 8, pitch)).to(dev)
                _, _, a = render(out, T, LK, lw, lh)
                if float((a < 0.3).float().mean()) < 1e-4:
                    continue
                u, v, z = project(X, T, LK)
                idx = (can & (z > 0.1) & (u >= 0) & (u < lw - 1) & (v >= 0) & (v < lh - 1)).nonzero()[:, 0]
                back[idx[a[v[idx].long(), u[idx].long()] < 0.3]] = True
    if back.any():
        out = {k: torch.cat([out[k], v.to(dev).float()]) for k, v in gaussians(back.cpu().numpy()).items()}

    # third pass, for the view from above: floor points that have no Gaussian near floor level around them
    # (left out by the camera votes, but the cameras never looked straight down there) are put back
    cell = 0.05
    m0 = out["means"]
    low = (m0[:, 1] < 0.25) & (torch.sigmoid(out["opacities"]) > 0.3)
    org = torch.minimum(m0[low][:, [0, 2]].min(0).values, X[:, [0, 2]].min(0).values) - cell
    top = torch.maximum(m0[low][:, [0, 2]].max(0).values, X[:, [0, 2]].max(0).values) + cell
    gw, gh = [int(v) + 2 for v in ((top - org) / cell).tolist()]
    occ = torch.zeros(gw, gh, device=dev)
    ij = ((m0[low][:, [0, 2]] - org) / cell).long()
    occ[ij[:, 0], ij[:, 1]] = 1
    occ = Fn.max_pool2d(occ[None, None], 3, 1, 1)[0, 0] > 0
    sj = ((X[:, [0, 2]] - org) / cell).long()
    bare = horizontal & (X[:, 1] < 0.25) & ~keep & ~back & ~occ[sj[:, 0], sj[:, 1]]
    if bare.any():
        out = {k: torch.cat([out[k], v.to(dev).float()]) for k, v in gaussians(bare.cpu().numpy()).items()}
    return out, {"inferred_gaussians": int(keep.sum() + back.sum() + bare.sum()), "shell_points": n}


# ---------------------------------------------------------------- 3. preview
def look_dir_c2w(pos, yaw, pitch=0.0):
    """Camera (OpenCV axes) at pos looking along yaw (around world y, which is up) with pitch (up = positive)."""
    f = np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)])
    up = np.array([0, 1.0, 0])
    r = np.cross(f, up)                                      # OpenCV: x right, y down, z forward
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    T = np.eye(4, dtype=np.float32)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = r, d, f, pos
    return T


@torch.no_grad()
def look_around(P, c2w, path, n_pos=3, n_yaw=8, size=(480, 400), fov=80.0, before=None):
    """Sheet: n_pos places on the walked path x n_yaw directions. With `before`, each row is doubled
    (splat as trained above the finished one)."""
    dev = P["means"].device
    W, H = size
    f = 0.5 * W / math.tan(math.radians(fov) / 2)
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], device=dev)
    centres = c2w[:, :3, 3].cpu().numpy()
    rows = []
    for k in np.linspace(0, len(centres) - 1, n_pos + 2)[1:-1].astype(int):
        for Q in ([before, P] if before is not None else [P]):
            tiles = []
            for j in range(n_yaw):
                T = torch.from_numpy(look_dir_c2w(centres[k], 2 * math.pi * j / n_yaw)).to(dev)
                rgb, _, a = render(Q, T, K, W, H)
                img = (rgb.clamp(0, 1) * a[..., None]).cpu().numpy()        # empty places stay black
                tiles.append((img * 255).astype(np.uint8))
            rows.append(np.hstack(tiles))
    cv2.imwrite(path, cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


@torch.no_grad()
def empty_fraction(P, c2w, n_pos=6, n_yaw=8, size=(240, 200), fov=80.0):
    """Share of pixels that show nothing when looking around (level, all directions) from the walked path."""
    dev = P["means"].device
    W, H = size
    f = 0.5 * W / math.tan(math.radians(fov) / 2)
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], device=dev)
    centres = c2w[:, :3, 3].cpu().numpy()
    tot = 0.0
    cnt = 0
    for k in np.linspace(0, len(centres) - 1, n_pos + 2)[1:-1].astype(int):
        for j in range(n_yaw):
            for pitch in (-0.6, 0.0, 0.6):
                T = torch.from_numpy(look_dir_c2w(centres[k], 2 * math.pi * j / n_yaw, pitch)).to(dev)
                _, _, a = render(P, T, K, W, H)
                tot += float((a < 0.5).float().mean())
                cnt += 1
    return tot / cnt


# ---------------------------------------------------------------- all steps
def finish(P, run, c2w, K, W, H, depth, out_dir, spacing=0.03):
    """P: dict of tensors (means, sh0, shN, opacities, scales, quats) on the GPU. Returns the finished dict
    and a stats dict. c2w [N,4,4], K [N,3,3] tensors on the GPU; depth [N,h,w] CPU tensor."""
    glb = f"{run}/01_clean_model/structure_only.glb"
    stats = {"gaussians_trained": int(len(P["means"]))}
    stats["empty_view_share_before"] = round(empty_fraction(P, c2w), 4)
    import trimesh
    bounds = trimesh.load(glb).bounds if os.path.exists(glb) else None
    if bounds is None:
        b = P["means"].detach().cpu().numpy()
        bounds = (np.percentile(b, 1, 0), np.percentile(b, 99, 0))
    stats["room_bounds"] = [[round(float(v), 3) for v in bounds[0]], [round(float(v), 3) for v in bounds[1]]]
    Q, st = clean(P, c2w, K, depth, bounds)
    planes = load_planes(run)
    stats["walls"] = [{k: p[k] for k in ("axis", "offset", "sign", "lo", "hi")} for p in planes if p["kind"] == "wall"]
    stats.update(st)
    log(f"[splat] clean: {st}")
    if os.path.exists(glb):
        Q, st = fill(Q, glb, c2w, K, W, H, spacing)
        stats.update(st)
        log(f"[splat] fill: {st['inferred_gaussians']:,} inferred Gaussians of the room model added "
            f"(of {st['shell_points']:,} sampled)")
    else:
        log("[splat] fill skipped: no clean room model (01_clean_model/structure_only.glb)")
    stats["empty_view_share_after"] = round(empty_fraction(Q, c2w), 4)
    stats["gaussians"] = int(len(Q["means"]))
    try:
        look_around(Q, c2w, f"{out_dir}/look_around.jpg", before=P)
    except Exception as e:  # noqa: BLE001 - preview only
        log(f"[splat] look_around.jpg skipped: {e}")
    log(f"[splat] looking around from the walked path, empty share of the view: "
        f"{stats['empty_view_share_before'] * 100:.1f}% -> {stats['empty_view_share_after'] * 100:.1f}%")
    return Q, stats


def main():
    from train_splat import load_ply, load_run, save_ply
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--spacing", type=float, default=0.03, help="distance of the inferred Gaussians (m)")
    a = ap.parse_args()
    run = os.path.abspath(a.run)
    out = f"{run}/10_splat"
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.8)
    src = f"{out}/scene_trained.ply"
    if not os.path.exists(src):                      # older run: keep what was trained before finishing it
        os.replace(f"{out}/scene.ply", src)
    P = load_ply(src, dev)
    imgs, K, c2w, depth, _, _ = load_run(run)
    H, W = imgs.shape[1:3]
    Q, stats = finish(P, run, torch.from_numpy(c2w).to(dev), torch.from_numpy(K).to(dev), W, H,
                      torch.from_numpy(depth), out, a.spacing)
    save_ply(f"{out}/scene.ply", Q, sh_degree_of(Q))
    ev_path = f"{out}/eval.json"
    ev = json.load(open(ev_path)) if os.path.exists(ev_path) else {}
    ev["finish"] = stats
    json.dump(ev, open(ev_path, "w"), indent=2)
    log(f"[splat] finished scene.ply: {stats['gaussians']:,} Gaussians")


if __name__ == "__main__":
    main()
