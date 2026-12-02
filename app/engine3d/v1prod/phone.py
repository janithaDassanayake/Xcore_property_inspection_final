"""Phone AR poses (ARKit / ARCore) uploaded with the walkthrough video.

The phone's AR system tracks its camera in real metres from the camera + motion sensors. We use it
as an independent second observer of the DA3 camera path:

  * metric scale  : Umeyama similarity DA3 centres -> phone centres replaces the
                    "camera held 1.5 m above the floor" guess
  * pose agreement: per frame, how well the DA3 pose matches the phone pose after that alignment
                    (1 = agree, 0 = disagree) -> lowers the coverage trust of frames where they differ
                    and keeps bad frames out of the fused mesh
  * gravity       : the phone's world is gravity-aligned (y up); mapped into the DA3 frame through the
                    camera orientations it gives the true "up" for the floor / wall alignment
  * trajectory    : DA3 camera centres are moved onto the phone path (in the DA3 frame), which removes
                    DA3's scale drift between its 100-frame chunks

File format (JSON), one entry per phone camera frame, times relative to the first video frame:

    {"source": "arcore", "convention": "opengl", "time_offset_s": 0.0,
     "frames": [{"t": 0.033, "c2w": [[...4], [...4], [...4], [0, 0, 0, 1]]}, ...]}

c2w = camera-to-world (row-major). convention "opengl" (ARKit / ARCore / WebXR: camera x right,
y up, z backwards) or "opencv" (x right, y down, z forward). The phone world must be gravity-aligned
with "world_up" (default [0, 1, 0], as in ARKit / ARCore).
"""

import json

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

GL_TO_CV = np.diag([1.0, -1.0, -1.0])     # flips camera y and z axes (OpenGL <-> OpenCV camera)
MIN_PATH_M = 0.5                          # less phone movement than this -> scale not observable
AGREE_POS_M = (0.05, 0.30)                # position residual: full agreement .. none
AGREE_ROT_DEG = (3.0, 15.0)               # rotation residual: full agreement .. none


def load(path):
    """-> (times (M,), c2w (M, 4, 4) in OpenCV camera axes, meta dict)."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    fr = sorted(d["frames"], key=lambda x: x["t"])
    t = np.array([x["t"] for x in fr], float) - float(d.get("time_offset_s", 0.0))
    T = np.array([x["c2w"] for x in fr], float)
    if T.ndim != 3 or T.shape[1:] != (4, 4) or len(T) < 2:
        raise ValueError("phone poses: need >= 2 frames with a 4x4 'c2w'")
    if d.get("convention", "opengl").lower() == "opengl":
        T[:, :3, :3] = T[:, :3, :3] @ GL_TO_CV
    return t, T, {k: v for k, v in d.items() if k != "frames"}


def interpolate(t_ph, T_ph, t_query, max_gap=0.25):
    """Phone pose at each query time (linear position, slerp rotation). NaN where the nearest
    phone sample is more than max_gap seconds away (phone tracking lost / outside the recording)."""
    out = np.full((len(t_query), 4, 4), np.nan)
    tq = np.asarray(t_query, float)
    inside = (tq >= t_ph[0]) & (tq <= t_ph[-1])
    near = np.min(np.abs(tq[:, None] - t_ph[None, :]), axis=1) <= max_gap
    ok = inside & near
    if not ok.any():
        return out
    sl = Slerp(t_ph, Rotation.from_matrix(T_ph[:, :3, :3]))
    R = sl(tq[ok]).as_matrix()
    P = np.stack([np.interp(tq[ok], t_ph, T_ph[:, i, 3]) for i in range(3)], axis=1)
    out[ok] = np.eye(4)
    out[ok, :3, :3] = R
    out[ok, :3, 3] = P
    return out


def umeyama(src, dst):
    """Similarity (s, R, t) with dst ~ s R src + t (least squares)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    A, B = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(B.T @ A / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    var = (A ** 2).sum() / len(src)
    s = float(np.trace(np.diag(S) @ D) / max(var, 1e-12))
    return s, R, mu_d - s * R @ mu_s


def _ramp(x, lo, hi):
    return np.clip(1.0 - (x - lo) / (hi - lo), 0.0, 1.0)


def rotation_alignment(R_da3, R_phone):
    """World rotation R with R_phone_k ~ R R_da3_k (chordal L2 mean over all frames). Camera
    orientations pin down the rotation far better than a mostly flat walking path does."""
    U, _, Vt = np.linalg.svd(np.einsum("nij,nkj->ik", R_phone, R_da3))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def compare(c2w_da3, c2w_phone, world_up=(0.0, 1.0, 0.0)):
    """Align the DA3 camera path to the phone path. c2w_phone rows may be NaN (no phone pose).
    Returns None when the phone moved too little to observe scale, else a dict with
    scale (metres per DA3 unit), residuals and agreement (F,) in [0, 1] (NaN = no phone pose)."""
    ok = np.isfinite(c2w_phone[:, 0, 0])
    if ok.sum() < 5:
        return None
    Cd, Cp = c2w_da3[ok, :3, 3], c2w_phone[ok, :3, 3]
    path = float(np.linalg.norm(np.diff(Cp, axis=0), axis=1).sum())
    if path < MIN_PATH_M:
        return None
    # robust: refit on the frames that agree, so a few bad DA3 poses do not tilt the alignment of all others
    inl = np.ones(len(Cd), bool)
    for _ in range(3):
        s, R, t = umeyama(Cd[inl], Cp[inl])
        r = np.linalg.norm((s * Cd @ R.T + t) - Cp, axis=1)
        new = r <= max(AGREE_POS_M[0], 3.0 * float(np.median(r)))
        if new.sum() < 5 or (new == inl).all():
            break
        inl = new
    F = len(c2w_da3)
    pos_res = np.full(F, np.nan)
    rot_res = np.full(F, np.nan)
    pos_res[ok] = np.linalg.norm((s * Cd @ R.T + t) - Cp, axis=1)
    Rd = R @ c2w_da3[ok, :3, :3]
    rel = np.einsum("nji,njk->nik", c2w_phone[ok, :3, :3], Rd)          # R_phone^T R_da3
    rot_res[ok] = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    agree = np.full(F, np.nan)
    agree[ok] = np.minimum(_ramp(pos_res[ok], *AGREE_POS_M), _ramp(rot_res[ok], *AGREE_ROT_DEG))
    # gravity in the DA3 frame, from the orientation-based world rotation
    Rr = rotation_alignment(c2w_da3[ok, :3, :3], c2w_phone[ok, :3, :3])
    up = Rr.T @ (np.asarray(world_up, float) / np.linalg.norm(world_up))
    # scale drift: the same fit on the first and the second half of the walk
    idx = np.flatnonzero(ok)
    h = len(idx) // 2
    drift = None
    if h >= 5:
        s1 = umeyama(c2w_da3[idx[:h], :3, 3], c2w_phone[idx[:h], :3, 3])[0]
        s2 = umeyama(c2w_da3[idx[h:], :3, 3], c2w_phone[idx[h:], :3, 3])[0]
        drift = round(100.0 * abs(s1 - s2) / s, 1)
    return {"scale": s, "matched_frames": int(ok.sum()), "phone_path_m": round(path, 2),
            "pos_rms_m": round(float(np.sqrt(np.nanmean(pos_res ** 2))), 4),
            "rot_median_deg": round(float(np.nanmedian(rot_res)), 2),
            "agreeing_frames": int((agree[ok] >= 0.5).sum()), "scale_drift_pct": drift,
            "up_da3": up, "R": R, "t": t,
            "agreement": agree, "pos_res_m": pos_res, "rot_res_deg": rot_res}


def corrected_centres(c2w_da3, c2w_phone, r, min_matched=0.8):
    """DA3 camera centres moved onto the phone path, expressed in the DA3 frame (DA3 units).
    Frames without a phone pose get the offset interpolated from their neighbours. None when too
    few frames have a phone pose (the correction would be patchy)."""
    ok = np.isfinite(c2w_phone[:, 0, 0])
    if ok.mean() < min_matched:
        return None
    Cd = c2w_da3[:, :3, 3]
    target = np.full_like(Cd, np.nan)
    target[ok] = ((c2w_phone[ok, :3, 3] - r["t"]) @ r["R"]) / r["scale"]      # inverse similarity
    off = target - Cd
    k = np.arange(len(Cd))
    for i in range(3):
        off[:, i] = np.interp(k, k[ok], off[ok, i])
    return Cd + off
