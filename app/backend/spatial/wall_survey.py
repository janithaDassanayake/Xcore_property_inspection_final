"""Wall survey: what the reconstructed geometry says about one wall of the room model.

Used by room_measure.py. Pure OpenCV + numpy, no AI.

A wall is the vertical rectangle between two plan points (a, b) and the floor / ceiling. Its own
coordinates are t (metres along the wall from a), y (height) and d (distance from the wall plane,
positive towards the room). The points lying on the wall are counted on a 2 cm grid over (t, y):

  * cells with points are reconstructed surface -> coverage of the wall;
  * empty rectangles are openings: a door (from the floor to a lintel at 1.9 m or more, 0.55-1.8 m
    wide), a window (sill at 0.3 m or more, below the ceiling) or a pass-through (from the floor,
    other proportions). Points behind the wall plane show that an opening is seen through; a surface
    a few centimetres behind it is a closed door or a window pane / blind;
  * every other empty or thin region is a coverage gap, with its reason: no points, low density, or
    occluded by the object that stands in front of it.

Opening edges are placed finer than the grid by counting: where wall points arrive at a steady rate
per metre next to an edge, the number of points between a start position and the middle of the
opening, divided by that rate, is the distance from the start to the edge.

Also here: the line model of a wall on the plan (fit, residual statistics, position uncertainty) and
even sampling of a triangle mesh, which room_measure.py needs to prepare its inputs.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CELL = 0.02            # m, grid cell of a wall's occupancy image
EDGE_MARGIN = 0.04     # m, rows this close to the floor / ceiling belong to the junction and are not judged

_K3 = np.ones((3, 3), np.uint8)
_K5 = np.ones((5, 5), np.uint8)


# ---------------------------------------------------------------- mesh sampling
def sample_mesh_points(vertices: np.ndarray, faces: np.ndarray, spacing: float, max_points: int,
                       seed: int = 0) -> np.ndarray:
    """Points spread evenly over the surface of a triangle mesh (about one per spacing x spacing),
    followed by the mesh's own vertices. Large flat triangles would otherwise be almost empty."""
    p0, p1, p2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    count = int(min(max_points, areas.sum() / spacing ** 2))
    if count <= 0:
        return vertices
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(faces), count, p=areas / areas.sum())
    r1, r2 = rng.random(count), rng.random(count)
    root = np.sqrt(r1)                                   # square root -> uniform over the triangle
    weights = np.stack([1 - root, root * (1 - r2), root * r2], 1)
    inside = weights[:, :1] * p0[picked] + weights[:, 1:2] * p1[picked] + weights[:, 2:] * p2[picked]
    return np.concatenate([inside, vertices])


# ---------------------------------------------------------------- a wall as a line on the plan
class WallLine:
    """Line on the plan (x, z): a point on it and its unit direction. The normal is the direction
    turned 90 degrees to the left."""

    def __init__(self, point, direction):
        self.point = np.asarray(point, float)
        self.direction = np.asarray(direction, float) / np.linalg.norm(direction)

    @property
    def normal(self) -> np.ndarray:
        return np.array([-self.direction[1], self.direction[0]])

    def offset_of(self, q):
        """Signed distance of plan point(s) q from the line."""
        return (q - self.point) @ self.normal

    def along(self, q):
        """Position of plan point(s) q along the line."""
        return (q - self.point) @ self.direction

    def reversed(self) -> "WallLine":
        return WallLine(self.point, -self.direction)


def fit_line(points: np.ndarray) -> WallLine:
    """Robust line through plan points (OpenCV's Huber fit, so a few stray points do not turn it)."""
    vx, vy, x0, y0 = cv2.fitLine(np.ascontiguousarray(points, np.float32), cv2.DIST_HUBER, 0, 0.001, 0.001).ravel()
    direction = np.array([vx, vy], np.float64)
    return WallLine(np.array([x0, y0], np.float64), direction / np.linalg.norm(direction))


def line_stats(line: WallLine, points: np.ndarray, heights: np.ndarray, cell: float = CELL) -> dict:
    """How well the points support the line: residual RMS, the number of independent samples (occupied
    cell x cell patches of the wall) and where along the line the points lie."""
    residual, t = line.offset_of(points), line.along(points)
    patches = np.unique(np.stack([np.floor(t / cell), np.floor(heights / cell)], 1), axis=0)
    return {"rms": float(np.sqrt(np.mean(residual ** 2))), "n_eff": int(len(patches)), "n": int(len(t)),
            "t_mean": float(t.mean()), "var_t": float(t.var())}


def position_sigma(stats: dict, t: float) -> float:
    """1-sigma error of the fitted line's position at t along it: smallest at the centre of the points,
    growing towards and beyond their ends (prediction error of a straight-line fit)."""
    lever = 1.0 + (t - stats["t_mean"]) ** 2 / max(stats["var_t"], 1e-6)
    return stats["rms"] / np.sqrt(stats["n_eff"]) * np.sqrt(lever)


# ---------------------------------------------------------------- the wall's own grid
class _WallGrid:
    def __init__(self, a, b, height: float):
        self.a = np.asarray(a, float)
        b = np.asarray(b, float)
        self.length = float(np.linalg.norm(b - self.a))
        self.u = (b - self.a) / self.length
        self.inward = np.array([-self.u[1], self.u[0]])
        self.height = height
        self.cols = int(np.ceil(self.length / CELL))
        self.rows = int(np.ceil(height / CELL))

    def project(self, points: np.ndarray):
        """3D points -> (t, y, d)."""
        q = points[:, [0, 2]] - self.a
        return q @ self.u, points[:, 1], q @ self.inward

    def count(self, t: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Points per cell; row 0 is at the floor."""
        keep = (t >= 0) & (t < self.length) & (y >= 0) & (y < self.height)
        image = np.zeros((self.rows, self.cols), np.float32)
        np.add.at(image, ((y[keep] / CELL).astype(int), (t[keep] / CELL).astype(int)), 1)
        return image

    def seen(self, t: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.count(t, y) > 0


@dataclass
class _EmptyRegion:
    col: int
    row: int
    width: int
    height: int
    cells: int
    mask: np.ndarray           # the region on the whole grid
    behind_leaf: bool          # mostly covered by something standing right against the wall


def _empty_regions(empty: np.ndarray, against_wall: np.ndarray) -> list[_EmptyRegion]:
    """Connected empty regions. A region is cut where it changes between "hidden by something standing
    against the wall" and "not hidden": an open door and the wall behind its leaf are one empty blob,
    and the leaf separates the two at the hinge."""
    n, labels, boxes, _ = cv2.connectedComponentsWithStats(empty, connectivity=8)
    regions = []
    for label in range(1, n):
        x, y, w, h, _ = boxes[label]
        blob = labels[y:y + h, x:x + w] == label
        hidden = (against_wall[y:y + h, x:x + w] & blob).sum(0) / np.maximum(blob.sum(0), 1) > 0.5
        if w >= 5:                                   # no pieces narrower than a few columns
            hidden = np.convolve(hidden.astype(float), np.ones(5) / 5, "same") > 0.5
        changes = np.flatnonzero(np.diff(hidden.astype(int))) + 1
        for c0, c1 in zip(np.r_[0, changes], np.r_[changes, w]):
            piece = np.zeros_like(empty, dtype=bool)
            piece[y:y + h, x + c0:x + c1] = blob[:, c0:c1]
            used_rows = np.flatnonzero(piece.any(1))
            if len(used_rows):
                regions.append(_EmptyRegion(x + c0, used_rows[0], c1 - c0, used_rows[-1] - used_rows[0] + 1,
                                            int(piece.sum()), piece, bool(hidden[c0])))
    return regions


def _edge_by_count(values: np.ndarray, coarse: float, wall_side: int, lo: float, hi: float, centre: float,
                   expected_rate: float, bin_width: float = 0.02):
    """Edge of an opening finer than the grid -> (position, refined?).

    values: positions of the wall points (already limited to the band across the opening) on the axis
    the edge is on. wall_side -1: the wall is below `coarse` (left jamb, sill); +1: above it (right
    jamb, lintel). The rate of points per metre is taken from the well-filled bins of the 15 cm of
    wall next to the edge; when that strip is mostly empty the grid edge is kept."""
    if wall_side < 0:
        strip0, strip1 = max(coarse - 0.15, lo), coarse - 0.02
    else:
        strip0, strip1 = coarse + 0.02, min(coarse + 0.15, hi)
    if strip1 - strip0 < 0.04:
        return coarse, False
    bins = int((strip1 - strip0) / bin_width)
    hist, _ = np.histogram(values, bins=bins, range=(strip0, strip0 + bins * bin_width))
    filled = hist[hist >= 0.5 * hist.max()] if hist.max() > 0 else hist
    rate = float(np.mean(filled)) / bin_width
    if rate < 0.3 * expected_rate or rate <= 0:
        return coarse, False
    if wall_side < 0:
        start = max(coarse - 0.04, lo)
        return start + np.count_nonzero((values >= start) & (values < centre)) / rate, True
    stop = min(coarse + 0.04, hi)
    return stop - np.count_nonzero((values > centre) & (values <= stop)) / rate, True


def _gap(wall_id, t0, t1, y0, y1, reason, cells) -> dict:
    return {"wall": wall_id, "from": round(t0, 3), "to": round(t1, 3), "y_from": round(y0, 3), "y_to": round(y1, 3),
            "reason": reason, "area_m2": round(cells * CELL * CELL, 3)}


def _join_gaps(gaps: list[dict], touch: float = 0.05, sliver: float = 0.1) -> list[dict]:
    """Neighbouring gaps of one wall that overlap in height: joined when they have the same reason; a
    piece narrower than 10 cm is taken over by its neighbour."""
    joined: list[dict] = []
    for g in sorted(gaps, key=lambda g: g["from"]):
        prev = joined[-1] if joined else None
        if prev is not None:
            side_by_side = (g["from"] - prev["to"] <= touch
                            and min(g["y_to"], prev["y_to"]) > max(g["y_from"], prev["y_from"]))
            same = g["reason"] == prev["reason"]
            thin = (g["to"] - g["from"] < sliver) or (prev["to"] - prev["from"] < sliver)
            if side_by_side and same:
                joined[-1] = dict(prev, to=max(prev["to"], g["to"]), y_from=min(prev["y_from"], g["y_from"]),
                                  y_to=max(prev["y_to"], g["y_to"]), area_m2=round(prev["area_m2"] + g["area_m2"], 3))
                continue
            if side_by_side and thin:
                wider = prev if (prev["to"] - prev["from"]) >= (g["to"] - g["from"]) else g
                joined[-1] = dict(wider, **{"from": prev["from"], "to": max(prev["to"], g["to"])})
                continue
        joined.append(g)
    return joined


def _cut_openings_out(gaps: list[dict], openings: list[dict]) -> list[dict]:
    """Gaps without the stretches of wall that turned out to be openings (pieces under 10 cm are dropped)."""
    out = []
    for g in gaps:
        pieces = [(g["from"], g["to"])]
        for o in openings:
            o0, o1 = o["offset"], o["offset"] + o["width"]
            kept = []
            for p0, p1 in pieces:
                if o1 <= p0 or o0 >= p1:
                    kept.append((p0, p1))
                    continue
                if o0 - p0 >= 0.1:
                    kept.append((p0, o0))
                if p1 - o1 >= 0.1:
                    kept.append((o1, p1))
            pieces = kept
        full = max(g["to"] - g["from"], 1e-9)
        for p0, p1 in pieces:
            out.append(dict(g, **{"from": round(float(p0), 3), "to": round(float(p1), 3)},
                            area_m2=round(g["area_m2"] * (p1 - p0) / full, 3)))
    return out


def _opening(kind, wall_id, left, right, sill, top, sigma, see, refined, state, hinge=None, **extra) -> dict:
    return dict(type=kind, wall=wall_id, offset=float(left), width=float(right - left), sill=float(sill),
                height=float(top - sill), sigma=round(sigma, 4), see_through=round(see, 3), refined=bool(refined),
                state=state, hinge_side=hinge, **extra)


# ---------------------------------------------------------------- one wall
def survey_wall(wall_id: str, a, b, height: float, cloud: np.ndarray, band: float, blockers: list[dict],
                roughness: float) -> dict:
    """Coverage, openings and coverage gaps of one wall.

    a, b: the wall on the plan, ordered so that the room is on the left of a -> b. cloud: surface points
    of the model. band: points within this distance of the wall plane are the wall. blockers: objects in
    the room, each {"points": their surface points}. roughness: RMS of the wall surface (for the +/- of
    the opening sizes).

    Returns {"coverage", "openings", "gaps", "image" (points per cell), "points", "spacing"}."""
    grid = _WallGrid(a, b, height)
    L, H, rows, cols = grid.length, height, grid.rows, grid.cols
    t, y, d = grid.project(cloud)
    on_wall = (np.abs(d) < band) & (t > -0.05) & (t < L + 0.05) & (y > EDGE_MARGIN) & (y < H - EDGE_MARGIN)
    tw, yw = t[on_wall], y[on_wall]
    counts = grid.count(tw, yw)
    margin = int(np.ceil(EDGE_MARGIN / CELL))
    row_lo, row_hi = margin, rows - margin
    surface = cv2.morphologyEx((counts > 0).astype(np.uint8), cv2.MORPH_CLOSE, _K3)
    judged = np.zeros_like(surface)
    judged[row_lo:row_hi, :] = 1
    empty = cv2.morphologyEx(((surface == 0) & (judged == 1)).astype(np.uint8), cv2.MORPH_OPEN, _K3)

    # what lies behind the wall plane: far behind = another room / outside seen through an opening,
    # just behind = a closed door leaf, a window pane or a blind
    in_rect = (t > 0) & (t < L) & (y > 0) & (y < H)
    far_behind = (d < -0.08) & in_rect
    just_behind = (d < -band) & (d >= -0.08) & in_rect
    through = grid.seen(t[far_behind], y[far_behind])
    set_back = grid.seen(t[just_behind], y[just_behind])
    back_t, back_y = t[just_behind], y[just_behind]

    # what stands in front of the wall (up to 1 m): the part of the wall each object hides
    hidden_by = np.full(surface.shape, -1, np.int32)
    against_wall = np.zeros(surface.shape, bool)
    leaf_t, leaf_y = [np.zeros(0)], [np.zeros(0)]            # points touching the wall (a door leaf at its hinge)
    for k, blocker in enumerate(blockers):
        bt, by, bd = grid.project(blocker["points"])
        front = (bd > 0.02) & (bd < 1.0) & (bt > 0) & (bt < L)
        if front.sum() < 20:
            continue
        cast = cv2.dilate(grid.seen(bt[front], by[front]).astype(np.uint8), _K5)
        hidden_by[(cast > 0) & (hidden_by < 0)] = k
        close = front & (bd < 0.35)
        if close.sum() >= 20:
            against_wall |= grid.seen(bt[close], by[close])
            touching = front & (bd < 0.12)
            leaf_t.append(bt[touching])
            leaf_y.append(by[touching])
    leaf_t, leaf_y = np.concatenate(leaf_t), np.concatenate(leaf_y)
    against_wall = cv2.dilate(against_wall.astype(np.uint8), _K3) > 0

    has_points = counts > 0
    points_per_m2 = len(tw) / max(has_points.sum() * CELL * CELL, 1e-6)
    spacing = 1.0 / np.sqrt(max(len(tw) / max(L * (H - 2 * EDGE_MARGIN), 1e-6), 1.0))
    edge_sigma = float(np.sqrt(spacing ** 2 / 12 + roughness ** 2))   # sampling step + surface noise

    openings, gaps = [], []
    for reg in _empty_regions(empty, against_wall):
        if reg.cells * CELL * CELL < 0.02:
            continue
        x, r, w, h = reg.col, reg.row, reg.width, reg.height
        t0, t1, y0, y1 = x * CELL, (x + w) * CELL, r * CELL, (r + h) * CELL
        width, tall = t1 - t0, y1 - y0
        # how much of its bounding box the region fills, after closing pin-holes (stray points of a blind
        # or a curtain speckle a window without changing its shape)
        box = cv2.copyMakeBorder(reg.mask[r:r + h, x:x + w].astype(np.uint8), 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0)
        fill = float(cv2.morphologyEx(box, cv2.MORPH_CLOSE, _K5)[2:-2, 2:-2].sum()) / float(w * h)
        hiders = hidden_by[reg.mask]
        hidden = float((hiders >= 0).mean())
        see = float(through[reg.mask].mean())
        back = float(set_back[reg.mask].mean())
        from_floor, to_ceiling = r <= row_lo, r + h >= row_hi
        inside_wall = x > 0 and x + w < cols                 # wall on both sides of it

        kind = None
        if not reg.behind_leaf and inside_wall and fill >= 0.8 and (hidden < 0.6 or see + back > 0.5):
            if from_floor and not to_ceiling and y1 >= 1.9 and 0.55 <= width <= 1.8:
                kind = "door"
            elif not from_floor and not to_ceiling and y0 >= 0.3 and width >= 0.25 and tall >= 0.25:
                kind = "window"
            elif from_floor and width >= 0.5 and tall >= 1.0:
                kind = "opening"
        if (kind is None and not reg.behind_leaf and inside_wall and 0.6 <= fill < 0.8 and back >= 0.8
                and hidden < 0.6 and not from_floor and not to_ceiling and y0 >= 0.3 and width >= 0.4 and tall >= 0.4):
            kind = "window"                                  # a window behind a blind: ragged outline, full set-back surface

        if kind is None:
            reason = "no points"
            if fill >= 0.5 and (counts[r:r + h, x:x + w] > 0).mean() >= 0.15:
                reason = "low density"
            elif hidden >= 0.4:
                ids, n_cells = np.unique(hiders[hiders >= 0], return_counts=True)
                reason = f"occluded by o{int(ids[np.argmax(n_cells)])}"
            gaps.append(_gap(wall_id, t0, t1, y0, y1, reason, reg.cells))
            continue

        state = "closed" if back > 0.5 and see < 0.2 else ("open" if see > 0.2 else "unknown")
        # the four edges on the wall's own points: the jambs from the points at mid height of the opening,
        # lintel and sill from the points at its mid width
        across = tw[(yw > y0 + 0.2 * tall) & (yw < y1 - 0.2 * tall)]
        upright = yw[(tw > t0 + 0.15 * width) & (tw < t1 - 0.15 * width)]
        tc, yc = 0.5 * (t0 + t1), 0.5 * (y0 + y1)
        rate_t, rate_y = points_per_m2 * (0.6 * tall), points_per_m2 * (0.7 * width)
        left, ok_left = _edge_by_count(across, t0, -1, 0.0, L, tc, rate_t)
        right, ok_right = _edge_by_count(across, t1, +1, 0.0, L, tc, rate_t)
        # a jamb hidden behind an open door leaf: the end of the leaf nearest the wall is the edge
        leaf = leaf_t[(leaf_y > y0 + 0.2 * tall) & (leaf_y < y1 - 0.2 * tall)]
        hinge = None
        if not ok_left and x > 0 and against_wall[r:r + h, x - 1].mean() > 0.5:
            near = leaf[(leaf < t0 + 0.06) & (leaf > t0 - 0.3)]
            if len(near) >= 10:
                left, ok_left, hinge = float(np.percentile(near, 98)), True, "a"
        if not ok_right and x + w < cols and against_wall[r:r + h, x + w].mean() > 0.5:
            near = leaf[(leaf > t1 - 0.06) & (leaf < t1 + 0.3)]
            if len(near) >= 10:
                right, ok_right, hinge = float(np.percentile(near, 2)), True, "b"
        top, ok_top = (H, False) if to_ceiling else _edge_by_count(upright, y1, +1, 0.0, H - EDGE_MARGIN, yc, rate_y)
        sill, ok_sill = (_edge_by_count(upright, y0, -1, EDGE_MARGIN, H, yc, rate_y) if kind == "window" else (0.0, True))
        from_pane = False
        if kind == "window" and back >= 0.8 and see < 0.2:
            # closed window: the pane / blind itself outlines it more cleanly than the wall around it
            m = (back_t > t0 - 0.1) & (back_t < t1 + 0.1) & (back_y > y0 - 0.1) & (back_y < y1 + 0.1)
            if m.sum() >= 100:
                left, right = float(np.percentile(back_t[m], 1)), float(np.percentile(back_t[m], 99))
                sill, top = float(np.percentile(back_y[m], 1)), float(np.percentile(back_y[m], 99))
                ok_left = ok_right = ok_top = ok_sill = from_pane = True
        edges_ok = (ok_left, ok_right, ok_top, ok_sill)
        # +/- of the size: two edges, plus one grid cell for every edge that stayed on the grid, plus 2 cm
        # when the edge came from a pane or from a door leaf instead of the wall
        sigma = float(np.sqrt(2 * edge_sigma ** 2 + sum(not ok for ok in edges_ok) * (CELL ** 2 / 3)))
        for indirect in (from_pane, hinge):
            if indirect:
                sigma = float(np.sqrt(sigma ** 2 + 0.02 ** 2))
        openings.append(_opening(kind, wall_id, left, right, sill, top, sigma, see, all(edges_ok), state, hinge))

    late = _doorways_by_column(wall_id, surface, judged, through, hidden_by >= 0, openings, tw, yw, L, H,
                               points_per_m2, edge_sigma)
    late += _flush_closed_doors(wall_id, set_back, surface, openings + late, back_t, back_y, roughness, spacing)
    if late:
        openings += late
        gaps = _cut_openings_out(gaps, late)

    # coverage of the wall outside its openings, and patches that have points but far fewer than the rest
    is_opening = np.zeros_like(surface)
    for o in openings:
        c0, c1 = int(o["offset"] / CELL), int(np.ceil((o["offset"] + o["width"]) / CELL))
        r0, r1 = int(o["sill"] / CELL), int(np.ceil((o["sill"] + o["height"]) / CELL))
        is_opening[max(r0, 0):r1, max(c0, 0):c1] = 1
    wall_area = (judged == 1) & (is_opening == 0)
    coverage = float(surface[wall_area].mean()) if wall_area.any() else 0.0
    typical = float(np.median(counts[has_points])) if has_points.any() else 0.0
    thin = ((cv2.boxFilter(counts, -1, (5, 5)) < 0.25 * typical) & (surface > 0) & wall_area).astype(np.uint8)
    thin = cv2.morphologyEx(thin, cv2.MORPH_OPEN, _K3)
    n, _, boxes, _ = cv2.connectedComponentsWithStats(thin, connectivity=8)
    for label in range(1, n):
        x, r, w, h, cells = boxes[label]
        if cells * CELL * CELL >= 0.08:
            gaps.append(_gap(wall_id, x * CELL, (x + w) * CELL, r * CELL, (r + h) * CELL, "low density", cells))
    return {"openings": openings, "gaps": _join_gaps(gaps), "coverage": coverage, "image": counts,
            "points": int(on_wall.sum()), "spacing": spacing}


def _doorways_by_column(wall_id, surface, judged, through, hidden, found, tw, yw, L, H, points_per_m2, edge_sigma):
    """Doorways whose empty region runs on into a part of the wall that was not filmed, so it is not a
    clean rectangle. For every column the empty stretch from the floor up is measured. A doorway is a
    run of columns 0.55-1.8 m wide that is empty up to 1.9 m or more and ends under a lintel, with wall
    at floor level on both sides, the room behind it seen through, and nothing standing in front."""
    rows, cols = surface.shape
    margin = int(np.ceil(EDGE_MARGIN / CELL))
    solid = (surface > 0) | (judged == 0)
    solid[:margin] = False
    above = solid[margin:]
    has_solid = above.any(0)
    first_solid = np.where(has_solid, above.argmax(0), len(above))          # rows of empty wall from the floor up
    under_lintel = has_solid & (margin + first_solid < rows - margin - 1)
    clear_to = (first_solid + margin) * CELL
    tall, wall_at_floor = clear_to >= 1.9, clear_to < 0.3
    taken = np.zeros(cols, bool)
    for o in found:
        taken[max(int(o["offset"] / CELL), 0):int(np.ceil((o["offset"] + o["width"]) / CELL))] = True
    candidate = tall & ~taken
    # runs of neighbouring candidate columns
    padded = np.r_[False, candidate, False]
    starts, stops = np.flatnonzero(padded[1:] & ~padded[:-1]), np.flatnonzero(~padded[1:] & padded[:-1])
    doors = []
    for x0, x1 in zip(starts, stops):
        width = (x1 - x0) * CELL
        if not (0.55 <= width <= 1.8) or x0 < 2 or x1 > cols - 2:
            continue
        if not (wall_at_floor[max(x0 - 3, 0):x0].any() and wall_at_floor[x1:x1 + 3].any()):
            continue                                     # needs a jamb on both sides
        if under_lintel[x0:x1].mean() < 0.6:
            continue                                     # no lintel: a full-height gap, not a door
        top_row = int(np.median(first_solid[x0:x1][under_lintel[x0:x1]])) + margin
        see = float(through[margin:top_row, x0:x1].mean()) if top_row > margin else 0.0
        if see < 0.2:
            continue                                     # nothing seen through: unfilmed wall
        if hidden[margin:top_row, x0:x1].mean() > 0.4:
            continue                                     # hidden behind furniture or an open leaf
        t0, t1, top = x0 * CELL, x1 * CELL, top_row * CELL
        across = tw[(yw > 0.2 * top) & (yw < 0.8 * top)]
        upright = yw[(tw > t0 + 0.15 * width) & (tw < t1 - 0.15 * width)]
        tc = 0.5 * (t0 + t1)
        left, ok_left = _edge_by_count(across, t0, -1, 0.0, L, tc, points_per_m2 * 0.6 * top)
        right, ok_right = _edge_by_count(across, t1, +1, 0.0, L, tc, points_per_m2 * 0.6 * top)
        lintel, ok_top = _edge_by_count(upright, top, +1, 0.0, H - EDGE_MARGIN, 0.5 * top, points_per_m2 * 0.7 * width)
        edges_ok = (ok_left, ok_right, ok_top)
        sigma = float(np.sqrt(2 * edge_sigma ** 2 + sum(not ok for ok in edges_ok) * (CELL ** 2 / 3)))
        doors.append(_opening("door", wall_id, left, right, 0.0, lintel, sigma, see, all(edges_ok), "open"))
    return doors


def _flush_closed_doors(wall_id, set_back, surface, found, back_t, back_y, roughness, spacing):
    """Closed doors whose leaf lies in the wall plane: the wall looks complete, but the joints between
    leaf and frame draw a door-shaped outline a few centimetres behind it. Such an outline counts when
    it is door-sized (0.6-1.25 m wide, from below 0.3 m up to a head at 1.85-2.3 m), both of its sides
    run the full height, it has a head across the top and the wall plane inside it is filled (the leaf)."""
    rows, cols = set_back.shape
    if cols < 10 or rows < int(2.0 / CELL):
        return []
    outline = cv2.morphologyEx(set_back.astype(np.uint8), cv2.MORPH_CLOSE, _K3)
    n, labels, boxes, _ = cv2.connectedComponentsWithStats(outline, connectivity=8)
    body = slice(int(0.15 / CELL), int(1.8 / CELL))          # rows between 0.15 m and 1.8 m
    taken = [(o["offset"], o["offset"] + o["width"]) for o in found]
    doors = []
    for label in range(1, n):
        x, r, w, h, _ = boxes[label]
        width, bottom, head = w * CELL, r * CELL, (r + h) * CELL
        if not (0.6 <= width <= 1.25 and bottom <= 0.3 and 1.85 <= head <= 2.3):
            continue
        shape = cv2.dilate((labels == label).astype(np.uint8), np.ones((1, 3), np.uint8)) > 0
        left_side = shape[body, x:x + 6].any(1).mean()
        right_side = shape[body, x + w - 6:x + w].any(1).mean()
        if left_side < 0.6 or right_side < 0.6:
            continue
        if shape[r + h - 4:r + h, x:x + w].any(0).mean() < 0.5:
            continue
        if surface[body, x + 4:x + w - 4].mean() < 0.6:
            continue
        t0, t1 = x * CELL, (x + w) * CELL
        if any(min(t1, e) - max(t0, s) > 0.1 for s, e in taken):
            continue
        # width = outer extent of the side joints on the points themselves, height = the head joint
        sides = (back_y > 0.15) & (back_y < 1.8) & (back_t > t0 - CELL) & (back_t < t1 + CELL)
        if sides.sum() >= 40:
            t0, t1 = float(np.percentile(back_t[sides], 1)), float(np.percentile(back_t[sides], 99))
        top = (back_t > t0 + 0.1) & (back_t < t1 - 0.1) & (back_y > head - 0.1) & (back_y < head + CELL)
        door_height = float(np.median(back_y[top])) if top.sum() >= 20 else head
        edge = float(np.sqrt(spacing ** 2 / 12 + roughness ** 2 + 0.02 ** 2))     # +2 cm: joint vs. clear width
        doors.append(_opening("door", wall_id, t0, t1, 0.0, door_height, float(np.sqrt(2) * edge), 0.0, True,
                              "closed", flush=True))
        taken.append((t0, t1))
    return doors


# ---------------------------------------------------------------- pictures
def save_wall_images(walls: list[dict], surveys: dict, gaps: list[dict], openings: list[dict], out_dir,
                     scale: int = 3) -> dict:
    """walls/<id>.png for every surveyed wall: its grid with the floor at the bottom (dark = surface),
    openings in green, gaps in red (no points) or orange (occluded / low density).

    walls: [{"id", "length", "coverage"}]; gaps and openings in metres along the wall (openings:
    {"id", "wall", "offset", "width", "sill", "height"}). Returns {wall id: path relative to out_dir}."""
    folder = Path(out_dir) / "walls"
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for wall in walls:
        survey = surveys.get(wall["id"])
        if survey is None:
            continue
        counts = survey["image"]
        rows = counts.shape[0]
        grey = np.where(counts > 0, 90, 245).astype(np.uint8)[::-1]
        picture = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
        picture = cv2.resize(picture, (picture.shape[1] * scale, picture.shape[0] * scale), interpolation=cv2.INTER_NEAREST)

        def px(t, y):
            return int(t / CELL * scale), int((rows - y / CELL) * scale)

        for g in gaps:
            if g["wall"] == wall["id"]:
                colour = (0, 0, 220) if g["reason"] == "no points" else (0, 150, 255)
                cv2.rectangle(picture, px(g["from"], g["y_to"]), px(g["to"], g["y_from"]), colour, 2)
        for o in openings:
            if o["wall"] == wall["id"]:
                top = o["sill"] + o["height"]
                cv2.rectangle(picture, px(o["offset"], top), px(o["offset"] + o["width"], o["sill"]), (0, 170, 0), 2)
                corner = px(o["offset"], top)
                cv2.putText(picture, o["id"], (corner[0] + 4, corner[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 120, 0), 1, cv2.LINE_AA)
        cv2.putText(picture, f"{wall['id']}  {wall['length']:.3f} m  coverage {wall['coverage'] * 100:.0f}%", (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(folder / f"{wall['id']}.png"), picture)
        files[wall["id"]] = f"walls/{wall['id']}.png"
    return files
