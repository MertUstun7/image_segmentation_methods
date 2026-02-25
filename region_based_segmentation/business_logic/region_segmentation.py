import cv2
import numpy as np
from collections import deque
from associated_func.business import ColorSpace, RegionMethods

def convert_image_space(img_bgr, space: ColorSpace):
    if space == ColorSpace.grayscale:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif space == ColorSpace.hsv:
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    elif space == ColorSpace.rgb:
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_bgr


def apply_region_growing(img_bgr, seeds=[], tolerance=20, space: ColorSpace = ColorSpace.rgb, connectivity=4,fixed_range=True, alpha=0.35):

    working_img = convert_image_space(img_bgr, space).copy() if space is not None else img_bgr.copy()

    h, w = img_bgr.shape[:2]

    mask = np.zeros((h + 2, w + 2), np.uint8)

    loDiff = (tolerance, tolerance, tolerance)
    upDiff = (tolerance, tolerance, tolerance)
    conn = 8 if int(connectivity) == 8 else 4


    base_flags = conn | cv2.FLOODFILL_MASK_ONLY

    if fixed_range:
        base_flags |= cv2.FLOODFILL_FIXED_RANGE


    label_id = 0

    for (seed_x, seed_y) in seeds:

        if not (0 <= seed_x < w and 0 <= seed_y < h):
            continue

        if mask[seed_y + 1, seed_x + 1] != 0:
            continue


        label_id += 1


        if label_id >= 255:
            break

        flags = base_flags | (label_id << 8)

        cv2.floodFill(working_img, mask, (seed_x, seed_y), 0, loDiff, upDiff, flags)

    labels = mask[1:-1, 1:-1]

    K = int(labels.max())

    rng = np.random.default_rng()

    color_lut = rng.integers(50, 130, size=(K + 1, 3), dtype=np.uint8)

    color_lut[0] = (0, 0, 0)

    color_img = color_lut[labels]

    result = img_bgr.copy()

    idx = labels > 0

    if np.any(idx):

        result[idx] = (result[idx].astype(np.float32) * (1 - alpha) +
                       color_img[idx].astype(np.float32) * alpha).astype(np.uint8)

    edges = np.zeros((h, w), dtype=bool)

    edges[:, 1:] |= (labels[:, 1:] != labels[:, :-1]) & (labels[:, 1:] > 0)

    edges[1:, :] |= (labels[1:, :] != labels[:-1, :]) & (labels[1:, :] > 0)

    result[edges] = (0, 0, 0)

    return result


def apply_watershed(img_bgr, space: ColorSpace = ColorSpace.rgb, connectivity: int = 8):

    if space == ColorSpace.hsv:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        gray = hsv[:, :, 2]
    else:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)

    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg, connectivity=connectivity)
    markers = markers + 1
    markers[unknown == 255] = 0

    cv2.watershed(img_bgr, markers)

    final_img = img_bgr.copy()
    final_img[markers == -1] = [255, 0, 0]
    return final_img


N8 = [(-1, -1), (-1, 0), (-1, 1),
      ( 0, -1),          ( 0, 1),
      ( 1, -1), ( 1, 0), ( 1, 1)]


def _seed_selection_rgb(img_rgb_u8: np.ndarray) -> np.ndarray:
    h, w, _ = img_rgb_u8.shape
    seeds = np.zeros((h, w), dtype=bool)
    if h < 3 or w < 3:
        return seeds

    core = img_rgb_u8[1:-1, 1:-1, :]
    ok = np.ones((h - 2, w - 2), dtype=bool)

    for dy, dx in N8:
        neigh = img_rgb_u8[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx, :]
        ok &= np.all(core == neigh, axis=2)

    seeds[1:-1, 1:-1] = ok
    return seeds


def _region_growing_1ch(channel_f: np.ndarray, seeds: np.ndarray, mu: float) -> np.ndarray:
    h, w = channel_f.shape
    labels = np.full((h, w), -1, dtype=np.int32)
    current_label = 0

    def grow(y0: int, x0: int, lab: int):
        q = deque([(y0, x0)])
        labels[y0, x0] = lab
        mean = float(channel_f[y0, x0])
        size = 1

        while q:
            y, x = q.popleft()
            for dy, dx in N8:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and labels[ny, nx] == -1:
                    dist = abs(float(channel_f[ny, nx]) - mean)
                    if dist <= mu:
                        labels[ny, nx] = lab
                        q.append((ny, nx))
                        mean = (mean * size + float(channel_f[ny, nx])) / (size + 1)
                        size += 1

    for (y, x) in np.argwhere(seeds):
        if labels[y, x] == -1:
            current_label += 1
            grow(int(y), int(x), current_label)

    for y in range(h):
        for x in range(w):
            if labels[y, x] == -1:
                current_label += 1
                grow(y, x, current_label)

    _, inv = np.unique(labels, return_inverse=True)
    return inv.reshape(h, w).astype(np.int32)


def _combine_labels(r_lab, g_lab, b_lab) -> np.ndarray:
    rmax = int(r_lab.max())
    gmax = int(g_lab.max())
    key = (r_lab.astype(np.int64)
           + (rmax + 1) * g_lab.astype(np.int64)
           + (rmax + 1) * (gmax + 1) * b_lab.astype(np.int64))
    _, inv = np.unique(key, return_inverse=True)
    return inv.reshape(r_lab.shape).astype(np.int32)


def _random_pixel_elimination(labels: np.ndarray, iterations: int = 1) -> np.ndarray:
    h, w = labels.shape
    out = labels.copy()

    def required_s(y, x):
        if (y in (0, h - 1)) and (x in (0, w - 1)):
            return 3
        if y in (0, h - 1) or x in (0, w - 1):
            return 4
        return 7

    for _ in range(max(1, int(iterations))):
        nxt = out.copy()
        for y in range(h):
            for x in range(w):
                cur = out[y, x]
                neigh = []
                same = 0
                for dy, dx in N8:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w:
                        v = out[ny, nx]
                        neigh.append(v)
                        if v == cur:
                            same += 1
                if neigh and same < required_s(y, x):
                    vals, cnts = np.unique(np.array(neigh, np.int32), return_counts=True)
                    nxt[y, x] = vals[np.argmax(cnts)]
        out = nxt

    _, inv = np.unique(out, return_inverse=True)
    return inv.reshape(h, w).astype(np.int32)


def _labels_to_mean_color(img_rgb_u8: np.ndarray, labels: np.ndarray) -> np.ndarray:
    h, w, _ = img_rgb_u8.shape
    lab = labels.reshape(-1)
    pix = img_rgb_u8.reshape(-1, 3).astype(np.float64)
    k = int(labels.max()) + 1

    counts = np.bincount(lab, minlength=k).astype(np.float64)
    counts[counts == 0] = 1.0

    means = np.zeros((k, 3), dtype=np.float64)
    for c in range(3):
        sums = np.bincount(lab, weights=pix[:, c], minlength=k).astype(np.float64)
        means[:, c] = sums / counts

    seg = means[lab].reshape(h, w, 3)
    return np.clip(seg, 0, 255).astype(np.uint8)


def _labels_to_mean_1ch(channel_u8: np.ndarray, labels: np.ndarray) -> np.ndarray:
    h, w = channel_u8.shape
    lab = labels.reshape(-1)
    pix = channel_u8.reshape(-1).astype(np.float64)
    k = int(labels.max()) + 1

    counts = np.bincount(lab, minlength=k).astype(np.float64)
    counts[counts == 0] = 1.0
    sums = np.bincount(lab, weights=pix, minlength=k).astype(np.float64)
    means = sums / counts

    out = means[lab].reshape(h, w)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_paper_rgb_channels(img_bgr: np.ndarray, mu: float = 0.2, rpe_iters: int = 1) -> np.ndarray:
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # 1) Seed selection
    seeds = _seed_selection_rgb(img_rgb)
    if not np.any(seeds):
        h, w = seeds.shape
        seeds[h // 2, w // 2] = True

    # 2) Normalize (0..1)
    img_f = img_rgb.astype(np.float32) / 255.0

    # 3) Kanal kanal region growing
    r_lab = _region_growing_1ch(img_f[:, :, 0], seeds, mu=mu)
    g_lab = _region_growing_1ch(img_f[:, :, 1], seeds, mu=mu)
    b_lab = _region_growing_1ch(img_f[:, :, 2], seeds, mu=mu)

    r_mean = _labels_to_mean_1ch(img_rgb[:, :, 0], r_lab)
    g_mean = _labels_to_mean_1ch(img_rgb[:, :, 1], g_lab)
    b_mean = _labels_to_mean_1ch(img_rgb[:, :, 2], b_lab)

    vis_r = cv2.merge([np.zeros_like(r_mean), np.zeros_like(r_mean), r_mean])  # (B,G,R)
    vis_g = cv2.merge([np.zeros_like(g_mean), g_mean, np.zeros_like(g_mean)])
    vis_b = cv2.merge([b_mean, np.zeros_like(b_mean), np.zeros_like(b_mean)])

    combined = _combine_labels(r_lab, g_lab, b_lab)
    cleaned = _random_pixel_elimination(combined, iterations=rpe_iters)

    vis_final = _labels_to_mean_color(img_rgb, cleaned)
    vis_final = cv2.cvtColor(vis_final, cv2.COLOR_RGB2BGR)

    h, w = img_bgr.shape[:2]
    top_row = np.hstack((vis_r, vis_g))
    bottom_row = np.hstack((vis_b, vis_final))
    grid_result = np.vstack((top_row, bottom_row))

    font_scale = 0.5
    thickness = 1
    font = cv2.FONT_ITALIC

    def put_text(img, text, x, y):
        cv2.putText(img, text, (x + 2, y + 2), font, font_scale, (0, 0, 0), thickness + 1)
        cv2.putText(img, text, (x, y), font, font_scale, (255, 255, 255), thickness)

    put_text(grid_result, "Red Channel Seg.", 10, 20)
    put_text(grid_result, "Green Channel Seg.", w + 10, 20)
    put_text(grid_result, "Blue Channel Seg.", 10, h + 20)
    put_text(grid_result, "Final Combined Result", w + 10, h + 20)

    return grid_result


class UnionFind:
    def __init__(self, n):
        self.p = np.arange(n, dtype=np.int32)
        self.r = np.zeros(n, dtype=np.int32)

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1
        return True


class QuadTree:
    def __init__(self, img, std_threshold=20.0, min_size=8, max_depth=10):
        self.img = img
        self.threshold = float(std_threshold)
        self.min_size = int(min_size)
        self.max_depth = int(max_depth)
        self.regions = []  # (x, y, w, h)

    def split(self, x, y, w, h, depth=0):
        if w <= 0 or h <= 0:
            return

        roi = self.img[y:y + h, x:x + w]
        if roi.size == 0:
            return

        mean, stddev = cv2.meanStdDev(roi)
        max_std = float(np.max(stddev))

        can_split = (w >= 2 * self.min_size) and (h >= 2 * self.min_size)

        if (max_std > self.threshold) and can_split and (depth < self.max_depth):
            half_w = w // 2
            half_h = h // 2

            self.split(x,           y,           half_w,         half_h,         depth + 1)
            self.split(x + half_w,  y,           w - half_w,     half_h,         depth + 1)
            self.split(x,           y + half_h,  half_w,         h - half_h,     depth + 1)
            self.split(x + half_w,  y + half_h,  w - half_w,     h - half_h,     depth + 1)
        else:
            self.regions.append((x, y, w, h))


def _regions_to_label_map(h, w, regions):
    labels = np.full((h, w), -1, dtype=np.int32)
    for rid, (x, y, rw, rh) in enumerate(regions):
        labels[y:y+rh, x:x+rw] = rid
    return labels


def _build_adjacency_edges(labels):
    a = labels[:, :-1]
    b = labels[:, 1:]
    m = a != b
    pairs1 = np.stack([a[m], b[m]], axis=1) if np.any(m) else np.empty((0, 2), np.int32)

    c = labels[:-1, :]
    d = labels[1:, :]
    m2 = c != d
    pairs2 = np.stack([c[m2], d[m2]], axis=1) if np.any(m2) else np.empty((0, 2), np.int32)

    pairs = np.vstack([pairs1, pairs2]).astype(np.int32)
    if pairs.size == 0:
        return pairs

    pairs = np.sort(pairs, axis=1)
    pairs = np.unique(pairs, axis=0)

    pairs = pairs[(pairs[:, 0] >= 0) & (pairs[:, 1] >= 0)]
    return pairs


def apply_split_and_merge(
    img_bgr,
    split_std_threshold=20,
    min_size=8,
    max_depth=10,
    do_merge=True,
    merge_thresh=15.0,
    draw_boundaries=False
):
    h, w = img_bgr.shape[:2]

    qt = QuadTree(img_bgr, std_threshold=split_std_threshold, min_size=min_size, max_depth=max_depth)
    qt.split(0, 0, w, h)

    regions = qt.regions
    n = len(regions)

    means = np.zeros((n, 3), dtype=np.float64)
    counts = np.zeros((n,), dtype=np.float64)

    for rid, (x, y, rw, rh) in enumerate(regions):
        roi = img_bgr[y:y+rh, x:x+rw]
        if roi.size == 0:
            continue
        m = cv2.mean(roi)[:3]  # B,G,R
        means[rid] = np.array(m, dtype=np.float64)
        counts[rid] = rw * rh

    if not do_merge:
        out = np.zeros_like(img_bgr)
        for rid, (x, y, rw, rh) in enumerate(regions):
            color = tuple(int(v) for v in means[rid])
            cv2.rectangle(out, (x, y), (x + rw - 1, y + rh - 1), color, -1)
        return out

    labels = _regions_to_label_map(h, w, regions)
    edges = _build_adjacency_edges(labels)

    uf = UnionFind(n)

    for a, b in edges:
        ra, rb = uf.find(int(a)), uf.find(int(b))
        if ra == rb:
            continue
        dist = np.linalg.norm(means[ra] - means[rb])
        if dist <= merge_thresh:
            uf.union(ra, rb)

    roots = np.array([uf.find(i) for i in range(n)], dtype=np.int32)
    uniq, inv = np.unique(roots, return_inverse=True)
    region_to_group = inv.astype(np.int32)
    G = int(region_to_group.max()) + 1

    g_sum = np.zeros((G, 3), dtype=np.float64)
    g_cnt = np.zeros((G,), dtype=np.float64)
    for rid in range(n):
        gid = int(region_to_group[rid])
        g_sum[gid] += means[rid] * counts[rid]
        g_cnt[gid] += counts[rid]
    g_cnt[g_cnt == 0] = 1.0
    g_mean = g_sum / g_cnt[:, None]


    out = np.zeros_like(img_bgr)
    for rid, (x, y, rw, rh) in enumerate(regions):
        gid = int(region_to_group[rid])
        color = tuple(int(v) for v in g_mean[gid])
        cv2.rectangle(out, (x, y), (x + rw - 1, y + rh - 1), color, -1)

    if draw_boundaries:
        group_labels = region_to_group[labels]
        edge_mask = np.zeros((h, w), dtype=bool)
        edge_mask[:, 1:] |= group_labels[:, 1:] != group_labels[:, :-1]
        edge_mask[1:, :] |= group_labels[1:, :] != group_labels[:-1, :]
        out[edge_mask] = (0, 0, 255)

    return out

def run_region_pipeline(
    img_bgr,
    connectivity: int,
    method: RegionMethods,
    seeds: list,
    tolerance: int = 20,
    space: ColorSpace = ColorSpace.rgb,
    merge_thresh:int=20,
    fixed_range:bool=True,
    alpha: float = 0.35,
    rpe_iters: int = 1,
    max_depth: int = 10
):
    if method == RegionMethods.region_growing:
        return apply_region_growing(img_bgr, seeds, tolerance, space, connectivity, fixed_range, alpha)

    elif method == RegionMethods.watershed:
        return apply_watershed(img_bgr, space,connectivity)

    elif method == RegionMethods.paper_rgb_channels:
        # tolerance int -> mu (0..1). mu=0.2 için tolerance~51
        mu = float(tolerance) / 255.0
        return apply_paper_rgb_channels(img_bgr, mu=mu, rpe_iters=rpe_iters)



    elif method == RegionMethods.split_merge:


        min_blk_size = int(connectivity)


        if min_blk_size not in (2, 4, 8, 16, 32):
            min_blk_size = 8


        return apply_split_and_merge(

            img_bgr,

            split_std_threshold=tolerance,

            min_size=min_blk_size,

            max_depth=max_depth,

            do_merge=True,

            merge_thresh=merge_thresh

        )

    return img_bgr

