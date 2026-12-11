"""
Reconstructa - training data for the wall model.

1. CubiCasa5K: each floor plan has an image (F1_scaled.png) and drawn labels (model.svg).
   The wall polygons of the SVG become a black-and-white wall mask (white = wall);
   door and window polygons are cut out of it, so openings stay open.
2. "Ageing": every training crop is made to look like an old scan (yellowed or dark paper,
   stains, folds, faded or thicker lines, hatching, dotted 1-bit scans, blur, JPEG).
   Some walls are emptied so that only their outline is left, because walls drawn as
   two thin lines are what the rule-based vectorizer misses today.
3. Crops are rescaled so walls are 6 to 30 pixels thick, the range seen in our own scans.

No PyTorch needed here: this file only uses NumPy and OpenCV.
"""
import csv, os, random, re
from multiprocessing import Pool
from xml.etree import ElementTree as ET

import cv2
import numpy as np

NUM = re.compile(r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')
WALL_PX = (6, 30)          # wall thickness range (px) used for training crops


# ----------------------------------------------------------------- 1. SVG -> wall mask
def _tag(el):
    return el.tag.split('}')[-1]


def _kind(el):
    """'wall', 'opening' or None for an SVG group (CubiCasa marks them with id and class)."""
    ident, cls = el.get('id') or '', (el.get('class') or '').split()
    first = cls[0] if cls else ''
    if ident == 'Wall' or first == 'Wall':
        return 'wall'
    if ident in ('Door', 'Window') or first in ('Door', 'Window'):
        return 'opening'
    return None


def _polygons(group):
    """Polygons drawn directly inside a group (not inside its sub-groups)."""
    out = []
    for ch in group:
        if _tag(ch) == 'polygon':
            v = [float(x) for x in NUM.findall(ch.get('points', ''))]
            if len(v) >= 6:
                out.append(np.array(v[:len(v) // 2 * 2]).reshape(-1, 2))
    return out


def _size(root):
    """Width and height the SVG says it was drawn at."""
    w, h = root.get('width'), root.get('height')
    try:
        return float(NUM.findall(w)[0]), float(NUM.findall(h)[0])
    except Exception:
        vb = [float(x) for x in NUM.findall(root.get('viewBox', ''))]
        return (vb[2], vb[3]) if len(vb) == 4 else (None, None)


def read_svg(svg_path):
    """Wall polygons, opening polygons and the drawing size of a CubiCasa model.svg."""
    root = ET.parse(svg_path).getroot()
    walls, holes = [], []
    for g in root.iter():
        if _tag(g) != 'g':
            continue
        k = _kind(g)
        if k == 'wall':
            walls += _polygons(g)
        elif k == 'opening':
            holes += _polygons(g)
    return walls, holes, _size(root)


def draw_mask(walls, holes, height, width, fx=1.0, fy=1.0):
    m = np.zeros((height, width), np.uint8)
    scale = lambda p: np.round(p * [fx, fy]).astype(np.int32)
    if walls:
        cv2.fillPoly(m, [scale(p) for p in walls], 255)
    if holes:
        cv2.fillPoly(m, [scale(p) for p in holes], 0)
    return m


def wall_mask(svg_path, height, width, gray=None):
    """Wall mask (uint8, 255 = wall) at the size of the image.
    CubiCasa's own loader uses the SVG numbers as pixels of F1_scaled.png. If the SVG states
    another size, both readings are drawn and the one that lies better on the ink is kept."""
    walls, holes, (sw, sh) = read_svg(svg_path)
    m = draw_mask(walls, holes, height, width)
    if sw and sh and gray is not None and (abs(sw - width) > 2 or abs(sh - height) > 2):
        m2 = draw_mask(walls, holes, height, width, width / sw, height / sh)
        if ink_match(gray, m2) > ink_match(gray, m):
            m = m2
    return m


def wall_thickness(mask):
    """Typical wall thickness in pixels (twice the distance from the wall centre line to its edge)."""
    if not mask.any():
        return 0.0
    dt = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    ridge = (dt > 0) & (dt == cv2.dilate(dt, np.ones((3, 3), np.float32)))
    return float(np.median(2 * dt[ridge]))


def ink_match(gray, mask):
    """Share of the wall edges that lie on dark ink: low values mean the labels do not fit the image.
    Only the edges are checked, so walls drawn solid and walls drawn as two thin lines both score high."""
    if not mask.any():
        return 0.0
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = cv2.dilate(ink, np.ones((5, 5), np.uint8))
    edge = (mask > 0) & (cv2.erode(mask, np.ones((5, 5), np.uint8)) == 0)
    return float((ink[edge] > 0).mean()) if edge.any() else 0.0


# ----------------------------------------------------------------- 2. prepare the dataset
def find_samples(src):
    """Every folder with F1_scaled.png and model.svg. Returns {relative folder: absolute folder}."""
    out = {}
    for d, _, files in os.walk(src):
        if 'model.svg' in files and ('F1_scaled.png' in files or 'F1_original.png' in files):
            out[os.path.relpath(d, src).strip('/')] = d
    return out


def read_splits(src, names):
    """train / val / test from CubiCasa's own lists if present, otherwise a fixed random 90/5/5 split."""
    lists = {}
    for d, _, files in os.walk(src):
        for s in ('train', 'val', 'test'):
            if f'{s}.txt' in files and s not in lists:
                lists[s] = [l.strip().strip('/') for l in open(os.path.join(d, f'{s}.txt')) if l.strip()]
    split = {}
    if lists:
        for s, items in lists.items():
            for it in items:
                for n in names:                                 # list entries may hold a shorter or longer path
                    if n == it or n.endswith('/' + it) or it.endswith('/' + n):
                        split[n] = s
    rest = sorted(n for n in names if n not in split)
    random.Random(0).shuffle(rest)
    for i, n in enumerate(rest):
        split[n] = 'val' if i % 20 == 0 else 'test' if i % 20 == 1 else 'train'
    return split


def _prepare_one(job):
    name, folder, split, out, max_side = job
    try:
        f1 = 'F1_scaled.png' if os.path.exists(os.path.join(folder, 'F1_scaled.png')) else 'F1_original.png'
        img = cv2.imread(os.path.join(folder, f1), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        H, W = img.shape
        m = wall_mask(os.path.join(folder, 'model.svg'), H, W, img)
        f = min(1.0, max_side / max(H, W))
        if f < 1.0:
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            m = (cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8) * 255
        t, match = wall_thickness(m), ink_match(img, m)
        key = name.replace('/', '_')
        os.makedirs(os.path.join(out, split), exist_ok=True)
        cv2.imwrite(os.path.join(out, split, key + '_img.png'), img)
        cv2.imwrite(os.path.join(out, split, key + '_mask.png'), m)
        return dict(split=split, key=key, width=img.shape[1], height=img.shape[0],
                    wall_px=round(t, 2), wall_share=round(float((m > 0).mean()), 4), ink_match=round(match, 3))
    except Exception as e:                                      # one broken sample must not stop the rest
        return dict(split='error', key=name, error=str(e)[:200])


def prepare(src, out, max_side=2048, workers=4, limit=None, progress=None):
    """Turn the CubiCasa folders into image + mask PNG pairs and an index.csv.
    Samples whose walls are too thin or whose labels do not match the ink are marked 'skip'."""
    samples = find_samples(src)
    if not samples:
        raise SystemExit(f'No CubiCasa plans found in {src} (folders with F1_scaled.png and model.svg).')
    split = read_splits(src, list(samples))
    names = sorted(samples)[:limit] if limit else sorted(samples)
    jobs = [(n, samples[n], split[n], out, max_side) for n in names]
    rows = []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_prepare_one, jobs, chunksize=8)):
            if r: rows.append(r)
            if progress and (i + 1) % 250 == 0:
                progress(i + 1, len(jobs))
    for r in rows:
        if r['split'] != 'error' and (r['wall_px'] < 2 or r['ink_match'] < 0.7 or r['wall_share'] < 0.002):
            r['use'] = 'skip'
        else:
            r['use'] = 'yes' if r['split'] != 'error' else 'skip'
    keys = ['split', 'key', 'width', 'height', 'wall_px', 'wall_share', 'ink_match', 'use', 'error']
    with open(os.path.join(out, 'index.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader()
        for r in sorted(rows, key=lambda r: (r['split'], r['key'])):
            w.writerow({k: r.get(k, '') for k in keys})
    return rows


def read_index(folder, split):
    rows = list(csv.DictReader(open(os.path.join(folder, 'index.csv'))))
    return [dict(r, wall_px=float(r['wall_px'])) for r in rows if r['split'] == split and r['use'] == 'yes']


# ----------------------------------------------------------------- 3. ageing
def _blobs(shape, rng, cells=6):
    """Smooth random field 0..1 (stains, uneven paper)."""
    small = rng.random((cells, cells)).astype(np.float32)
    return cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def _bayer(n):
    m = np.array([[0, 2], [3, 1]], np.float32)
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / m.size


def age(gray, rng):
    """Make a clean drawing (uint8, white paper) look like an old scan. Returns uint8."""
    f = gray.astype(np.float32) / 255.0
    H, W = f.shape
    if rng.random() < 0.3:                                     # thin, faded lines
        f = cv2.dilate(f, np.ones((2, 2), np.float32))
    elif rng.random() < 0.2:                                   # thicker, bleeding ink
        f = cv2.erode(f, np.ones((2, 2), np.float32))
    if rng.random() < 0.3:                                     # hatching or tiles inside a region (not walls)
        x0, y0 = rng.integers(0, W // 2), rng.integers(0, H // 2)
        x1, y1 = x0 + rng.integers(W // 6, W // 2), y0 + rng.integers(H // 6, H // 2)
        lay = np.ones_like(f)
        step, ang = int(rng.integers(5, 16)), rng.choice([0, 45, 90, 135])
        for k in range(-max(H, W), 2 * max(H, W), step):
            if ang == 0: p, q = (0, k), (W, k)
            elif ang == 90: p, q = (k, 0), (k, H)
            elif ang == 45: p, q = (k, 0), (k - H, H)
            else: p, q = (k, 0), (k + H, H)
            cv2.line(lay, p, q, 0.0, 1)
        region = np.zeros_like(f); region[y0:y1, x0:x1] = 1
        f = np.where(region > 0, np.minimum(f, 0.35 + 0.65 * lay), f)
    paper, ink = rng.uniform(0.72, 1.0), rng.uniform(0.0, 0.45)
    f = ink + (paper - ink) * f
    if rng.random() < 0.6:                                     # stains and uneven paper
        f *= 1 - rng.uniform(0.05, 0.3) * _blobs(f.shape, rng, int(rng.integers(3, 9)))
    if rng.random() < 0.3:                                     # a fold: a soft dark band across the sheet
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        a = rng.uniform(0, np.pi)
        d = np.abs((xx - rng.uniform(0, W)) * np.sin(a) - (yy - rng.uniform(0, H)) * np.cos(a))
        f *= 1 - rng.uniform(0.05, 0.25) * np.exp(-(d / rng.uniform(2, 8)) ** 2)
    if rng.random() < 0.5:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(0.4, 1.4))
    if rng.random() < 0.2:                                     # 1-bit scan: grey areas become dots
        thr = _bayer(4)
        if rng.random() < 0.5:
            thr = np.kron(thr, np.ones((2, 2), np.float32))    # bigger dots
        n = thr.shape[0]
        thr = np.tile(thr, (H // n + 1, W // n + 1))[:H, :W]
        f = (f > thr * rng.uniform(0.8, 1.1)).astype(np.float32)
    f += rng.normal(0, rng.uniform(0, 0.05), f.shape).astype(np.float32)
    out = (f.clip(0, 1) * 255).astype(np.uint8)
    if rng.random() < 0.5:
        ok, enc = cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 90))])
        out = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return out


def hollow_walls(gray, mask, rng):
    """Keep only the outline of the walls (walls drawn as two thin lines). The label stays the full wall."""
    t = wall_thickness(mask)
    if t < 6:
        return gray
    b = int(max(1, round(t * rng.uniform(0.1, 0.25))))          # line width of the outline
    inner = cv2.erode(mask, np.ones((2 * b + 1, 2 * b + 1), np.uint8))
    out = gray.copy()
    out[inner > 0] = 255
    edge = (mask > 0) & (inner == 0)
    out[edge] = np.minimum(out[edge], 40)                       # the outline itself is dark ink
    return out


def normalise(gray, k=81):
    """Remove the paper colour and stains (divide by the background), as vectorize.py does.
    Used on training crops and on our plans alike, so the model sees the same kind of image."""
    bg = cv2.GaussianBlur(cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))), (0, 0), 25)
    return cv2.divide(gray, bg, scale=255)


# ----------------------------------------------------------------- 4. training crops
def crop(gray, mask, wall_px, size, rng, aged=True):
    """One training example: a square crop, rescaled so walls are 6-30 px thick, flipped/turned at random,
    then aged and cleaned like our scans. Returns (image uint8, label uint8 0/1)."""
    target = rng.uniform(*WALL_PX)
    s = float(np.clip(target / max(wall_px, 1.0), 0.25, 4.0))
    win = max(16, int(round(size / s)))
    H, W = gray.shape
    if rng.random() < 0.75 and mask.any():                     # most crops are centred on a wall
        ys, xs = np.nonzero(mask[::4, ::4])
        k = rng.integers(len(ys)); cy, cx = 4 * ys[k], 4 * xs[k]
    else:
        cy, cx = rng.integers(0, H), rng.integers(0, W)
    y0, x0 = int(cy - win // 2 + rng.integers(-win // 4, win // 4 + 1)), int(cx - win // 2 + rng.integers(-win // 4, win // 4 + 1))
    g = np.full((win, win), 255, np.uint8); m = np.zeros((win, win), np.uint8)
    sy0, sx0, sy1, sx1 = max(0, y0), max(0, x0), min(H, y0 + win), min(W, x0 + win)
    if sy1 > sy0 and sx1 > sx0:
        g[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = gray[sy0:sy1, sx0:sx1]
        m[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = mask[sy0:sy1, sx0:sx1]
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    g = cv2.resize(g, (size, size), interpolation=interp)
    m = (cv2.resize(m, (size, size), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8) * 255
    k = int(rng.integers(4))
    g, m = np.rot90(g, k), np.rot90(m, k)
    if rng.random() < 0.5:
        g, m = g[:, ::-1], m[:, ::-1]
    g, m = np.ascontiguousarray(g), np.ascontiguousarray(m)
    if aged:
        if rng.random() < 0.3:
            g = hollow_walls(g, m, rng)
        g = age(g, rng)
    g = normalise(g)
    return g, (m > 0).astype(np.uint8)


def overlay(gray, mask, color=(0, 0, 230), alpha=0.5):
    """Grey image with the mask painted on top (for checking by eye)."""
    v = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    lay = v.copy(); lay[mask > 0] = color
    return cv2.addWeighted(lay, alpha, v, 1 - alpha, 0)
