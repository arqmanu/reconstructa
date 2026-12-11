"""
Reconstructa - prototype: scanned floor plan -> walls, openings and rooms as a to-scale DXF.

Usage:
    python3 vectorize.py plan.jpg --width 7.00 --output result

--width:  real distance (m) between the outer faces of the two side walls of the
          building. The image must be oriented with this dimension horizontal.
--no-ocr: do not read the texts of the plan.
--table:  also write a CSV table with one row per room.

Steps:
 1. Cleaning: straighten the scan, remove the paper background and binarize.
 2. Walls: measure how thick walls are drawn and keep the strokes at least that thick.
 3. Straight walls: split the wall mask into horizontal and vertical rectangles, merge
    aligned pieces and extend free ends to the perpendicular wall.
 4. Curved and diagonal walls: found from the direction of the wall centre line and
    kept with their real shape; outlines are fitted with straight lines and true arcs.
 5. Openings between wall ends: WINDOW (thin glazing lines join the two ends),
    DOOR (a door swing is drawn next to it) or plain OPENING (anything else).
 6. Scale from the known width; rooms = regions enclosed by walls and openings.
 7. OCR: read room names and written areas and compare them with the calculated areas.
 8. Export: layered DXF (arcs as real arcs) + check image + metrics.
"""
import argparse, json, csv, io, os, re, subprocess, tempfile, difflib
import cv2
import numpy as np

# ----------------------------------------------------------------- parameters
P = dict(
    background_kernel=81,  # px; must be larger than the thickest dark element
    wall_min=7,            # px; strokes thinner than this are not walls
    min_length=25,         # px; a wall piece must be at least this long
    align_tol=5,           # px; tolerance to treat two pieces as aligned
    thickness_tol=6,       # px; thickness difference allowed when merging
    merge_gap=8,           # px; smaller gaps are treated as breaks and closed
    opening_min_m=0.35,    # m; minimum door/window opening
    opening_max_m=2.60,    # m; maximum opening
    extension=18,          # px; how far a free end may be extended to a perpendicular wall
    room_min_m2=1.0,       # m²; smaller regions are discarded
    big_area=3000,         # px²; pieces this large define the building area
    keep_area=800,         # px²; compact pieces this large are kept as walls
    block_thick=15,        # px; short pieces this thick are kept (pillars)
    hough_len=250,         # px; minimum line length used to measure the rotation
)


# ----------------------------------------------------------------- 0. automatic parameters
BASE = dict(P)   # values tuned on the first test plan, where walls were ~20 px thick


def auto_params(img):
    """Measure how thick the walls are drawn in this image and scale every
    pixel-based parameter accordingly, so the program works at any resolution
    and with walls drawn as solid fills or as thick lines."""
    bw = clean(img)
    dt = cv2.distanceTransform(bw, cv2.DIST_L2, 5)
    ridge = (dt > 0) & (dt == cv2.dilate(dt, np.ones((3, 3))))
    widths = np.bincount((2 * dt[ridge]).round().astype(int))
    # wall thickness = the stroke width (6 px or more) that covers the most ink
    cand = [(w * c, w) for w, c in enumerate(widths) if w >= 6]
    T = max(cand)[1] if cand else 6
    return set_params(T)


def mask_thickness(mask):
    """Typical wall thickness (px) of a wall mask, e.g. the one drawn by the AI model."""
    dt = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    ridge = (dt > 0) & (dt == cv2.dilate(dt, np.ones((3, 3))))
    return int(max(6, round(float(np.median(2 * dt[ridge]))))) if ridge.any() else 6


def set_params(T):
    """Scale every pixel-based parameter to a wall thickness of T pixels."""
    wall_min = int(np.clip(round(T / 3), 3, 7))
    f = wall_min / BASE['wall_min']
    P.update(wall_min=wall_min,
             min_length=max(8, round(BASE['min_length'] * f)),
             align_tol=max(2, round(BASE['align_tol'] * f)),
             thickness_tol=max(2, round(BASE['thickness_tol'] * f)),
             merge_gap=max(3, round(BASE['merge_gap'] * f)),
             extension=max(6, round(BASE['extension'] * f)),
             big_area=3000 * f * f, keep_area=800 * f * f, block_thick=15 * f,
             hough_len=max(80, round(BASE['hough_len'] * f)))
    return T, f


# ----------------------------------------------------------------- 1. cleaning
def load_image(path):
    """Open JPG, PNG, GIF, TIFF... (Pillow is used for formats OpenCV cannot read)."""
    img = cv2.imread(path)
    if img is None:
        try:
            from PIL import Image
            img = cv2.cvtColor(np.array(Image.open(path).convert('RGB')), cv2.COLOR_RGB2BGR)
        except Exception:
            img = None
    return img


def clean(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (P['background_kernel'],) * 2)
    bg = cv2.GaussianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, k), (0, 0), 25)
    norm = cv2.divide(g, bg, scale=255)
    _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw


def deskew(img, walls=None):
    """Measure the scan rotation from long wall lines and correct it.
    With `walls` (a wall mask from the AI model) the rotation is measured on it, and it is turned too."""
    m = wall_mask(walls)[0] if walls is not None else wall_mask(clean(img))[0]
    L = cv2.HoughLinesP(m, 1, np.pi / 3600, int(0.6 * P['hough_len']), minLineLength=P['hough_len'], maxLineGap=10)
    if L is None:
        return (img, 0.0) if walls is None else (img, walls, 0.0)
    ang = [((np.degrees(np.arctan2(y1 - y0, x1 - x0)) + 45) % 90 - 45) for x0, y0, x1, y1 in L.reshape(-1, 4)]
    angle = float(np.median(ang))
    h, w = img.shape[:2]
    R = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(img, R, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    if walls is None:
        return out, angle
    walls = (cv2.warpAffine(walls, R, (w, h), flags=cv2.INTER_LINEAR, borderValue=0) > 127).astype(np.uint8) * 255
    return out, walls, angle


def text_mask(img, bw):
    """Letters and numbers read by OCR are removed from the ink before looking for walls:
    stencil lettering can be as thick as a wall. Only ink pieces that lie entirely inside a
    word box are removed, so a wall that passes under a dimension is kept."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    f = min(1.5, 6000 / max(H, W))
    big = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    boxes = []
    for deg in (0, 90, 270):
        im = big if deg == 0 else cv2.rotate(big, cv2.ROTATE_90_CLOCKWISE if deg == 90 else cv2.ROTATE_90_COUNTERCLOCKWISE)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'i.png'); cv2.imwrite(p, im)
            tsv = subprocess.run(['tesseract', p, '-', '--psm', '11', 'tsv'], capture_output=True, text=True).stdout
        bh, bwid = im.shape
        for line in tsv.splitlines()[1:]:
            c = line.split('\t')
            if len(c) < 12 or not c[11].strip(): continue
            t = re.sub(r'[^A-Za-z0-9]', '', c[11])
            if float(c[10]) < 55 or len(t) < 2: continue
            x, y, w, h = [int(v) for v in c[6:10]]
            if deg == 90: x, y, w, h = y, bwid - x - w, h, w
            elif deg == 270: x, y, w, h = bh - y - h, x, h, w
            x, y, w, h = [v / f for v in (x, y, w, h)]
            if w * h > 0.02 * H * W: continue
            p = 0.15 * min(w, h)
            boxes.append((int(x - p), int(y - p), int(x + w + p), int(y + h + p)))
    out = bw.copy()
    if not boxes: return out, 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw)
    removed = 0
    inbox = np.zeros(n, bool)
    for x0, y0, x1, y1 in boxes:
        ids = np.unique(lab[max(0, y0):y1, max(0, x0):x1])
        for i in ids:
            if i == 0: continue
            x, y, w, h = st[i, :4]
            if x >= x0 and y >= y0 and x + w <= x1 and y + h <= y1:
                inbox[i] = True
    out[inbox[lab]] = 0
    return out, int(inbox.sum())


# ----------------------------------------------------------------- 2. walls
def wall_mask(bw):
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (P['wall_min'],) * 2)
    m = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    areas = st[1:, cv2.CC_STAT_AREA]
    # building area = bounding box of the large pieces
    large = [i + 1 for i, a in enumerate(areas) if a > P['big_area']]
    if not large:
        raise SystemExit('No walls found in the image. Check that the image contains a single floor plan '
                         '(crop away other drawings, title blocks and margins) and that it is not too small: '
                         'walls should be at least about 6 pixels thick.')
    x0 = min(st[i, 0] for i in large); y0 = min(st[i, 1] for i in large)
    x1 = max(st[i, 0] + st[i, 2] for i in large); y1 = max(st[i, 1] + st[i, 3] for i in large)
    out = np.zeros_like(m)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        inside = x >= x0 - 5 and y >= y0 - 5 and x + w <= x1 + 5 and y + h <= y1 + 5
        elongated = max(w, h) >= 3 * min(w, h) and max(w, h) >= P['min_length']
        if inside and (a > P['keep_area'] or elongated):
            out[lab == i] = 255
    return out, (x0, y0, x1, y1)


# ----------------------------------------------------------------- 3. rectangles
def rectangles(m, horizontal):
    """Split the mask into rectangles (x0, y0, x1, y1) of one orientation.
    Scans column by column, following each run of pixels."""
    L = P['min_length']
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1) if horizontal else (1, L))
    part = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    if not horizontal:
        part = np.ascontiguousarray(part.T)
    part = (part > 0).astype(np.int8)
    rects, active = [], []           # active = [x_start, y0, y1, x_last]
    for x in range(part.shape[1]):
        d = np.diff(np.concatenate(([0], part[:, x], [0])))
        runs = list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1))
        new = []
        for y0, y1 in runs:
            for r in active:
                if r[3] == x - 1 and abs(r[1] - y0) <= 2 and abs(r[2] - y1) <= 2:
                    r[3] = x; new.append(r); break
            else:
                new.append([x, y0, y1, x])
        for r in active:
            if not any(r is q for q in new):
                rects.append(r)
        active = new
    rects += active
    out = []
    for x0, y0, y1, xl in rects:
        length, thick = xl - x0 + 1, y1 - y0 + 1
        if length >= L // 2 and thick <= length:   # a block thicker than long comes from the other orientation
            out.append((int(x0), int(y0), int(xl) + 1, int(y1) + 1))
    if not horizontal:
        out = [(y0, x0, y1, x1) for (x0, y0, x1, y1) in out]
    return out


def to_segments(rects, horizontal):
    """Rectangle -> wall segment: axis, ends and thickness."""
    t = []
    for x0, y0, x1, y1 in rects:
        if horizontal:
            t.append(dict(o='H', c=(y0 + y1) / 2, a=x0, b=x1, g=y1 - y0))
        else:
            t.append(dict(o='V', c=(x0 + x1) / 2, a=y0, b=y1, g=x1 - x0))
    return t


# ----------------------------------------------------------------- 4. geometric cleanup
def merge(segs, max_gap):
    """Join aligned segments of similar thickness separated by less than max_gap."""
    segs = sorted(segs, key=lambda s: (s['o'], round(s['c'] / P['align_tol']), s['a']))
    changed = True
    while changed:
        changed = False
        out = []
        for s in sorted(segs, key=lambda s: (s['o'], s['c'], s['a'])):
            for r in out:
                if (r['o'] == s['o'] and abs(r['c'] - s['c']) <= P['align_tol']
                        and abs(r['g'] - s['g']) <= P['thickness_tol']
                        and s['a'] - r['b'] <= max_gap and r['a'] - s['b'] <= max_gap):
                    la, lb = r['b'] - r['a'], s['b'] - s['a']
                    r['c'] = (r['c'] * la + s['c'] * lb) / (la + lb)
                    r['g'] = max(r['g'], s['g'])
                    r['a'] = min(r['a'], s['a']); r['b'] = max(r['b'], s['b'])
                    changed = True
                    break
            else:
                out.append(dict(s))
        segs = out
    return segs


def openings(segs, bw, ppm, shape, extra=None):
    """From each free wall end, step forward along the wall: if another wall appears
    0.35-2.60 m away, that empty stretch is an opening (door or window)."""
    omin, omax = int(P['opening_min_m'] * ppm), int(P['opening_max_m'] * ppm)
    wall = np.zeros(shape, np.uint8)
    for s in segs:
        draw(wall, s, 255)
    if extra is not None:
        wall = cv2.bitwise_or(wall, extra)
    H, W = shape
    cand = []
    for s in segs:
        c = int(round(s['c']))
        for end, step in (('a', -1), ('b', +1)):
            p = int(round(s[end]))
            for d in range(2, omax + 1):
                q = p + step * d
                y, x = (c, q) if s['o'] == 'H' else (q, c)
                if not (0 <= x < W and 0 <= y < H):
                    break
                if wall[y, x]:
                    if d >= omin:
                        a, b = sorted((p, q - step))
                        cand.append(dict(o=s['o'], c=s['c'], a=a, b=b, g=s['g']))
                    break
    # remove duplicates (the same opening seen from both ends or from two wall faces)
    res = []
    for h in sorted(cand, key=lambda h: -h['g']):      # on duplicates, the thicker wall wins
        if any(r['o'] == h['o'] and abs(r['c'] - h['c']) <= 0.5 * ppm and
               min(r['b'], h['b']) - max(r['a'], h['a']) > 0.5 * (h['b'] - h['a']) for r in res):
            continue
        res.append(h)
    return res


def classify(ops, segs, bw, shape, extra=None):
    """Door or window. Windows are only on the facade and have thin lines parallel
    to the wall inside the opening; interior openings are always doors."""
    canvas = np.zeros(shape, np.uint8)
    for s in segs + ops:
        draw(canvas, s, 255)
    if extra is not None:
        canvas = cv2.bitwise_or(canvas, extra)
    n, lab = cv2.connectedComponents(cv2.bitwise_not(canvas), connectivity=4)
    exterior = {lab[0, 0], lab[0, -1], lab[-1, 0], lab[-1, -1]}
    H, W = shape
    for h in ops:
        mid = (h['a'] + h['b']) / 2; off = h['g'] / 2 + 12
        pts = [(mid, h['c'] - off), (mid, h['c'] + off)] if h['o'] == 'H' else [(h['c'] - off, mid), (h['c'] + off, mid)]
        facade = any(lab[min(max(int(y), 0), H - 1), min(max(int(x), 0), W - 1)] in exterior for x, y in pts)
        g = h['g']
        if h['o'] == 'H':
            zone = bw[int(h['c'] - g / 2):int(h['c'] + g / 2) + 1, int(h['a']):int(h['b'])]
        else:
            zone = bw[int(h['a']):int(h['b']), int(h['c'] - g / 2):int(h['c'] + g / 2) + 1].T
        lines = int(((zone > 0).mean(axis=1) > 0.5).sum()) if zone.size else 0
        h['facade'] = bool(facade)
        h['type'] = 'WINDOW' if facade and lines >= 2 else 'DOOR'
    return ops


def extend(segs):
    """Extend each free end into the nearest perpendicular wall, up to its far face,
    so that T and L joints are completely filled."""
    for s in segs:
        for end in ('a', 'b'):
            best = None
            for r in segs:
                tol = s['g'] + 2                                 # the other wall may stop short of my axis (L corner)
                if r['o'] == s['o'] or not (r['a'] - tol <= s['c'] <= r['b'] + tol):
                    continue
                d = (s['a'] - r['c']) if end == 'a' else (r['c'] - s['b'])
                if -r['g'] / 2 <= d <= P['extension'] + r['g'] / 2 and (best is None or abs(d) < abs(best[0])):
                    best = (d, r['c'] - r['g'] / 2 if end == 'a' else r['c'] + r['g'] / 2)
            if best:
                s[end] = min(s[end], best[1]) if end == 'a' else max(s[end], best[1])
    return segs


# ----------------------------------------------------------------- 5. scale
def scale(segs, width_m):
    """Pixels per metre from the real building width.
    The outer faces are the leftmost and rightmost wall lines that run along a good
    part of the building (at least 25 % of its depth). Short stubs that stick out,
    such as balcony fronts or pillars, are ignored."""
    v = [s for s in segs if s['o'] == 'V']
    depth = max(s['b'] for s in v) - min(s['a'] for s in v)
    tol = 2 * P['align_tol'] + 2
    def line_length(s0):            # total length of vertical walls on the same line
        return sum(s['b'] - s['a'] for s in v if abs(s['c'] - s0['c']) <= tol)
    long_lines = [s for s in v if line_length(s) >= 0.25 * depth] or v
    left = min(long_lines, key=lambda s: s['c'] - s['g'] / 2)
    right = max(long_lines, key=lambda s: s['c'] + s['g'] / 2)
    x0, x1 = left['c'] - left['g'] / 2, right['c'] + right['g'] / 2
    return (x1 - x0) / width_m, (x0, x1)


def orthogonal(pts, mask):
    """Remove the small diagonal 'chamfers' that pixel tracing leaves at corners:
    every diagonal step is replaced by a right-angle corner inside the shape."""
    pts = [tuple(map(int, p)) for p in pts]
    out = []
    n = len(pts)
    for i in range(n):
        p, q = pts[i], pts[(i + 1) % n]
        out.append(p)
        if p[0] != q[0] and p[1] != q[1]:
            c1, c2 = (q[0], p[1]), (p[0], q[1])
            h, w = mask.shape
            inside = lambda c: mask[min(max(c[1], 0), h - 1), min(max(c[0], 0), w - 1)] > 0
            out.append(c1 if inside(c1) else c2)
    clean_pts = []                  # drop points that lie on a straight line
    n = len(out)
    for i in range(n):
        a, b, c = out[i - 1], out[i], out[(i + 1) % n]
        if not ((a[0] == b[0] == c[0]) or (a[1] == b[1] == c[1])):
            clean_pts.append(b)
    return clean_pts or out


# ----------------------------------------------------------------- 6. rooms
def rooms(segs, ops, shape, ppm, box, extra=None):
    """Regions enclosed by walls and openings. `extra` = curved walls and their openings."""
    canvas = np.zeros(shape, np.uint8)
    for s in segs + ops:
        draw(canvas, s, 255)
    near_curved = None
    if extra is not None and extra.any():
        canvas = cv2.bitwise_or(canvas, extra)
        near_curved = cv2.dilate(extra, np.ones((5, 5), np.uint8))
    x0, y0, x1, y1 = box
    free = cv2.bitwise_not(canvas)
    n, lab, st, cen = cv2.connectedComponentsWithStats(free, connectivity=4)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        touches_edge = x <= x0 or y <= y0 or x + w >= x1 or y + h >= y1
        m2 = a / ppm ** 2
        if not touches_edge and m2 >= P['room_min_m2']:
            region = (lab == i).astype(np.uint8)
            curvy = near_curved is not None and bool((near_curved[y:y + h, x:x + w][region[y:y + h, x:x + w] > 0]).any())
            cnt, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE if curvy else cv2.CHAIN_APPROX_SIMPLE)
            big = max(cnt, key=cv2.contourArea)[:, 0, :]
            if curvy:                                           # lines and arcs
                verts = fit_outline(big)
            else:                                               # right angles only
                verts = [(float(px), float(py), None) for px, py in orthogonal(big, region)]
            poly = [[float(px), float(py)] for px, py in polygon_points(verts)]
            cx, cy = cen[i]
            if not region[int(cy), int(cx)]:                    # centre outside the room (L or curved shapes)
                dt = cv2.distanceTransform(region, cv2.DIST_L2, 3)
                cy, cx = np.unravel_index(int(dt.argmax()), dt.shape)
            out.append(dict(m2=round(float(m2), 2), centre=(float(cx), float(cy)), poly=poly, verts=verts))
    return out


def draw(img, s, color, thick=-1):
    if s['o'] == 'H':
        p0 = (int(s['a']), int(s['c'] - s['g'] / 2)); p1 = (int(s['b']), int(s['c'] + s['g'] / 2))
    else:
        p0 = (int(s['c'] - s['g'] / 2), int(s['a'])); p1 = (int(s['c'] + s['g'] / 2), int(s['b']))
    cv2.rectangle(img, p0, p1, color, thick)


# ----------------------------------------------------------------- 7. DXF (R12, no dependencies)
class DXF:
    def __init__(self):
        self.layers = {}; self.ents = []

    def layer(self, name, color):
        self.layers[name] = color

    def line(self, layer, p, q):
        self.ents += ['0', 'LINE', '8', layer, '10', f'{p[0]:.4f}', '20', f'{p[1]:.4f}', '30', '0',
                      '11', f'{q[0]:.4f}', '21', f'{q[1]:.4f}', '31', '0']

    def polyline(self, layer, pts, closed=True, color=None):
        self.ents += ['0', 'POLYLINE', '8', layer] + (['62', str(color)] if color else []) + ['66', '1', '70', '1' if closed else '0']
        for pt in pts:                                          # (x, y) or (x, y, bulge); bulge = arc to the next vertex
            self.ents += ['0', 'VERTEX', '8', layer, '10', f'{pt[0]:.4f}', '20', f'{pt[1]:.4f}', '30', '0']
            if len(pt) > 2 and abs(pt[2]) > 1e-6:
                self.ents += ['42', f'{pt[2]:.6f}']
        self.ents += ['0', 'SEQEND', '8', layer]

    def text(self, layer, p, h, t, color=None):
        self.ents += ['0', 'TEXT', '8', layer] + (['62', str(color)] if color else []) + ['10', f'{p[0]:.4f}', '20', f'{p[1]:.4f}', '30', '0',
                      '40', f'{h:.3f}', '1', t]

    def save(self, path):
        L = ['0', 'SECTION', '2', 'HEADER', '9', '$INSUNITS', '70', '6', '0', 'ENDSEC',
             '0', 'SECTION', '2', 'TABLES', '0', 'TABLE', '2', 'LAYER', '70', str(len(self.layers))]
        for n, c in self.layers.items():
            L += ['0', 'LAYER', '2', n, '70', '0', '62', str(c), '6', 'CONTINUOUS']
        L += ['0', 'ENDTAB', '0', 'ENDSEC', '0', 'SECTION', '2', 'ENTITIES'] + self.ents + ['0', 'ENDSEC', '0', 'EOF']
        with open(path, 'w', encoding='cp1252', newline='\r\n') as f:
            f.write('\n'.join(L) + '\n')


def wall_outline(segs, shape, ppm, curved=None):
    """Merge all walls into one silhouette and return its outlines as lists of vertices
    (x, y, apex): straight lines, plus true arcs where the walls are curved.
    Walls drawn as two parallel lines leave a narrow empty strip inside; strips
    narrower than 30 cm are filled so each wall becomes one solid piece."""
    canvas = np.zeros(shape, np.uint8)
    for s in segs:
        draw(canvas, s, 255)
    has_curves = curved is not None and curved.any()
    if has_curves:
        canvas = cv2.bitwise_or(canvas, curved)
    holes, hier = cv2.findContours(canvas, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for c, h in zip(holes, hier[0] if hier is not None else []):
        if h[3] >= 0 and 2 * cv2.contourArea(c) / max(cv2.arcLength(c, True), 1) < 0.30 * ppm:  # narrow hole (≈ its width)
            cv2.drawContours(canvas, [c], -1, 255, -1)
    if not has_curves:
        cnts, hier = cv2.findContours(canvas, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        return [[(float(x), float(y), None) for x, y in orthogonal(c[:, 0, :], canvas)]
                for c in cnts if cv2.contourArea(c) > 20]
    near = cv2.dilate(curved, np.ones((5, 5), np.uint8))
    cnts, hier = cv2.findContours(canvas, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) <= 20: continue
        pts = c[:, 0, :]
        if near[pts[:, 1], pts[:, 0]].any():
            out.append(fit_outline(pts))
        else:
            out.append([(float(x), float(y), None) for x, y in orthogonal(pts, canvas)])
    return out


# ----------------------------------------------------------------- 9. curved and diagonal walls
# The rectangle pipeline only understands horizontal and vertical walls. These functions
# (a) find the wall pixels that are curved or diagonal, (b) find the openings at their ends,
# and (c) turn any outline into straight lines and true circular arcs.

def split_curved(m, T):
    """Return the part of the wall mask that is NOT horizontal/vertical (curved or diagonal walls).
    The wall direction is measured along the centre line (skeleton) of the walls."""
    try:
        from skimage.morphology import skeletonize
    except ImportError:                     # without scikit-image only straight walls are handled
        return np.zeros_like(m)
    sk = skeletonize(m > 0)
    if not sk.any():
        return np.zeros_like(m)
    w = int(max(10, T))
    k = (2 * w + 1, 2 * w + 1)
    f = sk.astype(np.float64)
    ys, xs = np.mgrid[0:m.shape[0], 0:m.shape[1]].astype(np.float64)
    box = lambda a: cv2.boxFilter(a, -1, k, normalize=False, borderType=cv2.BORDER_CONSTANT)
    n = box(f); n[n == 0] = 1
    mx, my = box(f * xs) / n, box(f * ys) / n
    a = box(f * xs * xs) / n - mx * mx
    c = box(f * ys * ys) / n - my * my
    b = box(f * xs * ys) / n - mx * my
    root = np.sqrt(((a - c) / 2) ** 2 + b ** 2)
    l1, l2 = (a + c) / 2 + root, (a + c) / 2 - root
    line_like = (l2 < 0.03 * l1) & (n >= w)
    ang = np.degrees(0.5 * np.arctan2(2 * b, a - c)) % 90        # 0..90; 0 and 90 are the axes
    dev = np.minimum(ang, 90 - ang)
    non = sk & line_like & (dev >= 5)
    orth = sk & line_like & (dev < 5)

    def components(mask):
        return cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)

    # short non-orthogonal runs are skeleton noise at corners, junctions and wall ends
    nn, lab, st, _ = components(non)
    for i in range(1, nn):
        if st[i, cv2.CC_STAT_AREA] < max(12, 1.2 * T):
            non[lab == i] = False
    # short orthogonal runs that continue a curve (where the curve is tangent to an axis) belong to the curve
    near = cv2.dilate(non.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    nn, lab, st, _ = components(orth)
    for i in range(1, nn):
        if st[i, cv2.CC_STAT_AREA] < 4 * T and (near & (lab == i)).any():
            non[lab == i] = True; orth[lab == i] = False
    if not non.any():
        return np.zeros_like(m)
    # every wall pixel takes the class of the nearest classified centre-line pixel
    seeds = non | orth
    _, labels = cv2.distanceTransformWithLabels((~seeds).astype(np.uint8), cv2.DIST_L2, 5,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    is_non = np.zeros(labels.max() + 1, bool)
    is_non[labels[non]] = True
    curved = ((m > 0) & is_non[labels]).astype(np.uint8) * 255
    nn, lab, st, _ = components(curved > 0)
    for i in range(1, nn):
        # drop slivers, and pieces that fit in a straight axis-aligned band about one wall thick:
        # those are straight walls with a ragged or faded edge in the scan, not curved ones
        straight = min(st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]) <= T + max(4, 0.3 * T)
        if st[i, cv2.CC_STAT_AREA] < T * T or straight:
            curved[lab == i] = 0
    return curved


def wall_ends(curved, canvas, T):
    """End points of the curved/diagonal walls: (point just outside the wall end, unit direction, thickness)."""
    from skimage.morphology import skeletonize
    sk = skeletonize(curved > 0).astype(np.uint8)
    nb = lambda s: cv2.filter2D(s, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - s
    for _ in range(int(0.3 * T)):                               # remove the small hooks at thick ends
        ends = (sk == 1) & (nb(sk) <= 1)
        if not ends.any(): break
        sk[ends] = 0
    H, W = canvas.shape
    ys, xs = np.nonzero((sk == 1) & (nb(sk) == 1))
    pts_sk = np.column_stack(np.nonzero(sk)[::-1]).astype(np.float64)
    thick = 2 * cv2.distanceTransform((curved > 0).astype(np.uint8), cv2.DIST_L2, 3)
    out = []
    for x, y in zip(xs, ys):
        d = np.hypot(pts_sk[:, 0] - x, pts_sk[:, 1] - y)
        nearby = pts_sk[(d > 0.2 * T) & (d < 1.2 * T)]
        if len(nearby) < 3: continue
        v = np.array([x, y], float) - nearby.mean(axis=0)
        v /= (np.hypot(*v) + 1e-9)
        p = np.array([x, y], float)
        for _ in range(int(2.5 * T)):                           # walk forward until leaving the wall
            p = p + v
            xi, yi = int(round(p[0])), int(round(p[1]))
            if not (0 <= xi < W and 0 <= yi < H): p = None; break
            if not canvas[yi, xi]: break
        else:
            p = None                                            # the wall continues: not a real end
        if p is not None:
            out.append((p, v, float(min(T, max(3.0, thick[y, x])))))   # point, direction, wall thickness there
    return out


def curved_openings(ends, segs, canvas, ppm, T):
    """Openings at the ends of curved/diagonal walls: two wall ends that face each other
    at door/window distance. Returns dict(p, q, g) in pixels."""
    omin, omax = P['opening_min_m'] * ppm, P['opening_max_m'] * ppm
    allends = list(ends) + _wall_ends_of_segments(segs)
    H, W = canvas.shape
    res, used = [], set()
    for i, (p, v, t) in enumerate(ends):                        # only curved ends start a search
        best = None
        for j, (q, u, _) in enumerate(allends):
            if j == i: continue
            d = q - p; dist = np.hypot(*d)
            if not (omin <= dist <= omax): continue
            if np.dot(v, d) / dist < 0.94 or np.dot(u, -d) / dist < 0.94: continue   # must face each other (20°)
            if best is None or dist < best[0]:
                best = (dist, j, q)
        if best:
            key = tuple(sorted((i, best[1])))
            if key in used: continue
            used.add(key); res.append(dict(p=p, q=best[2], g=t))
    return res


def ahead_openings(ends, canvas, ink, ink_fat, ppm):
    """A curved wall end that looks straight at a wall (not at another wall end):
    it is a window if lines are drawn across the gap, a door if a door swing is drawn."""
    omin, omax = P['opening_min_m'] * ppm, P['opening_max_m'] * ppm
    H, W = canvas.shape
    res = []
    for p, v, t in ends:
        for k in range(1, int(omax) + 1):
            q = p + v * k
            xi, yi = int(round(q[0])), int(round(q[1]))
            if not (0 <= xi < W and 0 <= yi < H): break
            if canvas[yi, xi]:
                if k >= omin:
                    if is_glazing([p, q], t, ink):
                        res.append(dict(p=p, q=q, g=t, type='WINDOW', facade=True))
                    elif door_swing(p, q, t, ink_fat):
                        res.append(dict(p=p, q=q, g=t, type='DOOR', facade=False))
                break
    return res


def fit_path(pts, tol=1.5, depth=0):
    """Open path -> vertices (x, y, apex): one line or one arc if it fits, otherwise split in two."""
    pts = np.asarray(pts, float)
    a, b = pts[0], pts[-1]
    if len(pts) < 4 or _fit_line(pts)[2] <= tol:
        return [(a[0], a[1], None)]
    r = _fit_circle(pts)
    if (r is not None and r[2] <= tol) or depth >= 5:
        apex = pts[len(pts) // 2]
        return [(a[0], a[1], (float(apex[0]), float(apex[1])))]
    h = len(pts) // 2
    return fit_path(pts[:h + 1], tol, depth + 1) + fit_path(pts[h:], tol, depth + 1)


def fine_ink(img, bw):
    """Every drawn line, including thin light-grey ones that the main black/white image loses."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (P['background_kernel'],) * 2)
    bg = cv2.GaussianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, k), (0, 0), 25)
    norm = cv2.divide(g, bg, scale=255)
    return cv2.bitwise_or(((norm < 225) * 255).astype(np.uint8), bw)


def _wall_ends_of_segments(segs):
    """Ends of the horizontal/vertical walls: (point just outside, direction, thickness)."""
    out = []
    for s in segs:
        for end, sg in (('a', -1.0), ('b', 1.0)):
            pt = np.array([s[end], s['c']] if s['o'] == 'H' else [s['c'], s[end]], float)
            v = np.array([sg, 0.0] if s['o'] == 'H' else [0.0, sg])
            out.append((pt + v, v, float(s['g'])))
    return out


def lines_across(pts, t, ink):
    """Cut across a path at regular steps and count the drawn lines met:
    inside the wall band, and just outside it on each side. Returns three medians."""
    H, W = ink.shape
    half = t / 2 + 3
    inside = np.arange(-half, half + 1.0)
    left, right = np.arange(-half - 14, -half - 1), np.arange(half + 2, half + 15)
    pts = np.asarray(pts, float)
    if len(pts) < 8:                                            # short path: resample every 2 px
        seg = np.cumsum(np.r_[0, np.hypot(*np.diff(pts, axis=0).T)])
        s = np.arange(0, seg[-1], 2.0)
        pts = np.column_stack([np.interp(s, seg, pts[:, 0]), np.interp(s, seg, pts[:, 1])])
    res = [[], [], []]
    for i in range(3, len(pts) - 3, 3):
        d = pts[i + 3] - pts[i - 3]; n = np.hypot(*d)
        if n < 1e-6: continue
        nrm = np.array([-d[1], d[0]]) / n
        for k, offs in enumerate((inside, left, right)):
            xs = np.clip(np.round(pts[i][0] + nrm[0] * offs).astype(int), 0, W - 1)
            ys = np.clip(np.round(pts[i][1] + nrm[1] * offs).astype(int), 0, H - 1)
            on = ink[ys, xs] > 0
            res[k].append(int((np.diff(on.astype(np.int8)) == 1).sum() + on[0]))
    return [float(np.median(r)) if r else 0.0 for r in res]


def is_glazing(pts, t, ink):
    """Two or more lines side by side along the path, and not in the middle of a floor pattern
    (a pattern of parallel lines continues on both sides; a window does not)."""
    mid, left, right = lines_across(pts, t, ink)
    return mid >= 2 and min(left, right) == 0


def door_swing(p, q, g, ink_fat):
    """Is a door drawn at this opening (from p to q, in a wall of thickness g)?
    Looks for the quarter-circle of the door swing: centred on one side of the opening
    (on the wall axis or on either wall face), radius about the opening width.
    The arc must be much better covered by ink than circles a bit smaller or larger,
    so that floor patterns (lines everywhere) do not count."""
    H, W = ink_fat.shape
    p, q = np.asarray(p, float), np.asarray(q, float)
    w = np.hypot(*(q - p))
    if w < 6: return False
    theta = np.radians(np.linspace(12, 78, 34))

    def cover(h, t, n, r):
        xs = np.round(h[0] + r * (np.cos(theta) * t[0] + np.sin(theta) * n[0])).astype(int)
        ys = np.round(h[1] + r * (np.cos(theta) * t[1] + np.sin(theta) * n[1])).astype(int)
        ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        return float((ink_fat[ys[ok], xs[ok]] > 0).mean()) if ok.sum() >= 20 else 0.0

    for end, other in ((p, q), (q, p)):
        t = (other - end) / w
        for s in (1.0, -1.0):
            n = s * np.array([-t[1], t[0]])                     # the side the door opens to
            for dn in np.arange(0, g / 2 + 4, 2.0):             # hinge between the wall axis and its face...
                for dt in (-6, -3, 0, 3, 6):                    # ...and a little before or after the wall end
                    h = end + n * dn + t * dt
                    for f in (0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2):
                        c = cover(h, t, n, f * w)
                        if c >= 0.8 and c - max(cover(h, t, n, 0.7 * f * w), cover(h, t, n, 1.3 * f * w)) >= 0.3:
                            return True
    return False


def glazing_links(starts, targets, fine, walls, T, ppm):
    """Windows: thin drawn lines that leave one wall end and arrive at another wall end,
    following a smooth path (straight or curved), with at least two lines side by side.
    Lines that only reach the side of a wall (floor patterns, furniture), single lines
    (door sills) or lines that turn sharply are not windows."""
    from skimage.graph import MCP_Geometric
    H, W = walls.shape
    ink = cv2.bitwise_and(fine, cv2.bitwise_not(cv2.dilate(walls, np.ones((3, 3), np.uint8))))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    ink = cv2.bitwise_and(ink, cv2.bitwise_not(walls))
    _, lab = cv2.connectedComponents(ink, connectivity=8)       # which lines are joined to which
    omin, reach = P['opening_min_m'] * ppm, 7 * ppm
    lag = int(max(8, T / 2))

    def cap(c, t):
        """Pixels of the drawing just in front of a wall end (a disc as wide as the wall)."""
        r = int(t / 2 + 4)
        x0, y0 = max(0, int(c[0]) - r), max(0, int(c[1]) - r)
        x1, y1 = min(W, int(c[0]) + r + 1), min(H, int(c[1]) + r + 1)
        ys, xs = np.mgrid[y0:y1, x0:x1]
        ok = ((xs - c[0]) ** 2 + (ys - c[1]) ** 2 <= r * r) & (ink[y0:y1, x0:x1] > 0)
        return xs[ok], ys[ok]

    def smooth_enough(pts, v, u):
        if len(pts) < 2 * lag + 2: return True
        k = np.ones(7) / 7
        sm = np.column_stack([np.convolve(pts[:, 0], k, 'valid'), np.convolve(pts[:, 1], k, 'valid')])
        d = sm[lag:] - sm[:-lag]; d = d / (np.hypot(d[:, 0], d[:, 1])[:, None] + 1e-9)
        turn = np.degrees(np.arccos(np.clip((d[lag:] * d[:-lag]).sum(axis=1), -1, 1))) if len(d) > lag else np.zeros(1)
        ang = lambda a, b: np.degrees(np.arccos(np.clip(a @ b, -1, 1)))
        return turn.max() <= 40 and ang(d[0], v) <= 50 and ang(d[-1], -u) <= 80

    caps = [cap(q, t) for q, u, t in targets]
    cap_labels = [set(np.unique(lab[ys, xs]).tolist()) for xs, ys in caps]
    found = []
    for p, v, t in starts:
        sx, sy = cap(p, t)
        if len(sx) == 0: continue
        mine = set(np.unique(lab[sy, sx]).tolist())
        cands = [j for j, (q, u, _) in enumerate(targets)
                 if omin <= np.hypot(*(q - p)) <= reach and mine & cap_labels[j]]
        if not cands: continue                                  # no drawn line joins this end to another end
        far = max(np.hypot(*(targets[j][0] - p)) for j in cands)
        x0, y0 = int(max(0, p[0] - far - 2 * T)), int(max(0, p[1] - far - 2 * T))
        x1, y1 = int(min(W, p[0] + far + 2 * T)), int(min(H, p[1] + far + 2 * T))
        sub = np.isin(lab[y0:y1, x0:x1], list(mine))
        mcp = MCP_Geometric(np.where(sub, 1.0, -1.0))
        cost, _ = mcp.find_costs([(y - y0, x - x0) for x, y in zip(sx, sy) if y0 <= y < y1 and x0 <= x < x1])
        best = None
        for j in cands:
            q, u, _ = targets[j]
            xs, ys = caps[j]
            keep = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
            if not keep.any(): continue
            cc = cost[ys[keep] - y0, xs[keep] - x0]
            if not np.isfinite(cc).any(): continue
            k = int(np.argmin(cc)); dist = np.hypot(*(q - p))
            if cc[k] > 1.7 * dist + 2 * T or (best is not None and cc[k] >= best[0]): continue
            mid = np.array([(c + x0, r + y0) for r, c in mcp.traceback((ys[keep][k] - y0, xs[keep][k] - x0))], float)
            pts = np.vstack([p, mid, q])
            if smooth_enough(mid, v, u) and is_glazing(pts, t, ink):
                best = (cc[k], pts)
        if best is None: continue
        pts = best[1]
        if any(np.hypot(*(pts[0] - f['path'][-1])) < T and np.hypot(*(pts[-1] - f['path'][0])) < T for f in found):
            continue                                            # same window found from its other end
        found.append(dict(path=[np.array(c) for c in pts], p=pts[0], q=pts[-1], g=max(3.0, t / 2), type='WINDOW', facade=True))
    return found


def classify_generic(ops, bw, exterior_of):
    """Door or window for openings in any direction. A window has thin lines running along the gap:
    walking across the gap we cross ink at least twice. It must also be on the facade."""
    H, W = bw.shape
    for o in ops:
        p, q = o['p'], o['q']
        d = q - p; L = np.hypot(*d); t = d / (L + 1e-9); nrm = np.array([-t[1], t[0]])
        half = o['g'] / 2 + max(3, 0.12 * L)                    # allow for the curve of the glass
        counts = []
        for a in np.linspace(0.2, 0.8, 7):
            c = p + d * a
            prof = []
            for s in np.arange(-half, half + 1):
                x, y = int(round(c[0] + nrm[0] * s)), int(round(c[1] + nrm[1] * s))
                prof.append(bw[y, x] > 0 if 0 <= x < W and 0 <= y < H else False)
            prof = np.array(prof, np.int8)
            counts.append(int((np.diff(prof) == 1).sum() + prof[0]))
        mid = (p + q) / 2; off = o['g'] / 2 + 12
        o['facade'] = bool(exterior_of(mid + nrm * off) or exterior_of(mid - nrm * off))
        o['type'] = 'WINDOW' if o['facade'] and np.median(counts) >= 2 else 'DOOR'
    return ops


# ----- outline -> straight lines and circular arcs
def _fit_line(pts):
    c = pts.mean(axis=0)
    u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    d = vt[0]; n = np.array([-d[1], d[0]])
    return c, d, float(np.abs((pts - c) @ n).max())


def _fit_circle(pts):
    """Taubin circle fit. Returns centre, radius, max radial error (or None for a straight run)."""
    c0 = pts.mean(axis=0); x, y = (pts - c0).T
    z = x * x + y * y; zm = z.mean()
    if zm < 1e-9: return None
    z0 = (z - zm) / (2 * np.sqrt(zm))
    _, _, vt = np.linalg.svd(np.column_stack([z0, x, y]), full_matrices=False)
    A = vt[2].copy(); A[0] /= 2 * np.sqrt(zm)
    if abs(A[0]) < 1e-12: return None
    A3 = -zm * A[0]
    cx, cy = -A[1] / (2 * A[0]), -A[2] / (2 * A[0])
    r2 = (A[1] ** 2 + A[2] ** 2 - 4 * A[0] * A3) / (4 * A[0] ** 2)
    if r2 <= 0: return None
    R = np.sqrt(r2); c = np.array([cx, cy]) + c0
    return c, R, float(np.abs(np.hypot(*(pts - c).T) - R).max())


def fit_outline(contour, tol=1.2, min_arc=10):
    """Turn a closed pixel outline into lines and arcs.
    Returns a list of vertices (x, y, apex): the piece from each vertex to the next one is a straight
    line (apex None) or a circular arc passing through `apex`."""
    pts = np.asarray(contour, float).reshape(-1, 2)
    N = len(pts)
    if N < 8:
        return [(float(x), float(y), None) for x, y in pts]
    # start at a sharp corner so no piece is cut in two
    ap = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), 3.0, True).reshape(-1, 2)
    start = 0
    if len(ap) >= 3:
        best = -1
        for i in range(len(ap)):
            a, b, c = ap[i - 1], ap[i], ap[(i + 1) % len(ap)]
            v1, v2 = b - a, c - b
            turn = abs(np.degrees(np.arctan2(v1[0] * v2[1] - v1[1] * v2[0], v1 @ v2)))
            if turn > best:
                best = turn; start = int(np.argmin(np.hypot(*(pts - b).T)))
    P2 = np.vstack([pts[start:], pts[:start], pts[start:start + 1]])        # closed, starts at the corner
    M = len(P2) - 1

    def sub(s, e, cap=80):
        idx = np.unique(np.linspace(s, e, min(cap, e - s + 1)).astype(int))
        return P2[idx]

    def grow(s, ok, first=2):
        """Largest e so that points s..e pass the test `ok` (doubling, then bisection)."""
        lo, step = s + first, 4
        if lo > M or not ok(s, lo): return min(s + 1, M)
        while True:
            hi = min(lo + step, M)
            if ok(s, hi):
                lo = hi
                if hi == M: return M
                step *= 2
            else:
                break
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if ok(s, mid): lo = mid
            else: hi = mid
        return lo

    line_ok = lambda s, e: _fit_line(sub(s, e))[2] <= tol

    def arc_ok(s, e):
        if e - s < min_arc: return False
        r = _fit_circle(sub(s, e))
        return r is not None and r[2] <= tol and (e - s) / r[1] <= 2.9      # at most ~165° per arc

    prims, s = [], 0
    while s < M:
        eL = grow(s, line_ok)
        eA = grow(s, arc_ok, min_arc) if M - s >= min_arc else s
        use_arc = False
        if eA - s >= min_arc and eA - s > 1.25 * (eL - s):
            c, R, _ = _fit_circle(sub(s, eA))
            chord = np.hypot(*(P2[eA] - P2[s]))
            sag = R - np.sqrt(max(R * R - (chord / 2) ** 2, 0)) if chord < 2 * R else R
            use_arc = sag >= 1.5 and R >= 4
        if use_arc:
            prims.append(dict(kind='arc', s=s, e=eA, c=c, R=R)); s = eA
        else:
            c, d, _ = _fit_line(sub(s, eL))
            pr = dict(kind='line', s=s, e=eL, c=c, d=d)
            seg = P2[s:eL + 1]
            if np.ptp(seg[:, 1]) <= 1.5 and eL - s >= 3:                    # horizontal: make it exact
                pr.update(c=np.array([c[0], np.median(seg[:, 1])]), d=np.array([1.0, 0.0]))
            elif np.ptp(seg[:, 0]) <= 1.5 and eL - s >= 3:                  # vertical
                pr.update(c=np.array([np.median(seg[:, 0]), c[1]]), d=np.array([0.0, 1.0]))
            prims.append(pr); s = eL

    # drop tiny pieces (1-3 px steps at pixel corners); their neighbours will meet at an intersection
    if len(prims) > 3:
        prims = [p for p in prims if p['e'] - p['s'] >= 3 or p['kind'] == 'arc'] or prims
    # merge consecutive pieces that are the same line or the same circle
    merged = []
    for p in prims:
        q = merged[-1] if merged else None
        if q and q['kind'] == p['kind'] == 'line' and abs(q['d'][0] * p['d'][1] - q['d'][1] * p['d'][0]) < 0.03 \
                and abs((p['c'] - q['c']) @ np.array([-q['d'][1], q['d'][0]])) < 1.0:
            q['e'] = p['e']
        elif q and q['kind'] == p['kind'] == 'arc' and np.hypot(*(q['c'] - p['c'])) < 0.05 * q['R'] + 2 \
                and abs(q['R'] - p['R']) < 0.05 * q['R'] + 2 and (p['e'] - q['s']) / q['R'] <= 2.9:
            q['e'] = p['e']
        else:
            merged.append(dict(p))
    prims = merged
    if len(prims) < 2:
        return [(float(x), float(y), None) for x, y in ap] if len(ap) >= 3 else [(float(x), float(y), None) for x, y in pts[::max(1, N // 12)]]

    def meet(A, B, near):
        """Intersection of the two supports closest to the point `near` (None if far or parallel)."""
        cands = []
        if A['kind'] == 'line' and B['kind'] == 'line':
            den = A['d'][0] * B['d'][1] - A['d'][1] * B['d'][0]
            if abs(den) > 0.05:
                t = ((B['c'][0] - A['c'][0]) * B['d'][1] - (B['c'][1] - A['c'][1]) * B['d'][0]) / den
                cands.append(A['c'] + t * A['d'])
        elif A['kind'] == 'arc' and B['kind'] == 'arc':
            dv = B['c'] - A['c']; dd = np.hypot(*dv)
            if 1e-6 < dd < A['R'] + B['R'] and dd > abs(A['R'] - B['R']):
                a = (A['R'] ** 2 - B['R'] ** 2 + dd * dd) / (2 * dd); h = np.sqrt(max(A['R'] ** 2 - a * a, 0))
                m = A['c'] + a * dv / dd; n = np.array([-dv[1], dv[0]]) / dd
                cands += [m + h * n, m - h * n]
        else:
            Ln, Ar = (A, B) if A['kind'] == 'line' else (B, A)
            f = Ln['c'] - Ar['c']; bq = f @ Ln['d']; disc = bq * bq - (f @ f - Ar['R'] ** 2)
            if disc >= 0:
                cands += [Ln['c'] + (-bq + sg * np.sqrt(disc)) * Ln['d'] for sg in (1, -1)]
        cands = [c for c in cands if np.hypot(*(c - near)) <= 4.0]
        return min(cands, key=lambda c: np.hypot(*(c - near))) if cands else None

    verts = []
    for i, p in enumerate(prims):                               # vertex at the start of each piece
        prev = prims[i - 1]
        near = P2[p['s']]
        v = meet(prev, p, near)
        verts.append(v if v is not None else near)
    out = []
    for i, p in enumerate(prims):
        a, b = verts[i], verts[(i + 1) % len(prims)]
        apex = None
        if p['kind'] == 'arc':
            midpt = P2[(p['s'] + p['e']) // 2]
            u = midpt - p['c']; u /= (np.hypot(*u) + 1e-9)
            apex = p['c'] + p['R'] * u
            apex = (float(apex[0]), float(apex[1]))
        out.append((float(a[0]), float(a[1]), apex))
    return out


def _arc(p, apex, q):
    """Circle through three points: centre, radius, start angle and signed sweep from p to q via apex."""
    (x0, y0), (ax, ay), (x1, y1) = p, apex, q
    d = 2 * (x0 * (ay - y1) + ax * (y1 - y0) + x1 * (y0 - ay))
    if abs(d) < 1e-9:
        return None
    ux = ((x0 ** 2 + y0 ** 2) * (ay - y1) + (ax ** 2 + ay ** 2) * (y1 - y0) + (x1 ** 2 + y1 ** 2) * (y0 - ay)) / d
    uy = ((x0 ** 2 + y0 ** 2) * (x1 - ax) + (ax ** 2 + ay ** 2) * (x0 - x1) + (x1 ** 2 + y1 ** 2) * (ax - x0)) / d
    a0, am, a1 = [np.arctan2(y - uy, x - ux) for x, y in ((x0, y0), (ax, ay), (x1, y1))]
    two_pi = 2 * np.pi
    ccw = ((am - a0) % two_pi) < ((a1 - a0) % two_pi)
    sweep = (a1 - a0) % two_pi if ccw else -((a0 - a1) % two_pi)
    return ux, uy, float(np.hypot(x0 - ux, y0 - uy)), a0, sweep


def bulge(p, q, apex):
    """DXF bulge (tan of a quarter of the arc angle) for the arc from p to q through apex.
    Points in drawing coordinates (Y up): positive = counter-clockwise."""
    r = _arc(p, apex, q)
    return 0.0 if r is None else float(np.tan(r[4] / 4))


def polygon_points(verts, step=4.0):
    """Sample a line/arc outline into plain points (for drawing and for areas)."""
    pts = []
    n = len(verts)
    for i in range(n):
        x0, y0, apex = verts[i]; x1, y1, _ = verts[(i + 1) % n]
        pts.append((x0, y0))
        r = _arc((x0, y0), apex, (x1, y1)) if apex is not None else None
        if r is None: continue
        ux, uy, R, a0, sweep = r
        k = max(2, int(abs(sweep) * R / step))
        for t in np.linspace(0, 1, k + 1)[1:-1]:
            pts.append((ux + R * np.cos(a0 + sweep * t), uy + R * np.sin(a0 + sweep * t)))
    return pts


# ----------------------------------------------------------------- 8. OCR and verification
# Reads room names and written areas ("S: 10.30") with Tesseract, puts each label in its
# room and compares the written area with the calculated one (traffic light).
ROOM_WORDS = ['DORMITORIO', 'COCINA', 'COMEDOR', 'ESTAR', 'SALON', 'ASEO', 'BAÑO', 'BANO', 'WC', 'W.C.',
              'RECIBO', 'RECIBIDOR', 'HALL', 'VESTIBULO', 'DESPENSA', 'TERRAZA', 'LAVADERO', 'PASO',
              'DISTRIBUIDOR', 'PASILLO', 'ESCALERA', 'GARAJE', 'TRASTERO', 'LOCAL', 'ESTUDIO', 'DORM',
              'GALERIA', 'BALCON', 'ARMARIO', 'TENDEDERO', 'COMEDOR-ESTAR', 'COCINA-COMEDOR']


def text_image(img, bw):
    """Keep only small marks (letters and digits): remove long lines, walls and big shapes."""
    L = max(15, 4 * P_wall())
    h = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1)))
    v = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, L)))
    thick = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (P_wall(),) * 2))
    t = bw.copy(); t[(h > 0) | (v > 0) | (thick > 0)] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(t)
    big = 0.025 * max(img.shape[:2])
    out = np.zeros_like(t); hs = []
    for i in range(1, n):
        x, y, w, hh, a = st[i]
        if 3 <= max(w, hh) <= big and a >= 6:
            out[lab == i] = 255; hs.append(max(w, hh))
    return out, (np.median(hs) if hs else 10)


def P_wall():
    return int(P['wall_min'])


def tesseract_lines(gray):
    """Run Tesseract (sparse text) and return lines: text, confidence, box (x0,y0,x1,y1)."""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'i.png'); cv2.imwrite(p, gray)
        r = subprocess.run(['tesseract', p, '-', '--psm', '11', '-l', 'eng', 'tsv'], capture_output=True, text=True)
    rows = list(csv.DictReader(io.StringIO(r.stdout), delimiter='\t', quoting=csv.QUOTE_NONE))
    lines = {}
    for w in rows:
        t = (w.get('text') or '').strip()
        if not t or float(w['conf']) < 0: continue
        k = (w['block_num'], w['par_num'], w['line_num'])
        x, y, ww, hh = int(w['left']), int(w['top']), int(w['width']), int(w['height'])
        L = lines.setdefault(k, dict(words=[], conf=[], box=[x, y, x + ww, y + hh]))
        L['words'].append(t); L['conf'].append(float(w['conf']))
        b = L['box']; L['box'] = [min(b[0], x), min(b[1], y), max(b[2], x + ww), max(b[3], y + hh)]
    return [dict(text=' '.join(L['words']), conf=float(np.mean(L['conf'])), box=L['box']) for L in lines.values()]


def read_labels(img, bw, box=None):
    """Read room names and written areas. The text can be horizontal or rotated 90°,
    so the image is read in three orientations at one zoom first; only the
    orientations where room texts appear are read again at two more zooms."""
    timg, ch = text_image(img, bw)
    if box is not None:                                     # only the building area
        x0, y0, x1, y1 = [int(c) for c in box]
        mask = np.zeros_like(timg); mask[max(0, y0 - 20):y1 + 20, max(0, x0 - 20):x1 + 20] = 255
        timg = cv2.bitwise_and(timg, mask)
    gray = 255 - timg
    H, W = gray.shape
    base = 30 / max(ch, 1)                                  # zoom so letters are ~30 px high
    cap = (10e6 / (H * W)) ** 0.5                           # keep each image under ~10 megapixels
    rots = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}

    def run(deg, k):
        f = float(np.clip(base * k, 1, min(4, cap)))
        g = cv2.resize(gray if rots[deg] is None else cv2.rotate(gray, rots[deg]), None, fx=f, fy=f,
                       interpolation=cv2.INTER_CUBIC)
        res = []
        for L in join_s(tesseract_lines(g)):
            x0, y0, x1, y1 = [c / f for c in L['box']]
            if deg == 90:
                pts = [(y0, H - x0), (y1, H - x1)]
            elif deg == 270:
                pts = [(W - y0, x0), (W - y1, x1)]
            else:
                pts = [(x0, y0), (x1, y1)]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            res.append(dict(text=L['text'], conf=L['conf'], box=(min(xs), min(ys), max(xs), max(ys)), rot=deg))
        return res

    found, hits = [], {}
    for deg in rots:
        r = run(deg, 1.0); found += r
        lab, ar = parse(r)
        hits[deg] = len(lab) + len(ar)
    best = max(hits.values())
    for deg in [d for d in rots if hits[d] and hits[d] >= 0.5 * best]:
        for k in (0.65, 0.8):
            found += run(deg, k)
    return parse(found)


def join_s(lines):
    """A lone 'S' / 'S:' followed, on the same text row, by a number belongs to it."""
    out = []
    used = set()
    for i, L in enumerate(lines):
        if i in used: continue
        t = L['text'].strip()
        if re.fullmatch(r'S\s*[:=;.]?', t, re.I):
            h = L['box'][3] - L['box'][1]
            best = None
            for j, M in enumerate(lines):
                if j == i or j in used or not re.search(r'\d', M['text']): continue
                dx = M['box'][0] - L['box'][2]
                dy = abs((M['box'][1] + M['box'][3]) / 2 - (L['box'][1] + L['box'][3]) / 2)
                if -h <= dx <= 4 * h and dy <= 0.6 * h and (best is None or dx < best[0]):
                    best = (dx, j)
            if best:
                M = lines[best[1]]; used.add(best[1])
                b = [min(L['box'][0], M['box'][0]), min(L['box'][1], M['box'][1]),
                     max(L['box'][2], M['box'][2]), max(L['box'][3], M['box'][3])]
                out.append(dict(text='S ' + M['text'], conf=min(L['conf'], M['conf']), box=b)); continue
        out.append(L)
    return out


def match_name(text):
    """Find room words in an OCR line, tolerating misread letters."""
    up = text.upper()
    parts = [p for tok in re.split(r'[\s:;,]+', up) for p in tok.strip('.!|[]()').split('-')]
    parts += [re.sub(r'[^A-ZÑ]', '', up)]                    # the whole line without spaces
    best = {}
    for part in parts:
        if len(part) < 4: continue
        for wd in ROOM_WORDS:
            if '-' in wd or len(wd) < 4: continue
            if len(part) > len(wd) + 3:                     # long joined line: look for the word inside it
                r = max(difflib.SequenceMatcher(None, part[i:i + len(wd)], wd).ratio()
                        for i in range(len(part) - len(wd) + 1))
            else:
                r = difflib.SequenceMatcher(None, part, wd).ratio()
            need = 0.75 if len(wd) >= 7 else 0.8
            if r >= need and r > best.get(wd, 0):
                best[wd] = r
    if 'COCINA' in best and 'COMEDOR' in best: return 'COCINA-COMEDOR'
    if 'COMEDOR' in best and 'ESTAR' in best: return 'COMEDOR-ESTAR'
    if not best: return None
    # among overlapping candidates (RECIBO / RECIBIDOR), keep the best match
    name = max(best, key=lambda w: (best[w], -abs(len(w) - len(re.sub(r'[^A-Z]', '', up)))))
    return {'BANO': 'BAÑO'}.get(name, name)


AREA = re.compile(r"""^\s*S\s*[:=;.,]?\s*(\d{1,2})\s*[.,'’°`"]?\s*(\d{2})\b""", re.I)


def parse(found):
    labels, areas = [], []
    for t in found:
        n = match_name(t['text']) if t['conf'] >= 35 else None
        if n: labels.append(dict(name=n, box=t['box'], conf=t['conf'], rot=t['rot'], raw=t['text']))
        txt = re.sub(r'(?<=\d)[Oo]|[Oo](?=\d)', '0', t['text'])
        m = AREA.search(txt)
        if m and t['conf'] >= 20:
            a = float(m.group(1) + '.' + m.group(2))
            if 0.5 <= a <= 200:
                areas.append(dict(m2=a, box=t['box'], conf=t['conf'], rot=t['rot'], raw=t['text']))
    return dedupe(labels), dedupe(areas)


def dedupe(items):
    """The same text read at several zooms: keep the most confident reading."""
    out = []
    for it in sorted(items, key=lambda t: -t['conf']):
        b = it['box']; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if any(o['box'][0] - 5 <= cx <= o['box'][2] + 5 and o['box'][1] - 5 <= cy <= o['box'][3] + 5 for o in out):
            continue
        out.append(it)
    return out



def verify_rooms(rms, labels, areas, ppm):
    """Give each room its OCR name and written area, and a status:
    OK (within 5 %), CHECK (5-15 %), WRONG (>15 %), MERGED (two labels in one room),
    NAMED (name but no area read) or UNVERIFIED (no text found)."""
    def room_of(item):
        b = item['box']; c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        best = None
        for i, r in enumerate(rms):
            d = cv2.pointPolygonTest(np.array(r['poly'], np.int32), c, True)   # >0 inside
            if best is None or d > best[0]:
                best = (d, i)
        return best[1] if best and best[0] >= -0.3 * ppm else None
    for r in rms:
        r.update(names=[], written=[])
    lost = []
    for l in labels:
        i = room_of(l)
        (rms[i]['names'].append(l['name']) if i is not None else lost.append(l['name']))
    for a in areas:
        i = room_of(a)
        (rms[i]['written'].append(a['m2']) if i is not None else lost.append(f"S {a['m2']:.2f}"))
    for r in rms:
        r['name'] = ' / '.join(r['names']) if r['names'] else ''
        if len(r['names']) > 1 or len(set(r['written'])) > 1:
            r['status'], r['error'] = 'MERGED', None
        elif r['written']:
            w = r['written'][0]; r['error'] = (r['m2'] - w) / w
            r['status'] = 'OK' if abs(r['error']) <= 0.05 else 'CHECK' if abs(r['error']) <= 0.15 else 'WRONG'
        else:
            r['status'], r['error'] = ('NAMED' if r['names'] else 'UNVERIFIED'), None
    return lost


LAYER_OF = {'DOOR': 'DOORS', 'WINDOW': 'WINDOWS', 'OPENING': 'OPENINGS'}
TYPE_BGR = {'DOOR': (40, 170, 40), 'WINDOW': (220, 120, 20), 'OPENING': (0, 200, 255)}
STATUS_BGR = {'OK': (90, 200, 90), 'CHECK': (40, 180, 240), 'WRONG': (70, 70, 230),
              'MERGED': (200, 90, 200), 'NAMED': (200, 200, 200), 'UNVERIFIED': (230, 230, 230)}
STATUS_ACI = {'OK': 3, 'CHECK': 2, 'WRONG': 1, 'MERGED': 6, 'NAMED': 8, 'UNVERIFIED': 9}


def tesseract_available():
    try:
        return subprocess.run(['tesseract', '--version'], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


def add_legend(img, ocr_used):
    """Strip under the check image explaining the colours."""
    W = img.shape[1]; h = max(60, W // 18)
    strip = np.full((h, W, 3), 255, np.uint8)
    items = [('OK <5%', 'OK'), ('CHECK 5-15%', 'CHECK'), ('WRONG >15%', 'WRONG'),
             ('2 labels', 'MERGED'), ('no area read', 'NAMED')] if ocr_used else [('rooms (no OCR)', 'UNVERIFIED')]
    fs = h / 90; x = 10
    for label, st in items:
        cv2.rectangle(strip, (x, h // 4), (x + h // 2, 3 * h // 4), STATUS_BGR[st], -1)
        cv2.rectangle(strip, (x, h // 4), (x + h // 2, 3 * h // 4), (0, 0, 0), 1)
        cv2.putText(strip, label, (x + h // 2 + 6, 3 * h // 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1)
        x += h // 2 + 12 + int(cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0]) + 14
    note = 'numbers: calculated / written on plan (m2)'
    cv2.putText(strip, note, (10, h - 4), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, (60, 60, 60), 1)
    lines = np.full((h, W, 3), 255, np.uint8); x = 10      # second row: what the line colours mean
    for label, col in [('walls', (40, 40, 220)), ('doors', TYPE_BGR['DOOR']), ('windows', TYPE_BGR['WINDOW']),
                       ('plain openings', TYPE_BGR['OPENING'])]:
        cv2.line(lines, (x, h // 2), (x + h // 2, h // 2), col, max(3, h // 10))
        cv2.putText(lines, label, (x + h // 2 + 6, 3 * h // 5), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1)
        x += h // 2 + 12 + int(cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0]) + 14
    return np.vstack([img, lines, strip])


# ----------------------------------------------------------------- 10. one object per wall (IDs, records, trust)
TRUST_BGR = {'HIGH': (60, 170, 60), 'MEDIUM': (30, 160, 240), 'LOW': (40, 40, 220)}


def _rect(s, H, W):
    """Pixel box (x0, y0, x1, y1) of a straight wall or opening, clipped to the image."""
    if s['o'] == 'H':
        x0, x1, y0, y1 = s['a'], s['b'], s['c'] - s['g'] / 2, s['c'] + s['g'] / 2
    else:
        x0, x1, y0, y1 = s['c'] - s['g'] / 2, s['c'] + s['g'] / 2, s['a'], s['b']
    return (max(0, int(round(x0))), max(0, int(round(y0))), min(W, int(round(x1)) + 1), min(H, int(round(y1)) + 1))


def _overlap(b1, b2):
    return b1[0] < b2[2] and b2[0] < b1[2] and b1[1] < b2[3] and b2[1] < b1[3]


def trust_of(ai_probability, rule_agreement, connected_ends, length_m):
    """Trust score v0 (0-1) for one wall, from simple signals (no learning yet):
    how sure the AI is, whether the rule agrees, whether both ends meet another wall or an
    opening (a wall connected to nothing is suspicious), and length (tiny pieces are suspicious)."""
    ends = connected_ends / 2
    size = min(1.0, length_m / 0.5)
    if ai_probability is None:
        t = 0.7 * ends + 0.3 * size
    else:
        t = 0.45 * ai_probability + 0.15 * rule_agreement + 0.3 * ends + 0.1 * size
    t = round(float(t), 3)
    return t, ('HIGH' if t >= 0.7 else 'MEDIUM' if t >= 0.45 else 'LOW')


def wall_records(cleaned, curved, ops, gops, closure, rule_open, ai, ai_p, ppm, shape, name, M):
    """One record per wall piece: straight pieces from the rectangle pipeline, curved pieces as they are.
    Returns (records, label image with wall number + 1 on each wall pixel, mask of openings)."""
    from ifc_export import guid
    H, W = shape
    label = np.zeros(shape, np.int32)
    boxes = [_rect(s, H, W) for s in cleaned]
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        label[y0:y1, x0:x1] = i + 1
    nc, clab = cv2.connectedComponents((curved > 0).astype(np.uint8)) if curved.any() else (1, None)
    for j in range(1, nc):
        label[(clab == j) & (label == 0)] = len(cleaned) + j
    openings_px = closure.copy()
    for h in ops:
        draw(openings_px, h, 255)
    for o in gops:
        cv2.line(openings_px, tuple(np.round(o['p']).astype(int)), tuple(np.round(o['q']).astype(int)), 255, max(3, int(o['g'])))
    # outside = free space reachable from the edge of the image
    solid = ((label > 0) | (openings_px > 0)).astype(np.uint8) * 255
    _, flab = cv2.connectedComponents(cv2.bitwise_not(solid), connectivity=4)
    edge = set(np.unique(np.concatenate([flab[0], flab[-1], flab[:, 0], flab[:, -1]]))) - {0}
    outside = np.isin(flab, list(edge)) & (solid == 0)

    def stats(sel):
        rule = float((rule_open[sel] > 0).mean()) if sel.any() else 0.0
        if ai is None:
            return round(rule, 3), None, None, 'rule'
        a_share = float((ai[sel] > 0).mean()) if sel.any() else 0.0
        prob = round(float(ai_p[sel].mean()) / 255, 3) if sel.any() else 0.0
        src = 'both' if rule >= 0.5 and a_share >= 0.5 else 'ai' if a_share >= 0.5 else 'rule' if rule >= 0.5 else 'neither'
        return round(min(rule, a_share) if src == 'both' else rule, 3), prob, a_share, src

    recs = []
    for i, s in enumerate(cleaned):
        x0, y0, x1, y1 = boxes[i]
        sel = np.zeros(shape, bool); sel[y0:y1, x0:x1] = True
        agree, prob, _, src = stats(sel)
        connected = 0
        for end in ('a', 'b'):
            e = s[end]; sg = -1 if end == 'a' else 1
            lo, hi = sorted((e - 2 * sg, e + 4 * sg))
            if s['o'] == 'H':
                eb = (int(lo), int(s['c'] - s['g'] / 2), int(hi) + 1, int(s['c'] + s['g'] / 2) + 1)
            else:
                eb = (int(s['c'] - s['g'] / 2), int(lo), int(s['c'] + s['g'] / 2) + 1, int(hi) + 1)
            eb = (max(0, eb[0]), max(0, eb[1]), min(W, eb[2]), min(H, eb[3]))
            hit = any(k != i and _overlap(eb, boxes[k]) for k in range(len(boxes)))
            if not hit and eb[2] > eb[0] and eb[3] > eb[1]:
                reg = label[eb[1]:eb[3], eb[0]:eb[2]]
                hit = bool(((reg > len(cleaned))).any() or (openings_px[eb[1]:eb[3], eb[0]:eb[2]] > 0).any())
            connected += hit
        L = (s['b'] - s['a']) / ppm
        p, q = ((s['a'], s['c']), (s['b'], s['c'])) if s['o'] == 'H' else ((s['c'], s['a']), (s['c'], s['b']))
        X0, Y0, X1, Y1 = max(0, x0 - 4), max(0, y0 - 4), min(W, x1 + 4), min(H, y1 + 4)
        t, cls = trust_of(prob, agree, connected, L)
        P0, Q0 = M(*p), M(*q)
        recs.append(dict(id=f'WALL-{len(recs) + 1:03d}', kind='straight', p=P0, q=Q0, thickness=round(s['g'] / ppm, 3),
                         length_m=round(L, 3), source=src, ai_probability=prob, rule_agreement=agree,
                         connected_ends=connected, free_ends=2 - connected, is_external=bool(outside[Y0:Y1, X0:X1].any()),
                         trust=t, trust_class=cls, px=(x0, y0, x1, y1),
                         guid=guid(name, 'wall', [round(v, 2) for v in P0 + Q0])))
    for j in range(1, nc):
        piece = clab == j
        if piece.sum() < 4: continue
        agree, prob, _, src = stats(piece)
        ring = cv2.dilate(piece.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        others = set(np.unique(label[ring & ~piece])) - {0, len(cleaned) + j}
        touches_opening = bool((openings_px[ring & ~piece] > 0).any())
        connected = min(2, len(others) + touches_opening)
        cnt, _ = cv2.findContours(piece.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = cv2.approxPolyDP(max(cnt, key=cv2.contourArea), 1.0, True)[:, 0, :]
        if len(c) < 3: continue
        dt = cv2.distanceTransform(piece.astype(np.uint8), cv2.DIST_L2, 3)
        thick = max(1.0, 2 * float(np.median(dt[dt >= max(1.0, 0.8 * dt.max())])))
        L = piece.sum() / thick / ppm
        ys, xs = np.nonzero(piece)
        X0, Y0, X1, Y1 = max(0, xs.min() - 4), max(0, ys.min() - 4), min(W, xs.max() + 5), min(H, ys.max() + 5)
        t, cls = trust_of(prob, agree, connected, L)
        outline = [M(float(x), float(y)) for x, y in c]
        recs.append(dict(id=f'WALL-{len(recs) + 1:03d}', kind='curved', outline=outline, thickness=round(thick / ppm, 3),
                         length_m=round(L, 3), source=src, ai_probability=prob, rule_agreement=agree,
                         connected_ends=connected, free_ends=2 - connected,
                         is_external=bool((outside[Y0:Y1, X0:X1] & ring[Y0:Y1, X0:X1]).any()),
                         trust=t, trust_class=cls, piece=j,
                         guid=guid(name, 'wall', 'curved', [round(v, 2) for v in outline[0]], len(outline))))
    return recs, (label, clab, len(cleaned)), openings_px


def opening_records(ops, gops, label_info, walls, ppm, name, M):
    """Doors, windows and plain openings with IDs, and the walls on each side ("Between")."""
    from ifc_export import guid
    label, clab, n_straight = label_info
    H, W = label.shape
    wall_of = {}                                                # label value -> wall id
    k = 0
    for w in walls:
        if w['kind'] == 'straight':
            k += 1; wall_of[k] = w['id']
        else:
            wall_of[n_straight + w['piece']] = w['id']

    def near(pt, direction, g):
        ids = set()
        for d in (2, 4, 6):
            x, y = pt[0] + direction[0] * d, pt[1] + direction[1] * d
            r = int(max(2, g / 2))
            x0, y0 = max(0, int(x) - r), max(0, int(y) - r)
            ids |= {wall_of.get(int(v)) for v in np.unique(label[y0:int(y) + r + 1, x0:int(x) + r + 1]) if v}
        return {i for i in ids if i}

    out, count = [], {'DOOR': 0, 'WINDOW': 0, 'OPENING': 0}
    items = []
    for h in ops:
        p, q = ((h['a'], h['c']), (h['b'], h['c'])) if h['o'] == 'H' else ((h['c'], h['a']), (h['c'], h['b']))
        items.append((h['type'], np.array(p, float), np.array(q, float), h['g'], h.get('facade', False), None))
    for o in gops:
        p = np.array(o['path'][0] if 'path' in o else o['p'], float); q = np.array(o['path'][-1] if 'path' in o else o['q'], float)
        items.append((o['type'], p, q, o['g'], o.get('facade', False), o.get('path')))
    for typ, p, q, g, facade, *path in items:
        v = q - p; L = float(np.hypot(*v))
        if L < 1: continue
        u = v / L
        between = sorted(near(p, -u, g) | near(q, u, g))
        count[typ] += 1
        P0, Q0 = M(*p), M(*q)
        out.append(dict(id=f'{typ}-{count[typ]:02d}', type=typ, p=P0, q=Q0, thickness=round(max(g, 3) / ppm, 3),
                        width_m=round(L / ppm, 3), facade=bool(facade), between=' '.join(between) or None,
                        path=[M(float(x), float(y)) for x, y in path[0]] if path and path[0] is not None and len(path[0]) > 2 else None,
                        guid=guid(name, typ, [round(c, 2) for c in P0 + Q0])))
    return out


def trust_image(img, walls, label_info):
    """Grey plan with every wall coloured by its trust: green HIGH, orange MEDIUM, red LOW, and its number."""
    label, clab, n_straight = label_info
    g = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    g = cv2.addWeighted(g, 0.5, np.full_like(g, 255), 0.5, 0)
    lay = g.copy()
    for w in walls:
        col = TRUST_BGR[w['trust_class']]
        if w['kind'] == 'straight':
            x0, y0, x1, y1 = w['px']; lay[y0:y1, x0:x1] = col
        else:
            lay[clab == w['piece']] = col
    out = cv2.addWeighted(lay, 0.8, g, 0.2, 0)
    fs = max(0.35, min(img.shape[:2]) / 2500)
    for w in walls:
        if w['kind'] == 'straight':
            x0, y0, x1, y1 = w['px']; c = ((x0 + x1) // 2, (y0 + y1) // 2)
        else:
            ys, xs = np.nonzero(clab == w['piece']); c = (int(xs.mean()), int(ys.mean()))
        cv2.putText(out, w['id'][5:], (c[0] + 3, c[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    Wd = out.shape[1]; h = max(50, Wd // 22)
    strip = np.full((h, Wd, 3), 255, np.uint8); x = 10; f2 = h / 80
    n = {k: sum(w['trust_class'] == k for w in walls) for k in TRUST_BGR}
    for k, label_ in [('HIGH', 'reliable'), ('MEDIUM', 'check'), ('LOW', 'probably wrong')]:
        cv2.rectangle(strip, (x, h // 4), (x + h // 2, 3 * h // 4), TRUST_BGR[k], -1)
        txt = f'{label_} ({n[k]})'
        cv2.putText(strip, txt, (x + h // 2 + 6, 3 * h // 5), cv2.FONT_HERSHEY_SIMPLEX, f2, (0, 0, 0), 1, cv2.LINE_AA)
        x += h // 2 + 20 + cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, f2, 1)[0][0]
    cv2.putText(strip, 'wall trust v0 (numbers = wall IDs)', (x + 10, 3 * h // 5), cv2.FONT_HERSHEY_SIMPLEX, f2 * 0.8, (90, 90, 90), 1, cv2.LINE_AA)
    return np.vstack([out, strip])


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('image'); ap.add_argument('--width', type=float,
                    help='outer width of the building in metres (sets the scale)')
    ap.add_argument('--ppm', type=float, help='pixels per metre, instead of --width (e.g. from dpi and drawing scale)')
    ap.add_argument('--output', default='result')
    ap.add_argument('--no-ocr', action='store_true', help='skip reading the texts of the plan')
    ap.add_argument('--table', action='store_true', help='also write a CSV table with one row per room')
    ap.add_argument('--walls-mask', help='wall mask drawn by the AI model (white = wall, same size as the image)')
    ap.add_argument('--walls', choices=['rule', 'ai', 'both'], help='where the walls come from: the thickness rule, '
                    'the AI mask, or both together (default: ai if --walls-mask is given, otherwise rule)')
    ap.add_argument('--ifc', action='store_true', help='also write an IFC4 file (one storey; heights assumed)')
    ap.add_argument('--name', help='name of the drawing, used in the IFC and for stable element IDs')
    ap.add_argument('--storey', default='Level 0', help='storey name in the IFC')
    ap.add_argument('--storey-height', type=float, default=2.8, help='assumed storey height in metres (IFC only)')
    a = ap.parse_args()
    a.name = a.name or os.path.splitext(os.path.basename(a.image))[0]
    a.walls = a.walls or ('ai' if a.walls_mask else 'rule')
    if a.walls != 'rule' and not a.walls_mask:
        raise SystemExit('--walls ai or both needs --walls-mask (the wall mask drawn by the AI model).')
    if not a.width and not a.ppm:
        raise SystemExit('Give either --width (metres) or --ppm (pixels per metre).')

    img, angle = load_image(a.image), 0.0
    if img is None:
        raise SystemExit(f'Could not open the image {a.image}.')
    ai = ai_p = None
    if a.walls_mask:
        ai = cv2.imread(a.walls_mask, cv2.IMREAD_GRAYSCALE)
        if ai is None:
            raise SystemExit(f'Could not open the wall mask {a.walls_mask}.')
        if ai.shape != img.shape[:2]:
            ai = cv2.resize(ai, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        ai_p = ai.copy()                    # grey = probability (0-255) when the notebook saves it so
        ai = (ai > 127).astype(np.uint8) * 255
        if not ai.any():
            raise SystemExit('The AI wall mask is empty: the model found no walls in this image.')
    if a.walls == 'ai':
        T, f = set_params(mask_thickness(ai))   # wall thickness from the AI mask, not from the ink
    else:
        T, f = auto_params(img)
    for _ in range(3):                      # the rotation is refined over several passes
        if a.walls == 'ai':
            img, ai, g = deskew(img, ai)
            if abs(g) > 0:
                h_, w_ = img.shape[:2]
                ai_p = cv2.warpAffine(ai_p, cv2.getRotationMatrix2D((w_ / 2, h_ / 2), g, 1.0), (w_, h_), borderValue=0)
        else:
            img, g = deskew(img)
            if ai is not None and abs(g) > 0:
                h_, w_ = img.shape[:2]
                R = cv2.getRotationMatrix2D((w_ / 2, h_ / 2), g, 1.0)
                ai = (cv2.warpAffine(ai, R, (w_, h_), borderValue=0) > 127).astype(np.uint8) * 255
                ai_p = cv2.warpAffine(ai_p, R, (w_, h_), borderValue=0)
        angle += g
        if abs(g) < 0.05: break
    H, W = img.shape[:2]
    bw = clean(img)
    letters = 0
    if not a.no_ocr and tesseract_available():
        bw_walls, letters = text_mask(img, bw)
    else:
        bw_walls = bw
    rule_open = cv2.morphologyEx(bw_walls, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (P['wall_min'],) * 2))
    if a.walls == 'rule':
        m, box = wall_mask(bw_walls)
    elif a.walls == 'ai':
        m, box = wall_mask(ai)
    else:                                   # both: what either of them calls wall
        m, box = wall_mask(cv2.bitwise_or(rule_open, ai))

    # curved and diagonal walls are set apart; the rest goes through the rectangle pipeline
    curved = split_curved(m, T)
    m_orth = cv2.bitwise_and(m, cv2.bitwise_not(curved))
    raw = to_segments(rectangles(m_orth, True), True) + to_segments(rectangles(m_orth, False), False)

    cleaned = merge([dict(s) for s in raw], P['merge_gap'])
    cleaned = [s for s in cleaned if s['b'] - s['a'] >= P['min_length'] or s['g'] >= P['block_thick']]
    ppm = a.ppm if a.ppm else scale(cleaned, a.width)[0]
    cleaned = extend(cleaned)
    explained = np.zeros((H, W), np.uint8)
    for s in cleaned:
        draw(explained, s, 255)
    left = cv2.bitwise_and(m_orth, cv2.bitwise_not(cv2.dilate(explained, np.ones((5, 5), np.uint8))))
    left = cv2.morphologyEx(left, cv2.MORPH_OPEN, np.ones((P['wall_min'],) * 2, np.uint8))
    nl, labl, stl, _ = cv2.connectedComponentsWithStats(left)
    by_curved = cv2.dilate(curved, np.ones((7, 7), np.uint8)) > 0
    for i in range(1, nl):                                      # big pieces, or small ones stuck to a curved wall
        piece = labl == i
        if stl[i, cv2.CC_STAT_AREA] >= T * T or (by_curved & piece).any():
            curved[cv2.dilate(piece.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 255
    curved = cv2.bitwise_and(curved, m)
    ops = openings(cleaned, bw, ppm, (H, W), extra=curved)

    # openings at the ends of curved walls, and everything that closes rooms besides the straight walls
    walls_all = curved.copy()
    for s in cleaned:
        draw(walls_all, s, 255)
    ends = wall_ends(curved, walls_all, T) if curved.any() else []
    fine = fine_ink(img, bw)                                    # all drawn lines, also the thin grey ones
    thin = cv2.bitwise_and(fine, cv2.bitwise_not(cv2.dilate(walls_all, np.ones((3, 3), np.uint8))))
    thin_fat = cv2.dilate(thin, np.ones((3, 3), np.uint8))
    ops_mask = np.zeros((H, W), np.uint8)
    for h in ops:
        draw(ops_mask, h, 255)
    wins = []
    if ends:                                                    # windows: thin lines joining two wall ends
        seg_ends = _wall_ends_of_segments(cleaned)
        free_seg = [(p, vv, tt) for p, vv, tt in seg_ends
                    if 0 <= int(p[0] + 2 * vv[0]) < W and 0 <= int(p[1] + 2 * vv[1]) < H
                    and not walls_all[int(p[1] + 2 * vv[1]), int(p[0] + 2 * vv[0])]
                    and not ops_mask[int(p[1] + 2 * vv[1]), int(p[0] + 2 * vv[0])]]
        wins = glazing_links(ends + free_seg, ends + seg_ends, fine, walls_all, T, ppm)
    closure = curved.copy()
    for o in wins:                                              # as wide as the wall, so it seals against wall ends
        cv2.polylines(closure, [np.round(np.array(o['path'])).astype(np.int32)], False, 255, int(2 * o['g']) + 2)
    blocked = cv2.bitwise_or(walls_all, closure)
    win_tips = [o['path'][0] for o in wins] + [o['path'][-1] for o in wins]
    free_ends = [e for e in ends if not blocked[int(round(e[0][1])), int(round(e[0][0]))]
                 and not any(np.hypot(*(e[0] - w)) < T for w in win_tips)]            # ends that already have a window
    gops = curved_openings(free_ends, cleaned, blocked, ppm, T) if free_ends else []
    paired = [o['p'] for o in gops] + [o['q'] for o in gops]
    alone = [e for e in free_ends if not any(np.hypot(*(e[0] - w)) < 3 for w in paired)]
    ahead = ahead_openings(alone, blocked, thin, thin_fat, ppm)
    for o in gops + ahead:
        cv2.line(closure, tuple(np.round(o['p']).astype(int)), tuple(np.round(o['q']).astype(int)), 255, max(3, int(o['g'])))
    ops = classify(ops, cleaned, bw, (H, W), extra=closure)
    if gops:
        allc = closure.copy()
        for s in cleaned + ops:
            draw(allc, s, 255)
        _, labx = cv2.connectedComponents(cv2.bitwise_not(allc), connectivity=4)
        ext = {labx[0, 0], labx[0, -1], labx[-1, 0], labx[-1, -1]}
        gops = classify_generic(gops, bw, lambda pt: labx[min(max(int(pt[1]), 0), H - 1), min(max(int(pt[0]), 0), W - 1)] in ext)
    # a door is only called a door when its swing is drawn; otherwise it is just an opening
    for h in ops:
        if h['type'] == 'DOOR':
            pq = ((h['a'], h['c']), (h['b'], h['c'])) if h['o'] == 'H' else ((h['c'], h['a']), (h['c'], h['b']))
            if not door_swing(pq[0], pq[1], h['g'], thin_fat): h['type'] = 'OPENING'
    for o in gops:
        if o['type'] == 'DOOR' and not door_swing(o['p'], o['q'], o['g'], thin_fat): o['type'] = 'OPENING'
    gops = gops + ahead + wins
    rms = rooms(cleaned, ops, (H, W), ppm, box, extra=closure)

    # --- read room names and written areas, and check each room
    ocr_used = not a.no_ocr and tesseract_available()
    labels, areas = read_labels(img, bw, box) if ocr_used else ([], [])
    lost = verify_rooms(rms, labels, areas, ppm)

    # --- one object per wall, with an ID and a record (for the IFC, the review and the trust score)
    def M(x, y): return (x / ppm, (H - y) / ppm)
    walls_rec, label, openings_px = wall_records(cleaned, curved, ops, gops, closure, rule_open, ai, ai_p, ppm, (H, W), a.name, M)
    door_rec = opening_records(ops, gops, label, walls_rec, ppm, a.name, M)

    # --- DXF in metres, Y up
    d = DXF()
    d.layer('WALLS', 7); d.layer('WALL_AXES', -8); d.layer('DOORS', 3); d.layer('WINDOWS', 5); d.layer('OPENINGS', 30)
    d.layer('ROOMS', 2); d.layer('TEXT', 1)
    d.layer('WALL_PIECES', -3); d.layer('WALL_IDS', -2)       # one object per wall, with its ID (switched off)
    for w in walls_rec:
        pts = w['outline'] if w['kind'] == 'curved' else None
        if pts is None:
            (x0, y0), (x1, y1) = w['p'], w['q']; L = max(np.hypot(x1 - x0, y1 - y0), 1e-9)
            nx, ny = -(y1 - y0) / L * w['thickness'] / 2, (x1 - x0) / L * w['thickness'] / 2
            pts = [(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)]
        d.polyline('WALL_PIECES', pts)
        cx, cy = float(np.mean([p_[0] for p_ in pts])), float(np.mean([p_[1] for p_ in pts]))
        d.text('WALL_IDS', (cx, cy), 0.12, w['id'])
    def dxf_verts(verts):                                       # image vertices -> metres, with arc bulges
        out = []
        for i, (x, y, apex) in enumerate(verts):
            nx, ny, _ = verts[(i + 1) % len(verts)]
            out.append(M(x, y) + ((bulge(M(x, y), M(nx, ny), M(*apex)),) if apex is not None else ()))
        return out
    outlines = wall_outline(cleaned, (H, W), ppm, curved)
    for c in outlines:
        d.polyline('WALLS', dxf_verts(c))
    for s in cleaned:
        p, q = ((s['a'], s['c']), (s['b'], s['c'])) if s['o'] == 'H' else ((s['c'], s['a']), (s['c'], s['b']))
        d.line('WALL_AXES', M(*p), M(*q))
    for h in ops:
        p, q = ((h['a'], h['c']), (h['b'], h['c'])) if h['o'] == 'H' else ((h['c'], h['a']), (h['c'], h['b']))
        d.line(LAYER_OF[h['type']], M(*p), M(*q))
    for o in gops:
        if 'path' in o:                                         # window that follows the wall line (may be curved)
            fp = fit_path(o['path']) + [(o['path'][-1][0], o['path'][-1][1], None)]
            d.polyline('WINDOWS', dxf_verts(fp)[:-1] + [M(fp[-1][0], fp[-1][1])], closed=False)
        else:
            d.line(LAYER_OF[o['type']], M(*o['p']), M(*o['q']))
    for r in rms:
        col = STATUS_ACI[r['status']]
        d.polyline('ROOMS', dxf_verts(r['verts']), color=col)
        cx, cy = M(*r['centre'])
        if r['name']:
            d.text('TEXT', (cx - 0.6, cy + 0.25), 0.16, r['name'], color=col)
        d.text('TEXT', (cx - 0.6, cy), 0.18, f"{r['m2']:.2f} m2", color=col)
        if r['written']:
            d.text('TEXT', (cx - 0.6, cy - 0.25), 0.14, f"plan: {r['written'][0]:.2f} m2 ({r['status']})", color=col)
    d.save(a.output + '.dxf')

    # --- check image
    over = img.copy()
    lay = over.copy()
    for r in rms:
        cv2.fillPoly(lay, [np.array(r['poly'], np.int32)], STATUS_BGR[r['status']])
    over = cv2.addWeighted(lay, 0.45, over, 0.55, 0)
    for s in cleaned:
        draw(over, s, (40, 40, 220))
    over[curved > 0] = (40, 40, 220)
    thin_w = max(2, int(0.15 * T))                              # plain openings are drawn thin
    for h in ops:
        if h['type'] == 'OPENING':
            pq = ((h['a'], h['c']), (h['b'], h['c'])) if h['o'] == 'H' else ((h['c'], h['a']), (h['c'], h['b']))
            cv2.line(over, tuple(map(int, pq[0])), tuple(map(int, pq[1])), TYPE_BGR['OPENING'], thin_w)
        else:
            draw(over, h, TYPE_BGR[h['type']])
    for o in gops:
        col = TYPE_BGR[o['type']]
        wd = thin_w if o['type'] == 'OPENING' else max(3, int(o['g']))
        if 'path' in o:
            cv2.polylines(over, [np.round(np.array(o['path'])).astype(np.int32)], False, col, wd)
        else:
            cv2.line(over, tuple(np.round(o['p']).astype(int)), tuple(np.round(o['q']).astype(int)), col, wd)
    fs = max(0.4, 0.9 * f)
    for r in rms:
        cx, cy = map(int, r['centre'])
        txt = f"{r['m2']:.2f}" + (f" / {r['written'][0]:.2f}" if r['written'] else '')
        cv2.putText(over, txt, (cx - int(40 * fs), cy), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), max(1, int(2 * fs)))
    over = add_legend(over, ocr_used)
    cv2.imwrite(a.output + '_check.png', over)
    cv2.imwrite(a.output + '_trust.png', trust_image(img, walls_rec, label))

    ifc_info = None
    if a.ifc:
        import ifc_export
        spaces = [dict(id=f'ROOM-{i:02d}', guid=ifc_export.guid(a.name, 'space', i, round(r['m2'], 2)),
                       outline=[M(x, y) for x, y in r['poly']], name=r.get('name') or '', m2=float(r['m2']),
                       on_plan=r['written'][0] if r.get('written') else None, status=r.get('status'))
                  for i, r in enumerate(rms, 1)]
        ifc_info = ifc_export.export(a.output + '.ifc', a.name, walls_rec, door_rec, spaces, a.storey, a.storey_height)
        ifc_info['problems'] = ifc_export.check(a.output + '.ifc')

    # --- room table (only when asked for)
    if a.table:
        with open(a.output + '_rooms.csv', 'w', newline='', encoding='utf-8') as fcsv:
            wcsv = csv.writer(fcsv)
            wcsv.writerow(['room', 'name_read', 'area_calculated_m2', 'area_on_plan_m2', 'error_pct', 'status'])
            for i, r in enumerate(rms, 1):
                wcsv.writerow([i, r['name'], f"{r['m2']:.2f}", f"{r['written'][0]:.2f}" if r['written'] else '',
                               f"{100 * r['error']:+.1f}" if r['error'] is not None else '', r['status']])

    # --- metrics
    def met(ts):
        lm = [(s['b'] - s['a']) / ppm for s in ts]
        return dict(segments=len(ts), under_1m=int(sum(l < 1 for l in lm)), under_30cm=int(sum(l < 0.3 for l in lm)),
                    total_length_m=round(float(sum(lm)), 2))
    res = dict(walls_from=a.walls, px_per_metre=round(float(ppm), 2), letters_removed=letters, deskew_deg=round(angle, 2), wall_px=int(T), wall_min_px=P['wall_min'], raw=met(raw), cleaned=met(cleaned),
               doors=sum(h['type'] == 'DOOR' for h in ops + gops), windows=sum(h['type'] == 'WINDOW' for h in ops + gops),
               plain_openings=sum(h['type'] == 'OPENING' for h in ops + gops),
               curved_walls=bool(curved.any()),
               outline_pieces=dict(lines=sum(a is None for c in outlines for *_, a in c),
                                   arcs=sum(a is not None for c in outlines for *_, a in c)),
               rooms_m2=[float(r['m2']) for r in rms], ocr=ocr_used,
               rooms=[dict(name=r['name'], m2=r['m2'], on_plan=r['written'][0] if r['written'] else None,
                           status=r['status']) for r in rms],
               labels_outside_rooms=lost,
               trust={k: sum(w['trust_class'] == k for w in walls_rec) for k in TRUST_BGR},
               walls=[{k: v for k, v in w.items() if k not in ('outline', 'px', 'piece', 'p', 'q')} for w in walls_rec],
               openings=[{k: v for k, v in o.items() if k not in ('p', 'q', 'path')} for o in door_rec], ifc=ifc_info)
    json.dump(res, open(a.output + '_metrics.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))
    return raw, cleaned, ops, rms, ppm


if __name__ == '__main__':
    main()
