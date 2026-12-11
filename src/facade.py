"""
Reconstructa - facade module (prototype).

Scanned facade elevation -> DXF with windows (frame + panes), window shadows as a
separate filled layer, the main horizontal/vertical lines and the texts of the sheet.

Usage:
    python3 facade.py sheet.pdf --scale 50 --output result
    python3 facade.py image.jpg --scale 50 --dpi 200 --output result

--scale: drawing scale (50 for 1:50). With the scan resolution (dpi, read from the PDF)
         this gives pixels per metre, so no measurement has to be typed.
--unify: windows of the same type are drawn identically; a window of a type that has
         shadows elsewhere gets the shadow too (default on; --no-unify to switch off).
"""
import argparse, json, os, re, subprocess, tempfile, csv, io
import cv2
import numpy as np


# ----------------------------------------------------------------- input
def load(path, dpi):
    """Image + dpi. A PDF scan is read at its native resolution (its embedded image)."""
    if path.lower().endswith('.pdf'):
        d = tempfile.mkdtemp()
        lst = subprocess.run(['pdfimages', '-list', path], capture_output=True, text=True).stdout.splitlines()[2:]
        rows = [l.split() for l in lst if l.strip()]
        big = max(rows, key=lambda r: int(r[3]) * int(r[4]))
        xd, yd = float(big[12]), float(big[13])
        # the resolution stored in a PDF is only real if the page has the size of the original paper:
        # a drawing squeezed onto an A4 page gives a wrong value (often different across and down)
        if not dpi and abs(xd - yd) <= 0.03 * xd and 100 <= xd <= 800:
            dpi = xd
        subprocess.run(['pdfimages', '-j', '-f', big[0], '-l', big[0], path, os.path.join(d, 'p')], check=True)
        f = sorted(os.listdir(d))[0]
        img = cv2.imread(os.path.join(d, f))
        return img, dpi
    img = cv2.imread(path)
    if img is None:
        from PIL import Image
        img = cv2.cvtColor(np.array(Image.open(path).convert('RGB')), cv2.COLOR_RGB2BGR)
    return img, dpi


def binarize(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((61, 61), np.uint8)), (0, 0), 20)
    norm = cv2.divide(g, bg, scale=255)
    # ink = clearly darker than the paper (fixed threshold works better than Otsu on faint pencil)
    return ((norm < 175).astype(np.uint8) * 255), norm


def auto_orient(img):
    """Turn the sheet so that most of its text reads left to right."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = 1600 / max(g.shape); small = cv2.resize(g, None, fx=max(f, 0.5), fy=max(f, 0.5), interpolation=cv2.INTER_AREA)
    best = (-1, 0)
    for deg, code in ((0, None), (90, cv2.ROTATE_90_CLOCKWISE), (270, cv2.ROTATE_90_COUNTERCLOCKWISE)):
        im = small if code is None else cv2.rotate(small, code)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'i.png'); cv2.imwrite(p, im)
            txt = subprocess.run(['tesseract', p, '-', '--psm', '11'], capture_output=True, text=True).stdout
        score = sum(len(w) for w in re.findall(r'[A-Za-z]{4,}', txt))
        if score > best[0]: best = (score, deg)
    deg = best[1]
    if deg == 90: img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif deg == 270: img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img, deg


# ----------------------------------------------------------------- windows
def find_windows(bw, ppm):
    """Windows are compact rectangular clusters of ink on the facade. Long lines (cornices,
    outline, ground line) are removed first; what is left is closed into solid blocks.
    Inside each block, mullions are the columns that are inked almost full height."""
    t = max(3, int(0.03 * ppm))                                 # ~3 cm: thicker than any line
    shadow = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((t, t), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(shadow)
    for i in range(1, n):                                       # shadows are small; drop big dark areas and long bands
        x, y, w, h, a = st[i]
        if a > (0.6 * ppm) ** 2 or max(w, h) > 1.5 * ppm:
            shadow[lab == i] = 0
    # long straight lines are not windows
    L = int(3.2 * ppm)
    g = int(0.12 * ppm)                                         # also dashed and broken lines (axes, faded pencil)
    hz = cv2.morphologyEx(cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((1, g), np.uint8)), cv2.MORPH_OPEN, np.ones((1, L), np.uint8))
    vt = cv2.morphologyEx(cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((g, 1), np.uint8)), cv2.MORPH_OPEN, np.ones((L, 1), np.uint8))
    longl = cv2.bitwise_or(hz, vt)
    rest = cv2.bitwise_and(bw, cv2.bitwise_not(cv2.dilate(longl, np.ones((5, 5), np.uint8))))
    k = max(9, int(0.08 * ppm))
    blob = cv2.morphologyEx(rest, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    wins = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if not (0.3 * ppm <= w <= 3.5 * ppm and 0.25 * ppm <= h <= 3.0 * ppm): continue
        box = _tight(rest, (x, y, x + w, y + h), ppm)          # drop corner ticks that stick out of the frame
        if box is None: continue
        x0, y0, x1, y1 = box
        sub = cv2.dilate(rest[y0:y1, x0:x1], np.ones((5, 5), np.uint8)) > 0
        if sub.mean() > 0.6: continue                            # a solid patch (stamp, text), not a frame
        if (x1 - x0) > 2.6 * ppm or (y1 - y0) > 1.6 * ppm:
            continue                                            # balcony or door set: its windows are found pane by pane below
        wins.append(_panes(bw, rest, shadow, box, ppm))
    # second pass: plain windows (no shadow) inside larger drawings such as balconies
    covered = np.zeros_like(bw)
    for wd in wins:
        x0, y0, x1, y1 = wd['frame']; covered[y0:y1, x0:x1] = 255
    for p in _plain_panes(rest, covered, ppm, shadow):
        wins.append(p)
    return wins, shadow, longl


def _tight(rest, box, ppm):
    """Frame of a window block = outermost rows/columns that are inked along most of the block."""
    x0, y0, x1, y1 = box
    sub = cv2.dilate(rest[y0:y1, x0:x1], np.ones((3, 3), np.uint8)) > 0
    cols = np.nonzero(sub.mean(0) > 0.5)[0]; rows = np.nonzero(sub.mean(1) > 0.5)[0]
    if len(cols) < 2 or len(rows) < 2: return None
    nx0, nx1, ny0, ny1 = x0 + cols[0], x0 + cols[-1] + 1, y0 + rows[0], y0 + rows[-1] + 1
    if nx1 - nx0 < 0.3 * ppm or ny1 - ny0 < 0.6 * ppm: return None
    return int(nx0), int(ny0), int(nx1), int(ny1)


def _plain_panes(rest, covered, ppm, shadow=None):
    """Windows found from their glass panes: rectangular empty areas enclosed by thin lines,
    grown over the shadow that may fill their top and left, then grouped side by side."""
    k = max(3, int(0.03 * ppm))
    closed = cv2.morphologyEx(rest, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(closed), connectivity=4)
    sh = (shadow > 0) if shadow is not None else np.zeros(rest.shape, bool)
    panes = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if not (0.25 * ppm <= w <= 1.2 * ppm and 0.3 * ppm <= h <= 2.4 * ppm): continue   # narrower slots are railing gaps
        if a < 0.88 * w * h or covered[y + h // 2, x + w // 2]: continue
        # grow up and left while the next row/column is mostly shadow
        y0, x0 = y, x
        while y0 > 0 and sh[y0 - 1, x:x + w].mean() > 0.6: y0 -= 1
        while x0 > 0 and sh[y0:y + h, x0 - 1].mean() > 0.6: x0 -= 1
        P = dict(x=int(x0), y=int(y0), w=int(x + w - x0), h=int(y + h - y0))
        if P['h'] < 0.7 * ppm: continue
        m = sh[P['y']:P['y'] + P['h'], P['x']:P['x'] + P['w']]
        P.update(shadow=float(m.mean()), top=_band(m, 0), left=_band(m.T, 0))
        panes.append(P)
    tol, gap = 0.08 * ppm, 0.12 * ppm
    groups = []
    for p in sorted(panes, key=lambda p: p['x']):
        for g in groups:
            q = g[-1]
            if abs(q['y'] - p['y']) <= tol and abs(q['y'] + q['h'] - p['y'] - p['h']) <= tol and 0 <= p['x'] - (q['x'] + q['w']) <= gap:
                g.append(p); break
        else:
            groups.append([p])
    out = []
    pad = int(0.04 * ppm)
    for g in groups:
        if len(g) < 2 and g[0]['w'] > 0.9 * ppm: continue        # a lone big empty box is not a window
        x0 = min(p['x'] for p in g) - pad; y0 = min(p['y'] for p in g) - pad
        x1 = max(p['x'] + p['w'] for p in g) + pad; y1 = max(p['y'] + p['h'] for p in g) + pad
        out.append(dict(box=(x0, y0, x1, y1), frame=(x0, y0, x1, y1), panes=g,
                        shaded=any(p['shadow'] > 0.05 for p in g)))
    return out


def _runs(flags, min_len=1):
    out, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None: start = i
        if not f and start is not None:
            if i - start >= min_len: out.append((start, i))
            start = None
    return out


def _panes(bw, rest, shadow, box, ppm):
    x0, y0, x1, y1 = box
    ink = cv2.dilate(rest[y0:y1, x0:x1], np.ones((3, 3), np.uint8)) > 0
    lines_only = ink & ~(cv2.dilate(shadow[y0:y1, x0:x1], np.ones((3, 3), np.uint8)) > 0)
    H, W = ink.shape
    m = int(0.1 * H)
    colf = lines_only[m:H - m].mean(0)                          # mullions: vertical lines nearly full height
    rowf = lines_only[:, int(0.1 * W):W - int(0.1 * W)].mean(1)
    gap = int(0.06 * ppm)
    cols = _runs(colf > 0.6); rows = _runs(rowf > 0.6)
    def merge(r):
        out = []
        for a, b in r:
            if out and a - out[-1][1] <= gap: out[-1] = (out[-1][0], b)
            else: out.append((a, b))
        return out
    cols, rows = merge(cols), merge(rows)
    # panes between consecutive mullion groups; glazing between the top and bottom frame groups
    py0 = rows[0][1] if rows and rows[0][0] < 0.25 * H else 0
    py1 = rows[-1][0] if rows and rows[-1][1] > 0.75 * H else H
    xs = [0] + [v for a, b in cols for v in (a, b)] + [W]
    panes = []
    for i in range(0, len(xs) - 1, 2):
        a, b = xs[i], xs[i + 1]
        if b - a < 0.12 * ppm: continue
        px, py, pw, ph = x0 + a, y0 + py0, b - a, py1 - py0
        sh = shadow[py:py + ph, px:px + pw] > 0
        panes.append(dict(x=int(px), y=int(py), w=int(pw), h=int(ph), shadow=float(sh.mean()),
                          top=_band(sh, 0), left=_band(sh.T, 0)))
    if not panes:
        panes = [dict(x=x0, y=y0, w=x1 - x0, h=y1 - y0, shadow=0.0, top=0, left=0)]
    return dict(box=box, frame=box, panes=panes, shaded=any(p['shadow'] > 0.05 for p in panes))


def _band(mask, axis_unused):
    """Depth (px) of the solid band along the first rows of a pane: rows mostly dark.
    A few light rows at the very edge (the pane line itself) are skipped."""
    rows = mask.mean(axis=1) if mask.size else np.array([])
    start = 0
    while start < min(6, len(rows)) and rows[start] <= 0.5: start += 1
    if start == min(6, len(rows)): return 0
    d = start
    while d < len(rows) and rows[d] > 0.5: d += 1
    return int(d)


def _frame(lines, x0, y0, x1, y1, ppm):
    """Outer edge of the window frame: walk outward from the panes while lines continue."""
    H, W = lines.shape; lim = int(0.12 * ppm)
    def walk(edge, step, axis):
        last = edge
        for d in range(1, lim):
            k = edge + step * d
            if axis == 'x':
                if not 0 <= k < W: break
                col = lines[y0:y1, k] > 0
            else:
                if not 0 <= k < H: break
                col = lines[k, x0:x1] > 0
            if col.mean() > 0.6: last = k
        return last
    return walk(x0, -1, 'x'), walk(y0, -1, 'y'), walk(x1, 1, 'x'), walk(y1, 1, 'y')


def window_types(wins, ppm):
    """Same type = same number of panes and frame size within 6 cm."""
    tol = 0.06 * ppm; types = []
    for w in wins:
        fw = w['frame'][2] - w['frame'][0]; fh = w['frame'][3] - w['frame'][1]
        for t in types:
            if t['n'] == len(w['panes']) and abs(t['w'] - fw) <= tol and abs(t['h'] - fh) <= tol:
                t['members'].append(w); break
        else:
            types.append(dict(n=len(w['panes']), w=fw, h=fh, members=[w]))
    for k, t in enumerate(types):
        t['name'] = f'V{k + 1}'
        for w in t['members']: w['type'] = t['name']
        sh = [w for w in t['members'] if w['shaded']]
        t['with_shadow'] = len(sh)
        if len(sh) * 2 < len(t['members']): sh = []            # a lone 'shaded' one is likely a dark smudge
        # typical shadow of the type, per pane position: (top band, left band) as fraction of pane size
        t['shadow'] = None
        if sh:
            prof = []
            for i in range(t['n']):
                tops = [w['panes'][i]['top'] / w['panes'][i]['h'] for w in sh]
                lefts = [w['panes'][i]['left'] / w['panes'][i]['w'] for w in sh]
                prof.append((float(np.median(tops)), float(np.median(lefts))))
            t['shadow'] = prof
    # a type drawn without shadow takes it from a shaded type with the same panes and
    # nearly the same width (±15 %): the same window drawn with and without its shadow
    for t in types:
        t['borrowed_from'] = None
        if t['shadow']: continue
        for u in types:
            if u['shadow'] and u['n'] == t['n'] and u['n'] > 1 and abs(u['w'] - t['w']) <= 0.15 * u['w']:
                t['shadow'], t['borrowed_from'] = u['shadow'], u['name']; break
    return types


def shadow_shapes(w, prof):
    """Polygons (image px) of the shadow inside each pane: an L made of a top band and a left band."""
    out = []
    for p, (ft, fl) in zip(w['panes'], prof):
        x, y, pw, ph = p['x'], p['y'], p['w'], p['h']
        tb, lb = ft * ph, fl * pw
        if tb < 2 and lb < 2: continue
        if lb < 2:
            out.append([(x, y), (x + pw, y), (x + pw, y + tb), (x, y + tb)])
        elif tb < 2:
            out.append([(x, y), (x + lb, y), (x + lb, y + ph), (x, y + ph)])
        else:
            out.append([(x, y), (x + pw, y), (x + pw, y + tb), (x + lb, y + tb), (x + lb, y + ph), (x, y + ph)])
    return out


def own_shadow_profile(w):
    return [(p['top'] / p['h'], p['left'] / p['w']) for p in w['panes']]


# ----------------------------------------------------------------- straight lines
def long_lines(longl, wins, ppm):
    """Long horizontal and vertical lines (cornices, outline, ground line, axes).
    A component can hold several parallel lines a few px apart: split it by its profile."""
    out = []
    for horiz in (True, False):
        m = longl if horiz else longl.T
        L = int(0.8 * ppm)
        part = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, L), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(part)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            sub = lab[y:y + h, x:x + w] == i
            prof = sub.mean(1)
            for r0, r1 in _runs(prof > 0.3):
                cols = np.nonzero(sub[r0:r1].any(0))[0]
                if len(cols) < L: continue
                c = y + (r0 + r1) / 2
                p, q = (x + cols[0], c), (x + cols[-1], c)
                out.append((p, q) if horiz else ((p[1], p[0]), (q[1], q[0])))
    return out


# ----------------------------------------------------------------- texts
def read_texts(norm, wins, ppm):
    """Tesseract on the whole sheet (Spanish if available), keeping confident words grouped in lines."""
    langs = subprocess.run(['tesseract', '--list-langs'], capture_output=True, text=True).stdout.split()
    lang = 'spa' if 'spa' in langs else 'eng'
    g = norm.copy()
    for w in wins:                                              # windows only confuse the reader
        x0, y0, x1, y1 = w['frame']; g[y0:y1, x0:x1] = 255
    out = []
    for rot in (0, 90, 270):
        im = g if rot == 0 else cv2.rotate(g, cv2.ROTATE_90_CLOCKWISE if rot == 90 else cv2.ROTATE_90_COUNTERCLOCKWISE)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'i.png'); cv2.imwrite(p, im)
            tsv = subprocess.run(['tesseract', p, '-', '--psm', '11', '-l', lang, 'tsv'], capture_output=True, text=True).stdout
        rows = list(csv.DictReader(io.StringIO(tsv), delimiter='\t', quoting=csv.QUOTE_NONE))
        lines = {}
        for r in rows:
            t = (r.get('text') or '').strip()
            if not t or float(r['conf']) < 60 or not re.search(r'[A-Za-zÁÉÍÓÚÑáéíóúñ]{3,}|\d{2,}', t): continue
            k = (r['block_num'], r['par_num'], r['line_num'])
            x, y, w, h = int(r['left']), int(r['top']), int(r['width']), int(r['height'])
            L = lines.setdefault(k, dict(words=[], box=[x, y, x + w, y + h], hs=[]))
            L['words'].append(t); L['hs'].append(h)
            b = L['box']; L['box'] = [min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)]
        H, W = g.shape
        for L in lines.values():
            if not any(len(re.sub(r'[^A-Za-z0-9ÁÉÍÓÚÑáéíóúñ]', '', w)) >= 3 for w in L['words']): continue
            x0, y0, x1, y1 = L['box']
            if rot == 90: x0, y0, x1, y1 = y0, H - x1, y1, H - x0
            elif rot == 270: x0, y0, x1, y1 = W - y1, x0, W - y0, x1
            out.append(dict(text=' '.join(L['words']), box=(x0, y0, x1, y1), h=float(np.median(L['hs'])), rot=rot))
    # same place read in two orientations: keep the longer reading
    keep = []
    for t in sorted(out, key=lambda t: -len(t['text'])):
        cx, cy = (t['box'][0] + t['box'][2]) / 2, (t['box'][1] + t['box'][3]) / 2
        if any(k['box'][0] <= cx <= k['box'][2] and k['box'][1] <= cy <= k['box'][3] for k in keep): continue
        keep.append(t)
    return keep


# ----------------------------------------------------------------- DXF (R12 + style table, no dependencies)
class DXF:
    def __init__(self): self.layers = {}; self.e = []
    def layer(self, n, c): self.layers[n] = c
    def line(self, L, p, q):
        self.e += ['0', 'LINE', '8', L, '10', f'{p[0]:.4f}', '20', f'{p[1]:.4f}', '30', '0', '11', f'{q[0]:.4f}', '21', f'{q[1]:.4f}', '31', '0']
    def poly(self, L, pts, closed=True):
        self.e += ['0', 'POLYLINE', '8', L, '66', '1', '70', '1' if closed else '0']
        for x, y in pts: self.e += ['0', 'VERTEX', '8', L, '10', f'{x:.4f}', '20', f'{y:.4f}', '30', '0']
        self.e += ['0', 'SEQEND', '8', L]
    def solid(self, L, a, b, c, d):
        """Filled quadrilateral. DXF SOLID vertex order: a, b, d, c."""
        self.e += ['0', 'SOLID', '8', L]
        for k, (x, y) in zip(('0', '1', '2', '3'), (a, b, d, c)):
            self.e += [f'1{k}', f'{x:.4f}', f'2{k}', f'{y:.4f}', f'3{k}', '0']
    def text(self, L, p, h, t, rot=0):
        t = t.encode('cp1252', 'replace').decode('cp1252')
        self.e += ['0', 'TEXT', '8', L, '10', f'{p[0]:.4f}', '20', f'{p[1]:.4f}', '30', '0', '40', f'{h:.3f}', '1', t,
                   '50', f'{rot:.1f}', '7', 'STANDARD']
    def save(self, path):
        o = ['0', 'SECTION', '2', 'HEADER', '9', '$ACADVER', '1', 'AC1009', '9', '$INSUNITS', '70', '6', '0', 'ENDSEC',
             '0', 'SECTION', '2', 'TABLES',
             '0', 'TABLE', '2', 'STYLE', '70', '1',
             '0', 'STYLE', '2', 'STANDARD', '70', '0', '40', '0', '41', '1', '50', '0', '71', '0', '42', '0.2', '3', 'txt', '4', '',
             '0', 'ENDTAB',
             '0', 'TABLE', '2', 'LAYER', '70', str(len(self.layers))]
        for n, c in self.layers.items():
            o += ['0', 'LAYER', '2', n, '70', '0', '62', str(c), '6', 'CONTINUOUS']
        o += ['0', 'ENDTAB', '0', 'ENDSEC', '0', 'SECTION', '2', 'ENTITIES'] + self.e + ['0', 'ENDSEC', '0', 'EOF']
        with open(path, 'w', encoding='cp1252', newline='\r\n') as f: f.write('\n'.join(o) + '\n')


def solids_of(poly):
    """Split an L-shaped or rectangular shadow polygon into rectangles for SOLID entities."""
    xs = sorted({p[0] for p in poly}); ys = sorted({p[1] for p in poly})
    path = np.array(poly, np.float32); out = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            c = ((xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2)
            if cv2.pointPolygonTest(path, c, False) > 0:
                out.append(((xs[i], ys[j]), (xs[i + 1], ys[j]), (xs[i + 1], ys[j + 1]), (xs[i], ys[j + 1])))
    return out


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('image'); ap.add_argument('--scale', type=float, required=True)
    ap.add_argument('--dpi', type=float); ap.add_argument('--output', default='facade')
    ap.add_argument('--no-unify', action='store_true'); ap.add_argument('--no-ocr', action='store_true')
    a = ap.parse_args()
    img, dpi = load(a.image, a.dpi)
    if not dpi: raise SystemExit('Give --dpi for an image file (a PDF scan carries it).')
    ppm = dpi / 0.0254 / a.scale                                # pixels per real metre
    img, turned = auto_orient(img)
    H, W = img.shape[:2]
    bw, norm = binarize(img)
    wins, shadow, lines = find_windows(bw, ppm)
    texts = [] if a.no_ocr else read_texts(norm, [], ppm)
    def holds_text(w):
        x0, y0, x1, y1 = w['frame']
        return any(re.search(r'[A-Za-z]{4,}', t['text']) and
                   x0 <= (t['box'][0] + t['box'][2]) / 2 <= x1 and y0 <= (t['box'][1] + t['box'][3]) / 2 <= y1 for t in texts)
    def stamp_ink(w):                                       # rubber stamps are blue or violet, drawings grey/black
        x0, y0, x1, y1 = w['frame']
        px = img[y0:y1, x0:x1][bw[y0:y1, x0:x1] > 0].astype(int)
        return len(px) and np.mean(px[:, 0] - px[:, 2]) > 5
    wins = [w for w in wins if not holds_text(w) and not stamp_ink(w)]   # legend boxes, stamps
    types = window_types(wins, ppm)
    segs = long_lines(lines, wins, ppm)

    def M(x, y): return (x / ppm, (H - y) / ppm)
    d = DXF()
    for n, c in (('FACADE_LINES', 7), ('WINDOW_FRAMES', 5), ('WINDOW_PANES', 4), ('WINDOW_SHADOWS', 8),
                 ('WINDOW_SHADOWS_ADDED', 1), ('WINDOW_TYPES', 3), ('TEXT', 2)):
        d.layer(n, c)
    for p, q in segs: d.line('FACADE_LINES', M(*p), M(*q))
    added = 0
    for t in types:
        for w in t['members']:
            if a.no_unify or not t['shadow']:
                prof, layer = (own_shadow_profile(w), 'WINDOW_SHADOWS') if w['shaded'] else (None, None)
            else:
                prof = t['shadow']; layer = 'WINDOW_SHADOWS' if w['shaded'] else 'WINDOW_SHADOWS_ADDED'
                added += not w['shaded']
            x0, y0, x1, y1 = w['frame']
            d.poly('WINDOW_FRAMES', [M(x0, y0), M(x1, y0), M(x1, y1), M(x0, y1)])
            for p in w['panes']:
                d.poly('WINDOW_PANES', [M(p['x'], p['y']), M(p['x'] + p['w'], p['y']), M(p['x'] + p['w'], p['y'] + p['h']), M(p['x'], p['y'] + p['h'])])
            if prof:
                w['drawn_shadow'] = shadow_shapes(w, prof)
                for poly in w['drawn_shadow']:
                    for r in solids_of(poly): d.solid(layer, *[M(*v) for v in r])
            d.text('WINDOW_TYPES', M(x0, y1 + 0.12 * ppm), 0.08, t['name'])
    for t in texts:
        x0, y0, x1, y1 = t['box']; hm = t['h'] / ppm
        if t['rot'] == 0: d.text('TEXT', M(x0, y1), hm, t['text'])
        elif t['rot'] == 90: d.text('TEXT', M(x0, y0), hm, t['text'], 270)     # read clockwise: runs top to bottom
        else: d.text('TEXT', M(x1, y1), hm, t['text'], 90)
    d.save(a.output + '.dxf')

    # check image
    o = img.copy(); lay = o.copy()
    for w in wins:
        x0, y0, x1, y1 = w['frame']
        cv2.rectangle(o, (x0, y0), (x1, y1), (220, 120, 20), 3)
        for poly in w.get('drawn_shadow', []):
            cv2.fillPoly(lay, [np.array(poly, np.int32)], (60, 60, 230) if not w['shaded'] else (90, 90, 90))
        cv2.putText(o, w['type'] + ('' if w['shaded'] else ' +shadow' if w.get('drawn_shadow') else ''), (x0, y1 + int(0.15 * ppm)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 120, 20), 2)
    o = cv2.addWeighted(lay, 0.6, o, 0.4, 0)
    for p, q in segs: cv2.line(o, tuple(map(int, p)), tuple(map(int, q)), (40, 40, 220), 2)
    for t in texts:
        x0, y0, x1, y1 = map(int, t['box']); cv2.rectangle(o, (x0, y0), (x1, y1), (0, 170, 240), 2)
    cv2.imwrite(a.output + '_check.png', o)
    res = dict(px_per_metre=round(ppm, 2), dpi=dpi, turned_deg=turned, windows=len(wins), with_shadow=sum(w['shaded'] for w in wins),
               shadows_added=added,
               types=[dict(name=t['name'], panes=t['n'], width_m=round(t['w'] / ppm, 2), height_m=round(t['h'] / ppm, 2),
                           count=len(t['members']), with_shadow=t['with_shadow'], shadow_from=t['borrowed_from']) for t in types],
               lines=len(segs), texts=[t['text'] for t in texts])
    json.dump(res, open(a.output + '_metrics.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
