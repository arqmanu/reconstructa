"""
Reconstructa - stair finder (prototype).

A stair in plan is a run of parallel thin lines (the treads) of about the same length,
evenly spaced at one tread depth, often ending in a diagonal break line.

Usage:
    python3 stairs.py sheet.pdf --scale 50 --output result
Writes result.dxf (layers STAIR_OUTLINE, STAIR_TREADS, STAIR_BREAK, TEXT), result_check.png
and result_metrics.json. Texts of the sheet are read too (any orientation).
"""
import argparse, json
import cv2
import numpy as np
import facade as F                     # shared: input, binarization, text reading, DXF writer


def segments(bw, ppm, vertical):
    """Thin straight segments of one orientation, 0.5-2.5 m long: (centre, start, end)."""
    m = bw if vertical else bw.T
    g = max(5, int(0.03 * ppm))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((g, 1), np.uint8))       # bridge pencil breaks
    part = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((int(0.45 * ppm), 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(part)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if w > 0.04 * ppm or not (0.5 * ppm <= h <= 2.5 * ppm): continue        # thick = wall, not a tread
        out.append(dict(c=x + w / 2, a=y, b=y + h))
    return out


def stair_runs(segs, ppm, min_steps=5):
    """Group parallel segments that overlap along most of their length; inside a group,
    the tread depth is the typical gap between neighbours (15-40 cm). A run continues
    while gaps are whole multiples of that depth (missing treads are allowed)."""
    def same_span(s, t):
        ov = min(s['b'], t['b']) - max(s['a'], t['a'])
        return ov >= 0.7 * max(s['b'] - s['a'], t['b'] - t['a'])
    groups = []
    for s in sorted(segs, key=lambda s: s['c']):
        for g in groups:
            if same_span(g[0], s) and s['c'] - g[-1]['c'] <= 1.4 * ppm:
                g.append(s); break
        else:
            groups.append([s])
    runs = []
    for g in groups:
        d = np.diff([s['c'] for s in g])
        ok = d[(d >= 0.15 * ppm) & (d <= 0.40 * ppm)]
        if len(ok) < 3: continue
        step = float(np.median(ok))
        run = [g[0]]
        for s in g[1:]:
            gap = s['c'] - run[-1]['c']
            k = round(gap / step)
            if gap < 0.6 * step: continue                           # double line of the same tread
            if 1 <= k <= 4 and abs(gap - k * step) <= 0.25 * step:
                run.append(s)
            else:
                if len(run) >= min_steps: runs.append(run)
                run = [s]
        if len(run) >= min_steps: runs.append(run)
    return runs


def fill_missing(run):
    """Tread positions at a regular step, including the ones that were not drawn clearly."""
    cs = [s['c'] for s in run]
    diffs = np.diff(cs)
    step = float(np.min(diffs[diffs > 0.6 * np.median(diffs)])) if len(diffs) else 1.0
    step = float(np.median(diffs[diffs < 1.5 * step]))
    out = [cs[0]]
    for c in cs[1:]:
        while c - out[-1] > 1.5 * step: out.append(out[-1] + step)
        out.append(c)
    return out, step


def break_line(bw, box, ppm):
    """Diagonal break line inside the stair: the longest clearly non-orthogonal line."""
    m = int(0.5 * ppm)                                          # the break line is often at or past the last tread
    x0, y0, x1, y1 = [int(v) for v in box]
    x0, y0 = max(0, x0 - m), max(0, y0 - 5); x1, y1 = min(bw.shape[1], x1 + m), min(bw.shape[0], y1 + 5)
    sub = bw[y0:y1, x0:x1]
    L = cv2.HoughLinesP(sub, 1, np.pi / 180, 20, minLineLength=int(0.15 * ppm), maxLineGap=8)
    best = None
    for xa, ya, xb, yb in (L.reshape(-1, 4) if L is not None else []):
        ang = abs(np.degrees(np.arctan2(yb - ya, xb - xa))) % 90
        if 15 <= ang <= 75:
            ln = np.hypot(xb - xa, yb - ya)
            if best is None or ln > best[0]: best = (ln, (xa + x0, ya + y0), (xb + x0, yb + y0))
    return best[1:] if best else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('image'); ap.add_argument('--scale', type=float, required=True)
    ap.add_argument('--dpi', type=float); ap.add_argument('--output', default='stairs')
    ap.add_argument('--no-ocr', action='store_true')
    a = ap.parse_args()
    img, dpi = F.load(a.image, a.dpi)
    if not dpi: raise SystemExit('Give --dpi for an image file (a PDF scan carries it).')
    ppm = dpi / 0.0254 / a.scale
    H, W = img.shape[:2]
    bw, norm = F.binarize(img)
    stairs = []
    for vertical in (True, False):
        for run in stair_runs(segments(bw, ppm, vertical), ppm):
            cs, step = fill_missing(run)
            c0, c1 = cs[0], cs[-1]
            a0 = float(np.median([s['a'] for s in run])); b0 = float(np.median([s['b'] for s in run]))
            if vertical:
                treads = [((c, a0), (c, b0)) for c in cs]; box = (c0, a0, c1, b0)
            else:
                treads = [((a0, c), (b0, c)) for c in cs]; box = (a0, c0, b0, c1)
            stairs.append(dict(treads=treads, box=box, step_m=step / ppm, width_m=(b0 - a0) / ppm,
                               brk=break_line(bw, box, ppm)))
    texts = [] if a.no_ocr else F.read_texts(norm, [], ppm)

    def M(x, y): return (x / ppm, (H - y) / ppm)
    d = F.DXF()
    for n, c in (('STAIR_OUTLINE', 6), ('STAIR_TREADS', 4), ('STAIR_BREAK', 1), ('TEXT', 2)): d.layer(n, c)
    for s in stairs:
        x0, y0, x1, y1 = s['box']
        d.poly('STAIR_OUTLINE', [M(x0, y0), M(x1, y0), M(x1, y1), M(x0, y1)])
        for p, q in s['treads']: d.line('STAIR_TREADS', M(*p), M(*q))
        if s['brk']: d.line('STAIR_BREAK', M(*s['brk'][0]), M(*s['brk'][1]))
    for t in texts:
        x0, y0, x1, y1 = t['box']; hm = t['h'] / ppm
        if t['rot'] == 0: d.text('TEXT', M(x0, y1), hm, t['text'])
        elif t['rot'] == 90: d.text('TEXT', M(x0, y0), hm, t['text'], 270)
        else: d.text('TEXT', M(x1, y1), hm, t['text'], 90)
    d.save(a.output + '.dxf')

    o = img.copy()
    for s in stairs:
        x0, y0, x1, y1 = map(int, s['box'])
        cv2.rectangle(o, (x0 - 8, y0 - 8), (x1 + 8, y1 + 8), (200, 40, 200), 6)
        for p, q in s['treads']: cv2.line(o, tuple(map(int, p)), tuple(map(int, q)), (220, 120, 20), 3)
        if s['brk']: cv2.line(o, tuple(map(int, s['brk'][0])), tuple(map(int, s['brk'][1])), (40, 40, 220), 4)
        cv2.putText(o, f"{len(s['treads'])} treads", (x0, y0 - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 40, 200), 3)
    for t in texts:
        x0, y0, x1, y1 = map(int, t['box']); cv2.rectangle(o, (x0, y0), (x1, y1), (0, 170, 240), 2)
    cv2.imwrite(a.output + '_check.png', o)
    res = dict(px_per_metre=round(ppm, 2), stairs=[dict(treads=len(s['treads']), tread_depth_m=round(s['step_m'], 3),
               width_m=round(s['width_m'], 2), break_line=bool(s['brk']),
               box_px=[int(v) for v in s['box']]) for s in stairs], texts=[t['text'] for t in texts])
    json.dump(res, open(a.output + '_metrics.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
