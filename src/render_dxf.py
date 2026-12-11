"""Draw a DXF written by these scripts (LINE, POLYLINE, SOLID, TEXT) to a PNG, to check it."""
import sys, cv2, numpy as np
L = [x.strip() for x in open(sys.argv[1], encoding='cp1252').read().split('\n')]
pairs = list(zip(L[0::2], L[1::2]))
start = pairs.index(('2', 'ENTITIES'))
ents, cur = [], None
for c, v in pairs[start + 1:]:
    if c == '0':
        cur = {'t': v, 'g': {}}; ents.append(cur)
    elif cur is not None:
        cur['g'].setdefault(c, []).append(v)
xs, ys = [], []
for e in ents:
    for k in ('10', '11', '12', '13'):
        if k in e['g']: xs += map(float, e['g'][k]); ys += map(float, e['g']['2' + k[1]])
S = float(sys.argv[3]) if len(sys.argv) > 3 else 60
x0, y1 = min(xs), max(ys)
W, H = int((max(xs) - x0) * S) + 40, int((y1 - min(ys)) * S) + 40
img = np.full((H, W, 3), 255, np.uint8)
T = lambda x, y: (int((x - x0) * S) + 20, int((y1 - y) * S) + 20)
col = {'WINDOW_SHADOWS': (60, 60, 60), 'WINDOW_SHADOWS_ADDED': (40, 40, 230), 'TEXT': (0, 120, 200),
       'STAIR_TREADS': (220, 120, 20), 'STAIR_BREAK': (40, 40, 230), 'STAIR_OUTLINE': (200, 40, 200)}
poly = None
for e in ents:
    g, layer = e['g'], e['g'].get('8', [''])[0]
    c = col.get(layer, (0, 0, 0))
    if e['t'] == 'LINE':
        cv2.line(img, T(float(g['10'][0]), float(g['20'][0])), T(float(g['11'][0]), float(g['21'][0])), c, 1)
    elif e['t'] == 'POLYLINE': poly = (layer, [])
    elif e['t'] == 'VERTEX' and poly: poly[1].append(T(float(g['10'][0]), float(g['20'][0])))
    elif e['t'] == 'SEQEND' and poly:
        cv2.polylines(img, [np.array(poly[1])], True, col.get(poly[0], (0, 0, 0)), 1); poly = None
    elif e['t'] == 'SOLID':
        p = [T(float(g[f'1{k}'][0]), float(g[f'2{k}'][0])) for k in '0123']
        cv2.fillPoly(img, [np.array([p[0], p[1], p[3], p[2]])], c)
    elif e['t'] == 'TEXT':
        h = float(g['40'][0]) * S
        x, y = T(float(g['10'][0]), float(g['20'][0])); rot = float(g.get('50', ['0'])[0])
        txt = g['1'][0]
        fs = max(0.3, h / 22)
        if rot == 0:
            cv2.putText(img, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs, c, 1)
        else:                                                   # rotated: draw on a strip and paste
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            strip = np.full((th + 6, tw + 4, 3), 255, np.uint8)
            cv2.putText(strip, txt, (2, th + 2), cv2.FONT_HERSHEY_SIMPLEX, fs, c, 1)
            strip = cv2.rotate(strip, cv2.ROTATE_90_COUNTERCLOCKWISE if rot == 90 else cv2.ROTATE_90_CLOCKWISE)
            sh, sw = strip.shape[:2]
            yy, xx = (y - sh, x - sw) if rot == 90 else (y, x)
            yy, xx = max(0, yy), max(0, xx)
            reg = img[yy:yy + sh, xx:xx + sw]; reg[:] = np.minimum(reg, strip[:reg.shape[0], :reg.shape[1]])
cv2.imwrite(sys.argv[2], img)
print('entities', len(ents), 'size m', round(max(xs) - x0, 2), 'x', round(y1 - min(ys), 2))
