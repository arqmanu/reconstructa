"""
Reconstructa - sheet reader (prototype).

Finds the title block of a scanned drawing sheet, reads it, and classifies the sheet
(plan, elevation, section, roof plan, structure) so the right module can be used.

Usage:
    python3 sheet.py sheet.jpg --output result
Writes result_sheet.json (title block box, text, parsed fields, sheet type) and
result_sheet.png (check image).
"""
import argparse, json, os, re, subprocess, tempfile
import cv2
import numpy as np


def binarize(g):
    bg = cv2.GaussianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8)), (0, 0), 15)
    norm = cv2.divide(g, bg, scale=255)
    return ((norm < 170).astype(np.uint8) * 255), norm


def hlines(bw, min_len):
    """Horizontal line segments (x0, x1, y) at least min_len long."""
    m = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, min_len), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    return [(int(x), int(x + w), int(y + h / 2)) for x, y, w, h, a in st[1:] if h <= 8]


KEYS = ['ESCALA', 'ARQUITECTO', 'MINISTERIO', 'CULTURA', 'FECHA', 'PLANO', 'EMPLAZAMIENTO', 'DIBUJADO',
        'DELINEADO', 'TOMA', 'DATOS', 'COLABORADOR', 'COLABORADORES', 'SERVICIO', 'JEFE', 'DIRECCION', 'GENERAL',
        'SUBDIRECCION', 'OFICINA', 'TECNICA', 'OBRAS', 'MADRID', 'NUMERO', 'PROPIEDAD', 'APAREJADOR', 'MONUMENTO']
SKIP = ['KODAK', 'GRAY', 'SCALE', 'LICENSED', 'PRODUCT', 'TIFFEN', 'COMPANY', 'EASTMAN']


def words(norm, f=1.5):
    """OCR words with their boxes (original image coordinates)."""
    f = min(f, 9000 / max(norm.shape))                 # very large scans: keep the OCR image manageable
    g = cv2.resize(norm, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'i.png'); cv2.imwrite(p, g)
        tsv = subprocess.run(['tesseract', p, '-', '--psm', '11', '-l', 'spa', 'tsv'], capture_output=True, text=True).stdout
    out = []
    for line in tsv.splitlines()[1:]:
        c = line.split('\t')
        if len(c) < 12 or not c[11].strip() or float(c[10]) < 30: continue
        x, y, w, h = [int(v) / f for v in c[6:10]]
        out.append(dict(t=c[11].strip(), box=(x, y, x + w, y + h)))
    return out


def text_lines(ws):
    """Join OCR words that sit on the same text line, left to right."""
    rows = []
    for w in sorted(ws, key=lambda w: w['box'][0]):
        h = w['box'][3] - w['box'][1]; cy = (w['box'][1] + w['box'][3]) / 2
        for r in rows:
            last = r[-1]; lh = last['box'][3] - last['box'][1]
            if abs((last['box'][1] + last['box'][3]) / 2 - cy) < 0.5 * max(h, lh) and \
                    0 <= w['box'][0] - last['box'][2] < 2.5 * max(h, lh):
                r.append(w); break
        else:
            rows.append([w])
    return [' '.join(w['t'] for w in r) for r in rows]


def find_title_block(bw, ws):
    """Title block = the densest cluster of title-block words, grown to the ruled frame around it."""
    H, W = bw.shape
    import difflib
    def is_key(t):
        u = re.sub(r'[^A-ZÁÉÍÓÚÑ]', '', t.upper())
        return len(u) >= 4 and any(difflib.SequenceMatcher(None, u, k).ratio() >= 0.8 for k in KEYS)
    kodak = [w for w in ws if any(difflib.SequenceMatcher(None, re.sub(r'[^A-Z]', '', w['t'].upper()), k).ratio() >= 0.8 for k in SKIP)]
    hits = [w for w in ws if is_key(w['t'])]
    if len(hits) < 2: return None, kodak
    R = 0.18 * max(H, W)
    best = None
    for h in hits:                                   # cluster around each hit
        cx, cy = (h['box'][0] + h['box'][2]) / 2, (h['box'][1] + h['box'][3]) / 2
        grp = [g for g in hits if abs((g['box'][0] + g['box'][2]) / 2 - cx) < R and abs((g['box'][1] + g['box'][3]) / 2 - cy) < R]
        if best is None or len(grp) > len(best): best = grp
    if len(best) < 2: return None, kodak
    x0 = min(g['box'][0] for g in best); y0 = min(g['box'][1] for g in best)
    x1 = max(g['box'][2] for g in best); y1 = max(g['box'][3] for g in best)
    # grow to every word that sits inside or right next to the cluster (names, dates, numbers)
    m = 0.03 * max(H, W)
    changed = True
    while changed:
        changed = False
        for w in ws:
            if w in kodak: continue
            bx0, by0, bx1, by1 = w['box']
            if bx0 >= x0 - m and bx1 <= x1 + m and by0 >= y0 - m and by1 <= y1 + m and \
                    (bx0 < x0 or bx1 > x1 or by0 < y0 or by1 > y1):
                x0, y0, x1, y1 = min(x0, bx0), min(y0, by0), max(x1, bx1), max(y1, by1); changed = True
    p = int(0.01 * max(H, W))
    return (int(max(0, x0 - p)), int(max(0, y0 - p)), int(min(W, x1 + p)), int(min(H, y1 + p))), kodak


def ocr(img, psm=6):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'i.png'); cv2.imwrite(p, img)
        return subprocess.run(['tesseract', p, '-', '--psm', str(psm), '-l', 'spa'], capture_output=True, text=True).stdout


def read_box(norm, box):
    x0, y0, x1, y1 = box
    crop = norm[y0:y1, x0:x1]
    crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    crop = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    lines = [l.strip() for l in ocr(crop, 6).splitlines()]
    return [l for l in lines if len(re.sub(r'[^A-Za-zÁÉÍÓÚÑáéíóúñ0-9]', '', l)) >= 3]


def page_text(norm):
    """Big titles on the sheet (for sheets without a title block): whole page at 1.5x."""
    g = cv2.resize(norm, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    words = re.findall(r"[A-Za-zÁÉÍÓÚÑáéíóúñ0-9:/\.,'-]+", ocr(g, 11))
    return [w for w in words if len(w) >= 3]


def scales_in(T):
    """Every drawing scale written in a text, most frequent first (a sheet can have several)."""
    ok = {10, 20, 25, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 1000, 2000, 5000}
    found = [int(v) for v in re.findall(r'\b1\s*[:/]\s*(\d{2,4})\b', T) if int(v) in ok]
    # the reader often loses the colon: 'ESC 1 100' / 'ESCALA 1 100' (only after the word, to avoid stray numbers)
    found += [int(v) for v in re.findall(r'\b(?:ES[CG]\w*|E)\s*[:\.]?\s*1\s*(?:[:/\.]|\s\S{1,2})?\s+(\d{2,4})\b', T) if int(v) in ok]
    return [f'1:{v}' for v in sorted(set(found), key=lambda v: -found.count(v))]


MONTHS = 'ENERO|FEBRERO|MARZO|ABRIL|MAYO|JUNIO|JULIO|AGOSTO|SEPTIEMBRE|SETIEMBRE|OCTUBRE|NOVIEMBRE|DICIEMBRE|DIC|NOV|OCT'
TYPES = [('ROOF_STRUCTURE', r'ESTRUCTURA'), ('ROOF_PLAN', r'CUBIERTA'), ('SECTION', r'SECCI[OÓ]N|CORTE|COUPE'),
         ('ELEVATION', r'ALZADO|FACHADA'), ('PLAN', r'PLANTA|PLANO|PIANTA|PLAN')]


def parse(text):
    T = ' '.join(text).upper()
    out = {}
    m = re.search(r'(?:ESCALA|E\s*[:\.])?\s*1\s*[:/]\s*(\d{2,4})\b', T)
    if m: out['scale'] = '1:' + m.group(1)
    out['scales'] = scales_in(T)
    m = re.search(r'(' + MONTHS + r')[\s\.\-,]*(?:DE\s*)?(19\d\d|\d\d)\b', T)
    if m: out['date'] = (m.group(1) + ' ' + m.group(2)).title()
    m = re.search(r'\b(19[4-9]\d)\b', T)
    if m and 'date' not in out: out['date'] = m.group(1)
    m = re.search(r'ARQUITECTO\s*:?\s*(?:D\.?\s*)?([A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ\. ]{5,40})', T)
    if m: out['architect'] = m.group(1).strip().title()
    m = re.search(r'EMPLAZAMIENTO\s*:?\s*([A-ZÁÉÍÓÚÑ0-9\.\(\) ]{4,50})', T)
    if m: out['place'] = m.group(1).strip().title()
    m = re.search(r'EN (?:LA|EL) ([A-ZÁÉÍÓÚÑ ]{4,40}(?:\([A-ZÁÉÍÓÚÑ ]+\))?)', T)
    if m and 'place' not in out: out['place'] = m.group(1).strip().title()
    T2 = T.replace('OBRAS DE RESTAURACION', '').replace('OBRAS DE RESTAURACIÓN', '')
    out['estado'] = 'estado actual' if 'ESTADO ACTUAL' in T2 else 'restauración' if 'RESTAURACI' in T2 else None
    for name, rx in TYPES:
        if re.search(rx, T):
            out['type'] = name; break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('image'); ap.add_argument('--output', default='result')
    a = ap.parse_args()
    img = cv2.imread(a.image)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bw, norm = binarize(g)
    ws = words(norm)
    box, kodak = find_title_block(bw, ws)
    block = read_box(norm, box) if box else []
    fields = parse(block)
    source = 'title_block'
    sheet_fields = parse(text_lines([w for w in ws if w not in kodak]))
    fields['scales'] = fields.get('scales', []) + [v for v in sheet_fields['scales'] if v not in fields.get('scales', [])]
    if not box or 'type' not in fields or 'scale' not in fields:    # no block or incomplete: use the whole sheet
        more = sheet_fields
        for k, v in more.items():
            if v and not fields.get(k): fields[k] = v
        source = 'title_block+sheet' if box else 'sheet'
    kb = None
    if kodak:
        kb = [int(min(w['box'][0] for w in kodak)), int(min(w['box'][1] for w in kodak)), int(max(w['box'][2] for w in kodak)), int(max(w['box'][3] for w in kodak))]
    res = dict(file=os.path.basename(a.image), scan_card=kb, title_block=box, title_block_text=block, fields=fields, read_from=source)
    json.dump(res, open(a.output + '_sheet.json', 'w'), indent=1, ensure_ascii=False)
    o = img.copy()
    if box: cv2.rectangle(o, box[:2], box[2:], (40, 40, 220), 8)
    if kb: cv2.rectangle(o, tuple(kb[:2]), tuple(kb[2:]), (220, 120, 20), 6)
    lab = f"{fields.get('type', '?')}  {fields.get('scale', 'scale ?')}"
    cv2.putText(o, lab, (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (40, 40, 220), 6)
    cv2.imwrite(a.output + '_sheet.png', cv2.resize(o, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == '__main__':
    main()
