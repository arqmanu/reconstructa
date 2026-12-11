"""Builds Reconstructa_AI.ipynb: one notebook for every tool, with the AI wall model.
Usage: python3 build_nb.py Reconstructa_AI.ipynb
(vectorize.py, facade.py, stairs.py, sheet.py, walls_data.py, walls_model.py, ifc_export.py in the same folder)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))       # the four programs must sit next to this script
MODULES = ('vectorize', 'facade', 'stairs', 'sheet', 'walls_data', 'walls_model', 'ifc_export')
src = {n: open(os.path.join(HERE, f'{n}.py')).read() for n in MODULES}


def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
def cc(s, form=True): return {"cell_type": "code", "metadata": ({"cellView": "form"} if form else {}),
                              "execution_count": None, "outputs": [], "source": s.splitlines(True)}


INTRO = """# Reconstructa AI · Old drawing sheet → DXF

Upload a scanned drawing sheet (PDF, JPG, PNG, GIF or TIFF). The notebook:
1. **Reads the title block** (cajetín): sheet type, scale, date, architect.
2. **Suggests the right tool** and the scale. You can change both.
3. Lets you **choose one drawing** of the sheet, by typing its position on a numbered grid.
4. Runs the tool and gives you a **DXF**, for plans also an **IFC**, and **check images**:
   - **plan**: walls (straight and curved), windows, doors, openings, rooms with m², stairs, texts.
     Walls are found by an **AI model** trained for this, by the older **thickness rule**, or by both;
     Every wall is a separate object with an ID and a **trust** colour (reliable / check / probably wrong);
   - **facade**: windows and their shadows (missing shadows added on their own layer), texts.

Run the cells **in order** with ▶. Steps 1 and 2 only once per session; for another sheet, go back to Step 3.
If Colab disconnects or gives you a new machine, start again from Step 1.

**The AI model** is one file, `best.pt` (about 30 MB), made by the notebook *Reconstructa_train_walls*. Step 2
downloads it by itself from the project's GitHub repository (or you upload your own, or fetch it from your Google Drive,
or work without it). Without the AI model everything still works, with the thickness rule. No GPU is needed:
with the AI it takes about a minute more per plan.

**Scale without measuring.** If the scan is a PDF (or an image that carries its resolution), the program works out the real size from the **drawing scale** (1:50, 1:100). If not, type one real measurement instead: the outer width of the building.

**Texts look like empty boxes in LibreCAD?** Switch off **View → Draft**.

---
## Known limitations (27 Nov 2026)
**Works reasonably well**
- Plans with **thick or solid black walls**, straight and curved; scale; deskewing.
- Rooms that are fully closed: area error around ±5 %.
- Title blocks in a ruled box: found in 10 of 12 test sheets.
- Facade windows and their shadows on clean scans; stairs drawn as evenly spaced treads.

**Known to fail**
- **Big lettering** (titles, stencil text) can still be taken for walls when the text reader misses it. Since 26 Nov, text that is read is removed before looking for walls.
- **Walls drawn as two thin lines** (outline only): missed by the thickness rule; the **AI model** finds most of them
  (first version, 27 Nov: on test plans it finds about 86 % of the walls; it can also mark terrace edges,
  hatched areas or furniture lines as walls).
- **Black-and-white (1-bit) scans** with a dotted grey background: dots and text are taken for walls.
- **Thin partition walls**: rooms can merge. **False openings** along furniture can split a room.
- **Photos** taken at an angle: no perspective correction yet.
- **Sheets with several drawings**: one sheet type only, and the drawing has to be chosen by hand (Step 5). If several scales are written, the program lists them and you choose.
- **Sections** and **roof plans** have no tool of their own yet.
- **Stairs**: on noisy scans, groups of parallel lines (hatching, text, dimension lines) can be taken for stairs.
- **Text reading** misreads some numbers (3↔2, 5↔3) and small lettering; the room colours help a human check, they do not replace it.

- **IFC** (since 11 Dec): one storey per run; heights are assumed (a plan has none); doors and windows sit in the gap between two walls and do not cut them; fire ratings and other data that old drawings do not carry are left out on purpose.
- **Wall trust v0** is a hand-made score, not yet learned from reviewed plans.

Tested on about 40 sheets of very different styles (Spain, Argentina, Italy, 1874–1991). Always look at the check image before using the DXF.
"""

cells = [
    md(INTRO),
    md("## Step 1 · Set up the programs\nClick ▶ on the seven cells below. They show nothing important."),
] + [cc(f"%%writefile {n}.py\n" + src[n], False) for n in MODULES] + [
    md("""## Step 2 · Install the tools and load the AI model
Choose where the AI model comes from, then click ▶ (about 30 seconds):
- `download from GitHub`: the model published in github.com/arqmanu/reconstructa, folder `models/` (nothing to do).
- `upload best.pt`: a **Choose files** button appears; pick a file `best.pt` on your computer (for example one you trained).
- `from my Google Drive`: allow access to your Drive; the file must be at `Reconstructa_walls/model/best.pt`
  (that is where the training notebook saves it).
- `no AI`: walls are found with the thickness rule only. Nothing to upload, no Drive."""),
    cc("""#@title Install (click ▶)
AI_MODEL_FROM = 'download from GitHub'  #@param ['download from GitHub', 'upload best.pt', 'from my Google Drive', 'no AI']
MODEL_URL = 'https://github.com/arqmanu/reconstructa/raw/main/models/best.pt'
!apt-get -qq update > /dev/null && apt-get -qq install -y tesseract-ocr tesseract-ocr-spa poppler-utils > /dev/null && echo 'Text reader and PDF tools installed.'
import os, shutil, subprocess
AI_MODEL = None
if AI_MODEL_FROM == 'download from GitHub':
    r = subprocess.run(['wget', '-q', '-O', 'best.pt', MODEL_URL])
    if r.returncode == 0 and os.path.getsize('best.pt') > 1e6:
        AI_MODEL = 'best.pt'
    else:
        print('⚠ Could not download the AI model from GitHub.')
elif AI_MODEL_FROM == 'upload best.pt':
    from google.colab import files
    print('Choose the file best.pt on your computer:')
    got = [k for k in files.upload() if k.lower().endswith('.pt')]
    if got:
        os.replace(got[0], 'best.pt'); AI_MODEL = 'best.pt'
    else:
        print('⚠ No .pt file was chosen.')
elif AI_MODEL_FROM == 'from my Google Drive':
    from google.colab import drive
    drive.mount('/content/drive')
    found = '/content/drive/MyDrive/Reconstructa_walls/model/best.pt'
    if os.path.exists(found):
        shutil.copy(found, 'best.pt'); AI_MODEL = 'best.pt'
    else:
        print('⚠ No AI model in your Drive at Reconstructa_walls/model/best.pt.')
if AI_MODEL:
    import torch, walls_model
    try:
        walls_model.load(AI_MODEL)
        print('AI model ready' + (' (with GPU).' if torch.cuda.is_available() else ' (no GPU: about a minute more per plan).'))
    except Exception as e:
        AI_MODEL = None
        print('⚠ That file is not a Reconstructa wall model (' + str(e)[:80] + ').')
if not AI_MODEL:
    print('Walls will be found with the thickness rule (no AI).')"""),
    md("## Step 3 · Upload the sheet\nClick ▶, then **Choose files**, and pick one sheet."),
    cc("""#@title Upload (click ▶)
from google.colab import files
import subprocess, os, cv2, numpy as np
from PIL import Image
uploaded = files.upload()
SHEET = list(uploaded)[0]
SHEET_DPI = None
if SHEET.lower().endswith('.pdf'):
    from facade import load
    img, SHEET_DPI = load(SHEET, None)
else:
    im = Image.open(SHEET)
    SHEET_DPI = (im.info.get('dpi') or (None,))[0]
    if SHEET_DPI and SHEET_DPI < 100: SHEET_DPI = None      # 72/96 dpi = screen value, not the scan
    img = cv2.cvtColor(np.array(im.convert('RGB')), cv2.COLOR_RGB2BGR)
from facade import auto_orient
img, TURNED = auto_orient(img)                  # turn the sheet so that its text reads normally
cv2.imwrite('sheet.png', img)
if TURNED: print(f'The sheet was turned {TURNED}° so that its text reads normally.')
print(f'Sheet received: {SHEET} · {img.shape[1]} x {img.shape[0]} px · scan resolution: ' +
      (f'{SHEET_DPI:.0f} dpi' if SHEET_DPI else 'unknown or not reliable (you will type a measurement instead)'))"""),
    md("## Step 4 · Read the title block\nClick ▶. The red box is the title block found; the line on top says what the program read. Wait 30–90 seconds."),
    cc("""#@title Read the title block (click ▶)
import json
from IPython.display import Image as Show, display
r = subprocess.run(['python3', 'sheet.py', 'sheet.png', '--output', 'sheet'], capture_output=True, text=True)
info = json.load(open('sheet_sheet.json')) if r.returncode == 0 else {'fields': {}, 'title_block': None}
F = info['fields']
SUGGESTED_TOOL = {'ELEVATION': 'facade', 'PLAN': 'plan', 'ROOF_PLAN': 'plan', 'ROOF_STRUCTURE': 'plan'}.get(F.get('type'), 'plan')
SCALES = [int(v.split(':')[1]) for v in F.get('scales', [])]
SUGGESTED_SCALE = int(F['scale'].split(':')[1]) if F.get('scale') and int(F['scale'].split(':')[1]) in SCALES else (SCALES[0] if SCALES else 0)

def grid(img, box=None, width=1100):
    # sheet with a numbered grid (percent of width and height) to read the crop numbers
    s = width / img.shape[1]; v = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = v.shape[:2]
    for k in range(0, 101, 5):
        x, y = int((w - 1) * k / 100), int((h - 1) * k / 100)
        c, t = ((0, 150, 0), 2) if k % 10 == 0 else ((150, 220, 150), 1)
        cv2.line(v, (x, 0), (x, h), c, t if k % 10 == 0 else 1); cv2.line(v, (0, y), (w, y), c, t if k % 10 == 0 else 1)
        if k % 10 == 0:
            cv2.putText(v, str(k), (x + 3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 230), 2)
            cv2.putText(v, str(k), (3, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 230), 2)
    if box:
        x0, y0, x1, y1 = [int(round(p * (w - 1) / 100)) for p in (box[0], box[2], box[1], box[3])]
        cv2.rectangle(v, (x0, y0), (x1, y1), (230, 60, 0), 4)
    return v
print('Title block found:', 'yes' if info.get('title_block') else 'no')
for k, label in [('type', 'Sheet type'), ('scale', 'Scale'), ('date', 'Date'), ('architect', 'Architect'), ('place', 'Place'), ('estado', 'State')]:
    if F.get(k): print(f'  {label}: {F[k]}')
if F.get('type') in ('SECTION', 'ROOF_PLAN', 'ROOF_STRUCTURE'):
    print(f"  Note: there is no tool for {F['type'].lower().replace('_', ' ')} sheets yet; 'plan' is the closest.")
print(f'Suggested tool: {SUGGESTED_TOOL} · suggested scale: ' + (f'1:{SUGGESTED_SCALE}' if SUGGESTED_SCALE else 'not read'))
if len(SCALES) > 1:
    print('⚠ Several scales are written on this sheet: ' + ', '.join(f'1:{v}' for v in SCALES) +
          '. Check which one belongs to the drawing you will crop, and type it in Step 5.')
display(Show('sheet_sheet.png', width=800))
cv2.imwrite('grid.png', grid(cv2.imread('sheet.png')))
print('The same sheet with a grid: use the numbers to choose the part to crop in Step 5.')
display(Show('grid.png'))"""),
    md("""## Step 5 · Choose the tool, the scale and the part of the sheet
- **TOOL**: `auto` uses the suggestion above; or choose `plan` or `facade` yourself.
- **SCALE**: 0 uses the suggested scale; otherwise type it (100 for 1:100). If Step 4 found several scales, type the one of the drawing you crop.
- **WIDTH_METRES**: only if the scan resolution is unknown, or to override it: the outer width of the building in the part you crop. Leave 0 otherwise.
- **WALLS** (plans only): who finds the walls.
  - `auto`: the AI model and the thickness rule are compared; if the rule misses most walls (thin-line drawings), only the AI is used, otherwise both together.
  - `ai`: only the AI model. · `ai + rule`: both together. · `rule`: only the thickness rule (as before 27 Nov).
- **AI_ZOOM**: the AI knows walls 6–30 px thick. If it misses walls that are drawn very thin in a large image, try 2; if walls are very thick, try 0.5.
- **EXPORT_IFC** (plans only): also write an **IFC** file: one IfcWall per wall, doors, windows, rooms (IfcSpace) with the names and areas read, in one storey called **STOREY_NAME**. A floor plan has no heights, so the storey is **STOREY_HEIGHT** metres high and doors and windows get standard heights; the IFC says so in each element.
- **The part of the sheet**: read the numbers on the grid of Step 4 (red numbers, percent of the sheet) and type where the drawing **starts and ends**:
  - **FROM_LEFT / TO_RIGHT**: the numbers along the top edge (left and right side of the drawing);
  - **FROM_TOP / TO_BOTTOM**: the numbers down the left edge (top and bottom of the drawing).
  The whole sheet is 0, 100, 0, 100. Click ▶: the **blue box** shows what will be processed. Adjust and click ▶ again until it holds only the drawing you want."""),
    cc("""#@title Settings (change, then click ▶)
TOOL = 'auto'  #@param ['auto', 'plan', 'facade']
SCALE = 0  #@param {type:"integer"}
WIDTH_METRES = 0.0  #@param {type:"number"}
WALLS = 'auto'  #@param ['auto', 'ai', 'ai + rule', 'rule']
AI_ZOOM = 1.0  #@param {type:"number"}
EXPORT_IFC = True  #@param {type:"boolean"}
STOREY_NAME = 'Level 0'  #@param {type:"string"}
STOREY_HEIGHT = 2.8  #@param {type:"number"}
FROM_LEFT = 0  #@param {type:"number"}
TO_RIGHT = 100  #@param {type:"number"}
FROM_TOP = 0  #@param {type:"number"}
TO_BOTTOM = 100  #@param {type:"number"}
tool = SUGGESTED_TOOL if TOOL == 'auto' else TOOL
scale = SCALE or SUGGESTED_SCALE
img = cv2.imread('sheet.png'); H, W = img.shape[:2]
L, R = sorted((max(0, min(100, FROM_LEFT)), max(0, min(100, TO_RIGHT))))
T, B = sorted((max(0, min(100, FROM_TOP)), max(0, min(100, TO_BOTTOM))))
if (L, R, T, B) != (FROM_LEFT, TO_RIGHT, FROM_TOP, TO_BOTTOM):
    print('Note: the numbers were put in order / kept between 0 and 100.')
x0, x1, y0, y1 = int(W * L / 100), int(W * R / 100), int(H * T / 100), int(H * B / 100)
if x1 - x0 < 20 or y1 - y0 < 20:
    raise SystemExit('The part chosen is empty: check the four numbers.')
cv2.imwrite('work.png', img[y0:y1, x0:x1])
cv2.imwrite('crop_preview.png', grid(img, (L, R, T, B)))
if WIDTH_METRES > 0:
    how = f'from the width you typed ({WIDTH_METRES} m)'
elif SHEET_DPI and scale:
    how = f'from the scan ({SHEET_DPI:.0f} dpi) and the scale 1:{scale}'
else:
    how = None
print(f'Tool: {tool} · scale: ' + (f'1:{scale}' if scale else 'none') + ' · real size ' + (how or 'UNKNOWN'))
print(f'Part of the sheet: from {L} to {R} across, from {T} to {B} down.')
if not how:
    print('⚠ Type the SCALE (if the scan resolution is known) or WIDTH_METRES, then click ▶ again.')
if tool == 'facade' and not (SHEET_DPI and scale):
    print('⚠ The facade tool needs the scale and a scan with known resolution (a PDF scan).')
display(Show('crop_preview.png'))"""),
    md("""## Step 6 · Run
Click ▶ and wait (30 seconds to a few minutes).

**Plan** check image: red = walls, blue = windows, green = doors, yellow = plain openings; rooms coloured by how their area matches the area written on the plan (green <5 %, orange 5–15 %, red >15 %, purple = two rooms merged, grey = not checked).

**Wall trust** image: every wall is a separate object with an ID (WALL-001…), coloured by how much it can be trusted: **green** reliable, **orange** check, **red** probably wrong. Trust v0 combines how sure the AI is, whether the thickness rule agrees, whether both ends meet another wall or an opening, and length. It is a first, hand-made score: it tells you where to look first, it does not prove a wall is right. The same IDs are in the DXF (layers WALL_PIECES and WALL_IDS, switched off) and in the IFC.

A last image shows the **stairs** found.

**Facade** check image: blue boxes = windows; grey = shadow drawn on the plan; **red = shadow added** so that windows of the same type match; V1, V2… = window types."""),
    cc("""#@title Run (click ▶)
assert how, 'Go back to Step 5: the scale or the width is missing.'
OUT = []
if tool == 'plan':
    cmd = ['python3', 'vectorize.py', 'work.png', '--output', 'result']
    cmd += ['--width', str(WIDTH_METRES)] if WIDTH_METRES > 0 else ['--ppm', str(SHEET_DPI / 0.0254 / scale)]
    NAME = os.path.splitext(SHEET)[0] + ('' if (L, R, T, B) == (0, 100, 0, 100) else f'_part_{L}-{R}_{T}-{B}')
    cmd += ['--name', NAME]
    if EXPORT_IFC:
        cmd += ['--ifc', '--storey', STOREY_NAME, '--storey-height', str(STOREY_HEIGHT)]
    walls = 'rule'
    if WALLS != 'rule' and AI_MODEL:
        import walls_model as WM
        print('The AI model is looking for walls...')
        g = cv2.imread('work.png', 0)
        prob = WM.predict(WM.load(AI_MODEL), g, AI_ZOOM)
        cv2.imwrite('work_ai_walls.png', (prob * 255).astype(np.uint8))   # grey = how sure the AI is (white = wall)
        ai = ((prob >= 0.5) * 255).astype(np.uint8)
        rule = WM.rule_mask(g)
        # share of the AI walls that the rule also fills (a wall drawn as two thin lines is mostly empty for the rule)
        found_by_rule = float((ai[cv2.dilate(rule, np.ones((3, 3), np.uint8)) > 0] > 0).sum() / max((ai > 0).sum(), 1))
        if not ai.any():
            print('The AI model found no walls here: the thickness rule is used.')
        elif WALLS == 'auto':
            walls = 'ai' if found_by_rule < 0.5 else 'both'
            print(f'The thickness rule finds {found_by_rule:.0%} of the walls the AI finds: using ' +
                  ('the AI only.' if walls == 'ai' else 'both together.'))
        else:
            walls = {'ai': 'ai', 'ai + rule': 'both'}[WALLS]
        if walls != 'rule':
            cmd += ['--walls-mask', 'work_ai_walls.png', '--walls', walls]
    elif WALLS != 'rule':
        print('No AI model loaded (Step 2): the thickness rule is used.')
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 and walls != 'rule':
        print('With the AI walls it did not work (' + (r.stderr.strip().splitlines() or [r.stdout])[-1] + '); trying the thickness rule...')
        walls = 'rule'
        r = subprocess.run(cmd[:cmd.index('--walls-mask')], capture_output=True, text=True)
    if r.returncode != 0:
        print('Could not vectorize this drawing:', (r.stderr.strip().splitlines() or [r.stdout])[-1])
    else:
        m = json.load(open('result_metrics.json'))
        print({'rule': 'Walls found by the thickness rule.', 'ai': 'Walls found by the AI model.',
               'both': 'Walls found by the AI model and the thickness rule together.'}[walls])
        print(f"Walls: {m['cleaned']['segments']} straight pieces" + (f" + curved walls ({m['outline_pieces']['arcs']} arcs)" if m.get('curved_walls') else '')
              + f" · windows {m['windows']} · doors {m['doors']} · plain openings {m['plain_openings']} · rooms {len(m['rooms'])}")
        st = [x['status'] for x in m['rooms']]
        print('Rooms checked against the plan: ' + (', '.join(f'{k}: {st.count(k)}' for k in ['OK', 'CHECK', 'WRONG', 'MERGED'] if st.count(k)) or 'none'))
        display(Show('result_check.png', width=900)); OUT += ['result.dxf', 'result_check.png', 'result_trust.png']
        n = m.get('trust', {})
        print(f"Wall trust: reliable {n.get('HIGH', 0)} · check {n.get('MEDIUM', 0)} · probably wrong {n.get('LOW', 0)}")
        display(Show('result_trust.png', width=900))
        if m.get('ifc'):
            i = m['ifc']
            print(f"IFC: {i['walls']} walls, {i['doors']} doors, {i['windows']} windows, {i['plain_openings']} plain openings, "
                  f"{i['spaces']} rooms, storey '{STOREY_NAME}'" + (' · ⚠ ' + '; '.join(i['problems'][:3]) if i['problems'] else ''))
            OUT += ['result.ifc']
    if SHEET_DPI and scale:
        r2 = subprocess.run(['python3', 'stairs.py', 'work.png', '--scale', str(scale), '--dpi', str(SHEET_DPI), '--output', 'stairs', '--no-ocr'], capture_output=True, text=True)
        if r2.returncode == 0:
            s = json.load(open('stairs_metrics.json'))['stairs']
            print(f'Stairs found: {len(s)}' + ''.join(f"\\n  {k}: {x['treads']} treads, tread depth {x['tread_depth_m']} m, width {x['width_m']} m" for k, x in enumerate(s, 1)))
            if s: display(Show('stairs_check.png', width=900)); OUT += ['stairs.dxf']
    else:
        print('Stairs: skipped (they need the scale and the scan resolution).')
else:
    r = subprocess.run(['python3', 'facade.py', 'work.png', '--scale', str(scale), '--dpi', str(SHEET_DPI), '--output', 'result'], capture_output=True, text=True)
    if r.returncode != 0:
        print('Could not process this facade:', (r.stderr.strip().splitlines() or [r.stdout])[-1])
    else:
        m = json.load(open('result_metrics.json'))
        print(f"Windows: {m['windows']} · with shadow on the plan: {m['with_shadow']} · shadows added: {m['shadows_added']}")
        for t in m['types']:
            print(f"  {t['name']}: {t['count']} windows, {t['panes']} panes, {t['width_m']} x {t['height_m']} m" + (f" · shadow taken from {t['shadow_from']}" if t.get('shadow_from') else ''))
        display(Show('result_check.png', width=900)); OUT += ['result.dxf', 'result_check.png']"""),
    md("""## Step 7 · Check the IFC (optional)
Click ▶ to open the IFC with **IfcOpenShell**, the standard library for IFC (installed the first time, about 30 seconds).
It lists what is in the file and runs IfcOpenShell's own validation against the IFC4 schema."""),
    cc("""#@title Check the IFC (click ▶)
if not os.path.exists('result.ifc'):
    print('No IFC in this run (plans only, with EXPORT_IFC ticked).')
else:
    try:
        import ifcopenshell
    except ImportError:
        subprocess.run(['pip', 'install', '-q', 'ifcopenshell'], check=True); import ifcopenshell
    import ifcopenshell.validate, ifcopenshell.util.element as UE, logging
    f = ifcopenshell.open('result.ifc')
    print('Schema:', f.schema, '·', len(list(f)), 'entities')
    for c in ('IfcBuildingStorey', 'IfcWall', 'IfcDoor', 'IfcWindow', 'IfcVirtualElement', 'IfcSpace'):
        print(f'  {c}: {len(f.by_type(c))}')
    w = f.by_type('IfcWall')[0]
    print('Example:', w.Name, w.GlobalId, UE.get_psets(w).get('Pset_ReconstructaWall'))
    log = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(f, log)
    print('Validation: ' + ('no errors' if not log.statements else f'{len(log.statements)} problems, first ones:'))
    for st in log.statements[:5]: print('  ', st.get('message', st))"""),
    md("## Step 8 · Download\nClick ▶ to download the DXF file(s), the IFC and the check images."),
    cc("""#@title Download (click ▶)
base = os.path.splitext(SHEET)[0] + '_' + tool
for f in OUT:
    dst = base + ('_' + f if not f.startswith('result') else f[len('result'):])
    os.replace(f, dst); files.download(dst)"""),
    md("---\nAnother sheet? Go back to **Step 3**.\n\nReconstructa AI"),
]
nb = {"nbformat": 4, "nbformat_minor": 0, "metadata": {"colab": {"provenance": [], "toc_visible": True},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}, "cells": cells}
json.dump(nb, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
print('cells', len(cells))
