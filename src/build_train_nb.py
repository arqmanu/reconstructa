"""Builds Reconstructa_train_walls.ipynb (wall model training, Google Colab).
Usage: python3 build_train_nb.py Reconstructa_train_walls.ipynb   (walls_data.py and walls_model.py in the same folder)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
src = {n: open(os.path.join(HERE, f'{n}.py')).read() for n in ('walls_data', 'walls_model')}


def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.splitlines(True)}
def cc(s, form=True): return {"cell_type": "code", "metadata": ({"cellView": "form"} if form else {}),
                              "execution_count": None, "outputs": [], "source": s.splitlines(True)}


INTRO = """# Reconstructa · Train the wall model (AI)

The rule-based vectorizer finds walls drawn **thick or solid**, but misses walls drawn as **two thin lines**,
and gets confused by dotted 1-bit scans and hatching. This notebook trains an AI model that marks, pixel by
pixel, **what is wall**. Later, `vectorize.py` can use its result instead of the thickness rule.

**How it learns**
1. **Data:** CubiCasa5K, 5,000 floor plans with their walls drawn as labels (Zenodo, about 5.5 GB).
2. **Ageing:** every training piece is made to look like an old scan: yellowed paper, stains, folds,
   faded lines, hatching, dotted scans, blur. Some walls are emptied so only their outline is left.
3. **Model:** a small U-Net (a standard network for marking pixels), trained on a free Colab GPU.
4. **Test:** on **our own plans**, side by side with today's rule. If you upload a hand-drawn wall mask,
   both get a score.

**Before you start:** *Runtime → Change runtime type → T4 GPU → Save.*

**Time:** the first time, Step 3 takes about 30–40 minutes (download and preparation); after that about
2 minutes, because the prepared data is kept in your Google Drive (it needs about 2–3 GB free there).
Training: a few minutes per round.

**If Colab disconnects** (it does after a while on the free plan): run Steps 1, 2, 3 and 5 again.
Training **continues where it stopped**: everything is saved in your Drive after every round.

**Licence:** CubiCasa5K is CC BY-NC-SA 4.0 (non-commercial, share alike). A model trained on it carries the
same limits: fine for the master's project, not for selling.

Run the cells **in order** with ▶.
"""

cells = [
    md(INTRO),
    md("## Step 1 · Connect Google Drive and check the GPU\nClick ▶ and allow access to your Drive. Results and the model are kept in the folder **Reconstructa_walls** of your Drive."),
    cc("""#@title Connect Drive and check the GPU (click ▶)
from google.colab import drive
import os, shutil, subprocess
drive.mount('/content/drive')
ROOT = '/content/drive/MyDrive/Reconstructa_walls'
os.makedirs(ROOT, exist_ok=True)
try:
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
except FileNotFoundError:                     # no GPU in this runtime
    gpu = ''
print('Drive folder:', ROOT)
print('GPU:', gpu if gpu else 'NONE. Go to Runtime → Change runtime type → T4 GPU, then run this cell again.')
print(f"Free space in this Colab machine: {shutil.disk_usage('/content').free / 1e9:.0f} GB")"""),
    md("## Step 2 · Set up the programs\nClick ▶ on the two cells below. They show nothing important."),
] + [cc(f"%%writefile {n}.py\n" + src[n], False) for n in ('walls_data', 'walls_model')] + [
    md("""## Step 3 · Get the training data
Click ▶. **The first time** it downloads CubiCasa5K (about 5.5 GB), turns each plan into an image and a wall
mask, and saves the result in your Drive (about 30–40 minutes in total). **Next times** it only copies it back
from your Drive (about 2 minutes).

At the end you see three plans with their walls in red: **the red must lie on the walls of the drawing.**
If it is shifted or the wrong size, stop here and tell the team: the labels are not being read right."""),
    cc("""#@title Get the training data (click ▶)
import csv, glob, time, cv2, numpy as np
from collections import Counter
from IPython.display import Image as Show, display
import walls_data as D
DATA = '/content/prep'
RAW = '/content/cubicasa_raw'
ZIP = '/content/cubicasa5k.zip'
SAVED = f'{ROOT}/cubicasa_prepared.zip'
URL = 'https://zenodo.org/records/2613548/files/cubicasa5k.zip?download=1'
t0 = time.time()
if os.path.exists(f'{DATA}/index.csv'):
    print('The prepared data is already here.')
elif os.path.exists(SAVED):
    print('Copying the prepared data from your Drive...')
    subprocess.run(['unzip', '-q', '-o', SAVED, '-d', '/content'], check=True)
else:
    if shutil.disk_usage('/content').free < 20e9:
        raise SystemExit('Less than 20 GB free in this Colab machine: use a GPU runtime (they have more disk) and try again.')
    have_raw = os.path.isdir(RAW) and bool(D.find_samples(RAW))
    if not have_raw:
        print('1/3 Downloading CubiCasa5K (about 5.5 GB, 5-15 minutes)...')
        r = subprocess.run(['wget', '-c', '-q', '--show-progress', '--progress=bar:force:noscroll', URL, '-O', ZIP])
        if r.returncode != 0:
            raise SystemExit('The download failed. Run this cell again: it continues where it stopped.')
        print('   Checking the download...')
        md5 = subprocess.run(['md5sum', ZIP], capture_output=True, text=True).stdout.split()[0]
        if md5 != '0ce0b203d1e3c125b51087b219bd23b9':
            raise SystemExit('The download is incomplete or damaged. Run: !rm /content/cubicasa5k.zip  and then this cell again.')
        print('   Unzipping...')
        r = subprocess.run(['unzip', '-q', '-o', ZIP, '-d', RAW])
        if r.returncode != 0:
            raise SystemExit('The zip file could not be opened. Run: !rm /content/cubicasa5k.zip  and then this cell again.')
    print('2/3 Turning the plans into images and wall masks (15-25 minutes)...')
    rows = D.prepare(RAW, DATA, max_side=2048, workers=os.cpu_count() or 2,
                     progress=lambda i, n: print(f'   {i} of {n} plans'))
    print('3/3 Saving the prepared data in your Drive, for next time (a few minutes)...')
    subprocess.run(f'cd /content && rm -f prep.zip && zip -0 -qr prep.zip prep && cp prep.zip "{SAVED}"', shell=True, check=True)
rows = list(csv.DictReader(open(f'{DATA}/index.csv')))
use = Counter(r['split'] for r in rows if r['use'] == 'yes')
print(f'Done in {(time.time() - t0) / 60:.0f} min. Plans ready: training {use["train"]}, checking {use["val"]}, final test {use["test"]}; '
      f'set aside (labels did not match the drawing): {sum(r["use"] != "yes" for r in rows)}.')
if use['train'] < 1000:
    print('⚠ Far fewer plans than expected (about 4,000 for training). Something went wrong reading CubiCasa: tell the team.')
print('Typical wall thickness in these plans:', round(float(np.median([float(r['wall_px']) for r in rows if r['use'] == 'yes'])), 1), 'px')
ex = D.read_index(DATA, 'train')[:3]
views = []
for r in ex:
    g = cv2.imread(f"{DATA}/train/{r['key']}_img.png", 0); m = cv2.imread(f"{DATA}/train/{r['key']}_mask.png", 0)
    v = D.overlay(g, m); views.append(cv2.resize(v, (600, int(600 * v.shape[0] / v.shape[1]))))
h = max(v.shape[0] for v in views)
cv2.imwrite('examples.jpg', np.hstack([cv2.copyMakeBorder(v, 0, h - v.shape[0], 0, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for v in views]))
display(Show('examples.jpg'))"""),
    md("""## Step 4 · Look at the training pieces
Click ▶ to see 8 pieces exactly as the model will see them: aged like old scans, walls 6–30 px thick.
Top row: the image. Bottom row: the same with the walls it must find in red. Click ▶ again for others."""),
    cc("""#@title Show 8 training pieces (click ▶)
rng = np.random.default_rng()
rs = D.read_index(DATA, 'train')
tops, bottoms = [], []
for _ in range(8):
    r = rs[int(rng.integers(len(rs)))]
    g = cv2.imread(f"{DATA}/train/{r['key']}_img.png", 0); m = cv2.imread(f"{DATA}/train/{r['key']}_mask.png", 0)
    x, y = D.crop(g, m, r['wall_px'], 512, rng)
    tops.append(cv2.resize(cv2.cvtColor(x, cv2.COLOR_GRAY2BGR), (256, 256))); bottoms.append(cv2.resize(D.overlay(x, y), (256, 256)))
cv2.imwrite('pieces.jpg', np.vstack([np.hstack(tops[:4]), np.hstack(bottoms[:4]), np.hstack(tops[4:]), np.hstack(bottoms[4:])]))
display(Show('pieces.jpg'))"""),
    md("""## Step 5 · Train
- **QUICK_TEST**: tick it the **first time**. It trains for about a minute only, to check that everything works.
  Then untick it and click ▶ again for the real training.
- **ROUNDS**: how many rounds. 20 rounds ≈ 1–1.5 hours on a T4. You can stop at any time (■) and continue later.
- **START_FRESH**: tick only to throw away the saved training and start again.

After each round the model is checked on plans it does not train on. **IoU** is the overlap between the walls it
marks and the true walls (1 = perfect). It should rise round after round and then level off."""),
    cc("""#@title Train (change the settings, then click ▶)
QUICK_TEST = True  #@param {type:"boolean"}
ROUNDS = 20  #@param {type:"integer"}
STEPS_PER_ROUND = 400  #@param {type:"integer"}
BATCH = 8  #@param {type:"integer"}
START_FRESH = False  #@param {type:"boolean"}
import walls_model as M
if QUICK_TEST:
    OUTDIR = f'{ROOT}/quick_test'
    model, hist = M.train(DATA, OUTDIR, epochs=1, steps=20, batch=BATCH, val_crops=32, fresh=True)
    print('\\nQuick test passed. Untick QUICK_TEST and click ▶ again to train for real.')
else:
    OUTDIR = f'{ROOT}/model'
    model, hist = M.train(DATA, OUTDIR, epochs=ROUNDS, steps=STEPS_PER_ROUND, batch=BATCH, fresh=START_FRESH)
    if hist:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
        ax[0].plot([h['round'] for h in hist], [h['loss'] for h in hist], 'o-'); ax[0].set_title('Training loss (lower is better)')
        ax[1].plot([h['round'] for h in hist], [h['val_iou'] for h in hist], 'o-', color='tab:green'); ax[1].set_title('Validation IoU (higher is better)')
        for a in ax: a.set_xlabel('round'); a.grid(alpha=.3)
        plt.tight_layout(); plt.savefig(f'{OUTDIR}/training_curve.png', dpi=120); plt.show()
        b = max(hist, key=lambda h: h['val_iou'])
        print(f"Best model: round {b['round']}, validation IoU {b['val_iou']:.3f} (precision {b['val_precision']:.2f}, recall {b['val_recall']:.2f}). Saved as {OUTDIR}/best.pt")"""),
    md("""## Step 6 · Try it on our own plans
Click ▶ and choose one or more **plan images** (JPG, PNG, GIF, TIFF; one floor plan each, cropped like for the
vectorizer). Optional: for any plan, also upload a **hand-drawn wall mask** with the same name plus `_walls.png`
(for example `first_floor.jpg` and `first_floor_walls.png`): **white walls on black**, same size as the plan.
Then both the model and today's rule get a score.

- **SCALE**: the model knows walls 6–30 px thick. If the walls in your scan are much thicker, try 0.5;
  if much thinner, try 2.
- **THRESHOLD**: from 0 to 1; higher = only the walls it is surest about.

Result for each plan: **left** the scan · **middle** the AI model (red) · **right** today's rule (blue).
Everything is also saved in your Drive, in `Reconstructa_walls/tests/`.

**No GPU needed here.** To only try the model (for example when Colab says the GPU limit is reached), choose
*Connect without GPU* and run Steps 1, 2 and 6: Step 3 is not needed. Each plan takes about a minute."""),
    cc("""#@title Try on our plans (change the settings, then click ▶)
SCALE = 1.0  #@param {type:"number"}
THRESHOLD = 0.5  #@param {type:"number"}
from google.colab import files
from PIL import Image
from IPython.display import Image as Show, display
import csv, datetime, cv2, numpy as np, torch
import walls_data as D, walls_model as M
W = f'{ROOT}/model/best.pt' if os.path.exists(f'{ROOT}/model/best.pt') else f'{ROOT}/quick_test/best.pt'
if not os.path.exists(W):
    raise SystemExit('No trained model yet: run Step 5 first.')
if 'quick_test' in W:
    print('⚠ Using the QUICK TEST model: results will be poor. Train for real in Step 5 first.')
net = M.load(W)
up = files.upload()
OUT = f"{ROOT}/tests/{datetime.date.today()}"; os.makedirs(OUT, exist_ok=True)
def grey(path):
    return np.array(Image.open(path).convert('L'))
def side(views, h=700):
    vs = [cv2.resize(v, (int(h * v.shape[1] / v.shape[0]), h)) for v in views]
    return np.hstack([cv2.copyMakeBorder(v, 0, 0, 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for v in vs])
table = []
stems = {k.lower().rsplit('.', 1)[0] for k in up}
for name in up:
    stem = name.lower().rsplit('.', 1)[0]
    if stem.endswith('_walls') and stem[:-len('_walls')] in stems:
        continue                              # a hand-drawn mask of another uploaded plan, not a plan
    base = name.rsplit('.', 1)[0]
    g = grey(name)
    prob = M.predict(net, g, SCALE)
    ai = ((prob >= THRESHOLD) * 255).astype(np.uint8)
    rule = M.rule_mask(g)
    cv2.imwrite(f'{OUT}/{base}_ai_walls.png', ai); cv2.imwrite(f'{OUT}/{base}_rule_walls.png', rule)
    img = side([cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), D.overlay(g, ai, (0, 0, 230)), D.overlay(g, rule, (230, 90, 0))])
    cv2.imwrite(f'{OUT}/{base}_compare.jpg', img)
    print(f'\\n{name}: scan · AI model (red) · today\\'s rule (blue)')
    display(Show(f'{OUT}/{base}_compare.jpg', width=1100))
    truth = [k for k in up if k.lower().rsplit('.', 1)[0] == base.lower() + '_walls']
    if truth:
        t = grey(truth[0])
        if t.shape != g.shape:
            print(f'  The mask {truth[0]} is not the same size as the plan ({t.shape[1]}x{t.shape[0]} vs {g.shape[1]}x{g.shape[0]}): no score.')
            continue
        t = (t > 127).astype(np.uint8) * 255
        a, r = M.scores(ai, t), M.scores(rule, t)
        table.append(dict(plan=name, ai_iou=a['iou'], ai_precision=a['precision'], ai_recall=a['recall'],
                          rule_iou=r['iou'], rule_precision=r['precision'], rule_recall=r['recall']))
        print(f"  AI model:     IoU {a['iou']:.2f} · precision {a['precision']:.2f} · recall {a['recall']:.2f}")
        print(f"  Today's rule: IoU {r['iou']:.2f} · precision {r['precision']:.2f} · recall {r['recall']:.2f}")
if table:
    with open(f'{OUT}/scores.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, list(table[0])); w.writeheader(); w.writerows(table)
    print(f'\\nScores saved in {OUT}/scores.csv (precision and recall allow 2 px on the wall edges).')
print(f'\\nAll results saved in your Drive: {OUT}')"""),
    md("""## Step 7 · Where everything is
In your Google Drive, folder **Reconstructa_walls**:
- `model/best.pt`: the best model (to use later with the vectorizer); `model/history.csv` and `training_curve.png`: how training went;
- `tests/<date>/`: for each plan, the AI walls, the rule walls, the comparison image and `scores.csv`;
- `cubicasa_prepared.zip`: the prepared training data (about 2 GB). Delete it only if you need the space.

---
Reconstructa prototype · M10 FMP"""),
]
nb = {"nbformat": 4, "nbformat_minor": 0,
      "metadata": {"colab": {"provenance": [], "toc_visible": True, "gpuType": "T4"}, "accelerator": "GPU",
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "cells": cells}
json.dump(nb, open(sys.argv[1], 'w'), ensure_ascii=False, indent=1)
print('cells', len(cells))
