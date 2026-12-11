# Training the AI wall model

Notebook: `notebooks/Reconstructa_train_walls.ipynb`. Only needed to retrain or improve the model. Using the
model does **not** need this.

## What it does
1. Downloads **CubiCasa5K** (5,000 floor plans with walls labelled, about 5.5 GB, CC BY-NC-SA 4.0). It turns every
   plan into an image plus a wall mask and saves the result in **your Google Drive**
   (`Reconstructa_walls/cubicasa_prepared.zip`, about 2 GB), so later sessions skip this part.
2. Every training piece (512 px) is "aged" at random so that it looks like an old scan: yellowed paper, stains,
   folds, faded or thick lines, hatching, dotted 1-bit scans, blur, JPEG. In 30 % of the pieces the walls are
   emptied, so that only their outline is left (walls drawn as two thin lines).
3. Trains a small **U-Net** (about 7.8 million parameters): grey image in, wall probability per pixel out. The
   loss is cross-entropy plus Dice, the optimiser AdamW with a cosine schedule.
4. After every round it scores the model on held-out plans and saves `last.pt` (to resume) and `best.pt` in
   `Reconstructa_walls/model/`. If Colab disconnects, run Steps 1, 2, 3 and 5 again and it continues where it
   stopped.
5. Step 6 compares the model with the thickness rule on our own drawings (with hand-traced masks: see
   [ANNOTATION_GUIDE.md](ANNOTATION_GUIDE.md)).

## Needs
- A Colab **GPU**: *Runtime → Change runtime type → T4 GPU*. The free GPU runs out after about 2–3 hours a day.
- About 3 GB free in Google Drive.
- Time: the first preparation takes 30–40 min; then about 7 min per round. 20 rounds take about 2.5 hours.

## First model (27 Nov 2026)
4,151 training plans, 396 for validation. 20 rounds of 400 steps, batch 8. Best validation IoU **0.66**
(precision 0.74, recall 0.86), levelling off after round 13–14.

These numbers come from held-out CubiCasa plans aged like old scans, **not from our own drawings**. The IoU is
pixel-exact, so a wall drawn 1–2 px thicker lowers it even when the wall itself is right.

## Publishing a new model for everyone
The main notebook downloads `models/best.pt` from this repository. To publish a better model:
1. Download `Reconstructa_walls/model/best.pt` from your Drive.
2. Replace `models/best.pt` with it (on GitHub: open the `models` folder → *Add file → Upload files*; keep the exact
   file name `best.pt`), and add a line to `models/README.md` with the date, what changed and its scores.
3. Commit. From then on, the main notebook uses it. Older versions stay in the history of the file.

Keep the licence note: a model trained on CubiCasa5K is CC BY-NC-SA 4.0 (non-commercial, share-alike).
