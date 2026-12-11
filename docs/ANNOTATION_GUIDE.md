# Annotation guide: hand-traced wall masks

A **wall mask** is an image of the same size as the scan, with every wall painted **white** on a **black**
background. It is the answer key: with it, the training notebook (Step 6) scores both the AI model and the
thickness rule. Later, the same masks will check and train the per-wall trust score.

**Goal: 20–30 of our own drawings**, as varied as possible (solid walls, thin double lines, 1-bit scans, curved
walls, different decades and countries).

## How to make one (GIMP or Krita, both free)

1. Open the scan. Do **not** resize, crop or rotate it: the mask must match it pixel for pixel.
2. Add a new layer on top, filled **black**, at about 50 % opacity, so you can still see the drawing.
3. Paint every wall **white** (100 % white, hard brush, no anti-aliasing if your program allows it):
   - fill the whole thickness of each wall, including walls drawn as two thin lines;
   - **leave openings black**: doors, windows, gaps;
   - do not paint furniture, stairs, hatching, dimension lines, texts or the title block.
4. Set the layer back to 100 % opacity, hide the scan, and export **only that layer** as PNG.
5. Name it `<scan name>_walls.png`, for example `planta_piso1.jpg` → `planta_piso1_walls.png`.

Tips: the rectangle and polygon selection tools are faster than the brush for straight walls (select, then fill
white). A small mistake on the edge of a wall does not matter: the score allows 2 px.

## Record for each drawing

Keep a short note next to each mask: where the scan comes from (archive, URL, catalogue), the scale if known, and
anything special (1-bit, stains, folds).

**Privacy**: cover owners' names and addresses in title blocks before sharing. Do not upload client drawings to
public places or to services that train on your data. Keep the scans and the masks in the team's private storage,
**not in this repository**.

## Using the masks

Training notebook, Step 6: upload the scans and their `_walls.png` masks together. For each drawing it shows the
scan, the AI walls and the rule walls side by side, and gives IoU, precision and recall for both.
