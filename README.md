# Reconstructa

**Old scanned architectural drawings → DXF and IFC.**
Upload a scanned sheet (PDF or image). Reconstructa reads the title block, straightens the sheet, and turns a
floor plan into walls, doors, windows and rooms, or a facade into windows and shadows. You get a **DXF** for CAD,
an **IFC** for BIM, and **check images** that show what to review.

Walls are found by an **AI model** trained for old drawings, by a **thickness rule**, or by both. Every wall is a
separate object with an ID and a **trust** colour: green = reliable, orange = check, red = probably wrong.

Part of the final master's project (FMP) of the MAICEN master, module M10, 2026.

![The AI model finds the walls of a plan drawn in thin, faint lines; the thickness rule finds none](docs/images/abbey_AI_vs_rule.jpg)

---

## Start here

| | Open in Google Colab | What it is for |
|---|---|---|
| **Main notebook** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arqmanu/reconstructa/blob/main/notebooks/Reconstructa_AI.ipynb) | Turn a scanned sheet into DXF + IFC. **This is the one to use.** |
| Training notebook | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arqmanu/reconstructa/blob/main/notebooks/Reconstructa_train_walls.ipynb) | Train (or retrain) the AI wall model. Needs a GPU and a Google Drive. Only if you want to improve the model. |

Nothing to install. You need a Google account to run Colab, and nothing else: the main notebook downloads the
AI model by itself.

**Quick start (main notebook)**
1. Click the badge above. In Colab: *File → Save a copy in Drive* if you want to keep your own copy (optional).
2. Run the cells **in order** with ▶. Steps 1 and 2 once per session.
3. Step 3: upload one sheet. Step 5: choose the part of the sheet and the scale. Step 6: run.
4. Step 8: download the DXF, the IFC and the check images.

Step-by-step guide with every setting explained: **[docs/USER_GUIDE.md](docs/USER_GUIDE.md)**.

---

## What you get

| File | What is in it |
|---|---|
| `<sheet>_plan.dxf` | Walls (straight and curved, with true arcs), doors, windows, openings, rooms with m², texts. Extra layers `WALL_PIECES` and `WALL_IDS` (switched off): every wall separately, with its ID. |
| `<sheet>_plan.ifc` | IFC4, one storey: one `IfcWall` per wall, `IfcDoor`, `IfcWindow`, rooms as `IfcSpace` with the names and areas read on the plan, property sets with source, AI probability and trust. |
| `<sheet>_plan_check.png` | What was found: walls, doors, windows, openings, and rooms coloured by how their area matches the area written on the plan. |
| `<sheet>_plan_trust.png` | Every wall coloured by trust, with its number. Start your review with the orange and red ones. |
| `<sheet>_facade.dxf` | Facades: windows by type (V1, V2…), shadows, and missing shadows added on their own layer. |
| `<sheet>_plan_stairs.dxf` | Stairs: treads and break line (when the scale and scan resolution are known). |

What every field and layer means: **[docs/OUTPUTS.md](docs/OUTPUTS.md)**.

---

## How it works, in short

1. **Clean** the scan (paper colour, stains), straighten it, read the texts (Tesseract OCR) and the title block.
2. **Walls**:
   - The **thickness rule** keeps strokes as thick as a wall. It works on walls drawn solid or thick.
   - The **AI model** marks wall pixels. It also works on walls drawn as two thin lines. It is a small U-Net,
     trained on CubiCasa5K floor plans that are "aged" on purpose to look like old scans.
   - `auto` compares the two and picks the AI alone or both together.
3. **Geometry**: walls become straight pieces and true arcs; gaps between wall ends become doors, windows or
   plain openings; closed areas become rooms; OCR names and written areas are matched to rooms.
4. **One object per wall**: every wall gets an ID, a record and a **trust score v0**. The score combines how sure
   the AI is, whether the rule agrees, whether both ends meet something, and length. It is hand-made, not learned yet.
5. **Export**: DXF (written by hand, R12, opens in any CAD), IFC4 (written by hand), check images.

**AI model, first version (27 Nov 2026):** validation IoU 0.66, precision 0.74, recall 0.86. These were measured on
held-out CubiCasa plans aged like old scans, **not on our own drawings**. Numbers on real old drawings need
hand-traced answer keys: see [docs/ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md).

---

## Known limitations

- **IFC**: one storey per run. Heights are assumed, because a floor plan has none (storey 2.80 m, doors 2.10 m,
  windows 0.90 + 1.20 m), and each element says so. Doors and windows sit in the gap between two walls instead of
  cutting them. Fire ratings and similar data are not on old drawings and are left out on purpose.
- **AI walls** can include terrace edges, hatched areas, furniture or arrows. These usually come out orange or
  red in the trust image.
- **Rooms** need closed walls: when the AI leaves gaps, rooms may not close.
- **Sheets with several drawings**: choose the drawing by hand (Step 5).
- **Sections and roof plans** have no tool yet. **Photos** taken at an angle are not corrected.
- **Text reading** confuses some digits (3↔2, 5↔3).

Always look at the check images before using the DXF or the IFC.

---

## Repository layout

```
notebooks/   the two Colab notebooks (built from src/, do not edit by hand)
src/         the programs: vectorize.py (plans), facade.py, stairs.py, sheet.py (title block),
             walls_model.py + walls_data.py (AI model), ifc_export.py, render_dxf.py,
             build_nb.py / build_train_nb.py (rebuild the notebooks from the programs)
models/      best.pt: the AI wall model (see models/README.md for its scores and licence)
docs/        user guide, outputs, annotation guide, training guide
data/        CATALOG.md: the list of drawings we work with (no images: those stay in the team's private Drive)
```

## Working together

- **Drawings**: scans, hand-traced masks and results go in the team's private Google Drive folder
  `Reconstructa_data/` (`scans/`, `masks/`, `results/`). Each drawing gets a row in [data/CATALOG.md](data/CATALOG.md):
  source, scale, style, whether it can be public, and who traced its mask.
- **Something went wrong on a drawing?** Open an issue (*Issues → New issue → "A drawing did not come out right"*)
  with a screenshot of the check or trust image. Ideas go in *"Idea or request"*.
- **Hand-traced masks** are the most useful contribution: they give real accuracy numbers for the AI and the
  ground truth for the trust score. See [docs/ANNOTATION_GUIDE.md](docs/ANNOTATION_GUIDE.md).

To change the programs: edit `src/*.py`, then rebuild the notebooks.
```
cd src
python3 build_nb.py ../notebooks/Reconstructa_AI.ipynb
python3 build_train_nb.py ../notebooks/Reconstructa_train_walls.ipynb
```
The AI model is the file [`models/best.pt`](models/) (31 MB); the main notebook downloads it from there.
How to publish a new model: [docs/TRAINING.md](docs/TRAINING.md).

---

## Licences and credits

- **AI model (`best.pt`)**: trained on **CubiCasa5K** (Kalervo et al., 2019, Zenodo record 2613548), licensed
  **CC BY-NC-SA 4.0**. The model carries the same terms: non-commercial use, attribution, share-alike.
- **Code**: © 2026 the Reconstructa team. No open-source licence has been chosen yet, so all rights are reserved
  for now. You may read it and run the notebooks for study.
- Uses OpenCV, NumPy, scikit-image, Tesseract OCR, Poppler, PyTorch; IfcOpenShell only to check the IFC.
- **No client drawings are stored in this repository.** Keep scans and results in your own or the team's private storage.
