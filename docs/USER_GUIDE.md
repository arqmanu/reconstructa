# User guide: the main notebook

Notebook: `notebooks/Reconstructa_AI.ipynb`. Open it from the [README](../README.md) badge. Run the cells in order
with ▶. If Colab disconnects or gives you a new machine (for example after switching between GPU and no GPU),
start again from Step 1.

## Before you start: which drawings work best

1. A **scan**, not a photo, at 200–300 dpi, without perspective.
2. You know the **scale** (1:50, 1:100) or **one real measurement**: the outer width of the building.
3. **One drawing per run.** If the sheet has several, you crop one in Step 5.

## Step 1 · Set up the programs
Seven code cells. Click ▶ on each one. They write the programs to the Colab machine and show nothing important.

## Step 2 · Install the tools and load the AI model
Installs the text reader (Tesseract) and the PDF tools, and loads the AI model. Choose **AI_MODEL_FROM**:

| Option | When |
|---|---|
| `download from GitHub` (default) | Normal use. Downloads the latest published model. |
| `upload best.pt` | You have a model file of your own (for example one you just trained). |
| `from my Google Drive` | The model is in your Drive at `Reconstructa_walls/model/best.pt`, where the training notebook saves it. Colab asks for access to your Drive. |
| `no AI` | Only the thickness rule. Everything else works the same. |

No GPU is needed. Without a GPU, the AI adds about a minute per plan.

## Step 3 · Upload the sheet
PDF, JPG, PNG, GIF or TIFF.
- A PDF scan usually carries its resolution, so the real size can come from the drawing scale.
- The sheet is turned automatically so that its text reads normally.

## Step 4 · Read the title block
Shows the title block it found (red box) and what it read: sheet type, scale(s), date, architect. It suggests a
tool (plan or facade) and a scale.

It also shows the sheet with a **numbered grid** (percent of width and height). You will use those numbers in
Step 5. If several scales are written on the sheet, it lists them all: pick the one of the drawing you crop.

## Step 5 · Settings
| Setting | What it does |
|---|---|
| **TOOL** | `auto` uses the suggestion; or `plan` / `facade`. |
| **SCALE** | 0 = suggested scale; otherwise type it (100 for 1:100). |
| **WIDTH_METRES** | Only if the scan resolution is unknown (or to override it): the outer width of the building, in metres. |
| **WALLS** | Who finds the walls. `auto`: if the thickness rule misses most of what the AI finds (thin-line drawings), the AI alone; otherwise both. `ai`, `ai + rule`, `rule` force one. |
| **AI_ZOOM** | The AI knows walls 6–30 px thick. If it misses very thin walls on a large image, try 2; if walls are very thick, try 0.5. |
| **EXPORT_IFC** | Also write an IFC (plans only). |
| **STOREY_NAME**, **STOREY_HEIGHT** | Name and assumed height of the storey in the IFC. |
| **FROM_LEFT / TO_RIGHT / FROM_TOP / TO_BOTTOM** | The part of the sheet to process, in grid numbers (0–100). The whole sheet is 0, 100, 0, 100. |

Click ▶: a **blue box** shows what will be processed. Adjust the numbers and click ▶ again until the box holds only
the drawing you want.

## Step 6 · Run
30 seconds to a few minutes. For plans it shows:
- **Check image**:
  - walls red, windows blue, doors green, plain openings yellow;
  - rooms coloured by how their calculated area matches the area written on the plan: green <5 %, orange 5–15 %,
    red >15 %, purple = two labels in one room (rooms merged), grey = nothing to compare.
- **Trust image**: every wall green / orange / red with its number. Review orange and red first.
- **Stairs** found, if the scale and scan resolution are known.

For facades: windows (blue boxes), window types V1, V2…, shadows drawn on the plan (grey) and shadows added so
that windows of the same type match (red).

## Step 7 · Check the IFC (optional)
Opens the IFC with IfcOpenShell (installed the first time), counts what is in it and validates it against the
IFC4 schema. Run it before using the IFC elsewhere.

## Step 8 · Download
Downloads the DXF, the IFC and the check images. Another sheet? Go back to Step 3.

## Tips
- **Texts look like empty boxes in LibreCAD?** Switch off *View → Draft*.
- The DXF layers `WALL_PIECES` and `WALL_IDS` are switched off. Switch them on to see every wall with its ID.
- To see the IFC in 3D without installing anything, drop it on a web IFC viewer.
