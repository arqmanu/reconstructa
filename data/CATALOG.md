# Drawing catalogue

One row per drawing we work with. **No images here**: the scans, hand-traced masks and results live in the team's
private Google Drive folder `Reconstructa_data/` (`scans/`, `masks/`, `results/`). This file says what exists,
where it comes from, and what is still missing.

How to add a drawing:
1. Put the scan in `Reconstructa_data/scans/` with a clear name (`city_building_floor_year.jpg`).
2. Add a row below. Edit this file on GitHub (pencil icon) and "Commit changes". Or ask Manuel to add it.
3. When someone traces its walls ([ANNOTATION_GUIDE](../docs/ANNOTATION_GUIDE.md)), put the mask in `masks/`
   and fill in the *Mask by* column.

| Drawing (file name) | Type | Source (archive, URL, owner) | Year | Scale | Style notes | Can be public? | Mask by | Notes |
|---|---|---|---|---|---|---|---|---|
| *example:* `abbey_santantimo_plan.jpg` | plan | Image found online (title block: Soprintendenza ai Monumenti e alle Gallerie di Siena). Exact URL to be recorded | — | 1:100? | thin faint lines, grey paper | yes (online source) | — | AI finds cloister and north wing; rule finds nothing |

Columns:
- **Type**: plan, facade, section, roof, sheet with several drawings.
- **Style notes**: solid walls, thin double lines, 1-bit dotted, stains, folds, photo…
- **Can be public?**: `yes` only for public-domain or open-licence sources. Client drawings: always `no`.
  Cover owners' names and addresses before sharing anywhere.
