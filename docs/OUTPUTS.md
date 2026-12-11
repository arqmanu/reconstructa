# Outputs: what every file, layer and field means

All coordinates are in metres. In the DXF and the IFC, Y points up (the plan as drawn).

## Plan DXF (`<sheet>_plan.dxf`)

| Layer | Content |
|---|---|
| `WALLS` | Wall outlines merged into closed shapes. Curved walls are true arcs (polyline bulges). |
| `WALL_AXES` | Axis of each straight wall piece (switched off). |
| `WALL_PIECES` | Every wall separately, as a closed outline (switched off). Same pieces as in the IFC. |
| `WALL_IDS` | The ID of every wall (`WALL-001`…) at its centre (switched off). |
| `DOORS` | Openings where a door swing is drawn. |
| `WINDOWS` | Openings with glazing lines (curved windows follow the wall). |
| `OPENINGS` | Gaps with no door or window drawn. |
| `ROOMS` | Room outlines, coloured by area check (green OK <5 %, yellow CHECK 5–15 %, red WRONG >15 %, magenta MERGED, grey not checked). |
| `TEXT` | Room name read by OCR, calculated area, area written on the plan and check status. |

Stairs (`<sheet>_plan_stairs.dxf`): `STAIR_TREADS`, `STAIR_OUTLINE`, `STAIR_BREAK`, `TEXT`.
Facades (`<sheet>_facade.dxf`): `FACADE_LINES`, `WINDOW_FRAMES`, `WINDOW_PANES`, `WINDOW_SHADOWS`,
`WINDOW_SHADOWS_ADDED`, `WINDOW_TYPES`, `TEXT`.

## Plan IFC (`<sheet>_plan.ifc`, IFC4)

Structure: `IfcProject` → `IfcSite` → `IfcBuilding` → `IfcBuildingStorey`. Walls, doors, windows and openings are
contained in the storey; rooms (`IfcSpace`) are aggregated to it.

| Entity | One per | Notes |
|---|---|---|
| `IfcWall` | wall piece | `Name` and `Tag` = wall ID. Straight pieces: a box along the axis. Curved pieces: their outline, extruded. |
| `IfcDoor` | door | Placed in the gap between two walls (it does not cut a wall). `OverallWidth` = gap width. |
| `IfcWindow` | window | Same; at sill height. Windows along a curved wall follow the curve. |
| `IfcVirtualElement` | plain opening | A gap with no door or window drawn. |
| `IfcSpace` | room | `Name` = `ROOM-01`…; `LongName` = name read by OCR (empty if none was read). |

**GlobalIds are stable**: the same drawing and the same wall give the same ID on every run. This is what lets a
review ("accepted", "moved", "deleted") be linked to the wall that was proposed.

### Property sets

| Property set | On | Properties |
|---|---|---|
| `Pset_WallCommon` | walls | `IsExternal` |
| `Pset_DoorCommon`, `Pset_WindowCommon` | doors, windows | `IsExternal` (on the facade) |
| `Pset_ReconstructaWall` | walls | `Shape` (straight / curved), `Source` (rule / ai / both / neither), `AIProbability` (0–1, mean along the wall), `RuleAgreement` (0–1), `ConnectedEnds`, `FreeEnds`, `Trust` (0–1), `TrustClass` (HIGH / MEDIUM / LOW), `ReviewStatus` (`PROPOSED`) |
| `Pset_ReconstructaOpening` | doors, windows, openings | `Kind`, `WidthOnPlan` (m), `Between` (IDs of the walls on each side) |
| `Pset_ReconstructaSpace` | rooms | `AreaCalculated` (m²), `AreaOnPlan` (m², if read), `AreaCheck` (OK / CHECK / WRONG / MERGED / NAMED / UNVERIFIED), `NameReadByOCR` |
| `Pset_ReconstructaSource` | all elements | `SourceDrawing`, `AssumedHeights` |
| `Qto_WallBaseQuantities` | walls | `Length`, `Width`, `Height` |
| `Qto_SpaceBaseQuantities` | rooms | `NetFloorArea` |

**Left out on purpose**, because old drawings do not carry them: fire ratings, load-bearing, acoustic and thermal
data, materials. A property that is unknown is absent, never filled with a placeholder.

**Assumed, not measured**: all heights (storey 2.80 m by default, doors 2.10 m, windows sill 0.90 m + 1.20 m).

## Wall trust v0

A first, hand-made score per wall (0–1), meant to say **where to look first**. It does not prove a wall is right.

With the AI model: `0.45 × AI probability + 0.15 × rule agreement + 0.30 × (connected ends / 2) + 0.10 × min(1, length / 0.5 m)`.
Without it: `0.7 × (connected ends / 2) + 0.3 × min(1, length / 0.5 m)`.
**HIGH** ≥ 0.70 (green), **MEDIUM** ≥ 0.45 (orange), **LOW** below (red).

An end is *connected* when it meets another wall, a curved wall or an opening.

The weights are a first guess. Hand-traced answer keys ([ANNOTATION_GUIDE.md](ANNOTATION_GUIDE.md)) are what will
let us check the score and later learn it from reviewed plans.

## Metrics (`result_metrics.json`, inside the run)

Scale (`px_per_metre`), deskew angle, where the walls came from (`walls_from`), counts of walls, doors, windows and
rooms, every room with its area check, and the full record of every wall (`walls`) and opening (`openings`).
