# GeoVector

Prospectivity mapping and survey planning from digitized archival geological maps.

Developed by Shekaradan Tys AI Lab (STAIL). Built for the Kazakhmys hackathon,
industry track, task 01: digitalization of geological exploration and
identification of prospective ore zones.

Translations: [Русский](README.ru.md) | [Қазақша](README.kk.md)

## Problem

Exploration teams walk large territories with routes chosen manually. The
feedback loop between sampling, laboratory analysis and updated geological
knowledge takes months. Meanwhile decades of completed exploration sit in
archives as paper maps and unstructured CAD drawings that no algorithm can read.

GeoVector treats the archive as paid-for but unread data. It converts archival
maps into machine-readable layers, ranks the territory by mineral
prospectivity and compiles field itineraries and drone missions that maximize
the value collected per field day.

## Pipeline

    DWG/scan --> semantic vector layers --> raster masks
             --> prospectivity heatmap (gradient boosting, leave-one-body-out validation)
             --> target selection and orienteering under a time budget (OR-Tools)
             --> mission.waypoints / Litchi CSV / KML / GPX

Module by module:

| Stage | Module | Output |
|---|---|---|
| DXF repair after LibreDWG | `geovector.dxf_repair` | valid DXF |
| Mask rendering from DXF layers | `geovector.masks` | PNG masks + `georef.json` |
| Prospectivity model | `geovector.prospectivity` | heatmap + `report.json` |
| Cost surface, least-cost paths, orienteering | `geovector.routing` | `route.json` + pixel path |
| Autopilot and GPS export | `geovector.flight_export` | `.waypoints`, Litchi CSV, KML, GPX |
| Interactive demo map | `geovector.demo_map` | standalone HTML |

## Results on real data

Sheet: Karabulak gold deposit, Kyrgyzstan, scale 1:2000, digitized from an
archival DWG (23 semantic layers, 3935 entities, Pulkovo 1942 / Gauss-Krueger
zone 13). Data used with the owner's permission.

| Metric | Value |
|---|---|
| Hidden ore bodies recovered in top 15% of cells (leave-one-body-out) | 3 of 4 |
| Same, geology-only features (faults, contacts, alteration) | 3 of 4 |
| One field day, 45 min service time per target | 9 of 14 targets visited |
| Share of total target value captured within the day budget | 70.9% |

The geology-only variant matches the full variant, which shows the ranking is
driven by geological controls (alteration halos, lithological contacts, fault
intersections) rather than by exploration maturity leakage from trenches and
adits.

## Installation

Python 3.10 or newer.

    pip install -r requirements.txt

Reading DWG additionally requires LibreDWG (`dwg2dxf`). On single-CPU
machines compile with `CFLAGS="-O0"` and `make -j1`.

## Quick start, no data required

    python examples/synthetic_demo.py

Generates synthetic masks and a DEM, runs the full pipeline and writes
`synthetic_run/demo_map.html`.

## Usage on real data

    # 1. DWG to DXF and repair.
    dwg2dxf -o map_raw.dxf map.dwg
    python -m geovector.dxf_repair map_raw.dxf map.dxf

    # 2. Rasterize semantic layers. The layer mapping is per-sheet JSON,
    #    see examples/layers_karabulak.json.
    python -m geovector.masks map.dxf examples/layers_karabulak.json \
        --pixel-m 1.5 --out masks/

    # 3. Prospectivity with honest validation.
    python -m geovector.prospectivity --masks masks/ --out prosp/ --geology-only

    # 4. One-day survey route. Dwell is service time per target.
    python -m geovector.routing --heat prosp/prospectivity.npy \
        --budget-min 480 --dwell-min 45 --speed-kmh 3 --pixel-m 1.5 --out routes/

    # 5. Export to autopilot and GPS formats. EPSG:28413 is
    #    Pulkovo 1942 / Gauss-Krueger zone 13.
    python -m geovector.flight_export --route-px routes/route_px.npy \
        --georef masks/georef.json --epsg 28413 --alt 100 --out flight/

    # 6. Interactive map for the demo.
    python -m geovector.demo_map --heat prosp/prospectivity.npy \
        --route routes/route.json --route-px routes/route_px.npy \
        --georef masks/georef.json --epsg 28413 --out demo_map.html

`flight/mission.waypoints` opens directly in Mission Planner and any
ArduPilot ground station. `route.gpx` loads into handheld receivers and
phone apps for field crews.

## Validation methodology

Prospectivity is validated with a leave-one-body-out protocol. Each known ore
body is removed from training entirely, the model is retrained and the hidden
body counts as recovered if at least half of its cells score above the
top-fraction quantile of the prediction over the whole sheet. This is the
correct granularity: hiding random cells of a body would leak its neighbors
into training.

Features derived from exploration workings (trenches, adits) encode where
geologists already looked, not where ore forms. The `--geology-only` flag
trains on faults, lithological contacts and alteration halos only; report
both numbers.

## Repository layout

    src/geovector/        Package modules.
    examples/             Synthetic end-to-end demo and layer mapping samples.
    docs/                 Figures for slides and reports.

## Limitations

* One validated sheet so far; per-body statistics on a single sheet are
  proof-of-concept, not a production accuracy claim.
* Cost surface uses a flat or DEM-based model; hydrography and land cover
  penalties are not yet wired in.
* Coverage path planning for full-area drone photography is out of scope of
  this repository.
