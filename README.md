<p align="center"><img src="docs/logo.svg" width="160" alt="AC Stage Builder logo"></p>

# AC Stage Builder

© 2026 Andrea De Bortoli — [github.com/andreadebortoli01](https://github.com/andreadebortoli01)

Builds **Assetto Corsa** rally stages and hill climbs from real Italian roads. Pick start and finish on a map: the tool
downloads the data, builds the track and installs it into AC.

Project page: https://andreadebortoli01.github.io/ac-stage-builder/

## What it generates

- Road from the OpenStreetMap route, smoothed with a minimum hairpin radius, widths by road class
- Elevation from the TINITALY 10 m DTM (INGV): robust profile with a grade limit and crest/dip checks
- Bridges (deck, parapets, piers), sloping roundabouts with islands, blended junctions
- Terrain, forests (OSM + Sentinel-2), contour-following vineyards, rock on cuttings, OSM buildings
- Guardrails (estimated + mapped in OSM), walls, stage closures and an area boundary, all with collision
- Start/finish signs and gantry, a verified AI line (minimap), replay cameras, CSP config
- Automatic quality report (`build/tracks/<id>_report.txt`, `<id>_profile.png`)

## Usage

```
pip install -r requirements.txt
python tools/extract_kunos_trees.py      # once: tree textures from YOUR installed Kunos tracks (personal use only)
python tools/tree_atlas.py
"Creatore PS.bat"                        # local map app at http://127.0.0.1:8765
```

or from the command line: `python tools/make_stage.py stages/<id>.json`.

A stage is a JSON file in `stages/`: `name`, `waypoints` (the first one is the start), `finish`, and optionally
`length` (start computed backwards from the finish), `pre`/`post` (extra road before/after), `max_grade`, `widths`,
`pads` (flat areas such as car parks), `extra_roads` (lists of points routed on OSM and built as drivable streets
with terrain, houses and trees around them, outside the timed course).

Ice circuits: a config with `"type": "ice"`, a `center` on a flat area (e.g. a frozen lake), `axis_deg` and `plaza`
(length, width in metres) builds a closed drift loop on cleared ice between snowbanks, with snowy terrain, conifers,
the nearby village and winter mountains (`tools/build_ice.py`; example `stages/livigno_ice.json`). Grip is set with
`friction_ice` and `friction_snow`.

## Tools

| file | purpose |
|---|---|
| `tools/stage_gui.py` | local web app: map, route and elevation preview, progress and stop |
| `tools/stage_data.py` | downloads OSM, TINITALY, horizon DEM, Sentinel-2 |
| `tools/build_track.py` | builds the track (kn5 + data + ai + ui) |
| `tools/validate_ai.py` | replays AC's AI-spline rays: if a point is not over asphalt the AI line is dropped (avoids the AC crash) |
| `tools/check_stage.py` | quality report and profile chart |
| `tools/kn5.py`, `tools/kn5edit.py`, `tools/dds.py` | kn5 writer/reader, lossless kn5 editor, DXT5 DDS encoder |

## Data and licences

- OpenStreetMap © OpenStreetMap contributors, ODbL
- TINITALY/01 DEM, INGV, CC BY 4.0
- EU-DEM / Copernicus via OpenTopoData
- Sentinel-2 cloudless © EOX, CC BY-NC-SA 4.0 (non-commercial)
- AI line format and CSP config ideas: [OpenLaps](https://github.com/theopenlaps/openlaps) (MIT); AC/CSP behaviour notes:
  [AssettoMapper](https://github.com/draulpozas/assettomapper)
- No Kunos content is included. Tree textures are extracted from your own AC install and must not be redistributed,
  so tracks built with them are for personal use only.

## Copyright

© 2026 Andrea De Bortoli ([@andreadebortoli01](https://github.com/andreadebortoli01)). All rights reserved.
