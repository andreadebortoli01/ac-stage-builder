<p align="center"><img src="docs/logo.svg" width="160" alt="AC Stage Builder logo"></p>

# AC Stage Builder

© 2026 Andrea De Bortoli — [github.com/andreadebortoli01](https://github.com/andreadebortoli01)

Builds **Assetto Corsa** tracks from real Italian roads: pick the place on a map, the tool downloads the data, builds the track and
installs it into AC. Two kinds of track:

- **Special stage** (start, finish and the stops in between): the way to follow is marked with yellow arrows before the junctions and in yellow on the
  mini map; the streets around it are built too (up to about 450 m) and can be driven
- **Open world** (one point and a size, 2 to 4 km): every drivable road of the square, no finish line, go where you like; with a few
  stops it also gets a suggested tour, marked with the same arrows

Project page: https://andreadebortoli01.github.io/ac-stage-builder/

<p align="center"><img src="docs/img/povo_3-1280.webp" width="49%" alt="Trento - Povo"> <img src="docs/img/cevo_3-1280.webp" width="49%" alt="Demo - Cevo"></p>

<p align="center"><sub><!-- pictures -->Tracks built by the tool, drawn by its own renderer (<code>tools/cover.py</code>), not screenshots of the game.<!-- /pictures --></sub></p>

## What it generates

- Road from the OpenStreetMap route, smoothed with a minimum hairpin radius
- Adaptive width (config, OSM `width`, `lanes`, road class): wider in tight bends, narrower between houses; where OSM has
  no width it is an estimate, not a measurement
- Painted lines following the width (DPR 495/1992): solid in bends, dashed on straights, broken at junctions, none on narrow lanes
- One continuous height for the whole road network: OSM ways are joined into roads at their shared nodes, all their heights are
  solved together, and every cross-section is cut exactly at the edge of the road it joins. After each build `check_roads.py` drives
  every road on the finished model and lists the gaps and steps that are left
- Mountains all over Italy: 36 km of real relief (Copernicus 30 m) with the Sentinel-2 photo at 10 m; in the first 2-3 km the photo
  is sharpened with a 1 m map of tree heights: edges of the woods, clearings and single crowns are where they really are
- Elevation from the TINITALY 10 m DTM (INGV): robust profile with a grade limit and crest/dip checks
- Bridges (deck, parapets, piers) with 5 m of room over the road below, side roads that enter the mountain at a tunnel mouth, sloping roundabouts with islands, blended
  junctions
- Terrain, forests (OSM + Sentinel-2), contour-following vineyards, rock on cuttings, OSM buildings
- Trees where they really stand and as tall as they really are (Meta / WRI canopy heights); species (chestnut, oak, beech, ash, birch,
  spruce, pine) from OSM leaf type or altitude, not surveyed one by one
- Street furniture at its OSM position: traffic lights, stop / give-way / crossing / bus signs, zebra crossings, lamps, benches,
  pylons and power lines; delineators and bend chevrons are placed by rule, they are not real positions
- Guardrails at their real position where OpenStreetMap has them; where nobody has mapped any they are estimated on the steepest
  drops, and the log says so (see `guardrails` below). Walls, stage closures and an area boundary, all with collision
- Special stages: start/finish signs and gantry, yellow direction arrows before the junctions and where the stage turns off
- A verified AI line, mini map, replay cameras, CSP config
- Cover picture: a photo of the finished 3D stage with name, length, climb, outline and height profile
- Automatic quality reports (`build/tracks/<id>_report.txt`, `<id>_terrain_report.txt`, `<id>_roads_report.txt`, `<id>_profile.png`)

## Install

Download the installer from the [latest release](https://github.com/andreadebortoli01/ac-stage-builder/releases/latest): it carries
everything and needs no administrator rights. It is not signed with a paid certificate, so Windows SmartScreen may show a notice
the first time ("More info", then "Run anyway").

## Usage from the source

```
pip install -r requirements.txt
"Creatore PS.bat"                        # the map app, in its own window (ACSB_BROWSER=1: in the browser)
```

or from the command line: `python tools/make_stage.py stages/<id>.json`.

A stage is a JSON file in `stages/`: `name`, `waypoints` (the first one is the start), `finish`, and optionally
`length` (start computed backwards from the finish), `pre`/`post` (extra road before/after), `max_grade`, `widths`,
`pads` (flat areas such as car parks), `extra_roads` (lists of points routed on OSM and built as drivable streets
with terrain, houses and trees around them, outside the timed course).

`guardrails` says where they go: `"auto"` (default: OSM positions, estimated only where the area has none mapped), `"osm"` (only
the mapped ones), `"off"`, or your own list of `[side, from km, to km]`, e.g. `[["R", 1.20, 1.45], ["L", 3.0, 3.2]]`.

Open-world zones: `"type": "zone"` with a `center` and `size_m` (side of the square, in metres) builds every drivable road of the
square with terrain, houses and trees; the car starts at the centre, there is no start or finish, and an invisible wall closes the
edge (example `stages/maser_zona.json`). `tappe`, a list of `[lat, lon]` points inside the square, adds a suggested tour with arrows. The easiest way is the app: choose "Zona open world" and click the centre.

Ice circuits: a config with `"type": "ice"`, a `center` on a flat area (e.g. a frozen lake), `axis_deg` and `plaza`
(length, width in metres) builds a closed drift loop on cleared ice between snowbanks, with snowy terrain, conifers,
the nearby village and winter mountains (`tools/build_ice.py`; example `stages/livigno_ice.json`). Grip is set with
`friction_ice` and `friction_snow`.

## Tools

| file | purpose |
|---|---|
| `tools/stage_gui.py`, `tools/window.py` | the app: map, route and elevation preview, progress and stop, in its own window |
| `tools/stage_data.py` | downloads OSM, TINITALY, horizon DEM, Sentinel-2, canopy heights |
| `tools/build_track.py` | builds the track (kn5 + data + ai + ui) |
| `tools/street.py` | signs, traffic lights, lamps, pylons (shapes and texture) |
| `tools/make_tree_atlas.py` | rebuilds `assets/tree_atlas.*` from the Poly Haven models (only to change the trees) |
| `tools/road_profile.py` | adaptive road width and line layout |
| `tools/road_network.py` | joins the OSM roads into a network, solves their heights together, cuts and welds the junctions |
| `tools/check_roads.py`, `tools/rays.py` | drives every road of the finished model with rays: interruptions, steps, sharp crests |
| `tools/check_terrain.py` | holes, spikes, ground over the asphalt, floating or sunk houses |
| `tools/cover.py` | cover picture (`--shots N` also saves N plain photos of the stage) |
| `tools/validate_ai.py` | replays AC's AI-spline rays: if a point is not over asphalt the AI line is dropped (avoids the AC crash) |
| `tools/check_stage.py` | quality report and profile chart |
| `site/build.py`, `site/texts.py`, `site/shots.py` | project page in five languages (`docs/`): `python site/build.py --shots`; pictures and cameras are listed in `site/pictures.json` |
| `tools/kn5.py`, `tools/kn5edit.py`, `tools/dds.py` | kn5 writer/reader, lossless kn5 editor, DXT5 DDS encoder |

## Privacy and security

No accounts, no analytics. The program asks map services for the data of the area you choose: which ones, what stays on the computer and how to
check the installer are in [Privacy, security and terms](https://andreadebortoli01.github.io/ac-stage-builder/privacy.html). To report a security problem: [SECURITY.md](SECURITY.md).

## Data and licences

- OpenStreetMap © OpenStreetMap contributors, ODbL
- TINITALY/01 DEM, INGV, CC BY 4.0
- Copernicus DEM GLO-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the
  European Union and ESA; all rights reserved
- Sentinel-2 cloudless © EOX, CC BY-NC-SA 4.0 (non-commercial)
- Canopy height maps v2 (DINOv3), Meta and World Resources Institute, CC BY 4.0 ([registry](https://registry.opendata.aws/dataforgood-fb-forestsv2/))
- AI line format and CSP config ideas: [OpenLaps](https://github.com/theopenlaps/openlaps) (MIT); AC/CSP behaviour notes:
  [AssettoMapper](https://github.com/draulpozas/assettomapper)
- Trees: pictures of 3D-scanned models by [Poly Haven](https://polyhaven.com), CC0; the crowns of the broadleaved trees are put together
  from their leaves by `tools/make_tree_atlas.py`
- App map: Leaflet (BSD 2-Clause); satellite view Sentinel-2 cloudless (above); OpenTopoMap (CC-BY-SA,
  data OpenStreetMap and SRTM); search and routes by Nominatim and OSRM on OpenStreetMap data; preview heights by Open Topo Data from EU-DEM
  (© European Union, Copernicus Land Monitoring Service, European Environment Agency)
- Ground textures: ambientCG (CC0). Font: Archivo, The Archivo Project Authors (SIL Open Font License 1.1, `docs/fonts/OFL.txt`)
- Libraries: NumPy, SciPy, Matplotlib, tifffile, imagecodecs, pywebview (BSD or similar), Pillow, pyproj, ModernGL, glcontext, pythonnet, Bottle
  (MIT or similar), Requests (Apache 2.0)
- OpenStreetMap data is read through [Overpass](https://overpass-api.de); full licence texts of the libraries: `THIRD_PARTY_LICENSES.txt` in the installed program
- Custom Shaders Patch is optional: the tracks carry a configuration for it, not the patch itself, which is a separate project ([acstuff.club/patch](https://acstuff.club/patch/))
- Thanks to Kunos Simulazioni for Assetto Corsa and for keeping it open to mods, and to Ilja Jusupov (x4fab) for Content Manager and
  Custom Shaders Patch. This project is independent of all of them.
- No Kunos content is included. With `"kunos_trees": true` in a stage the trees come from your own AC install instead: they must
  not be redistributed, so tracks built that way are for personal use only.

## Copyright

© 2026 Andrea De Bortoli ([@andreadebortoli01](https://github.com/andreadebortoli01)). All rights reserved.
