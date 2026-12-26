<p align="center"><img src="docs/logo.svg" width="160" alt="AC Stage Builder logo"></p>

# AC Stage Builder

© 2026 Andrea De Bortoli — [github.com/andreadebortoli01](https://github.com/andreadebortoli01)

Builds **Assetto Corsa** tracks from real Italian roads: pick the place on a map, the tool downloads the data, builds the track and
installs it into AC. Two kinds of track:

- **Special stage** (start, finish and the stops in between): the way to follow is marked with yellow arrows before the junctions and in yellow on the
  mini map; the streets around it are built too (up to about 450 m) and can be driven
- **Open world** (one point and a size, 2 to 4 km): every drivable road of the square, no finish line, go where you like; with a few
  stops it also gets a suggested tour, marked with the same arrows

Project page: https://andreadebortoli01.github.io/ac-stage-builder/ · Manual, in Italian: https://andreadebortoli01.github.io/ac-stage-builder/manuale.html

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
- Junctions decided by the street names (the road that goes on keeps its heights and lines, the others give way), every roundabout as one ring,
  raised pavements where OpenStreetMap has them or houses stand on both sides, short underpasses open to traffic
- Terrain, forests (OSM + Sentinel-2), contour-following vineyards, rock on cuttings, OSM buildings
- Trees where they really stand and as tall as they really are (Meta / WRI canopy heights); species (chestnut, oak, beech, ash, birch,
  spruce, pine) from OSM leaf type or altitude, not surveyed one by one
- Street furniture at its OSM position: traffic lights, stop / give-way / crossing / bus signs, zebra crossings, lamps, benches,
  pylons and power lines; delineators and bend chevrons are placed by rule, they are not real positions
- Guardrails at their real position where OpenStreetMap has them; where nobody has mapped any they are estimated on the steepest
  drops, and the log says so (see `guardrails` below). Walls, stage closures and an area boundary, all with collision
- Special stages: start/finish signs and gantry, yellow direction arrows before the junctions and where the stage turns off
- Villages with a few people beside the roads and car parks with bays and parked cars (positions of the car parks from OSM; cars and
  people are placed by rule)
- Race equipment, if you want it: chicanes, barriers, spectators, marshals, ambulance, public parking
- A verified AI line, mini map, CSP config; replay cameras placed where they really see the road; a grid of up to 12 places, with the pits in a
  car park or beside the road near the start when they fit there
- Traffic on the two-lane roads, if you want it (`"traffic": true`), for the "Traffic" mode of Custom Shaders Patch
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

`fences` is about the fences, garden walls, hedges and gates of the houses: `"auto"` (default: the mapped ones, from the regional map in
Veneto and from OSM elsewhere; in a stage, not in an open world, also a plausible one in front of the houses close to a residential road
where nothing is mapped), `"all"` (the same in an open world too), `"known"` (only the mapped ones), `"off"`.

### Race equipment

`event_auto: true` dresses the stage by itself: marshal posts at bends and junctions, spectators behind tape on the safe side of the road,
crowd fences at the start and the finish, straw bales outside tight hairpins, an ambulance, a rescue car and a public car park near the
start. It never adds a chicane. `event` is a list of objects placed by hand; with `event_auto` only its chicanes are used. `event_on: false`
keeps everything in the file without building it. In the app: "Allestimento gara", No / Sì, then Automatico or Manuale.

```json
"event_on": true, "event_auto": false,
"event": [{"type": "chicane", "at": [46.068, 11.1397], "style": "bales", "gap": 3.8, "length": 40, "count": 3},
          {"type": "barrier", "km": 1.2, "style": "fence", "side": "right", "length": 30}]
```

Every object has a `type` and a place: `at` (`[lat, lon]`, moved to the nearest road, also a side road) or `km` from the start. `side` is
`left`, `right` or, where it makes sense, `both`; without it, the side where the point is.

| type | options (default) |
|---|---|
| `chicane` | `style` `bales` or `barrier` (`bales`), `gap` 3.2-6 m (3.8), `length` 24-120 m (40), `count` 3 or 4 obstacles (3); `side` = the first obstacle |
| `barrier` | `style` `bales`, `concrete`, `tyres`, `fence`, `tape` (`bales`), `length` 4-400 m (30). Only the tape has no collision |
| `spectators` | `count` 3-60 people (14), `length` 4-60 m (14) |
| `marshal` | a post with two marshals, flag, radio, extinguisher |
| `ambulance` | `style` `both`, `ambulance`, `rescue` (`both`) |
| `parking` | `cars` 6-80 places (24) on a flat field beside the road |

Nothing solid stands on the asphalt except a chicane, and the AI line is bent through its gaps. A chicane on a tight bend, a junction, a
bridge or less than 100 m from the start or the finish is moved up to 80 m along the road, or left out: the log says so. Spectators are never
put on the outside of a bend.

`"people": false` and `"car_parks": false` turn off the people of the villages and the parked cars. `"fields": false` and `"yards": false` do the same for the crops and
for the paved yards, `"small_roads": false` for the small roads of the regional map, `"laser": false` for the laser heights.

`"traffic": true` (off unless you write it) adds `data/traffic.json`: lanes on the right-hand side, one-way streets, speed limits (`maxspeed`, or by class
of road) and junctions, for the "Traffic" mode that Custom Shaders Patch has in the list of the game modes. It works offline only; the cars are those of the traffic
tool of CSP, which downloads them the first time. Only roads where two cars can pass get traffic, and dead ends do not. It also turns on the extended
physics of CSP for the track (`surfaces.ini`): everybody in an online session needs the same version of the track. With a chicane on the course there is no traffic.

Open-world zones: `"type": "zone"` with a `center` and `size_m` (side of the square, in metres), and an optional `start` ([lat, lon], moved to the nearest straight place of the main road), builds every drivable road of the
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
| `tools/access.py`, `tools/lidar.py` | regional data: small roads of Veneto, laser heights of Trentino |
| `tools/scene3d.py`, `tools/share.py` | 3D preview before building; tracks as a short code |
| `tools/build_track.py` | builds the track (kn5 + data + ai + ui) |
| `tools/street.py` | signs, traffic lights, lamps, pylons (shapes and texture) |
| `tools/race.py`, `tools/life.py`, `tools/props.py` | race equipment; people and car parks of the villages; their pictures and shapes, all drawn by code |
| `tools/make_tree_atlas.py` | grows the trees, shrubs and vines in 3D and draws `assets/tree_atlas.*` and `assets/vine_row.webp` (only to change them) |
| `tools/road_tex.py` | pictures of asphalt, repairs, paint, verges, ground and tufts of grass |
| `tools/road_profile.py` | adaptive road width and line layout |
| `tools/road_network.py` | joins the OSM roads into a network, solves their heights together, cuts and welds the junctions |
| `tools/check_roads.py`, `tools/rays.py` | drives every road of the finished model with rays: interruptions, steps, sharp crests |
| `tools/cameras.py`, `tools/grid.py`, `tools/scene.py` | replay cameras, grid and pits, chosen on the finished geometry with rays |
| `tools/traffic.py` | lanes and intersections for the traffic mode of CSP |
| `tools/check_race.py` | grid, pits, timing gates, what every replay camera sees, lanes of the traffic (`build/tracks/<id>_race_report.txt`) |
| `tools/check_terrain.py` | holes, spikes, ground over the asphalt, floating or sunk houses |
| `tools/cover.py` | cover picture (`--shots N` also saves N plain photos of the stage) |
| `tools/validate_ai.py` | replays AC's AI-spline rays: if a point is not over asphalt the AI line is dropped (avoids the AC crash) |
| `tools/check_stage.py` | quality report and profile chart |
| `site/build.py`, `site/texts.py`, `site/shots.py` | project page in five languages (`docs/`): `python site/build.py --shots`; pictures and cameras are listed in `site/pictures.json` |
| `tools/lighten.py` | last step of a build: joins small neighbouring pieces and limits how far things are drawn |
| `tools/kn5.py`, `tools/kn5edit.py`, `tools/dds.py` | kn5 writer/reader, lossless kn5 editor, DXT5 DDS encoder |

**Import and search**: "Importa GeoJSON" takes a `.geojson` file (degrees, WGS84): a line becomes the route, points become the stops in their order, an area becomes an open world zone. The search box finds places and also junctions, written as two streets: `Via Garibaldi / Via Roma, Feltre`.

## Privacy and security

No accounts, no analytics. The program asks map services for the data of the area you choose: which ones, what stays on the computer and how to
check the installer are in [Privacy, security and terms](https://andreadebortoli01.github.io/ac-stage-builder/privacy.html). To report a security problem: [SECURITY.md](SECURITY.md).

## Data and licences

- OpenStreetMap © OpenStreetMap contributors, ODbL
- TINITALY/01 DEM, INGV, CC BY 4.0
- In Veneto, use of the buildings, small access roads, fences, limits of the crops and land cover 2021: Regione del Veneto – L.R. n. 28/76 – Formazione della Carta Tecnica Regionale, and Banca Dati della Copertura del Suolo, [IODL 2.0](https://www.dati.gov.it/content/italian-open-data-license-v20)
- In Trentino, ground heights at 1 m: LiDAR DTM PAT 2014/2018, Provincia autonoma di Trento – Servizio Geologico, CC BY 4.0
- Copernicus DEM GLO-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the
  European Union and ESA; all rights reserved
- Sentinel-2 cloudless © EOX, CC BY-NC-SA 4.0 (non-commercial)
- Canopy height maps v2 (DINOv3), Meta and World Resources Institute, CC BY 4.0 ([registry](https://registry.opendata.aws/dataforgood-fb-forestsv2/))
- AI line format and CSP config ideas: [OpenLaps](https://github.com/theopenlaps/openlaps) (MIT); AC/CSP behaviour notes:
  [AssettoMapper](https://github.com/draulpozas/assettomapper)
- Trees, shrubs and vines: grown in 3D and drawn by this project's `tools/make_tree_atlas.py` (nothing downloaded)
- App map: Leaflet (BSD 2-Clause); satellite view Sentinel-2 cloudless (above); OpenTopoMap (CC-BY-SA,
  data OpenStreetMap and SRTM); search and routes by Nominatim and OSRM on OpenStreetMap data; preview heights by Open Topo Data from EU-DEM
  (© European Union, Copernicus Land Monitoring Service, European Environment Agency)
- Ground, plaster, stone and concrete textures: ambientCG (CC0). Font: Archivo, The Archivo Project Authors (SIL Open Font License 1.1, `docs/fonts/OFL.txt`)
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
