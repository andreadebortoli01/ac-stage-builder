"""One command: download data, build and install a stage.
usage: python tools/make_stage.py stages/<id>.json"""
import sys, os, json, shutil, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import WORK as ROOT, py_cmd, ac_tracks, find_ac, foreign_track

cfg = sys.argv[1]; CFG = json.load(open(cfg, encoding='utf8')); sid = CFG['id']
BUILDER = 'build_ice.py' if CFG.get('type') == 'ice' else 'build_track.py'      # ice plaza circuit or A-to-B stage
AC = ac_tracks()
if not AC:
    raise SystemExit('Assetto Corsa folder not found: set it in the app (Cartella Assetto Corsa)')
if foreign_track(sid):
    raise SystemExit('Assetto Corsa already has a track in the folder "%s" that was not made by this tool: give the stage another name' % sid)

# optional ("kunos_trees": true): tree sprites from the Kunos tracks of the local AC install (personal use, never redistributed)
if CFG.get('kunos_trees') and not os.path.exists(os.path.join(ROOT, 'data', 'tree_atlas.png')):
    print('@@FASE alberi', flush=True)
    env = dict(os.environ, AC_ROOT=find_ac())
    subprocess.check_call(py_cmd('extract_kunos_trees.py'), env=env)
    subprocess.check_call(py_cmd('tree_atlas.py'))

print('@@FASE dati', flush=True)
subprocess.check_call(py_cmd('stage_data.py', cfg))
print('@@FASE costruzione', flush=True)
subprocess.check_call(py_cmd(BUILDER, cfg))
print('@@FASE controllo', flush=True)
subprocess.call(py_cmd('validate_ai.py', sid, '--fix'))
subprocess.call(py_cmd('check_stage.py', sid))
subprocess.call(py_cmd('check_terrain.py', sid))
if BUILDER == 'build_track.py': subprocess.call(py_cmd('check_roads.py', sid))       # steps and interruptions of every road, driven on the finished model
print('@@FASE copertina', flush=True)
subprocess.call(py_cmd('cover.py', sid))
print('@@FASE installazione', flush=True)
dst = os.path.join(AC, sid)
if os.path.exists(dst): shutil.rmtree(dst)
shutil.copytree(os.path.join(ROOT, 'build', 'tracks', sid), dst)
print('installed ->', dst)
