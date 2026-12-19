"""One command: download data, build and install a stage.
usage: python tools/make_stage.py stages/<id>.json"""
import sys, os, json, shutil, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AC = 'C:/Program Files (x86)/Steam/steamapps/common/assettocorsa/content/tracks'
cfg = sys.argv[1]; sid = json.load(open(cfg, encoding='utf8'))['id']
py = sys.executable
print('@@FASE dati', flush=True)
subprocess.check_call([py, '-I', os.path.join(ROOT, 'tools', 'stage_data.py'), cfg])
print('@@FASE costruzione', flush=True)
subprocess.check_call([py, os.path.join(ROOT, 'tools', 'build_track.py'), cfg])
print('@@FASE controllo', flush=True)
subprocess.call([py, os.path.join(ROOT, 'tools', 'validate_ai.py'), sid, '--fix'])
subprocess.call([py, os.path.join(ROOT, 'tools', 'check_stage.py'), sid])
print('@@FASE installazione', flush=True)
dst = os.path.join(AC, sid)
if os.path.exists(dst): shutil.rmtree(dst)
shutil.copytree(os.path.join(ROOT, 'build', 'tracks', sid), dst)
print('installed ->', dst)
