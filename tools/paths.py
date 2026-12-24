"""Shared paths for the source tree and for the installed (PyInstaller) app.

APP  - read-only program files (tools/*.py, docs/logo.svg, default stages)
WORK - writable folder for stages/, data/, build/ (repo root when run from source,
       <install dir>/work when frozen, or ACSB_HOME if set)
"""
import os, sys, re, json, glob, math, shutil

FROZEN = getattr(sys, 'frozen', False)
APP = getattr(sys, '_MEIPASS', '') if FROZEN else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get('ACSB_HOME') or (os.path.join(os.path.dirname(sys.executable), 'work') if FROZEN else APP)
for _d in ('', 'stages', 'data', 'build', os.path.join('build', 'tracks')):
    os.makedirs(os.path.join(WORK, _d), exist_ok=True)
CONFIG = os.path.join(WORK, 'config.json')
DEFAULT_AC = 'C:/Program Files (x86)/Steam/steamapps/common/assettocorsa'


def metres_per_degree(lat):
    """length in metres of one degree of longitude and of latitude at this latitude (WGS84)"""
    a = math.radians(lat)
    return 111412.84 * math.cos(a) - 93.5 * math.cos(3 * a) + 0.118 * math.cos(5 * a), 111132.92 - 559.82 * math.cos(2 * a) + 1.175 * math.cos(4 * a)


def py_cmd(script, *args):
    """command line that runs one of the tools/ scripts (python from source, the app itself when frozen)"""
    if FROZEN:
        return [sys.executable, '--run', script] + [str(a) for a in args]
    exe = re.sub(r'pythonw\.exe$', 'python.exe', sys.executable, flags=re.I)          # (pythonw would lose what the scripts print)
    return [exe, os.path.join(APP, 'tools', script)] + [str(a) for a in args]


def load_config():
    try:
        return json.load(open(CONFIG, encoding='utf8'))
    except Exception:
        return {}


def save_config(**kw):
    c = load_config(); c.update(kw)
    json.dump(c, open(CONFIG, 'w', encoding='utf8'), indent=2)


def _steam_libraries():
    libs = []
    try:
        import winreg
        for hive, key in ((winreg.HKEY_CURRENT_USER, r'Software\Valve\Steam'), (winreg.HKEY_LOCAL_MACHINE, r'SOFTWARE\WOW6432Node\Valve\Steam')):
            try:
                with winreg.OpenKey(hive, key) as k:
                    for name in ('SteamPath', 'InstallPath'):
                        try: libs.append(winreg.QueryValueEx(k, name)[0])
                        except OSError: pass
            except OSError:
                pass
    except ImportError:
        pass
    for s in list(libs):
        vdf = os.path.join(s, 'steamapps', 'libraryfolders.vdf')
        if os.path.exists(vdf):
            import re
            libs += [p.replace('\\\\', '\\') for p in re.findall(r'"path"\s+"([^"]+)"', open(vdf, encoding='utf8', errors='replace').read())]
    return libs


def find_ac():
    """Assetto Corsa root: saved setting, AC_ROOT, Steam libraries, default path"""
    cands = [load_config().get('ac_root'), os.environ.get('AC_ROOT')]
    cands += [os.path.join(l, 'steamapps', 'common', 'assettocorsa') for l in _steam_libraries()]
    cands.append(DEFAULT_AC)
    for c in cands:
        if c and os.path.isdir(os.path.join(c, 'content', 'tracks')):
            return os.path.normpath(c)
    return ''


def ac_tracks():
    r = find_ac()
    return os.path.join(r, 'content', 'tracks') if r else ''


def foreign_track(sid):
    """is there a track with this folder name in AC that was not made by this tool? (it must never be replaced)"""
    d = os.path.join(ac_tracks(), sid) if ac_tracks() else ''
    if not d or not os.path.isdir(d) or not os.listdir(d): return False
    try:
        t = open(os.path.join(d, 'ui', 'ui_track.json'), encoding='utf8', errors='replace').read()
        return not ('ac-stage-builder' in t or 'AC stage builder' in t)          # (author of the very first version)
    except OSError:
        return True


def first_run():
    """copy the bundled example stages into the work folder (never overwrites)"""
    dst = os.path.join(WORK, 'stages'); os.makedirs(dst, exist_ok=True)
    if os.path.normcase(os.path.abspath(dst)) == os.path.normcase(os.path.abspath(os.path.join(APP, 'stages'))):
        return
    for f in glob.glob(os.path.join(APP, 'stages', '*.json')):
        t = os.path.join(dst, os.path.basename(f))
        if not os.path.exists(t): shutil.copy(f, t)
