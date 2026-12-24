"""Collects the licence texts of everything PyInstaller packs into one file. usage: python installer/licenses.py <output file>"""
import importlib.metadata as md, os, re, sys

ROOTS = ['numpy', 'scipy', 'pillow', 'requests', 'matplotlib', 'pyproj', 'tifffile', 'imagecodecs', 'moderngl', 'pywebview', 'pyinstaller']
seen, todo = {}, list(ROOTS)
while todo:          # with everything they depend on
    n = re.sub(r'[-_.]+', '-', todo.pop()).lower()
    if n in seen: continue
    try: seen[n] = md.distribution(n)
    except md.PackageNotFoundError: continue
    todo += [re.match(r'[\w.-]+', r).group(0) for r in seen[n].requires or [] if 'extra ==' not in r]
out = ['Licences of the software and fonts packed with AC Stage Builder\n']
for n, d in sorted(seen.items()):
    out.append('\n%s\n%s %s   %s\n%s\n' % ('=' * 90, d.metadata['Name'], d.version, d.metadata.get('Home-page') or '', '=' * 90)); k = 0
    for f in d.files or []:
        if re.search(r'licen[cs]e|copying|notice|authors', os.path.basename(str(f)) + '/' + os.path.basename(os.path.dirname(str(f))), re.I) and not str(f).endswith(('.py', '.pyc')):
            try: out.append('--- %s\n%s\n' % (os.path.basename(str(f)), open(d.locate_file(f), encoding='utf8', errors='replace').read())); k += 1
            except OSError: pass
    if not k: out.append('Licence: %s\n' % (d.metadata.get('License-Expression') or d.metadata.get('License') or 'see the project page')); print('no licence text packed with', n)
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for t, p in (('Python %s' % sys.version.split()[0], os.path.join(sys.base_prefix, 'LICENSE.txt')), ('Archivo font', os.path.join(here, 'docs', 'fonts', 'OFL.txt'))):
    out.append('\n%s\n%s\n%s\n%s\n' % ('=' * 90, t, '=' * 90, open(p, encoding='utf8', errors='replace').read()))
open(sys.argv[1], 'w', encoding='utf8').write('\n'.join(out)); print('%d packages -> %s' % (len(seen), sys.argv[1]))
