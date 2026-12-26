"""Entry point of the installed app (AC Stage Builder.exe).
no arguments          -> map GUI in its own window
--run <script> [args] -> run one of the tools/ scripts inside the bundled interpreter"""
import os, sys, runpy

HERE = os.path.join(sys._MEIPASS, 'tools') if getattr(sys, 'frozen', False) else os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _bundle_deps():
    """never called: static imports so PyInstaller packs every library the tools/ scripts use"""
    import numpy, scipy.spatial, scipy.ndimage, scipy.interpolate, scipy.cluster.hierarchy  # noqa
    import PIL.Image, PIL.ImageDraw, PIL.ImageFont, PIL.ImageFilter  # noqa
    import requests, pyproj, tifffile, matplotlib, matplotlib.pyplot, matplotlib.path  # noqa
    import xml.etree.ElementTree, heapq, struct, glob, shutil, winreg, http.server  # noqa
    import kn5, dds, pacenotes, paths, textures, check_terrain, check_roads, road_network, rays, road_profile, road_tex, street, props, life, race, scene, cameras, grid, traffic, cover  # noqa
    import webview, webview.platforms.winforms, webview.platforms.edgechromium, clr, window  # noqa
    import moderngl, glcontext, scipy.sparse.linalg, scipy.signal, concurrent.futures  # noqa


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--run':
        script = os.path.join(HERE, sys.argv[2])
        sys.argv = [script] + sys.argv[3:]
        runpy.run_path(script, run_name='__main__')
    else:
        import stage_gui
        stage_gui.main()
