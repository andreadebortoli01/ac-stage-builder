"""The map page in a window of its own (pywebview, on the WebView2 that Windows already has) instead of the browser."""
import os, sys, ctypes, subprocess

TITLE = 'AC Stage Builder'
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def available():
    """can the page be shown here? pywebview installed and WebView2 present (its fallback, Internet Explorer, cannot draw the map)"""
    if os.name != 'nt': return False
    try:
        from webview.platforms import winforms
        return bool(winforms.is_chromium)
    except Exception as e:
        print('own window not available (%s): using the browser' % str(e)[:120]); return False


def ask(text, buttons=0x34):          # yes / no, warning sign
    """message box of Windows; True = yes / OK"""
    return ctypes.windll.user32.MessageBoxW(None, text, TITLE, buttons | 0x10000 | 0x40000) in (1, 6)          # in front of the other windows


def has_console():
    h = ctypes.windll.kernel32.GetConsoleWindow() if os.name == 'nt' else 1
    return bool(h) and (os.name != 'nt' or bool(ctypes.windll.user32.IsWindowVisible(h)))


class Api:
    """what the page can ask to the window (window.pywebview.api)"""
    def pick_folder(self, start=''):
        import webview
        r = webview.windows[0].create_file_dialog(webview.FileDialog.FOLDER, directory=start if start and os.path.isdir(start) else '')
        return (r if isinstance(r, str) else r[0]) if r else ''


def icon(storage):
    """the logo as .ico (from source: the installed program already has it in the exe)"""
    png = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'logo.png'); ico = os.path.join(storage, 'app.ico')
    if getattr(sys, 'frozen', False) or not os.path.exists(png): return None
    try:
        from PIL import Image
        if not os.path.exists(ico): Image.open(png).convert('RGBA').save(ico, sizes=[(256, 256), (48, 48), (32, 32), (16, 16)])
        return ico
    except Exception: return None


def agent():
    """user agent of WebView2 with the name of the program: the map services want to know who is asking"""
    from webview.platforms import winforms          # noqa (loads the WebView2 assembly)
    from Microsoft.Web.WebView2.Core import CoreWebView2Environment
    v = str(CoreWebView2Environment.GetAvailableBrowserVersionString()).split('.')[0]
    return 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/%s.0.0.0 Safari/537.36 Edg/%s.0.0.0 ACStageBuilder/1.4.0' % (v, v)


def show(url, storage, busy=lambda: False, stop=lambda: None):
    """opens the window and comes back when it is closed. busy() = a track is being built: closing asks first, then stop()"""
    import webview
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('ACStageBuilder.App')          # its own button and logo on the taskbar, not Python's
    w = webview.create_window(TITLE, url, js_api=Api(), width=1360, height=860, min_size=(900, 600), background_color='#FFFFFF', text_select=True)

    def closing():
        if not busy(): return True
        if not ask('Una pista \u00e8 ancora in creazione. Chiudendo si ferma e non viene installata.\n\nChiudere lo stesso?'): return False
        stop(); return True
    w.events.closing += closing
    os.makedirs(storage, exist_ok=True)
    webview.settings['ALLOW_DOWNLOADS'] = True          # "Salva in un file" of the page: Windows asks where
    webview.start(gui='edgechromium', private_mode=False, user_agent=agent(), storage_path=storage, icon=icon(storage))
