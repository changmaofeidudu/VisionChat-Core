import ctypes
from ctypes import wintypes as w
from dataclasses import dataclass
import os

from PIL import ImageGrab

u = ctypes.WinDLL("user32", use_last_error=True)
u.GetForegroundWindow.restype = w.HWND
u.GetClientRect.argtypes = [w.HWND, ctypes.POINTER(w.RECT)]
u.ClientToScreen.argtypes = [w.HWND, ctypes.POINTER(w.POINT)]
u.GetWindowTextW.argtypes = [w.HWND, w.LPWSTR, ctypes.c_int]
u.GetWindowThreadProcessId.argtypes = [w.HWND, ctypes.POINTER(w.DWORD)]
u.IsIconic.argtypes = [w.HWND]


def enable_dpi():
    try:
        set_context = u.SetProcessDpiAwarenessContext
        set_context.argtypes = [ctypes.c_void_p]
        set_context.restype = w.BOOL
        if set_context(ctypes.c_void_p(-4)) or set_context(ctypes.c_void_p(-3)):
            return
    except AttributeError:
        pass
    try:
        if ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0:
            return
    except OSError:
        pass
    u.SetProcessDPIAware()


@dataclass(frozen=True)
class Window:
    handle: int
    pid: int
    title: str
    size: tuple


def foreground():
    handle = u.GetForegroundWindow()
    pid = w.DWORD()
    u.GetWindowThreadProcessId(handle, ctypes.byref(pid))
    if not handle or u.IsIconic(handle) or pid.value == os.getpid():
        raise ValueError("请先把要识别的聊天窗口切到前台。")
    rect, origin = w.RECT(), w.POINT()
    if not u.GetClientRect(handle, ctypes.byref(rect)) or not u.ClientToScreen(handle, ctypes.byref(origin)):
        raise ValueError("无法读取窗口位置，请重新绑定。")
    title = ctypes.create_unicode_buffer(512)
    u.GetWindowTextW(handle, title, len(title))
    if rect.right < 80 or rect.bottom < 60:
        raise ValueError("窗口过小，请展开后重新绑定。")
    return Window(handle, pid.value, title.value, (rect.right, rect.bottom)), (origin.x, origin.y)


def capture(window=None, region=None):
    current, (x, y) = foreground()
    if window is not None and current != window:
        raise ValueError("目标窗口不在前台，或标题、大小已改变。")
    left, top, right, bottom = region or (0, 0, *current.size)
    bounds = (x + left, y + top, x + right, y + bottom)
    vx, vy, vw, vh = (u.GetSystemMetrics(i) for i in (76, 77, 78, 79))
    if bounds[0] < vx or bounds[1] < vy or bounds[2] > vx + vw or bounds[3] > vy + vh:
        raise ValueError("识别区域超出屏幕，请把窗口移回屏幕内。")
    frame = ImageGrab.grab(bbox=bounds, all_screens=True)
    if foreground() != (current, (x, y)):
        raise ValueError("截取时窗口发生变化，请重试。")
    return current, frame
