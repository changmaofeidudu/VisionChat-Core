import ctypes as C
from ctypes import wintypes as W
from pathlib import Path
import re
import time

from .window_frame import grab_client
from imvision.screen import Window, u

ENUM = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
u.EnumWindows.argtypes = [ENUM, W.LPARAM]
u.IsWindowVisible.argtypes = [W.HWND]
u.ChildWindowFromPointEx.argtypes = [W.HWND, W.POINT, W.UINT]
u.ChildWindowFromPointEx.restype = W.HWND
u.MapWindowPoints.argtypes = [W.HWND, W.HWND, C.POINTER(W.POINT), W.UINT]
u.IsChild.argtypes = [W.HWND, W.HWND]
u.SendMessageTimeoutW.argtypes = [W.HWND,W.UINT,W.WPARAM,W.LPARAM,W.UINT,W.UINT,C.POINTER(C.c_size_t)]
k = C.WinDLL("kernel32", use_last_error=True)
k.OpenProcess.restype = W.HANDLE
k.QueryFullProcessImageNameW.argtypes = [W.HANDLE,W.DWORD,W.LPWSTR,C.POINTER(W.DWORD)]
k.GetTickCount.argtypes = []
k.GetTickCount.restype = W.DWORD

class LastInputInfo(C.Structure):
    _fields_ = [("cbSize", W.UINT), ("dwTime", W.DWORD)]

u.GetLastInputInfo.argtypes = [C.POINTER(LastInputInfo)]
u.GetLastInputInfo.restype = W.BOOL
u.GetAsyncKeyState.argtypes = [C.c_int]
u.GetAsyncKeyState.restype = W.SHORT

MANUAL_INPUT_MS = 1500
MANUAL_KEYS = (
    0x01, 0x02, 0x04, 0x05, 0x06,  # Mouse buttons
    0x08, 0x09, 0x0D, 0x10, 0x11, 0x12, 0x1B, 0x20, *range(0x21, 0x29), 0x2D, 0x2E,
    *range(0x30, 0x3A), *range(0x41, 0x5B), 0x5B, 0x5C, *range(0x60, 0x70),
)
_synthetic_input_tick = None

class WindowUnavailable(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


OPEN_WINDOW = "请先打开目标聊天窗口，保持窗口可见。"


def _window_title(handle):
    title = C.create_unicode_buffer(512)
    u.GetWindowTextW(handle, title, len(title))
    return title.value

def pid_of(handle):
    pid=W.DWORD()
    u.GetWindowThreadProcessId(handle,C.byref(pid))
    return pid.value

def inspect_window(handle):
    if u.IsIconic(handle):
        raise WindowUnavailable("WINDOW_MINIMIZED", "聊天窗口已最小化。请从任务栏或托盘恢复聊天窗口。")
    if not u.IsWindowVisible(handle):
        raise WindowUnavailable("WINDOW_HIDDEN", OPEN_WINDOW)
    rect=W.RECT()
    if not u.GetClientRect(handle,C.byref(rect)) or min(rect.right,rect.bottom)<80:
        raise WindowUnavailable("WINDOW_HIDDEN", "聊天窗口暂时不可见。请恢复或拉大聊天窗口。")
    return Window(handle,pid_of(handle),_window_title(handle),(rect.right,rect.bottom))

def process_name(pid):
    handle=k.OpenProcess(0x1000,False,pid)
    if not handle:
        return ""
    size=W.DWORD(32768)
    buf=C.create_unicode_buffer(size.value)
    try:
        if k.QueryFullProcessImageNameW(handle,0,buf,C.byref(size)):
            return Path(buf.value).name.lower()
        return ""
    finally:
        k.CloseHandle(W.HANDLE(handle))

def verified_window(title: str, executable: str):
    """Bind a single visible client window with exact title and process basename."""
    title = title.strip().casefold()
    executable = Path(executable).name.casefold()
    if not title or not executable:
        raise ValueError("需要明确指定窗口标题与进程文件名")

    candidates = []
    unavailable = {}

    @ENUM
    def visit(handle, _):
        if _window_title(handle).strip().casefold() != title:
            return True
        if process_name(pid_of(handle)) != executable:
            return True
        try:
            candidates.append(inspect_window(handle))
        except WindowUnavailable as exc:
            unavailable[exc.code] = exc
        return True

    u.EnumWindows(visit, 0)
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        raise WindowUnavailable("WINDOW_MULTIPLE", "检测到多个匹配窗口，请仅保留一个目标窗口。")
    for code in ("WINDOW_MINIMIZED", "WINDOW_HIDDEN"):
        if code in unavailable:
            raise unavailable[code]
    raise WindowUnavailable("WINDOW_NOT_FOUND", OPEN_WINDOW)


def check(win):
    if inspect_window(win.handle)!=win:
        raise ValueError("聊天窗口已更换或尺寸改变，请重新绑定或框选")

def capture_client(win):
    check(win)
    try:
        im=grab_client(win)
        if im.size != win.size or max(hi - lo for lo, hi in im.getextrema()) < 16:
            raise ValueError("窗口画面为空或尺寸异常")
    except Exception as exc:
        raise WindowUnavailable("WINDOW_CAPTURE_UNAVAILABLE", "暂时无法读取聊天窗口画面，请恢复聊天窗口后重试。") from exc
    check(win)
    return im

def note_synthetic_input(tick):
    global _synthetic_input_tick
    _synthetic_input_tick = tick

def user_in_target(win):
    foreground = u.GetForegroundWindow()
    if not foreground or pid_of(foreground) != win.pid:
        return False

    last_input = LastInputInfo(C.sizeof(LastInputInfo))
    if not u.GetLastInputInfo(C.byref(last_input)):
        return True  # We cannot confirm that the foreground window is idle.
    idle_ms = (k.GetTickCount() - last_input.dwTime) & 0xFFFFFFFF
    if idle_ms < MANUAL_INPUT_MS and last_input.dwTime != _synthetic_input_tick:
        return True
    return any(u.GetAsyncKeyState(key) & 0x8000 for key in MANUAL_KEYS)

def input_guard(win, yield_to_user: bool = True):
    check(win)
    if yield_to_user and user_in_target(win):
        raise ValueError("你正在操作聊天窗口，已让出该会话")
    foreground = u.GetForegroundWindow()
    if foreground and foreground != win.handle and pid_of(foreground) == win.pid:
        raise ValueError("聊天窗口弹窗位于前台，已让出该会话")

def recipient(win,x,y,yield_to_user: bool = True):
    input_guard(win,yield_to_user=yield_to_user)
    if not (0<=x<win.size[0] and 0<=y<win.size[1]):
        raise ValueError("操作位置已超出聊天窗口")
    h=win.handle
    point=W.POINT(x,y)
    while True:
        child=u.ChildWindowFromPointEx(h,point,7)
        if not child or child==h:
            return h, (point.y<<16)|(point.x&65535)
        if pid_of(child)!=win.pid:
            raise ValueError("聊天窗口子窗口身份不一致")
        u.MapWindowPoints(h,child,C.byref(point),1)
        h=child

def deliver(win,h,msg,wparam,lparam,yield_to_user: bool = True):
    input_guard(win,yield_to_user=yield_to_user)
    if pid_of(h)!=win.pid or (h!=win.handle and not u.IsChild(win.handle,h)):
        raise ValueError("接收操作的聊天窗口已变化")
    result=C.c_size_t()
    if not u.SendMessageTimeoutW(h,msg,wparam,lparam,0x22,350,C.byref(result)):
        raise ValueError("聊天窗口未确认后台操作，请检查会话")

def click(win,x,y,expected=None,yield_to_user: bool = True):
    h,pos=recipient(win,x,y,yield_to_user=yield_to_user)
    deliver(win,h,0x200,0,pos,yield_to_user=yield_to_user)
    deliver(win,h,0x201,1,pos,yield_to_user=yield_to_user)
    time.sleep(0.015)
    deliver(win,h,0x202,0,pos,yield_to_user=yield_to_user)
    return h


def scroll(win, x: int, y: int, steps: int = -3, yield_to_user: bool = True):
    """Send a background WM_MOUSEWHEEL scroll at client coordinates (x, y)."""
    h, _ = recipient(win, x, y, yield_to_user=yield_to_user)
    pt = W.POINT(int(x), int(y))
    u.ClientToScreen(win.handle, C.byref(pt))
    wparam = ((int(steps) * 120) & 0xFFFF) << 16
    lparam = ((pt.y & 0xFFFF) << 16) | (pt.x & 0xFFFF)
    deliver(win, h, 0x020A, wparam, lparam, yield_to_user=yield_to_user)
    return h

def single_line_reply(text: str) -> str:
    return re.sub(r"[\s\x00-\x1f\x7f-\x9f]+", " ", text).strip()


def type_text(win,text,target,yield_to_user: bool = True):
    raw=single_line_reply(text).encode("utf-16-le")
    for i in range(0,len(raw),2):
        deliver(win,target,0x102,int.from_bytes(raw[i:i+2],"little"),1,yield_to_user=yield_to_user)


def clear_draft(win, x, y, expected=None, yield_to_user: bool = True):
    """Focus the input box in the background and clear any leftover draft."""
    target = click(win, x, y, expected=expected, yield_to_user=yield_to_user)
    deliver(win, target, 0x0303, 0, 0, yield_to_user=yield_to_user)
    for _ in range(4):
        deliver(win, target, 0x0100, 0x08, 0, yield_to_user=yield_to_user)
        deliver(win, target, 0x0101, 0x08, 0, yield_to_user=yield_to_user)
    return target
