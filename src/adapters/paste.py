"""Optional foreground paste. Preserve supported clipboard formats and yield to manual focus changes."""
import ctypes as C
from ctypes import wintypes as W
from contextlib import contextmanager
import time
from .desktop import u,k,check,note_synthetic_input,pid_of,recipient,single_line_reply,user_in_target

def bind(dll,name,result,*args):
    fn=getattr(dll,name)
    fn.restype=result
    fn.argtypes=list(args)
    return fn

u.WindowFromPoint.argtypes = [W.POINT]
u.WindowFromPoint.restype = W.HWND
u.GetClipboardOwner.argtypes = []
u.GetClipboardOwner.restype = W.HWND

lock=bind(k,"GlobalLock",C.c_void_p,W.HANDLE)
unlock=bind(k,"GlobalUnlock",W.BOOL,W.HANDLE)
alloc=bind(k,"GlobalAlloc",W.HANDLE,W.UINT,C.c_size_t)
free=bind(k,"GlobalFree",W.HANDLE,W.HANDLE)
size=bind(k,"GlobalSize",C.c_size_t,W.HANDLE)
get=bind(u,"GetClipboardData",W.HANDLE,W.UINT)
put=bind(u,"SetClipboardData",W.HANDLE,W.UINT,W.HANDLE)
open_clip=bind(u,"OpenClipboard",W.BOOL,W.HWND)
create=bind(u,"CreateWindowExW",W.HWND,W.DWORD,W.LPCWSTR,W.LPCWSTR,W.DWORD,C.c_int,C.c_int,C.c_int,C.c_int,W.HWND,W.HMENU,W.HINSTANCE,W.LPVOID)
set_front=bind(u,"SetForegroundWindow",W.BOOL,W.HWND)
k.GetCurrentThreadId.argtypes = []
k.GetCurrentThreadId.restype = W.DWORD
u.AttachThreadInput.argtypes = [W.DWORD, W.DWORD, W.BOOL]
u.AttachThreadInput.restype = W.BOOL
u.BringWindowToTop.argtypes = [W.HWND]
u.BringWindowToTop.restype = W.BOOL
u.SwitchToThisWindow.argtypes = [W.HWND, W.BOOL]
u.SwitchToThisWindow.restype = None


def _activate_window(hwnd, fg_hwnd=None) -> bool:
    if set_front(hwnd):
        return True
    fg = u.GetForegroundWindow() if fg_hwnd is None else fg_hwnd
    cur_tid = k.GetCurrentThreadId()
    if not isinstance(cur_tid, int):
        return False
    attached = []
    for cand in (fg, hwnd):
        if cand:
            tid = u.GetWindowThreadProcessId(cand, None)
            if isinstance(tid, int) and tid and tid != cur_tid and tid not in attached:
                if u.AttachThreadInput(cur_tid, tid, True):
                    attached.append(tid)
    if not attached:
        return False
    try:
        u.BringWindowToTop(hwnd)
        if set_front(hwnd) or u.GetForegroundWindow() == hwnd:
            return True
    finally:
        for tid in reversed(attached):
            u.AttachThreadInput(cur_tid, tid, False)
    u.SwitchToThisWindow(hwnd, True)
    return u.GetForegroundWindow() == hwnd
class MouseInput(C.Structure):
    _fields_=[("dx",W.LONG),("dy",W.LONG),("data",W.DWORD),("flags",W.DWORD),("time",W.DWORD),("extra",C.c_size_t)]
class Keys(C.Structure):
    _fields_=[("vk",W.WORD),("scan",W.WORD),("flags",W.DWORD),("time",W.DWORD),("extra",C.c_size_t)]
class Payload(C.Union):
    _fields_=[("mouse",MouseInput),("key",Keys),("pad",C.c_byte*(32 if C.sizeof(C.c_void_p)==8 else 24))]
class Input(C.Structure):
    _fields_=[("kind",W.DWORD),("payload",Payload)]

def make_handle(data):
    h=alloc(2,len(data))
    addr=lock(h) if h else None
    if not addr:
        if h: free(h)
        raise ValueError("无法备份剪贴板")
    C.memmove(addr,data,len(data))
    unlock(h)
    return h

@contextmanager
def clipboard_text(text):
    owner=create(0,"STATIC","",0,0,0,0,0,W.HWND(-3),None,None,None)
    saved={}
    changed=False
    serial=None
    temp=None

    def read_copy(pid, send_copy):
        nonlocal serial
        starting = serial
        if not starting or u.GetClipboardSequenceNumber() != starting:
            return None
        send_copy()
        for _ in range(16):
            # Attribute only our application's copy, never another app's clipboard update.
            current = u.GetClipboardSequenceNumber()
            if current != starting:
                copied_owner = u.GetClipboardOwner()
                if not copied_owner or pid_of(copied_owner) != pid:
                    return None
                serial = current  # Restore even when the new content is unreadable or non-text.
                if open_clip(owner):
                    try:
                        if u.GetClipboardSequenceNumber() != current or u.GetClipboardOwner() != copied_owner:
                            return None
                        handle = get(13)  # CF_UNICODETEXT
                        length = size(handle) if handle else 0
                        if not 2 <= length <= 1024 * 1024:
                            return None
                        addr = lock(handle)
                        if not addr:
                            return None
                        try:
                            return C.string_at(addr, length - length % 2).decode("utf-16-le").partition("\0")[0]
                        except UnicodeDecodeError:
                            return None
                        finally:
                            unlock(handle)
                    finally:
                        u.CloseClipboard()
            time.sleep(.02)
        return None

    def restore():
        if not u.EmptyClipboard():
            raise ValueError("剪贴板还原失败，请人工检查")
        failed = False
        for fmt,h in list(saved.items()):
            if put(fmt,h):
                del saved[fmt]
            else:
                failed = True
        if failed:
            raise ValueError("部分剪贴板格式未能还原，请人工检查")
    try:
        if not owner or not open_clip(owner):
            raise ValueError("剪贴板正被占用，请稍后测试")
        try:
            fmt=0
            total=0
            while True:
                C.set_last_error(0)
                fmt=u.EnumClipboardFormats(fmt)
                if not fmt:
                    if C.get_last_error():
                        raise ValueError("无法完整读取剪贴板格式，已停止粘贴")
                    break
                label=C.create_unicode_buffer(128)
                u.GetClipboardFormatNameW(fmt,label,128)
                if fmt not in (1,7,13,16) and label.value not in ("HTML Format","Rich Text Format","PNG","Csv"):
                    raise ValueError("剪贴板含图片、文件或特殊格式，请保留内容并改用后台打字模式")
                raw=get(fmt)
                n=size(raw) if raw else 0
                total+=n
                if not n or total>16*1024*1024:
                    raise ValueError("剪贴板内容无法完整备份，已停止粘贴")
                addr=lock(raw)
                if not addr: raise ValueError("无法备份剪贴板")
                try:
                    saved[fmt]=make_handle(C.string_at(addr,n))
                finally:
                    unlock(raw)
            temp=make_handle((text+"\0").encode("utf-16-le"))
            if not u.EmptyClipboard(): raise ValueError("剪贴板不可写")
            changed=True
            if not put(13,temp):
                restore()
                raise ValueError("无法写入兼容粘贴话术")
            temp=None
            serial=u.GetClipboardSequenceNumber()
        finally:
            u.CloseClipboard()
        yield read_copy
    finally:
        try:
            if changed and serial is not None:
                for _ in range(20):
                    if open_clip(owner):
                        try:
                            if u.GetClipboardSequenceNumber()==serial:
                                restore()
                        finally:
                            u.CloseClipboard()
                        break
                    time.sleep(.025)
                else:
                    raise ValueError("剪贴板持续被占用，无法确认已还原，请人工检查")
        finally:
            for h in saved.values():
                free(h)
            if temp:
                free(temp)
            if owner:
                u.DestroyWindow(W.HWND(owner))

class GUIThread(C.Structure):
    _fields_=[("cb",W.DWORD),("flags",W.DWORD)]+[(n,W.HWND) for n in ("active","focus","capture","menu","move","caret")]+[("rect",W.RECT)]

def paste_into_target(win,target,text,verify_empty,yield_to_user: bool = True) -> str | None:
    check(win)
    previous = u.GetForegroundWindow()
    switched = previous != win.handle
    if switched:
        previous_pid = pid_of(previous) if previous else 0
        if not previous_pid or previous_pid == win.pid:
            raise ValueError("检测到人工接管，已取消兼容粘贴")
        if not _activate_window(win.handle, fg_hwnd=previous):
            raise ValueError("Windows 未允许临时激活聊天窗口，请使用后台模式或人工接管")
        time.sleep(0.04)
    try:
        def wait_foreground():
            cur = u.GetForegroundWindow()
            if switched and cur == previous:
                for step in range(8):
                    time.sleep(0.02)
                    cur = u.GetForegroundWindow()
                    if cur == win.handle:
                        break
                    if step == 3 and cur == previous:
                        _activate_window(win.handle, fg_hwnd=previous)
                        cur = u.GetForegroundWindow()
                        if cur == win.handle:
                            break
            return cur

        def guard(allow_settle: bool = False):
            check(win)
            if yield_to_user and not switched and user_in_target(win):
                raise ValueError("检测到人工接管，已取消兼容粘贴")
            info=GUIThread(C.sizeof(GUIThread))
            cur = wait_foreground() if allow_settle else u.GetForegroundWindow()
            if cur!=win.handle or not u.GetGUIThreadInfo(u.GetWindowThreadProcessId(win.handle,None),C.byref(info)):
                raise ValueError("兼容粘贴时焦点已变化")
            if info.focus != target and not u.IsChild(target, info.focus) and not (info.focus == win.handle and u.IsChild(win.handle, target)):
                raise ValueError("未确认聊天窗口输入区焦点，已取消粘贴")
        guard(allow_settle=True)
        verify_empty()

        def send_keys(events, failure):
            if any(u.GetAsyncKeyState(v)&0x8000 for v in (0x10,0x11,0x12,0x5b,0x5c)):
                raise ValueError("检测到用户正在按快捷键，已取消粘贴")
            # Distinguish our event from real input in the current system tick.
            tick = (k.GetTickCount() - 1) & 0xFFFFFFFF or 0xFFFFFFFF
            keys = (Input * len(events))(*(Input(1, Payload(key=Keys(vk, 0, flag, tick, 0)))
                                           for vk, flag in events))
            guard()
            if u.SendInput(len(keys), keys, C.sizeof(Input)) != len(keys):
                raise ValueError(failure)
            note_synthetic_input(tick)

        with clipboard_text(single_line_reply(text)) as read_copy:
            send_keys(((17, 0), (86, 0), (86, 2), (17, 2)), "聊天窗口未确认粘贴按键")
            time.sleep(.12)
            if read_copy is not None:
                send_keys(((17, 0), (65, 0), (65, 2), (17, 2)), "聊天窗口未确认选中草稿")
                try:
                    time.sleep(.025)
                    return read_copy(win.pid, lambda: send_keys(
                        ((17, 0), (67, 0), (67, 2), (17, 2)), "聊天窗口未确认复制草稿"))
                finally:
                    # Collapse the selection without modifying the draft or submitting it.
                    send_keys(((39, 0), (39, 2)), "未能取消草稿选中状态，请人工检查")
    finally:
        if switched and u.GetForegroundWindow()==win.handle:
            if pid_of(previous) != previous_pid or not _activate_window(previous, fg_hwnd=win.handle):
                raise ValueError("未能还原原前台窗口，已中止后续发送，请人工检查")
            if u.GetForegroundWindow() == win.handle:
                raise ValueError("前台仍停留在聊天窗口，已中止后续发送，请人工检查")


def foreground_click(win, x: int, y: int, yield_to_user: bool = True):
    check(win)
    target, _ = recipient(win, x, y, yield_to_user=yield_to_user)
    pt = W.POINT(x, y)
    if not u.ClientToScreen(W.HWND(win.handle), C.byref(pt)):
        raise ValueError("无法换算聊天窗口点击位置")
    previous = u.GetForegroundWindow()
    switched = previous != win.handle
    previous_pid = pid_of(previous) if (switched and previous) else 0
    if switched:
        if not previous_pid or previous_pid == win.pid:
            raise ValueError("检测到人工接管，已取消兼容点击")
        if not _activate_window(win.handle, fg_hwnd=previous):
            raise ValueError("Windows 未允许临时激活聊天窗口，请改用前台或人工操作")
        time.sleep(0.03)
    old_pos = W.POINT()
    can_restore = bool(u.GetCursorPos(C.byref(old_pos)))
    positioned = False
    try:
        check(win)
        if yield_to_user and not switched and user_in_target(win):
            raise ValueError("检测到人工接管，已取消兼容点击")
        cur = u.GetForegroundWindow()
        if switched and cur == previous:
            for step in range(8):
                time.sleep(0.02)
                cur = u.GetForegroundWindow()
                if cur == win.handle:
                    break
                if step == 3 and cur == previous:
                    _activate_window(win.handle, fg_hwnd=previous)
                    cur = u.GetForegroundWindow()
                    if cur == win.handle:
                        break
        if cur != win.handle:
            raise ValueError("兼容点击时窗口焦点已变化")
        if any(u.GetAsyncKeyState(v) & 0x8000 for v in (0x10, 0x11, 0x12, 0x5b, 0x5c)):
            raise ValueError("检测到用户正在按快捷键，已取消点击")
        tick = (k.GetTickCount() - 1) & 0xFFFFFFFF or 0xFFFFFFFF
        events = (Input * 2)(
            Input(0, Payload(mouse=MouseInput(0, 0, 0, 0x0002, tick, 0))),
            Input(0, Payload(mouse=MouseInput(0, 0, 0, 0x0004, tick, 0))),
        )
        if not u.SetCursorPos(pt.x, pt.y):
            raise ValueError("无法定位聊天窗口点击位置")
        positioned = True
        time.sleep(0.015)
        current_pos = W.POINT()
        if not u.GetCursorPos(C.byref(current_pos)) or abs(current_pos.x - pt.x) > 5 or abs(current_pos.y - pt.y) > 5:
            raise ValueError("检测到人工移动鼠标，已让出该会话")
        hit = u.WindowFromPoint(pt)
        if hit != target and not (hit and u.IsChild(target, hit) and pid_of(hit) == win.pid):
            raise ValueError("聊天窗口点击位置被遮挡，已让出该会话")
        if u.SendInput(2, events, C.sizeof(Input)) != 2:
            raise ValueError("聊天窗口未确认兼容点击操作")
        note_synthetic_input(tick)
        time.sleep(0.05)
    finally:
        if positioned and can_restore:
            current_pos = W.POINT()
            if u.GetCursorPos(C.byref(current_pos)) and (current_pos.x, current_pos.y) == (pt.x, pt.y):
                u.SetCursorPos(old_pos.x, old_pos.y)
        if switched and u.GetForegroundWindow() == win.handle:
            if pid_of(previous) != previous_pid or not _activate_window(previous, fg_hwnd=win.handle):
                raise ValueError("未能还原原前台窗口，已中止后续操作，请人工检查")
            if u.GetForegroundWindow() == win.handle:
                raise ValueError("前台仍停留在聊天窗口，已中止后续操作，请人工检查")
    return target


def clear_target_draft(win, x: int, y: int, yield_to_user: bool = True):
    """Foreground-click the input box and send Ctrl+A + Backspace to clear leftover draft."""
    target = foreground_click(win, x, y, yield_to_user=yield_to_user)
    previous = u.GetForegroundWindow()
    switched = previous != win.handle
    previous_pid = pid_of(previous) if (switched and previous) else 0
    if switched:
        if not previous_pid or previous_pid == win.pid or not _activate_window(win.handle, fg_hwnd=previous):
            raise ValueError("Windows 未允许临时激活聊天窗口以清空草稿")
        time.sleep(0.03)
    try:
        if any(u.GetAsyncKeyState(v) & 0x8000 for v in (0x10, 0x11, 0x12, 0x5b, 0x5c)):
            raise ValueError("检测到用户正在按快捷键，已取消清空草稿")
        tick = (k.GetTickCount() - 1) & 0xFFFFFFFF or 0xFFFFFFFF
        events = [(0x11, 0), (0x41, 0), (0x41, 2), (0x11, 2), (0x08, 0), (0x08, 2)]
        keys = (Input * len(events))(*(Input(1, Payload(key=Keys(vk, 0, flag, tick, 0))) for vk, flag in events))
        if u.SendInput(len(keys), keys, C.sizeof(Input)) != len(keys):
            raise ValueError("聊天窗口未确认清空草稿按键")
        note_synthetic_input(tick)
        time.sleep(0.06)
    finally:
        if switched and u.GetForegroundWindow() == win.handle:
            if pid_of(previous) == previous_pid:
                _activate_window(previous, fg_hwnd=win.handle)
    return target
