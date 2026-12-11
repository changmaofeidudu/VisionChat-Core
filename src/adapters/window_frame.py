import ctypes as C
from ctypes import wintypes as W
import threading

from PIL import Image
from imvision.screen import u

try:
    from windows_capture import WindowsCapture
except Exception:
    WindowsCapture = None

_last_capture_source = "unknown"


def capture_source() -> str:
    return _last_capture_source


def _bind(dll, name, result, *args):
    function = getattr(dll, name)
    function.restype = result
    function.argtypes = args
    return function


gdi = C.WinDLL("gdi32", use_last_error=True)
create_dc = _bind(gdi, "CreateCompatibleDC", W.HDC, W.HDC)
delete_dc = _bind(gdi, "DeleteDC", W.BOOL, W.HDC)
select_object = _bind(gdi, "SelectObject", W.HANDLE, W.HDC, W.HANDLE)
delete_object = _bind(gdi, "DeleteObject", W.BOOL, W.HANDLE)
create_dib = _bind(gdi, "CreateDIBSection", W.HBITMAP, W.HDC, W.LPCVOID, W.UINT,
                   C.POINTER(C.c_void_p), W.HANDLE, W.DWORD)
print_window = _bind(u, "PrintWindow", W.BOOL, W.HWND, W.HDC, W.UINT)
flush_gdi = _bind(gdi, "GdiFlush", W.BOOL)
PW_RENDERFULLCONTENT = 2


class BitmapInfoHeader(C.Structure):
    _fields_ = [("size", W.DWORD), ("width", W.LONG), ("height", W.LONG),
                ("planes", W.WORD), ("bit_count", W.WORD), ("compression", W.DWORD),
                ("size_image", W.DWORD), ("x_pels_per_meter", W.LONG), ("y_pels_per_meter", W.LONG),
                ("colors_used", W.DWORD), ("colors_important", W.DWORD)]


def client_box(win, size):
    origin=W.POINT()
    if not u.ClientToScreen(win.handle,C.byref(origin)):
        raise ValueError("无法定位聊天窗口客户区")
    rect=W.RECT()
    dwm=C.windll.dwmapi
    extended=dwm.DwmGetWindowAttribute(W.HWND(win.handle),9,C.byref(rect),C.sizeof(rect))==0
    bounds=[]
    if extended:
        bounds.append((rect.left,rect.top,rect.right,rect.bottom))
    if u.GetWindowRect(W.HWND(win.handle),C.byref(rect)):
        bounds.append((rect.left,rect.top,rect.right,rect.bottom))
    for left,top,right,bottom in bounds:
        if (right-left,bottom-top)==size:
            x,y=origin.x-left,origin.y-top
            w,h=win.size
            if x>=0 and y>=0 and x+w<=size[0] and y+h<=size[1]:
                return x,y,x+w,y+h
    if size==win.size:
        return (0,0,*size)
    raise ValueError("聊天窗口截图与客户区尺寸不一致，请恢复普通窗口后重试")

def _is_black(image):
    return all(high == 0 for _, high in image.getextrema())


def _grab_windows_capture(win):
    if WindowsCapture is None:
        raise RuntimeError("WindowsCapture 不可用")
    done=threading.Event()
    frames=[]
    errors=[]
    cap=WindowsCapture(window_hwnd=win.handle,cursor_capture=False,draw_border=None)
    @cap.event
    def on_frame_arrived(frame,control):
        try:
            if not frames and not errors:
                frames.append(Image.frombytes("RGB",(frame.width,frame.height),frame.frame_buffer.tobytes(),"raw","BGRX"))
        except Exception as exc:
            errors.append(exc)
        finally:
            try:
                control.stop()
            finally:
                done.set()
    @cap.event
    def on_closed():
        done.set()
    control=cap.start_free_threaded()
    try:
        if not done.wait(2) or errors or not frames:
            raise RuntimeError("Windows 暂未收到聊天窗口画面") from (errors[0] if errors else None)
    finally:
        if not control.is_finished():
            control.stop()
    return frames[0].crop(client_box(win,frames[0].size))


def _grab_print_window(win):
    hwnd = W.HWND(win.handle)
    rect, origin = W.RECT(), W.POINT()
    if not u.GetWindowRect(hwnd, C.byref(rect)) or not u.ClientToScreen(hwnd, C.byref(origin)):
        raise ValueError("无法定位聊天窗口客户区")
    width, height = rect.right - rect.left, rect.bottom - rect.top
    x, y = origin.x - rect.left, origin.y - rect.top
    right, bottom = x + win.size[0], y + win.size[1]
    if not (0 <= x < right <= width and 0 <= y < bottom <= height):
        raise ValueError("聊天窗口截图与客户区尺寸不一致，请恢复普通窗口后重试")

    dc = create_dc(None)
    if not dc:
        raise OSError("无法创建窗口截图设备")
    bitmap = previous = None
    try:
        header = BitmapInfoHeader(C.sizeof(BitmapInfoHeader), width, -height, 1, 32)
        pixels = C.c_void_p()
        bitmap = create_dib(dc, C.byref(header), 0, C.byref(pixels), None, 0)
        if not bitmap or not pixels.value:
            raise OSError("无法分配聊天窗口截图")
        previous = select_object(dc, bitmap)
        if not previous:
            raise OSError("无法绑定聊天窗口截图")
        count = width * height * 4
        for flags in (PW_RENDERFULLCONTENT, 0):
            C.memset(pixels, 0, count)
            if print_window(hwnd, dc, flags):
                flush_gdi()
                frame = Image.frombytes("RGB", (width, height), C.string_at(pixels, count), "raw", "BGRX")
                client = frame.crop((x, y, right, bottom))
                if not _is_black(client):
                    return client
        raise ValueError("PrintWindow 未返回可用的聊天窗口客户区画面")
    finally:
        if previous:
            select_object(dc, previous)
        if bitmap:
            delete_object(bitmap)
        delete_dc(dc)


def grab_client(win):
    global _last_capture_source
    try:
        image = _grab_windows_capture(win)
        if max(high - low for low, high in image.getextrema()) >= 16:
            _last_capture_source = "wgc"
            return image
    except Exception:
        # The native extension can fail at construction, during capture, or while stopping.
        pass
    _last_capture_source = "print_window"
    return _grab_print_window(win)
