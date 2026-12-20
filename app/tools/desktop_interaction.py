"""Bounded Windows desktop interaction handlers for the central tool executor."""

from __future__ import annotations

import ctypes
import os
import tempfile
import time
import uuid
from pathlib import Path

from app.tools import screen_tools, windows_uia

_TARGETS: dict[str, dict] = {}
_TARGET_TTL = 25.0
_MAX_TARGETS = 20
_MAX_OCR_ROWS = 100
_KEYS = {
    "enter": 0x0D, "tab": 0x09, "escape": 0x1B, "esc": 0x1B,
    "space": 0x20, "backspace": 0x08, "delete": 0x2E,
    "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27,
    "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    "ctrl": 0x11, "control": 0x11, "alt": 0x12, "shift": 0x10,
    "win": 0x5B, "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73,
    "f5": 0x74, "f6": 0x75, "f7": 0x76, "f8": 0x77,
    "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
}


def _is_windows():
    return os.name == "nt"


def list_windows(*, cancellation_event=None):
    return windows_uia.list_windows(cancellation_event=cancellation_event)


def inspect_window(window_title: str = "", target_process_id: int = 0, *, target_hwnd: int = 0, cancellation_event=None):
    return windows_uia.inspect_window(window_title, target_process_id=target_process_id,
                                      target_hwnd=target_hwnd,
                                      cancellation_event=cancellation_event)


def act_on_control(window_title: str, locator: dict, action: str, value: str = "",
                   target_process_id: int = 0, *, cancellation_event=None,
                   vertical_percent: float = None, horizontal_percent: float = None,
                   target_hwnd: int = 0):
    return windows_uia.act_on_control(window_title, locator, action, value,
                                      target_process_id=target_process_id,
                                      cancellation_event=cancellation_event,
                                      vertical_percent=vertical_percent,
                                      horizontal_percent=horizontal_percent,
                                      target_hwnd=target_hwnd)


def read_control_value(window_title: str, locator: dict, target_process_id: int = 0,
                       *, target_hwnd: int = 0, cancellation_event=None):
    return windows_uia.read_control_value(window_title, locator,
                                          target_process_id=target_process_id,
                                          target_hwnd=target_hwnd,
                                          cancellation_event=cancellation_event)


def act_on_window(window_title: str, action: str, target_process_id: int = 0,
                  target_hwnd: int = 0, *, cancellation_event=None):
    return windows_uia.act_on_window(window_title, action,
                                     target_process_id=target_process_id,
                                     target_hwnd=target_hwnd,
                                     cancellation_event=cancellation_event)


def _read_ocr(path: str):
    try:
        from PIL import Image
        with Image.open(path) as image:
            if image.width * image.height > 20_000_000:
                return None
    except Exception:
        return None
    try:
        import pytesseract
        from pytesseract import Output
        from PIL import Image
        with Image.open(path) as image:
            data = pytesseract.image_to_data(image, output_type=Output.DICT)
        lines = {}
        for i, raw in enumerate(data.get("text", [])):
            text = " ".join(str(raw).split())[:160]
            try:
                confidence = float(data.get("conf", [])[i])
                left, top = int(data["left"][i]), int(data["top"][i])
                width, height = int(data["width"][i]), int(data["height"][i])
            except (ValueError, TypeError, IndexError, KeyError):
                continue
            if text and confidence >= 40 and width > 0 and height > 0:
                key = tuple(data.get(field, [0] * len(data.get("text", [])))[i]
                            for field in ("block_num", "par_num", "line_num"))
                if key not in lines and len(lines) >= _MAX_OCR_ROWS:
                    break
                row = lines.setdefault(key, {"parts": [], "confidence": [],
                                             "left": left, "top": top,
                                             "right": left + width, "bottom": top + height})
                row["parts"].append(text)
                row["confidence"].append(confidence)
                row["left"] = min(row["left"], left)
                row["top"] = min(row["top"], top)
                row["right"] = max(row["right"], left + width)
                row["bottom"] = max(row["bottom"], top + height)
        rows = []
        for row in lines.values():
            rows.append({"text": " ".join(row["parts"])[:160],
                         "confidence": sum(row["confidence"]) / len(row["confidence"]),
                         "bounds": {"left": row["left"], "top": row["top"],
                                    "width": row["right"] - row["left"],
                                    "height": row["bottom"] - row["top"]}})
        return rows[:_MAX_OCR_ROWS]
    except Exception:
        pass
    try:
        from rapidocr_onnxruntime import RapidOCR
        result, _ = RapidOCR()(path)
        rows = []
        for item in (result or [])[:_MAX_OCR_ROWS]:
            points, text, confidence = item
            xs, ys = [float(p[0]) for p in points], [float(p[1]) for p in points]
            rows.append({"text": " ".join(str(text).split())[:160],
                         "confidence": float(confidence),
                         "bounds": {"left": int(min(xs)), "top": int(min(ys)),
                                    "width": int(max(xs)-min(xs)),
                                    "height": int(max(ys)-min(ys))}})
        return [row for row in rows if row["text"]][: _MAX_OCR_ROWS]
    except Exception:
        return None


def _capture_targets():
    fd, path = tempfile.mkstemp(prefix="vesper_observe_", suffix=".png")
    os.close(fd)
    try:
        capture = screen_tools.capture_screen(save_path=path)
        if not capture.get("ok") or not capture.get("path"):
            raise RuntimeError(capture.get("error", "Screen capture failed"))
        return _read_ocr(capture["path"])
    finally:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass


def find_visual_text(text: str, *, cancellation_event=None):
    query = " ".join(str(text or "").split())
    if not query or len(query) > 160:
        return {"ok": False, "error": "A bounded exact text query is required"}
    if cancellation_event and cancellation_event.is_set():
        return {"ok": False, "error": "Observation cancelled"}
    rows = _capture_targets()
    if rows is None:
        return {"ok": False, "error": "Local OCR is unavailable"}
    matches = [row for row in rows if row["text"].casefold() == query.casefold()]
    now = time.monotonic()
    for key in list(_TARGETS):
        if now - _TARGETS[key]["created"] > _TARGET_TTL:
            _TARGETS.pop(key, None)
    if len(_TARGETS) >= _MAX_TARGETS:
        oldest = min(_TARGETS, key=lambda key: _TARGETS[key]["created"])
        _TARGETS.pop(oldest, None)
    targets = []
    for row in matches[:10]:
        target_id = uuid.uuid4().hex
        _TARGETS[target_id] = {"created": now, "text": row["text"], "bounds": row["bounds"]}
        targets.append({"target_id": target_id, "text": row["text"],
                        "confidence": row["confidence"], "bounds": row["bounds"]})
    return {"ok": True, "matches": targets,
            "ambiguous": len(matches) > 1, "count": len(matches)}


def _resolve_fresh(target_id: str, rows=None):
    saved = _TARGETS.get(str(target_id))
    if not saved or time.monotonic() - saved["created"] > _TARGET_TTL:
        raise ValueError("Visual target expired; observe the screen again")
    rows = _capture_targets() if rows is None else rows
    if rows is None:
        raise ValueError("Local OCR is unavailable")
    matches = [row for row in rows if row["text"].casefold() == saved["text"].casefold()]
    if len(matches) != 1:
        raise ValueError("Visual target disappeared or became ambiguous")
    return matches[0]["bounds"]


def _move(x: int, y: int):
    if not _is_windows() or not ctypes.windll.user32.SetCursorPos(int(x), int(y)):
        raise RuntimeError("Pointer movement unavailable")


def _mouse(flag: int):
    ctypes.windll.user32.mouse_event(flag, 0, 0, 0, 0)


def _virtual_key(name: str):
    if name in _KEYS:
        return _KEYS[name]
    if len(name) == 1 and name.isascii() and name.isalnum():
        return ord(name.upper())
    return None


def _click(bounds: dict, double: bool = False, cancellation_event=None):
    x = int(bounds["left"] + bounds["width"] / 2)
    y = int(bounds["top"] + bounds["height"] / 2)
    _move(x, y)
    _mouse(0x0002)
    _mouse(0x0004)
    if double:
        if cancellation_event and cancellation_event.is_set():
            raise RuntimeError("Pointer action cancelled")
        time.sleep(0.08)
        _mouse(0x0002)
        _mouse(0x0004)
    return {"x": x, "y": y}


def pointer_action(action: str, target_id: str = "", destination_id: str = "",
                   amount: int = 3, *, cancellation_event=None):
    if not _is_windows():
        return {"ok": False, "error": "Pointer actions require Windows"}
    if action not in {"click", "double_click", "move", "drag", "scroll_up", "scroll_down"}:
        return {"ok": False, "error": "Unsupported pointer action"}
    try:
        if cancellation_event and cancellation_event.is_set():
            raise ValueError("Pointer action cancelled")
        if action.startswith("scroll_"):
            bounds = _resolve_fresh(target_id)
            if cancellation_event and cancellation_event.is_set():
                raise ValueError("Pointer action cancelled")
            _move(int(bounds["left"] + bounds["width"] / 2),
                  int(bounds["top"] + bounds["height"] / 2))
            steps = max(1, min(8, int(amount)))
            delta = 120 * steps * (1 if action == "scroll_up" else -1)
            ctypes.windll.user32.mouse_event(0x0800, 0, 0, delta & 0xFFFFFFFF, 0)
            return {"ok": True, "action": action, "verified": False}
        fresh_rows = _capture_targets()
        if fresh_rows is None:
            raise ValueError("Local OCR is unavailable")
        origin = _resolve_fresh(target_id, fresh_rows)
        if action == "drag":
            destination = _resolve_fresh(destination_id, fresh_rows)
            if cancellation_event and cancellation_event.is_set():
                raise ValueError("Pointer action cancelled")
            _move(int(origin["left"] + origin["width"] / 2),
                  int(origin["top"] + origin["height"] / 2))
            _mouse(0x0002)
            _move(int(destination["left"] + destination["width"] / 2),
                  int(destination["top"] + destination["height"] / 2))
            if cancellation_event and cancellation_event.is_set():
                raise ValueError("Pointer action cancelled")
            _mouse(0x0004)
            return {"ok": True, "action": action, "verified": False}
        if action == "move":
            if cancellation_event and cancellation_event.is_set():
                raise ValueError("Pointer action cancelled")
            _move(int(origin["left"] + origin["width"] / 2), int(origin["top"] + origin["height"] / 2))
        else:
            if cancellation_event and cancellation_event.is_set():
                raise ValueError("Pointer action cancelled")
            _click(origin, double=action == "double_click", cancellation_event=cancellation_event)
        return {"ok": True, "action": action, "verified": False}
    except Exception as exc:
        try:
            _mouse(0x0004)
        except Exception:
            pass
        return {"ok": False, "error": str(exc)[:240]}


def keyboard_action(action: str, keys=None, text: str = "", *, cancellation_event=None):
    if not _is_windows():
        return {"ok": False, "error": "Keyboard actions require Windows"}
    if cancellation_event and cancellation_event.is_set():
        return {"ok": False, "error": "Keyboard action cancelled"}
    user32 = ctypes.windll.user32
    if action == "shortcut":
        names = [str(key).lower() for key in (keys or [])]
        virtual_keys = [_virtual_key(key) for key in names]
        if not 1 <= len(names) <= 4 or any(key is None for key in virtual_keys):
            return {"ok": False, "error": "Unsupported or oversized keyboard shortcut"}
        pressed = []
        try:
            for key in virtual_keys:
                if cancellation_event and cancellation_event.is_set():
                    return {"ok": False, "error": "Keyboard action cancelled"}
                user32.keybd_event(key, 0, 0, 0)
                pressed.append(key)
            for key in reversed(pressed):
                user32.keybd_event(key, 0, 0x0002, 0)
            pressed.clear()
            return {"ok": True, "action": action, "verified": False}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:240]}
        finally:
            for key in reversed(pressed):
                user32.keybd_event(key, 0, 0x0002, 0)
    if action == "type_text":
        if (not isinstance(text, str) or len(text) > 2000 or
                any(ord(char) < 32 and char not in "\n\r\t" for char in text)):
            return {"ok": False, "error": "Text exceeds the keyboard input limit"}
        try:
            for char in text:
                if cancellation_event and cancellation_event.is_set():
                    return {"ok": False, "error": "Keyboard action cancelled"}
                encoded = char.encode("utf-16-le", errors="surrogatepass")
                units = [encoded[i] | (encoded[i + 1] << 8) for i in range(0, len(encoded), 2)]
                for unit in units:
                    user32.keybd_event(0, unit, 0x0004, 0)
                    user32.keybd_event(0, unit, 0x0004 | 0x0002, 0)
            return {"ok": True, "action": action, "characters": len(text), "verified": False}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:240]}
    return {"ok": False, "error": "Unsupported keyboard action"}
