import ctypes
import ctypes.wintypes
import datetime
import ipaddress
import json
import logging
import os
import shutil
import subprocess
import urllib.parse
import urllib.request
import webbrowser
import importlib
import threading
import shlex
import time
from urllib.parse import urlsplit, urlunsplit
from app.tools.app_discovery import (
    resolve_application,
    application_registry,
    disambiguate_application_matches,
)

logger = logging.getLogger(__name__)


def _safe_dict(ok: bool, **values):
    return {"ok": bool(ok), **values}


def get_system_status():
    battery_percent = charging = cpu_percent = ram_percent = None
    disks = {}
    top_cpu = []
    top_ram = []
    active_window = get_active_window_title()
    try:
        psutil = importlib.import_module("psutil")
        battery = psutil.sensors_battery()
        if battery:
            battery_percent = battery.percent
            charging = battery.power_plugged
        cpu_percent = psutil.cpu_percent(interval=0.2)
        ram_percent = psutil.virtual_memory().percent
        for letter in ("C", "D"):
            drive = f"{letter}:\\"
            if os.path.exists(drive):
                usage = psutil.disk_usage(drive)
                disks[letter] = {
                    "total_gb": round(usage.total / (1024 ** 3), 1),
                    "free_gb": round(usage.free / (1024 ** 3), 1),
                    "percent": usage.percent,
                }
        process_rows = []
        for proc in psutil.process_iter(["pid", "name", "cpu_percent", "memory_percent"]):
            try:
                info = proc.info
                process_rows.append(info)
            except Exception:
                continue
        top_cpu = sorted(process_rows, key=lambda item: item.get("cpu_percent") or 0, reverse=True)[:5]
        top_ram = sorted(process_rows, key=lambda item: item.get("memory_percent") or 0, reverse=True)[:5]
    except Exception:
        pass
    now = datetime.datetime.now()
    return _safe_dict(True, date=now.strftime("%Y-%m-%d"), time=now.strftime("%H:%M:%S"),
                      battery_percent=battery_percent, charging=charging,
                      cpu_percent=cpu_percent, ram_percent=ram_percent,
                      disks=disks, active_window=active_window,
                      top_cpu_processes=top_cpu, top_ram_processes=top_ram)


def get_active_window_title():
    if os.name != "nt":
        return ""
    try:
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
        buffer = ctypes.create_unicode_buffer(length + 1)
        ctypes.windll.user32.GetWindowTextW(hwnd, buffer, length + 1)
        return buffer.value
    except Exception:
        return ""


def _focus_window_for_pids(pids: set[int]):
    if os.name != "nt" or not pids:
        return None
    try:
        user32 = ctypes.windll.user32
        get_pid = user32.GetWindowThreadProcessId
        get_pid.argtypes = [ctypes.wintypes.HWND, ctypes.POINTER(ctypes.wintypes.DWORD)]
        get_pid.restype = ctypes.wintypes.DWORD
        callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        matches = []

        def visit(hwnd, _):
            if user32.IsWindowVisible(hwnd):
                pid = ctypes.wintypes.DWORD()
                get_pid(hwnd, ctypes.byref(pid))
                if pid.value in pids:
                    length = user32.GetWindowTextLengthW(hwnd)
                    if length > 0:
                        matches.append(int(hwnd))
                        return False
            return True

        user32.EnumWindows(callback_type(visit), 0)
        if not matches:
            return None
        hwnd = matches[0]
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        else:
            user32.ShowWindow(hwnd, 5)  # SW_SHOW
        user32.SetForegroundWindow(hwnd)
        return hwnd
    except Exception:
        return None


def open_application(app_name: str):
    raw_name = str(app_name).strip()
    name = raw_name.lower()
    logger.info(f"Attempting to open application: {name}")
    if not name:
        return _safe_dict(False, error="Application name is required")

    outcome = application_registry.resolve(raw_name)
    resolved_app = outcome.application
    if outcome.status == "ambiguous":
        disambiguated = disambiguate_application_matches(raw_name, outcome.matches)
        if disambiguated is not None:
            resolved_app = disambiguated
        else:
            matches = [
                {"name": item.application.name, "executable": item.application.executable,
                 "source": item.application.source}
                for item in outcome.matches
            ]
            return _safe_dict(False, status="ambiguous", app=name,
                              error="Application name is ambiguous",
                              reason=outcome.reason, matches=matches)
    elif outcome.status != "resolved" or resolved_app is None:
        return _safe_dict(False, status="not_found", app=name,
                          error=f"Application '{raw_name}' was not found via dynamic discovery",
                          reason=outcome.reason)

    executable = os.path.normpath(os.path.expandvars(resolved_app.executable))
    if not os.path.isfile(executable) or not executable.lower().endswith((".exe", ".bat", ".cmd", ".com")):
        return _safe_dict(False, status="invalid_executable", app=name,
                          error="Resolved executable is missing or invalid",
                          executable=executable)

    running = []
    if resolved_app.source != "packaged":
        try:
            import psutil
            target_name = str(resolved_app.process_name or "").casefold()
            for proc in psutil.process_iter(["pid", "name", "exe"]):
                try:
                    info = proc.info
                    exe = str(info.get("exe") or "")
                    name_matches = (
                        os.path.normcase(os.path.normpath(exe)) == os.path.normcase(os.path.normpath(executable))
                        if exe else str(info.get("name") or "").casefold() == target_name
                    )
                    if name_matches:
                        running.append({"pid": int(info["pid"]), "name": str(info.get("name") or "")})
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    continue
        except Exception:
            pass
    if running:
        focused_hwnd = _focus_window_for_pids({row["pid"] for row in running})
        return _safe_dict(True, status="already_running", app=name,
                          executable=executable, processes=running,
                          focused_hwnd=focused_hwnd, already_running=True)

    try:
        arguments = shlex.split(resolved_app.arguments, posix=False) if resolved_app.arguments else []
        command = [executable, *[arg.strip('"') for arg in arguments]]
        logger.info("Launching %s via %s", name, executable)
        process = subprocess.Popen(
            command,
            shell=False,
            cwd=resolved_app.working_directory or None,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        pid = int(process.pid)
        if resolved_app.source == "packaged":
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                code = process.poll()
                if code is not None:
                    if code in (0, 1):
                        return _safe_dict(True, status="launched", app=name,
                                          executable=executable, arguments=resolved_app.arguments,
                                          pid=pid, packaged=True, already_running=False)
                    return _safe_dict(False, status="launch_failed", app=name,
                                      executable=executable,
                                      error=f"Packaged application exited with code {code}")
                time.sleep(0.05)
            return _safe_dict(True, status="launched", app=name,
                              executable=executable, arguments=resolved_app.arguments,
                              pid=pid, packaged=True, already_running=False)

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            try:
                if process.poll() is not None:
                    return _safe_dict(False, status="launch_failed", app=name,
                                      executable=executable, error="Application exited immediately")
            except Exception:
                pass
            try:
                import psutil
                proc = psutil.Process(pid)
                if proc.is_running():
                    children = [child.pid for child in proc.children(recursive=True)]
                    return _safe_dict(True, status="launched", app=name,
                                      executable=executable, pid=pid,
                                      child_process_ids=children,
                                      already_running=False)
            except Exception:
                time.sleep(0.1)
        return _safe_dict(True, status="launched", app=name,
                          executable=executable, pid=pid,
                          already_running=False)
    except Exception as exc:
        logger.error("Error launching %s: %s", name, exc)
        return _safe_dict(False, status="launch_failed", app=name,
                          executable=executable, error=str(exc))


def control_volume(action: str, steps: int = 5):
    action = str(action).strip().lower()
    try:
        steps = max(1, min(int(steps), 20))
    except Exception:
        steps = 5
    if action in {"mute", "unmute"}:
        if os.name == "nt":
            try:
                pycaw = importlib.import_module("pycaw.pycaw")
                AudioUtilities = pycaw.AudioUtilities
                IAudioEndpointVolume = pycaw.IAudioEndpointVolume
                devices = AudioUtilities.GetSpeakers()
                volume = getattr(devices, "EndpointVolume", None)
                if volume is None:
                    comtypes = importlib.import_module("comtypes")
                    CLSCTX_ALL = comtypes.CLSCTX_ALL
                    interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                    volume = interface.QueryInterface(IAudioEndpointVolume)
                volume.SetMute(action == "mute", None)
                return _safe_dict(True, action=action, muted=action == "mute",
                                  volume_percent=_volume_percent_from_endpoint(volume))
            except Exception:
                pass
        if os.name == "nt":
            try:
                import shutil as _shutil
                nircmd = _shutil.which("nircmd") or _shutil.which("nircmd.exe")
                if nircmd:
                    subprocess.run([nircmd, "mutesysvolume", "1" if action == "mute" else "0"],
                                   capture_output=True, timeout=5, check=False)
                    return _safe_dict(True, action=action, muted=action == "mute",
                                      volume_percent=get_volume().get("volume_percent"))
            except Exception:
                pass
        key = 0xAD
        try:
            ctypes.windll.user32.keybd_event(key, 0, 0, 0)
            ctypes.windll.user32.keybd_event(key, 0, 2, 0)
            return _safe_dict(True, action=action, fallback="media_key", exact=False)
        except Exception as exc:
            return _safe_dict(False, error=str(exc))
    key = {"up": 0xAF, "down": 0xAE}.get(action)
    if key is None:
        return _safe_dict(False, error="Action must be up, down, mute, or unmute")
    try:
        if os.name == "nt":
            count = 1 if action == "mute" else steps
            for _ in range(count):
                ctypes.windll.user32.keybd_event(key, 0, 0, 0)
                ctypes.windll.user32.keybd_event(key, 0, 2, 0)
            return _safe_dict(True, action=action, steps=count)
    except Exception as exc:
        return _safe_dict(False, error=str(exc))
    return _safe_dict(False, error="Volume control is unavailable")


def _volume_percent_from_endpoint(endpoint):
    try:
        return round(endpoint.GetMasterVolumeLevelScalar() * 100)
    except Exception:
        return None


def _comtypes_endpoint():
    try:
        comtypes = importlib.import_module("comtypes")
        pycaw = importlib.import_module("pycaw.pycaw")
        CLSCTX_ALL = comtypes.CLSCTX_ALL
        AudioUtilities = pycaw.AudioUtilities
        IAudioEndpointVolume = pycaw.IAudioEndpointVolume
        devices = AudioUtilities.GetSpeakers()
        endpoint_volume = getattr(devices, "EndpointVolume", None)
        if endpoint_volume is not None:
            return endpoint_volume
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        return interface.QueryInterface(IAudioEndpointVolume)
    except Exception:
        try:
            comtypes = importlib.import_module("comtypes")
            comtypes_client = importlib.import_module("comtypes.client")
            pycaw = importlib.import_module("pycaw.pycaw")
            CLSCTX_ALL = comtypes.CLSCTX_ALL
            CreateObject = comtypes_client.CreateObject
            IAudioEndpointVolume = pycaw.IAudioEndpointVolume
            devices = CreateObject("MMDeviceEnumerator")
            endpoint = devices.GetDefaultAudioEndpoint(0, 1)
            interface = endpoint.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            return interface.QueryInterface(IAudioEndpointVolume)
        except Exception:
            return None


def get_volume():
    holder = []
    def worker():
        try:
            comtypes = importlib.import_module("comtypes")
            comtypes.CoInitialize()
            volume = _comtypes_endpoint()
            if volume is not None:
                percent = _volume_percent_from_endpoint(volume)
                holder.append(_safe_dict(True, volume_percent=percent,
                                         muted=bool(volume.GetMute()),
                                         method="pycaw"))
                return
            holder.append(_safe_dict(False, error="Endpoint unavailable"))
        except Exception as exc:
            holder.append(_safe_dict(False, error=str(exc)))
        finally:
            try:
                comtypes = importlib.import_module("comtypes")
                comtypes.CoUninitialize()
            except Exception:
                pass
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout=8)
    if holder and holder[0].get("ok"):
        return holder[0]
    if os.name == "nt":
        import shutil as _shutil
        nircmd = _shutil.which("nircmd") or _shutil.which("nircmd.exe")
        if nircmd:
            return _safe_dict(False, error="Exact status from NirCmd is unavailable",
                              fallback="nircmd")
        native_percent = _windows_audio_endpoint_script("get")
        if native_percent is not None:
            return _safe_dict(True, volume_percent=native_percent,
                              muted=None, method="windows_endpoint")
    return _safe_dict(False, error="Volume status unavailable")


def _windows_audio_endpoint_script(operation: str, percent: int | None = None):
    if os.name != "nt":
        return None
    if operation == "get":
        expression = (
            "$ep=$enumerator.GetDefaultAudioEndpoint(0,1);"
            "$vol=$ep.Activate([System.Guid]'5CDF2C82-841E-4546-9722-0CF74078229A',23,$null,[Type]$null);"
            "[Console]::Out.Write(($vol.GetMasterVolumeLevelScalar()*100).ToString('0'));"
        )
    else:
        if percent is None:
            return None
        expression = (
            "$ep=$enumerator.GetDefaultAudioEndpoint(0,1);"
            "$vol=$ep.Activate([System.Guid]'5CDF2C82-841E-4546-9722-0CF74078229A',23,$null,[Type]$null);"
            f"$vol.SetMasterVolumeLevelScalar({max(0, min(100, int(percent))) / 100.0},[System.Guid]::Empty);"
            "[Console]::Out.Write(($vol.GetMasterVolumeLevelScalar()*100).ToString('0'));"
        )
    script = (
        "Add-Type -AssemblyName System.Runtime;"
        "$type=[System.Runtime.InteropServices.Marshal];"
        "$enumerator=[Activator]::CreateInstance([type]::GetTypeFromCLSID([Guid]'BCDE0395-E52F-467C-8E3D-C4579291692E'));"
        + expression
    )
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True, text=True, timeout=8, check=False,
        )
        if result.returncode == 0:
            value = result.stdout.strip()
            if value:
                return round(float(value))
    except Exception:
        pass
    return None


def set_volume(percent: int):
    try:
        percent = max(0, min(100, int(percent)))
    except Exception:
        return _safe_dict(False, error="Volume percent must be an integer")
    result_holder = []
    def worker():
        try:
            comtypes = importlib.import_module("comtypes")
            comtypes.CoInitialize()
            pycaw = importlib.import_module("pycaw.pycaw")
            AudioUtilities = pycaw.AudioUtilities
            IAudioEndpointVolume = pycaw.IAudioEndpointVolume
            devices = AudioUtilities.GetSpeakers()
            volume = getattr(devices, "EndpointVolume", None)
            if volume is None:
                CLSCTX_ALL = comtypes.CLSCTX_ALL
                interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                volume = interface.QueryInterface(IAudioEndpointVolume)
            volume.SetMasterVolumeLevelScalar(percent / 100.0, None)
            actual = _volume_percent_from_endpoint(volume)
            result_holder.append(_safe_dict(True, volume=percent,
                                            volume_percent=actual,
                                            exact=actual is not None,
                                            method="pycaw"))
        except Exception as exc:
            result_holder.append(_safe_dict(False, error=str(exc)))
        finally:
            try:
                comtypes = importlib.import_module("comtypes")
                comtypes.CoUninitialize()
            except Exception:
                pass
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout=8)
    if result_holder and result_holder[0].get("ok"):
        return result_holder[0]
    if os.name == "nt":
        try:
            import shutil as _shutil
            nircmd = _shutil.which("nircmd") or _shutil.which("nircmd.exe")
            if nircmd:
                result = subprocess.run(
                    [nircmd, "setsysvolume", str(round(percent * 65535 / 100))],
                    capture_output=True,
                    timeout=5,
                    check=False,
                )
                if result.returncode == 0:
                    return _safe_dict(True, volume=percent, volume_percent=percent,
                                      exact=True, method="nircmd")
        except Exception:
            pass
        native_percent = _windows_audio_endpoint_script("set", percent)
        if native_percent is not None:
            return _safe_dict(True, volume=percent,
                              volume_percent=native_percent,
                              exact=native_percent == percent,
                              method="windows_endpoint")
    return _safe_dict(False, error="Volume control unavailable")


def get_brightness():
    try:
        sbc = importlib.import_module("screen_brightness_control")
        value = sbc.get_brightness()
        if isinstance(value, (list, tuple)):
            value = value[0] if value else None
        return _safe_dict(True, brightness=value)
    except Exception:
        pass
    if os.name != "nt":
        return _safe_dict(False, error="Brightness control unavailable")
    try:
        script = "(Get-Ciminstance -Namespace root/WMI -ClassName WmiMonitorBrightness | Select-Object -First 1).CurrentBrightness"
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            value = int(result.stdout.strip())
            return _safe_dict(True, brightness=value)
    except Exception:
        pass
    return _safe_dict(False, error="Brightness control unavailable")


def set_brightness(percent: int):
    try:
        percent = max(0, min(100, int(percent)))
    except Exception:
        return _safe_dict(False, error="Brightness percent must be an integer")
    try:
        sbc = importlib.import_module("screen_brightness_control")
        sbc.set_brightness(percent)
        return _safe_dict(True, brightness=percent)
    except Exception:
        pass
    if os.name != "nt":
        return _safe_dict(False, error="Brightness control unavailable")
    try:
        script = (
            "(Get-Ciminstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods "
            "| Select-Object -First 1).WmiSetBrightness(1,"
            f"{percent})"
        )
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            return _safe_dict(True, brightness=percent)
    except Exception:
        pass
    return _safe_dict(False, error="Brightness control unavailable")


def lock():
    try:
        if os.name == "nt":
            ctypes.windll.user32.LockWorkStation()
            return _safe_dict(True, action="lock")
    except Exception as exc:
        return _safe_dict(False, error=str(exc))
    return _safe_dict(False, error="Lock is unavailable")


def sleep():
    try:
        if os.name == "nt":
            subprocess.Popen(["rundll32.exe", "powrprof.dll,SetSuspendState", "0,1,0"], shell=False)
            return _safe_dict(True, action="sleep")
        return _safe_dict(False, error="Sleep is unavailable outside Windows")
    except Exception as exc:
        return _safe_dict(False, error=str(exc))


def restart():
    try:
        if os.name == "nt":
            subprocess.Popen(["shutdown", "/r", "/t", "5"], shell=False)
            return _safe_dict(True, action="restart")
        return _safe_dict(False, error="Restart is unavailable outside Windows")
    except Exception as exc:
        return _safe_dict(False, error=str(exc))


def shutdown():
    try:
        if os.name == "nt":
            subprocess.Popen(["shutdown", "/s", "/t", "5"], shell=False)
            return _safe_dict(True, action="shutdown")
        return _safe_dict(False, error="Shutdown is unavailable outside Windows")
    except Exception as exc:
        return _safe_dict(False, error=str(exc))


def list_processes(limit: int = 25):
    try:
        limit = max(1, min(200, int(limit)))
    except Exception:
        limit = 25
    try:
        import psutil
    except Exception:
        return _safe_dict(False, error="Process listing unavailable")
    try:
        processes = []
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                processes.append(proc.info)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
            if len(processes) >= limit:
                break
        return _safe_dict(True, processes=processes)
    except Exception:
        return _safe_dict(False, error="Process listing unavailable")


def get_environment_snapshot(section: str = "summary", refresh: bool = False):
    """Return bounded read-only host context through the IA-05 inventory."""
    from app.environment.discovery import EnvironmentInventory
    # Share one process-local inventory cache; section names are allowlisted.
    global _environment_inventory
    try:
        inventory = _environment_inventory
    except NameError:
        _environment_inventory = EnvironmentInventory()
        inventory = _environment_inventory
    snapshot = inventory.snapshot(refresh=bool(refresh)).as_dict()
    sections = snapshot["sections"]
    selected = {
        "summary": {key: sections[key] for key in ("system", "runtimes") if key in sections},
        "applications": {key: sections[key] for key in ("applications", "windows") if key in sections},
        "processes": {key: sections[key] for key in ("processes", "system") if key in sections},
        "development": {key: sections[key] for key in ("workspace", "runtimes", "system") if key in sections},
    }
    if section not in selected:
        return _safe_dict(False, error="Unknown environment section")
    return _safe_dict(True, collected_at=snapshot["collected_at"],
                      sections=selected[section], source_status=snapshot["source_status"])


def close_process(pid: int = 0, name: str = ""):
    protected_names = {
        "system", "registry", "smss.exe", "csrss.exe", "wininit.exe",
        "lsass.exe", "services.exe", "svchost.exe", "dwm.exe",
    }
    try:
        if pid:
            import psutil
            pid = int(pid)
            if pid <= 4 or pid == os.getpid():
                return _safe_dict(False, error="This process is protected")
            proc = psutil.Process(pid)
            proc.terminate()
            try:
                proc.wait(timeout=5)
                terminated = not proc.is_running()
            except psutil.TimeoutExpired:
                terminated = False
            return _safe_dict(bool(terminated), pid=pid, terminated=terminated,
                              error=None if terminated else "Process did not terminate within 5 seconds")
        if name:
            import psutil
            closed = []
            needle = str(name).strip().lower()
            if needle in protected_names:
                return _safe_dict(False, error="This process is protected")
            for proc in psutil.process_iter(["name"]):
                try:
                    process_name = str(proc.info.get("name") or "").lower()
                    if process_name == needle:
                        if proc.pid <= 4 or proc.pid == os.getpid() or process_name in protected_names:
                            continue
                        proc.terminate()
                        closed.append(proc.pid)
                except Exception:
                    continue
            return _safe_dict(True, name=name, closed=closed)
    except Exception as exc:
        return _safe_dict(False, error=str(exc))
    return _safe_dict(False, error="Provide pid or process name")


def close_application(app_name: str):
    """Close only processes associated with one resolved application entry."""
    raw_name = str(app_name or "").strip()
    if not raw_name:
        return _safe_dict(False, error="Application name is required")
    outcome = application_registry.resolve(raw_name)
    if outcome.status == "ambiguous":
        return _safe_dict(False, status="ambiguous", error="Application name is ambiguous",
                          reason=outcome.reason)
    if outcome.status != "resolved" or outcome.application is None:
        return _safe_dict(False, status="not_found", error="Application was not resolved")

    application = outcome.application
    executable = os.path.normpath(os.path.expandvars(application.executable))
    target_name = str(application.process_name or "").casefold()
    protected_names = {
        "system", "registry", "smss.exe", "csrss.exe", "wininit.exe",
        "lsass.exe", "services.exe", "svchost.exe", "dwm.exe",
    }
    try:
        import psutil
        targets = []
        for proc in psutil.process_iter(["pid", "name", "exe"]):
            try:
                info = proc.info
                exe = str(info.get("exe") or "")
                process_name = str(info.get("name") or "").casefold()
                matches = (
                    os.path.normcase(os.path.normpath(exe)) == os.path.normcase(os.path.normpath(executable))
                    if exe else process_name == target_name
                )
                if matches and proc.pid > 4 and proc.pid != os.getpid() and process_name not in protected_names:
                    targets.append(proc)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        if not targets:
            return _safe_dict(True, status="not_running", app=raw_name, closed=[])

        closed = []
        errors = []
        for proc in targets:
            try:
                proc.terminate()
                proc.wait(timeout=5)
                closed.append(proc.pid)
            except psutil.TimeoutExpired:
                errors.append({"pid": proc.pid, "error": "termination_timeout"})
            except (psutil.NoSuchProcess, psutil.AccessDenied) as exc:
                errors.append({"pid": proc.pid, "error": type(exc).__name__})
        return _safe_dict(not errors, status="closed" if not errors else "partial",
                          app=raw_name, closed=closed, errors=errors)
    except Exception as exc:
        return _safe_dict(False, status="close_failed", app=raw_name, error=str(exc))


def _packaged_app_id(application):
    arguments = str(getattr(application, "arguments", "") or "").strip()
    prefix = "shell:AppsFolder\\"
    if arguments.casefold().startswith(prefix.casefold()):
        return arguments[len(prefix):].strip().casefold()
    return ""


def _packaged_title_matches(application, title: str) -> bool:
    normalized_title = str(title or "").casefold()
    normalized_name = str(application.name or "").casefold()
    return bool(normalized_name and (
        normalized_title == normalized_name
        or normalized_title.endswith(" - " + normalized_name)
    ))


def _process_application_user_model_id(pid: int) -> str:
    """Return the Windows AppUserModelID for a process, if it has one."""
    if os.name != "nt":
        return ""
    handle = None
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        open_process = kernel32.OpenProcess
        open_process.argtypes = [ctypes.wintypes.DWORD, ctypes.wintypes.BOOL,
                                 ctypes.wintypes.DWORD]
        open_process.restype = ctypes.wintypes.HANDLE
        get_app_id = kernel32.GetApplicationUserModelId
        get_app_id.argtypes = [ctypes.wintypes.HANDLE,
                               ctypes.POINTER(ctypes.wintypes.UINT),
                               ctypes.wintypes.LPWSTR]
        get_app_id.restype = ctypes.wintypes.LONG
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = [ctypes.wintypes.HANDLE]
        close_handle.restype = ctypes.wintypes.BOOL
        handle = open_process(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ""
        length = ctypes.wintypes.UINT(512)
        buffer = ctypes.create_unicode_buffer(length.value)
        if get_app_id(handle, ctypes.byref(length), buffer) != 0:
            return ""
        return buffer.value.casefold()
    except (AttributeError, OSError, TypeError, ValueError):
        return ""
    finally:
        if handle:
            try:
                close_handle(handle)
            except Exception:
                pass


def _packaged_window_process_ids(application, title: str, descendant_process_ids) -> list[int]:
    expected_app_id = _packaged_app_id(application)
    if not expected_app_id or not _packaged_title_matches(application, title):
        return []
    return sorted({int(pid) for pid in descendant_process_ids
                   if int(pid) > 0 and
                   _process_application_user_model_id(int(pid)) == expected_app_id})


def get_application_windows(app_name: str):
    """Enumerate visible top-level Windows owned by one resolved application's process tree."""
    raw_name = str(app_name or "").strip()
    if os.name != "nt":
        return _safe_dict(False, error="Windows window enumeration is unavailable")
    outcome = application_registry.resolve(raw_name)
    if outcome.status == "ambiguous":
        return _safe_dict(False, status="ambiguous", error="Application name is ambiguous",
                          reason=outcome.reason)
    if outcome.status != "resolved" or outcome.application is None:
        return _safe_dict(False, status="not_found", error="Application was not resolved")

    application = outcome.application
    executable = os.path.normpath(os.path.expandvars(application.executable))
    process_ids = set()
    if application.source != "packaged":
        try:
            import psutil
            for proc in psutil.process_iter(["pid", "name", "exe"]):
                try:
                    info = proc.info
                    exe = str(info.get("exe") or "")
                    process_name = str(info.get("name") or "").casefold()
                    matches = (
                        os.path.normcase(os.path.normpath(exe)) == os.path.normcase(os.path.normpath(executable))
                        if exe else process_name == str(application.process_name or "").casefold()
                    )
                    if matches:
                        process_ids.add(proc.pid)
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    continue
        except Exception:
            pass

    try:
        user32 = ctypes.windll.user32
        get_pid = user32.GetWindowThreadProcessId
        get_pid.argtypes = [ctypes.wintypes.HWND, ctypes.POINTER(ctypes.wintypes.DWORD)]
        get_pid.restype = ctypes.wintypes.DWORD
        callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        candidate_windows = []

        def visit(hwnd, _):
            if user32.IsWindowVisible(hwnd):
                pid = ctypes.wintypes.DWORD()
                get_pid(hwnd, ctypes.byref(pid))
                length = user32.GetWindowTextLengthW(hwnd)
                if length:
                    title = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, title, length + 1)
                    candidate_windows.append({
                        "hwnd": int(hwnd),
                        "pid": pid.value,
                        "title": title.value[:500],
                        "minimized": bool(user32.IsIconic(hwnd)),
                    })
            return True

        user32.EnumWindows(callback_type(visit), 0)
        if application.source == "packaged":
            from app.tools.windows_uia import inspect_window
            windows = []
            # Exact display-title filtering keeps UIA inspection bounded and
            # avoids associating every Explorer window with the AppsFolder launcher.
            for candidate in candidate_windows:
                if not _packaged_title_matches(application, candidate["title"]):
                    continue
                try:
                    inspected = inspect_window(
                        candidate["title"], target_hwnd=candidate["hwnd"],
                        target_process_id=candidate["pid"],
                    )
                except Exception:
                    continue
                descendant_pids = {item.get("process_id") for item in inspected.get("elements", [])}
                packaged_pids = _packaged_window_process_ids(
                    application, candidate["title"], descendant_pids,
                )
                if packaged_pids:
                    process_ids.update(packaged_pids)
                    process_ids.add(candidate["pid"])
                    windows.append(candidate)
        else:
            windows = [candidate for candidate in candidate_windows
                       if candidate["pid"] in process_ids]
        if len(windows) == 0:
            status = "not_found"
        elif len(windows) == 1:
            status = "resolved"
        else:
            titles = {row["title"] for row in windows}
            status = "resolved" if len(titles) == 1 else "ambiguous"
        return _safe_dict(True, status=status, app=raw_name, windows=windows,
                          process_ids=sorted(process_ids),
                          reason="Multiple distinct top-level titles are associated" if status == "ambiguous" else "")
    except Exception as exc:
        return _safe_dict(False, status="enumeration_failed", app=raw_name, error=str(exc))


def open_website(query_or_url: str):
    value = str(query_or_url).strip()
    if not value:
        return _safe_dict(False, error="URL or search query is required")
    if "://" not in value:
        value = "https://www.google.com/search?q=" + urllib.parse.quote(value)
    try:
        opened = webbrowser.open(value)
        return _safe_dict(bool(opened), url=value)
    except Exception as exc:
        return _safe_dict(False, error=str(exc))


def open_camera():
    """Open the Windows Camera application."""
    try:
        outcome = application_registry.resolve("Camera")
        if outcome.status == "resolved" and outcome.application is not None:
            result = open_application(outcome.application.name)
            if result.get("ok"):
                return _safe_dict(True, status=result.get("status", "launched"),
                                  app="camera", method="app_registry", detail=result)
    except Exception:
        pass
    if os.name == "nt":
        try:
            if hasattr(os, "startfile"):
                os.startfile("microsoft.windows.camera:")
            else:
                subprocess.Popen(["explorer.exe", "microsoft.windows.camera:"], shell=False)
            return _safe_dict(True, status="launched", app="camera", method="uri")
        except Exception as exc:
            return _safe_dict(False, status="launch_failed", app="camera", error=str(exc))
    return _safe_dict(False, status="unavailable", app="camera",
                      error="Camera launch is only supported on Windows")


_PROACTIVE_LOCK = threading.Lock()
_PROACTIVE_SERVICE = None


def set_proactive_service(service) -> None:
    global _PROACTIVE_SERVICE
    with _PROACTIVE_LOCK:
        _PROACTIVE_SERVICE = service


def _get_proactive_service():
    global _PROACTIVE_SERVICE
    with _PROACTIVE_LOCK:
        if _PROACTIVE_SERVICE is None:
            from app.proactive.service import ProactiveService
            _PROACTIVE_SERVICE = ProactiveService()
        return _PROACTIVE_SERVICE


def _parse_due_time(raw_time: str) -> datetime.datetime:
    text = str(raw_time or "").strip()
    if not text:
        raise ValueError("Time is required")
    local_tz = datetime.datetime.now().astimezone().tzinfo or datetime.timezone.utc
    try:
        iso_parsed = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
        if iso_parsed.tzinfo is None:
            iso_parsed = iso_parsed.replace(tzinfo=local_tz)
        return iso_parsed.astimezone(datetime.timezone.utc)
    except ValueError:
        pass
    dateparser = importlib.import_module("dateparser")
    parsed = dateparser.parse(
        text,
        settings={
            "PREFER_DATES_FROM": "future",
            "RETURN_AS_TIMEZONE_AWARE": True,
        },
    )
    if parsed is None:
        raise ValueError(f"Could not understand time expression: '{text}'")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=local_tz)
    return parsed.astimezone(datetime.timezone.utc)


def set_reminder(message: str, due_time: str, title: str = ""):
    try:
        due_dt = _parse_due_time(due_time)
        service = _get_proactive_service()
        res = service.schedule_alert("reminder", message, due_dt, title=title)
        return _safe_dict(True, id=res["id"], kind="reminder",
                          title=res["title"], message=res["message"],
                          due_at=res["due_at"])
    except Exception as exc:
        return _safe_dict(False, error=str(exc))


def set_alarm(time_str: str, label: str = "Alarm"):
    try:
        due_dt = _parse_due_time(time_str)
        label_text = str(label or "").strip() or "Alarm"
        service = _get_proactive_service()
        res = service.schedule_alert("alarm", label_text, due_dt, title=label_text)
        return _safe_dict(True, id=res["id"], kind="alarm",
                          label=res["title"], due_at=res["due_at"])
    except Exception as exc:
        return _safe_dict(False, error=str(exc))


def list_reminders(include_completed: bool = False):
    try:
        service = _get_proactive_service()
        items = service.list_alerts(include_completed=bool(include_completed))
        return _safe_dict(True, items=items, count=len(items))
    except Exception as exc:
        return _safe_dict(False, items=[], count=0, error=str(exc))


def cancel_reminder(reminder_id: int):
    try:
        rid = int(reminder_id)
        service = _get_proactive_service()
        cancelled = bool(service.cancel_alert(rid))
        return _safe_dict(cancelled, cancelled=cancelled, id=rid,
                          **({} if cancelled else {"error": "Pending reminder or alarm not found"}))
    except Exception as exc:
        return _safe_dict(False, cancelled=False, id=reminder_id, error=str(exc))


def _loopback_cdp_endpoint() -> str:
    raw = os.environ.get("VESPER_CDP_ENDPOINT", "").strip() or "http://127.0.0.1:9222"
    try:
        parts = urlsplit(raw)
        host = (parts.hostname or "").lower()
        local = host == "localhost" or ipaddress.ip_address(host).is_loopback
        if (parts.scheme == "http" and local and parts.port
                and not parts.username and not parts.password):
            return f"{parts.scheme}://{parts.netloc}"
    except (ValueError, TypeError):
        pass
    return ""


def _probe_chrome_cdp_tabs(limit: int = 10) -> list[dict]:
    endpoint = _loopback_cdp_endpoint()
    if not endpoint:
        return []
    try:
        with urllib.request.urlopen(f"{endpoint}/json/list", timeout=0.025) as resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
    except Exception:
        return []
    if not isinstance(payload, list):
        return []
    tabs = []
    for entry in payload:
        if not isinstance(entry, dict) or entry.get("type") != "page":
            continue
        raw_url = str(entry.get("url") or "")
        safe_url = ""
        try:
            parts = urlsplit(raw_url)
            if (parts.scheme in {"http", "https"} and parts.hostname
                    and not parts.username and not parts.password):
                safe_url = urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))[:500]
        except Exception:
            safe_url = ""
        tabs.append({
            "title": str(entry.get("title") or "")[:300],
            "url": safe_url,
        })
        if len(tabs) >= limit:
            break
    return tabs


def get_live_context():
    """Return a fast (<30 ms) snapshot of foreground window, running apps, and Chrome state."""
    pid_names: dict[int, str] = {}
    chrome_running = False
    try:
        import psutil
        for proc in psutil.process_iter(["pid", "name"]):
            try:
                pid = int(proc.info["pid"])
                pname = str(proc.info.get("name") or "")
                pid_names[pid] = pname
                if pname.casefold() == "chrome.exe":
                    chrome_running = True
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
    except Exception:
        pass

    active_hwnd = 0
    active_pid = 0
    active_title = ""
    running_apps = []
    chrome_titles = []

    if os.name == "nt":
        try:
            user32 = ctypes.windll.user32
            get_pid = user32.GetWindowThreadProcessId
            get_pid.argtypes = [ctypes.wintypes.HWND, ctypes.POINTER(ctypes.wintypes.DWORD)]
            get_pid.restype = ctypes.wintypes.DWORD

            fg_hwnd = int(user32.GetForegroundWindow() or 0)
            active_hwnd = fg_hwnd
            if fg_hwnd:
                fg_pid = ctypes.wintypes.DWORD()
                get_pid(fg_hwnd, ctypes.byref(fg_pid))
                active_pid = int(fg_pid.value)
                fg_len = user32.GetWindowTextLengthW(fg_hwnd)
                if fg_len:
                    buf = ctypes.create_unicode_buffer(min(fg_len + 1, 512))
                    user32.GetWindowTextW(fg_hwnd, buf, len(buf))
                    active_title = buf.value[:300]

            callback_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

            def visit(hwnd, _):
                if user32.IsWindowVisible(hwnd):
                    length = user32.GetWindowTextLengthW(hwnd)
                    if length:
                        pid = ctypes.wintypes.DWORD()
                        get_pid(hwnd, ctypes.byref(pid))
                        buf = ctypes.create_unicode_buffer(min(length + 1, 512))
                        user32.GetWindowTextW(hwnd, buf, len(buf))
                        title = buf.value[:300]
                        if title:
                            pid_val = int(pid.value)
                            pname = pid_names.get(pid_val, "")
                            running_apps.append({
                                "title": title,
                                "hwnd": int(hwnd),
                                "pid": pid_val,
                                "process_name": pname,
                                "foreground": int(hwnd) == active_hwnd,
                            })
                            if "google chrome" in title.casefold() or pname.casefold() == "chrome.exe":
                                chrome_titles.append(title)
                return len(running_apps) < 30

            user32.EnumWindows(callback_type(visit), 0)
        except Exception:
            pass

    active_process_name = pid_names.get(active_pid, "") if active_pid else ""
    active_window = {
        "title": active_title,
        "hwnd": active_hwnd,
        "pid": active_pid,
        "process_name": active_process_name,
    }

    chrome_running = bool(chrome_running or chrome_titles)
    tabs = _probe_chrome_cdp_tabs() if chrome_running else []
    cdp_connected = bool(tabs)
    active_tab = None
    if tabs:
        for tab in tabs:
            tab_title = tab.get("title", "")
            if tab_title and active_title and tab_title.casefold() in active_title.casefold():
                active_tab = tab
                break
        if active_tab is None:
            active_tab = tabs[0]
    elif chrome_running:
        fallback_title = active_title if (
            "chrome" in active_title.casefold() or active_process_name.casefold() == "chrome.exe"
        ) else (chrome_titles[0] if chrome_titles else "")
        if fallback_title:
            active_tab = {"title": fallback_title, "url": ""}

    return _safe_dict(
        True,
        active_window=active_window,
        running_apps=running_apps,
        chrome={
            "running": chrome_running,
            "cdp_connected": cdp_connected,
            "active_tab": active_tab,
            "tabs": tabs,
        },
    )


def register_tools(target_registry) -> None:
    from app.tools.base import ToolSpec

    def _add(name, description, parameters, handler, domain, risk="normal",
             keywords=None, permissions=()):
        if target_registry.get(name) is not None:
            return
        target_registry.register(ToolSpec(
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
            domain=domain,
            risk=risk,
            keywords=keywords or [],
            permissions=permissions,
        ))

    def _schema(properties=None, required=None):
        return {
            "type": "object",
            "properties": properties or {},
            "required": required or [],
            "additionalProperties": False,
        }

    _add(
        "open_camera",
        "Open the Windows Camera application.",
        _schema(),
        open_camera,
        "applications",
        risk="normal",
        keywords=["camera", "webcam", "photo"],
    )
    _add(
        "set_reminder",
        "Schedule a reminder for a natural-language or ISO due time.",
        _schema({
            "message": {"type": "string"},
            "due_time": {"type": "string"},
            "title": {"type": "string", "default": ""},
        }, ["message", "due_time"]),
        set_reminder,
        "system",
        risk="normal",
        keywords=["reminder", "remind", "schedule"],
    )
    _add(
        "set_alarm",
        "Schedule an alarm for a natural-language or ISO time.",
        _schema({
            "time_str": {"type": "string"},
            "label": {"type": "string", "default": "Alarm"},
        }, ["time_str"]),
        set_alarm,
        "system",
        risk="normal",
        keywords=["alarm", "wake", "timer"],
    )
    _add(
        "list_reminders",
        "List pending or completed reminders and alarms.",
        _schema({"include_completed": {"type": "boolean", "default": False}}),
        list_reminders,
        "system",
        risk="read_only",
        keywords=["reminders", "alarms", "list reminders"],
    )
    _add(
        "cancel_reminder",
        "Cancel a pending reminder or alarm by its numeric id.",
        _schema({"reminder_id": {"type": "integer"}}, ["reminder_id"]),
        cancel_reminder,
        "system",
        risk="normal",
        keywords=["cancel reminder", "cancel alarm", "delete reminder"],
    )
    _add(
        "get_live_context",
        "Get live active window, visible running apps, and Chrome tab/URL context.",
        _schema(),
        get_live_context,
        "desktop",
        risk="read_only",
        keywords=["live context", "active window", "running apps", "chrome", "what is open"],
        permissions=("desktop.observe",),
    )
