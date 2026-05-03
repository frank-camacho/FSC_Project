import json, platform, shutil, subprocess, sys, asyncio
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional

# helpers --------------------------------------------------------------

def try_import(modname: str):
    try:
        return __import__(modname)
    except Exception:
        return None

def run_cmd(cmd: List[str], timeout: int = 8) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=timeout, shell=False)
        return out.decode(errors="ignore")
    except Exception:
        return ""

def which(cmd: str) -> bool:
    return shutil.which(cmd) is not None

# models ---------------------------------------------------------------

@dataclass
class SectionStatus:
    ok: bool
    detail: Any
    error: Optional[str] = None

@dataclass
class EnvReport:
    os: Dict[str, Any]
    network_interfaces: SectionStatus
    wifi: SectionStatus
    bluetooth: SectionStatus
    serial_ports: SectionStatus
    usb: SectionStatus
    hid: SectionStatus
    cameras: SectionStatus
    microphones: SectionStatus
    tips: List[str]

# collectors -----------------------------------------------------------

def collect_os() -> Dict[str, Any]:
    return {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "python": sys.version.split()[0]
    }

def collect_network_interfaces() -> SectionStatus:
    psutil = try_import("psutil")
    if not psutil:
        return SectionStatus(False, [], "psutil no instalado")
    try:
        detail = []
        for name, addrs in psutil.net_if_addrs().items():
            ips = []
            for a in addrs:
                fam = str(a.family)
                ips.append({"family": fam, "address": a.address})
            s = psutil.net_if_stats().get(name)
            detail.append({
                "name": name,
                "isup": getattr(s, "isup", None),
                "mtu": getattr(s, "mtu", None),
                "speed_mbps": getattr(s, "speed", None),
                "ips": ips
            })
        return SectionStatus(True, detail)
    except Exception as e:
        return SectionStatus(False, [], f"net_if_addrs error: {e}")

def collect_wifi() -> SectionStatus:
    sysname = platform.system().lower()
    try:
        if sysname == "windows":
            # redes visibles
            nets = run_cmd(["netsh", "wlan", "show", "networks", "mode=Bssid"])
            # perfil activo
            prof = run_cmd(["netsh", "wlan", "show", "interfaces"])
            return SectionStatus(True, {"networks_raw": nets, "interfaces_raw": prof})
        elif sysname == "linux":
            if which("nmcli"):
                out = run_cmd(["nmcli", "-t", "-f", "ACTIVE,SSID,BSSID,CHAN,SIGNAL,SECURITY", "dev", "wifi"])
                return SectionStatus(True, {"nmcli": out})
            elif which("iwlist"):
                out = run_cmd(["iwlist", "scan"])
                return SectionStatus(True, {"iwlist": out})
            else:
                return SectionStatus(False, {}, "nmcli/iwlist no disponibles")
        elif sysname == "darwin":
            airport = "/System/Library/PrivateFrameworks/Apple80211.framework/Versions/Current/Resources/airport"
            if which("networksetup"):
                cur = run_cmd(["networksetup", "-getairportnetwork", "en0"])
            else:
                cur = ""
            if which(airport):
                scan = run_cmd([airport, "--scan"])
            else:
                scan = ""
            return SectionStatus(True, {"current": cur, "scan": scan})
        else:
            return SectionStatus(False, {}, "SO no soportado")
    except Exception as e:
        return SectionStatus(False, {}, f"wifi error: {e}")

# Bluetooth: Bleak (BLE) con fallback a PyBluez en Linux ----------------

async def _bleak_scan(timeout: float = 5.0) -> List[Dict[str, Any]]:
    bleak = try_import("bleak")
    if not bleak:
        return []
    try:
        devices = await bleak.BleakScanner.discover(timeout=timeout)
        out = []
        for d in devices:
            out.append({"name": getattr(d, "name", None), "address": getattr(d, "address", None), "rssi": getattr(d, "rssi", None)})
        return out
    except Exception:
        return []

def collect_bluetooth(timeout: float = 5.0) -> SectionStatus:
    sysname = platform.system().lower()
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        ble = loop.run_until_complete(_bleak_scan(timeout=timeout))
        loop.close()
        detail = {"ble": ble}
        # Windows clásico (inquiry) no es trivial sin libs nativas; en Linux podemos probar pybluez
        if sysname == "linux":
            bluez = try_import("bluetooth")  # pybluez
            if bluez and hasattr(bluez, "discover_devices"):
                try:
                    devs = bluez.discover_devices(duration=4, lookup_names=True)
                    detail["classic"] = [{"address": a, "name": n} for (a, n) in devs]
                except Exception:
                    pass
        ok = bool(ble) or ("classic" in detail and detail["classic"])
        return SectionStatus(ok, detail, None if ok else "sin hallazgos (verifica BT encendido/permiso)")
    except Exception as e:
        return SectionStatus(False, {}, f"bluetooth error: {e}")

def collect_serial_ports() -> SectionStatus:
    serial = try_import("serial")
    if not serial:
        return SectionStatus(False, [], "pyserial no instalado")
    try:
        from serial.tools import list_ports
        ports = []
        for p in list_ports.comports():
            ports.append({
                "device": p.device,
                "name": p.name,
                "description": p.description,
                "hwid": p.hwid,
                "vid": getattr(p, "vid", None),
                "pid": getattr(p, "pid", None),
                "manufacturer": getattr(p, "manufacturer", None),
                "serial_number": getattr(p, "serial_number", None)
            })
        return SectionStatus(True, ports)
    except Exception as e:
        return SectionStatus(False, [], f"serial list error: {e}")

def collect_usb() -> SectionStatus:
    usb = try_import("usb.core")
    if not usb:
        return SectionStatus(False, [], "pyusb no instalado (y/o libusb faltante)")
    try:
        import usb.core, usb.util
        devs = []
        for d in usb.core.find(find_all=True):
            devs.append({
                "idVendor": hex(getattr(d, "idVendor", 0)),
                "idProduct": hex(getattr(d, "idProduct", 0)),
                "bus": getattr(d, "bus", None),
                "address": getattr(d, "address", None)
            })
        return SectionStatus(True, devs)
    except Exception as e:
        return SectionStatus(False, [], f"usb error: {e}")

def collect_hid() -> SectionStatus:
    hid = try_import("hid")
    if not hid:
        # alternativa: hidapi via 'hid' puede no estar; en Windows, 'hidapi' binaria ayuda
        return SectionStatus(False, [], "hid (hidapi) no instalado")
    try:
        devs = hid.enumerate()
        out = []
        for d in devs:
            out.append({
                "vendor_id": hex(d.get("vendor_id", 0)),
                "product_id": hex(d.get("product_id", 0)),
                "product_string": d.get("product_string"),
                "manufacturer_string": d.get("manufacturer_string"),
                "path": d.get("path").decode(errors="ignore") if isinstance(d.get("path"), bytes) else d.get("path")
            })
        return SectionStatus(True, out)
    except Exception as e:
        return SectionStatus(False, [], f"hid error: {e}")

def collect_cameras() -> SectionStatus:
    cv2 = try_import("cv2")
    if not cv2:
        return SectionStatus(False, [], "opencv-python no instalado")
    try:
        # probamos índices 0..4
        found = []
        for idx in range(0, 5):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if platform.system().lower()=="windows" else cv2.VideoCapture(idx)
            if cap is None or not cap.isOpened():
                continue
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            found.append({"index": idx, "width": w, "height": h})
            cap.release()
        return SectionStatus(bool(found), found, None if found else "no se detectaron cámaras en 0..4")
    except Exception as e:
        return SectionStatus(False, [], f"camera error: {e}")

def collect_microphones() -> SectionStatus:
    sd = try_import("sounddevice")
    if not sd:
        return SectionStatus(False, [], "sounddevice no instalado (PortAudio requerido)")
    try:
        devs = sd.query_devices()
        ins = [d for d in devs if d.get("max_input_channels", 0) > 0]
        return SectionStatus(bool(ins), ins, None if ins else "sin dispositivos de entrada")
    except Exception as e:
        return SectionStatus(False, [], f"audio error: {e}")

# main API -------------------------------------------------------------

def discover_environment() -> EnvReport:
    tips: List[str] = []
    osinfo = collect_os()
    ni = collect_network_interfaces()
    wifi = collect_wifi()
    bt = collect_bluetooth()
    sp = collect_serial_ports()
    usb = collect_usb()
    hid = collect_hid()
    cams = collect_cameras()
    mics = collect_microphones()

    # tips (acciones sugeridas para “dominar”)
    if not bt.ok:
        tips.append("Instala 'bleak' para escaneo BLE y asegúrate de que Bluetooth esté encendido.")
    if not sp.ok:
        tips.append("Instala 'pyserial' para detectar puertos COM/tty.")
    if osinfo.get("system") == "Windows" and not cams.ok:
        tips.append("Instala 'opencv-python' (y permite acceso a cámara en Privacidad de Windows).")
    if not usb.ok:
        tips.append("Instala 'pyusb' y libusb (en Windows, Zadig para driver WinUSB).")
    if not mics.ok:
        tips.append("Instala 'sounddevice' (requiere PortAudio) y habilita permisos de micrófono.")

    return EnvReport(
        os=osinfo,
        network_interfaces=ni,
        wifi=wifi,
        bluetooth=bt,
        serial_ports=sp,
        usb=usb,
        hid=hid,
        cameras=cams,
        microphones=mics,
        tips=tips
    )

def write_report(out_path_json: str, out_path_txt: Optional[str] = None):
    rep = discover_environment()
    with open(out_path_json, "w", encoding="utf-8") as f:
        json.dump({
            "os": rep.os,
            "network_interfaces": asdict(rep.network_interfaces),
            "wifi": asdict(rep.wifi),
            "bluetooth": asdict(rep.bluetooth),
            "serial_ports": asdict(rep.serial_ports),
            "usb": asdict(rep.usb),
            "hid": asdict(rep.hid),
            "cameras": asdict(rep.cameras),
            "microphones": asdict(rep.microphones),
            "tips": rep.tips
        }, f, indent=2, ensure_ascii=False)

    if out_path_txt:
        def flag(s: SectionStatus) -> str:
            return "OK" if s.ok else "FAIL"
        lines = []
        lines.append(f"OS: {rep.os}")
        lines.append(f"Network: {flag(rep.network_interfaces)} ({len(rep.network_interfaces.detail) if rep.network_interfaces.detail else 0} ifaces)")
        lines.append(f"Wi-Fi: {flag(rep.wifi)}")
        lines.append(f"Bluetooth: {flag(rep.bluetooth)}")
        lines.append(f"Serial: {flag(rep.serial_ports)}")
        lines.append(f"USB: {flag(rep.usb)}")
        lines.append(f"HID: {flag(rep.hid)}")
        lines.append(f"Cameras: {flag(rep.cameras)}")
        lines.append(f"Microphones: {flag(rep.microphones)}")
        lines.append("Tips:")
        for t in rep.tips: lines.append(f" - {t}")
        with open(out_path_txt, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
