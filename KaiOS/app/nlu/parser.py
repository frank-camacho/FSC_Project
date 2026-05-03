import re
from typing import Optional
from ..schemas import Intent

DEVICE_PAT = r"(?:device|equipo|máquina|machine)[\s:-]*([\w\-]+)"
WINDOW_PAT = r"(?:en|últimas?|last|past)\s*(\d+)\s*(min|mins|minutos|h|horas|d|d[ií]as)"
THRESH_PAT = r"(?:umbral|threshold|alerta)\s*(?:=|a|de)?\s*(\d+(?:\.\d+)?)"

def _match_device(s: str) -> Optional[str]:
    m = re.search(DEVICE_PAT, s)
    if m: return m.group(1)
    m2 = re.search(r"([\w\-]+)$", s)
    return m2.group(1) if m2 else None

def _match_metric(s: str) -> Optional[str]:
    candidates = ["temp_c","temperatura","oee","rpm","presion","presión","vibracion","vibración","power","corriente","voltaje","produccion","production"]
    for c in candidates:
        if c in s:
            if "temp" in c or "temper" in c: return "temp_c"
            if "produccion" in c or "production" in c: return "production"
            return c
    return None

def _match_window(s: str) -> Optional[str]:
    m = re.search(WINDOW_PAT, s)
    if not m: return None
    qty, unit = m.groups()
    return f"{qty}{unit[0]}"

def parse_intent(text: str) -> Intent:
    s = text.lower().strip()

    if any(k in s for k in ["estado", "status", "cómo va", "como va"]):
        return Intent(name="status", device_id=_match_device(s), metric=_match_metric(s), window=_match_window(s))
    if "alertas" in s or "anomal" in s:
        return Intent(name="alerts", device_id=_match_device(s), metric=_match_metric(s), window=_match_window(s))
    if any(k in s for k in ["reporte","informe","report","resumen"]):
        return Intent(name="report", device_id=_match_device(s), metric=_match_metric(s), window=_match_window(s))
    if "umbral" in s or "threshold" in s:
        thr = re.search(THRESH_PAT, s)
        return Intent(name="threshold", device_id=_match_device(s), metric=_match_metric(s),
                      threshold=(float(thr.group(1)) if thr else None))
    if any(k in s for k in ["encender","start","arrancar"]):
        return Intent(name="control:start", device_id=_match_device(s))
    if any(k in s for k in ["apagar","stop","detener"]):
        return Intent(name="control:stop", device_id=_match_device(s))

    # Fallback: status
    return Intent(name="status", device_id=_match_device(s), metric=_match_metric(s), window=_match_window(s))
