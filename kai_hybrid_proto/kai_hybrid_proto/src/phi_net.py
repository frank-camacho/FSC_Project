from dataclasses import dataclass
from typing import List, Dict
import hashlib
import base64
import os

@dataclass
class Token:
    route_id: int
    path: List[str]
    t0_ms: float
    ttl_ms: float
    mac: str

def hmac_stub(payload: str, key: str) -> str:
    """
    HMAC simplificado (demo). En producción: usar HMAC real (sha256) con clave rotativa.
    """
    return hashlib.sha256((payload + key).encode()).hexdigest()

def make_token(route_id: int, path: List[str], t0_ms: float, ttl_ms: float, key: str) -> Token:
    payload = f"{route_id}|{','.join(path)}|{int(t0_ms)}|{int(ttl_ms)}"
    mac = hmac_stub(payload, key)
    return Token(route_id=route_id, path=path, t0_ms=t0_ms, ttl_ms=ttl_ms, mac=mac)

class ProgrammedDelay:
    """
    Asigna una latencia programada por clase de enlace (bronze/silver/gold),
    con un jitter pequeño para evitar resonancias.
    """
    def __init__(self, class_delays: Dict[str, float], jitter_ms: float = 1.0):
        self.class_delays = class_delays
        self.jitter_ms = jitter_ms

    def delay_for(self, cls: str, rng) -> float:
        base = self.class_delays.get(cls, 8.0)
        # aleatoriedad leve
        return max(0.0, base + float(rng.uniform(-self.jitter_ms, self.jitter_ms)))
