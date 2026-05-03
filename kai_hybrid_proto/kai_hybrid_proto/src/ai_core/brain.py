import time
import numpy as np
from dataclasses import dataclass
from .actuators import SignalActuator

@dataclass
class Policy:
    slo_ms: float = 20.0
    conf_tau: float = 0.70

class PatternLibrary:
    """Librería mínima de plantillas anómalas."""
    def __init__(self, max_items=16):
        self.max_items = max_items
        self.items = []  # (vec_norm, meta)

    def add(self, w: np.ndarray, meta: dict):
        v = w.astype(float)
        v /= (np.linalg.norm(v) + 1e-9)
        self.items.append((v, meta))
        if len(self.items) > self.max_items:
            self.items.pop(0)

    def match(self, w: np.ndarray):
        if not self.items:
            return None
        v = w.astype(float)
        v /= (np.linalg.norm(v) + 1e-9)
        sims = [(float(np.dot(v, t[0])), t[1]) for t in self.items]
        sims.sort(key=lambda x: -x[0])
        best = sims[0]
        return {"sim": best[0], "meta": best[1]}

class Brain:
    def __init__(self, window, model, early, policy: Policy, actuator: SignalActuator | None = None):
        self.window = window
        self.model = model
        self.early = early
        self.policy = policy
        self.logs = []
        self.library = PatternLibrary()
        self.actuator = actuator or SignalActuator()

    def step(self, x, ts=None, index:int|None=None):
        t0 = time.perf_counter()
        self.window.push(x)
        if not self.window.ready():
            return None
        w = self.window.window()

        ee = self.early.maybe_exit(w)
        if ee["early"] and ee["conf"] >= self.policy.conf_tau:
            lat_ms = (time.perf_counter() - t0) * 1000.0
            self.library.add(w, {"ts": ts, "src": "early"})
            match = self.library.match(w)
            # intento de 'dominar' patrón
            corrected = self.actuator.maybe_correct(index or 0, ts, w, (match or {}).get("sim", None), x)
            self.logs.append({
                "ts": ts, "mode": "phi_neuro", "lat_ms": lat_ms,
                "score": None, "anomaly": True, "conf": ee["conf"],
                "wave_energy": ee["wave_energy"], "wave_lat_ms": ee["wave_latency_ms"],
                "used_wave": ee["used_wave"], "match_sim": (match or {}).get("sim", None),
                "corrected": corrected
            })
            return {"mode": "phi_neuro", "lat_ms": lat_ms, "anomaly": True, "conf": ee["conf"]}

        dec = self.model.decision(w)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        match_sim = None; corrected = None
        if dec["anomaly"]:
            self.library.add(w, {"ts": ts, "src": "full"})
            m = self.library.match(w); match_sim = (m or {}).get("sim", None)
            corrected = self.actuator.maybe_correct(index or 0, ts, w, match_sim, x)

        self.logs.append({
            "ts": ts, "mode": "full", "lat_ms": lat_ms, "score": dec["score"],
            "anomaly": dec["anomaly"], "conf": ee["conf"],
            "wave_energy": ee["wave_energy"], "wave_lat_ms": ee["wave_latency_ms"],
            "used_wave": ee["used_wave"], "match_sim": match_sim,
            "corrected": corrected
        })
        return {"mode": "full", "lat_ms": lat_ms, **dec, "conf": ee["conf"]}
