import numpy as np
from dataclasses import dataclass

@dataclass
class WaveCfg:
    band_edges: tuple = (0.10, 0.45)  # fracción de Nyquist (ajustado p/ ráfagas HF simuladas)
    energy_tau: float = 0.25          # << antes era 2.0: ahora sensible
    min_len: int = 32

class WaveProcessor:
    """
    Procesador de 'ondas' simple: energía de banda (FFT) en la ventana.
    Sirve como canal Φ_neuro: si la energía supera un umbral -> early-exit.
    """
    def __init__(self, cfg: WaveCfg = WaveCfg()):
        self.cfg = cfg

    def band_energy(self, w: np.ndarray) -> float:
        n = int(len(w))
        if n < self.cfg.min_len:
            return 0.0
        X = np.fft.rfft(w * np.hanning(n))
        P = (np.abs(X)**2) / n
        freqs = np.fft.rfftfreq(n, d=1.0)
        lo, hi = self.cfg.band_edges
        sel = (freqs >= lo) & (freqs <= hi)
        e_band = float(np.sum(P[sel]) / (np.sum(P) + 1e-12))
        return e_band

    def quick_decide(self, w: np.ndarray):
        import time
        t0 = time.perf_counter()
        e = self.band_energy(w)
        conf = 1 - np.exp(-3.0 * max(0.0, e))  # mapea energía -> confianza
        used = e >= self.cfg.energy_tau
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return used, e, conf, lat_ms
