import numpy as np
from dataclasses import dataclass
from .waveproc import WaveProcessor, WaveCfg

@dataclass
class EarlyCfg:
    prefix_ratio: float = 0.5
    tau_conf: float = 0.70   # antes 0.85 → más proclive a actuar
    hi_thresh: float = 1.80  # antes 3.0 → más sensible

class EarlyExit:
    """
    Early decision usando:
      a) desviación rápida en prefijo
      b) procesador de ondas (energía de banda)
    Si cualquiera da señal fuerte → early exit.
    """
    def __init__(self, cfg: EarlyCfg = EarlyCfg(), wave: WaveProcessor = WaveProcessor()):
        self.cfg = cfg
        self.wave = wave

    def quick_score_prefix(self, w: np.ndarray) -> float:
        n = max(4, int(len(w) * self.cfg.prefix_ratio))
        prefix = w[:n]
        m = float(np.mean(prefix))
        sd = float(np.std(prefix) + 1e-9)
        dev = float(np.mean(np.abs(prefix - m)) / sd)
        return dev

    def maybe_exit(self, w: np.ndarray):
        dev = self.quick_score_prefix(w)
        used_wave, e_band, conf_wave, wave_lat = self.wave.quick_decide(w)
        conf_pref = 1 - np.exp(-dev)
        conf = max(conf_pref, conf_wave)
        early = ((dev >= self.cfg.hi_thresh) or used_wave) and (conf >= self.cfg.tau_conf)
        return {
            "early": early,
            "anomaly": bool(early),
            "conf": float(conf),
            "dev": float(dev),
            "wave_energy": float(e_band),
            "wave_latency_ms": float(wave_lat),
            "used_wave": bool(used_wave)
        }
