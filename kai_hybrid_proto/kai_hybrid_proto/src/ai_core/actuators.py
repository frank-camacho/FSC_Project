import numpy as np
from dataclasses import dataclass

@dataclass
class ActuationLog:
    times: list
    idxs: list
    original: list
    corrected: list

class SignalActuator:
    """
    Simula escribir una corrección sobre la señal cuando
    la similitud con una plantilla superó el umbral.
    """
    def __init__(self, sim_tau: float = 0.88, alpha_lp: float = 0.3):
        self.sim_tau = sim_tau
        self.alpha_lp = alpha_lp
        self.log = ActuationLog([], [], [], [])

    def maybe_correct(self, i: int, ts: str, window: np.ndarray, match_sim, current_value: float):
        if match_sim is None or match_sim < self.sim_tau:
            return None
        # filtro low-pass sobre la ventana + amortiguar valor actual
        w = window.astype(float)
        y = 0.0
        for x in w:
            y = self.alpha_lp * x + (1 - self.alpha_lp) * y
        corrected = 0.5 * current_value + 0.5 * y
        self.log.times.append(ts); self.log.idxs.append(i)
        self.log.original.append(current_value); self.log.corrected.append(corrected)
        return corrected
