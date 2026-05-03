import numpy as np

class EWMAAnomalyModel:
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
        self.mean_ = None
        self.std_ = None

    def fit(self, series: np.ndarray):
        self.mean_ = float(np.mean(series))
        self.std_ = float(np.std(series) + 1e-9)

    def score_window(self, w: np.ndarray) -> float:
        ewma = 0.0
        s = 0.0
        for x in w:
            ewma = self.alpha * x + (1 - self.alpha) * ewma
            s += abs(x - ewma)
        s /= max(1, len(w))
        return float(s / self.std_)

    def decision(self, w: np.ndarray, thresh: float = 2.5) -> dict:
        sc = self.score_window(w)
        return {"score": sc, "anomaly": bool(sc >= thresh), "thresh": thresh}
