import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def simulate_series(n=1500, seed=11, scenario="anomalies"):
    rng = np.random.default_rng(seed)
    t0 = datetime(2025,10,27,9,0,0)
    ts = [t0 + timedelta(milliseconds=50*i) for i in range(n)]
    base = np.sin(np.linspace(0, 30*np.pi, n)) * 0.1 + rng.normal(0, 0.02, n)

    if scenario in ("anomalies","mixed"):
        for _ in range(4):
            a = rng.integers(200, n-200)
            base[a:a+30] += rng.normal(0.6, 0.1, 30)
        d0 = rng.integers(400, 800)
        base[d0:d0+200] += np.linspace(0, 0.4, 200)

    if scenario in ("connectivity","mixed"):
        for _ in range(5):
            s = rng.integers(100, n-150)
            burst = 0.08*np.sign(np.sin(np.linspace(0, 60*np.pi, 120)))
            base[s:s+120] += burst + rng.normal(0, 0.01, 120)

    return pd.DataFrame({"ts": ts, "value": base})
