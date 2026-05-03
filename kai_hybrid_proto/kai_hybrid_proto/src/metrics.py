import numpy as np
import pandas as pd

def p95(a):
    return float(np.percentile(a, 95))
def p99(a):
    return float(np.percentile(a, 99))

def recall_at_k(true_idx, approx_idx):
    s_true = set(true_idx.tolist())
    s_app = set(approx_idx.tolist())
    return len(s_true & s_app) / max(1, len(s_true))

def summarize(lat_classic, lat_phi_used, recalls, wins):
    return {
        "classic_p95_ms": p95(lat_classic),
        "classic_p99_ms": p99(lat_classic),
        "phi_used_p95_ms": p95(lat_phi_used) if len(lat_phi_used)>0 else None,
        "phi_used_p99_ms": p99(lat_phi_used) if len(lat_phi_used)>0 else None,
        "mean_recall_at_k": float(np.mean(recalls)) if len(recalls)>0 else None,
        "phi_win_rate": float(np.mean(wins)) if len(wins)>0 else None,
        "phi_usage_rate": float(len(lat_phi_used) / max(1, len(lat_classic)))
    }
