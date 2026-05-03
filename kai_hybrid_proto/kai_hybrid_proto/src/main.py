import os, time, json
import numpy as np
import pandas as pd

from config import (SLO_MS, RECALL_AT_K_MIN, K, HOT_PATH_FREQ, TTL_SECONDS,
                    NUM_DOCS, DIM, NUM_QUERIES, NUM_TABLES, BITS_PER_TABLE, 
                    CANDIDATE_MULTIPLIER, SEED)
from data import generate_corpus, generate_queries
from classic_engine import cosine_topk
from phi_opt import LSHIndex, approx_topk
from alpha import HotPathActivator
from omega import DecisionPolicy, decide_use_phi
from metrics import recall_at_k, summarize

def run_demo(outdir="outputs"):
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # Datos
    X = generate_corpus(NUM_DOCS, DIM, seed=SEED)
    Q, keys = generate_queries(X, NUM_QUERIES, seed=SEED+1)

    # Índice Φ (LSH)
    lsh = LSHIndex(DIM, num_tables=NUM_TABLES, bits_per_table=BITS_PER_TABLE, seed=SEED)
    t0 = time.perf_counter()
    lsh.build(X)
    build_ms = (time.perf_counter() - t0) * 1000.0

    # Activador y política
    activator = HotPathActivator(freq_threshold=HOT_PATH_FREQ, ttl_seconds=TTL_SECONDS)
    policy = DecisionPolicy(slo_ms=SLO_MS, recall_at_k_min=RECALL_AT_K_MIN, confidence_tau=0.70)

    # Métricas
    lat_classic = []
    lat_phi_used = []
    recalls = []
    wins = []
    rows = []

    for i in range(NUM_QUERIES):
        q = Q[i]
        key = int(keys[i])

        # Contabiliza popularidad
        activator.observe(key)
        use_phi_candidate = activator.is_active(key)

        # Baseline clásico (siempre medimos para calidad, pero lo usaríamos sólo en fallback)
        t1 = time.perf_counter()
        exact_idx, exact_sims = cosine_topk(q, X, K)
        exact_ms = (time.perf_counter() - t1) * 1000.0
        lat_classic.append(exact_ms)

        if use_phi_candidate:
            # Ejecutar Φ (aproximado)
            approx_idx, approx_sims, phi_ms, conf = approx_topk(q, lsh, K, candidate_multiplier=CANDIDATE_MULTIPLIER)
            # Estimación de recall (en demo usamos el recall real para evaluar decisión)
            r = recall_at_k(exact_idx, approx_idx)
            use_phi = decide_use_phi(phi_ms, r, conf, policy)
            if use_phi:
                lat_phi_used.append(phi_ms)
                recalls.append(r)
                wins.append(1 if phi_ms < exact_ms else 0)
                rows.append({"i": i, "mode": "phi", "lat_ms": phi_ms, "recall": r, "classic_ms": exact_ms, "conf": conf, "key": key})
            else:
                # fallback
                rows.append({"i": i, "mode": "fallback", "lat_ms": exact_ms, "recall": r, "classic_ms": exact_ms, "conf": conf, "key": key})
        else:
            # no hot path: usar clásico
            rows.append({"i": i, "mode": "classic", "lat_ms": exact_ms, "recall": None, "classic_ms": exact_ms, "conf": None, "key": key})

    df = pd.DataFrame(rows)
    metrics = summarize(lat_classic, lat_phi_used, recalls, wins)
    metrics["lsh_build_ms"] = build_ms

    with open(os.path.join(outdir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    df.to_csv(os.path.join(outdir, "latencies.csv"), index=False)

    print("=== METRICS ===")
    print(json.dumps(metrics, indent=2))
    print(f"Outputs saved in: {outdir}")
    return df, metrics

if __name__ == "__main__":
    run_demo()
