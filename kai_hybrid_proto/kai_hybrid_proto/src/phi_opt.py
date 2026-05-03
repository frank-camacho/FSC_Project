import numpy as np
from collections import defaultdict
import time

class LSHIndex:
    def __init__(self, dim, num_tables=6, bits_per_table=14, seed=42):
        self.dim = dim
        self.num_tables = num_tables
        self.bits_per_table = bits_per_table
        self.rng = np.random.default_rng(seed)
        # random hyperplanes por tabla
        self.planes = [self.rng.normal(size=(bits_per_table, dim)).astype(np.float32)
                       for _ in range(num_tables)]
        self.tables = [defaultdict(list) for _ in range(num_tables)]
        self.corpus = None

    def _hash(self, x, planes):
        # x: (D,), planes: (B,D) → bits en {0,1}
        bits = (planes @ x) >= 0.0
        # convertir a entero
        h = 0
        for b in bits:
            h = (h << 1) | int(b)
        return h

    def build(self, corpus):
        self.corpus = corpus
        n = corpus.shape[0]
        for i in range(n):
            v = corpus[i]
            for t in range(self.num_tables):
                h = self._hash(v, self.planes[t])
                self.tables[t][h].append(i)

    def query_candidates(self, q, k, candidate_multiplier=3):
        # reunir candidatos de múltiples tablas
        cand = set()
        for t in range(self.num_tables):
            h = self._hash(q, self.planes[t])
            bucket = self.tables[t].get(h, [])
            # sampling simple si bucket es muy grande
            if len(bucket) > k * candidate_multiplier:
                # muestrear sin reemplazo
                idx = np.random.choice(len(bucket), size=k * candidate_multiplier, replace=False)
                for j in idx:
                    cand.add(bucket[j])
            else:
                cand.update(bucket)
        return list(cand)

def approx_topk(query, index: LSHIndex, k, candidate_multiplier=3):
    start = time.perf_counter()
    cand = index.query_candidates(query, k, candidate_multiplier)
    # si no hay candidatos, medimos contra todo (degradación)
    if len(cand) == 0:
        sims = index.corpus @ query
        idx = np.argpartition(-sims, k)[:k]
        idx = idx[np.argsort(-sims[idx])]
        latency = (time.perf_counter() - start) * 1000.0
        return idx, sims[idx], latency, 0.0  # confianza 0 si no hubo bucket
    # calcular similitud sólo sobre candidatos
    C = np.array(cand, dtype=np.int32)
    sims_sub = index.corpus[C] @ query
    kk = min(k, sims_sub.shape[0])
    sub_idx = np.argpartition(-sims_sub, kk-1)[:kk]
    sub_idx = sub_idx[np.argsort(-sims_sub[sub_idx])]
    top_indices = C[sub_idx]
    top_sims = sims_sub[sub_idx]
    latency = (time.perf_counter() - start) * 1000.0
    # confianza heurística: proporción candidatos vs N y spread de similitudes
    spread = float(top_sims[0] - top_sims[-1] + 1e-6)
    conf = min(1.0, 0.5 + 0.5 * (len(C) / (k * candidate_multiplier + 1e-6)) * min(1.0, spread * 5.0))
    return top_indices, top_sims, latency, conf
