import numpy as np

def cosine_topk(query, corpus, k):
    # corpus: (N, D), query: (D,)
    sims = corpus @ query  # asumen normalizados
    idx = np.argpartition(-sims, k-1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return idx, sims[idx]
