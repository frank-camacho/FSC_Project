import numpy as np

def make_unit_vectors(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return X / norms

def generate_corpus(num_docs, dim, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(num_docs, dim)).astype(np.float32)
    X = make_unit_vectors(X)
    return X

def generate_queries(X, num_queries, zipf_param=2.2, seed=123):
    # Creamos consultas como combinaciones ruidosas de documentos "populares" (Zipf)
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    # Popularidad Zipf: índices con probs ~ 1/r^s
    ranks = np.arange(1, n+1)
    probs = 1.0 / (ranks ** zipf_param)
    probs /= probs.sum()
    # mapeo aleatorio de rank->doc index
    perm = rng.permutation(n)
    probs_perm = probs[perm]
    # sample de doc base para cada query
    bases = rng.choice(n, size=num_queries, p=probs_perm)
    noise = rng.normal(scale=0.1, size=(num_queries, X.shape[1])).astype(np.float32)
    Q = X[bases] + noise
    Q = make_unit_vectors(Q)
    # keys de popularidad (para activar hot paths)
    keys = bases  # usamos el índice del doc base como key caliente
    return Q, keys
