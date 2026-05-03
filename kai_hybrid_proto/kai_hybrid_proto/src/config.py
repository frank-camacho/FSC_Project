SLO_MS = 50.0               # p95 objetivo
RECALL_AT_K_MIN = 0.70       # calidad mínima aceptable
K = 10                       # top-k

# Activación de hot paths
HOT_PATH_FREQ = 2           # activación cuando una clave supera este conteo en ventana
TTL_SECONDS = 60             # TTL de caché/flujo dinámico

# Datos sintéticos
NUM_DOCS = 5000
DIM = 128
NUM_QUERIES = 1000

# LSH (random hyperplanes)
NUM_TABLES = 6               # tablas LSH (más = mejor recall, más coste)
BITS_PER_TABLE = 14          # hash bits por tabla (2^14 buckets teóricos, pero usamos dict)
CANDIDATE_MULTIPLIER = 3     # cuántos candidatos intentar (k*CANDIDATE_MULTIPLIER)
SEED = 42
