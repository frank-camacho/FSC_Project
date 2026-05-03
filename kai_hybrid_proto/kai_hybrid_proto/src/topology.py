import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple, List

@dataclass(frozen=True)
class Edge:
    u: str
    v: str

@dataclass
class LinkProps:
    base_ms: float     # latencia unidireccional base en ms
    jitter_ms: float   # jitter máximo
    cls: str           # clase: bronze/silver/gold

class Topology:
    """
    Grafo dirigido con latencias y drift suave (random walk) para simular congestión.
    """
    def __init__(self, nodes: List[str], edges: Dict[Tuple[str,str], LinkProps], seed: int = 7):
        self.nodes = nodes
        self.edges = edges
        self.rng = np.random.default_rng(seed)

    def edge_latency_oneway(self, u: str, v: str) -> float:
        lp = self.edges[(u, v)]
        jitter = float(self.rng.uniform(-lp.jitter_ms, lp.jitter_ms))
        # latencia >= 0.1ms
        return max(0.1, lp.base_ms + jitter)

    def drift(self, scale: float = 0.03):
        """
        Pequeño random walk sobre base_ms: simula tendencias de congestión.
        """
        for lp in self.edges.values():
            delta = float(self.rng.normal(0.0, lp.base_ms * scale))
            lp.base_ms = max(0.2, lp.base_ms + delta)
