from dataclasses import dataclass

@dataclass
class DecisionPolicy:
    slo_ms: float = 20.0
    recall_at_k_min: float = 0.90
    confidence_tau: float = 0.70

def decide_use_phi(latency_ms, est_recall, confidence, policy: DecisionPolicy):
    # Usar Φ si cumple SLO y confianza y est_recall (si se estima)
    if latency_ms < policy.slo_ms and confidence >= policy.confidence_tau and est_recall >= policy.recall_at_k_min:
        return True
    return False
