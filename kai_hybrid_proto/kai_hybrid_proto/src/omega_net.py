from dataclasses import dataclass

@dataclass
class PolicyNet:
    ttl_ms: float = 1200.0
    probe_period_ms: float = 100.0
    hysteresis: float = 0.07   # 7% mejora requerida para cambiar de ruta
    min_samples_to_switch: int = 2

class RouteDecider:
    """
    Decide la ruta activa en función del mejor tiempo medido.
    Aplica histéresis y exige 'min_samples_to_switch' victorias consecutivas
    para evitar flapping.
    """
    def __init__(self, policy: PolicyNet):
        self.policy = policy
        self.active_route_id = None
        self.last_best_ms = None
        self._streak = 0  # victorias consecutivas del candidato

    def consider(self, route_id: int, total_ms: float) -> bool:
        """
        Retorna True si se cambia a esta ruta; False si se mantiene la actual.
        """
        if self.active_route_id is None:
            self.active_route_id = route_id
            self.last_best_ms = total_ms
            self._streak = 1
            return True

        # ¿Mejora suficiente respecto al mejor actual?
        if total_ms < (1.0 - self.policy.hysteresis) * (self.last_best_ms or 1e9):
            self._streak += 1
            if self._streak >= self.policy.min_samples_to_switch:
                self.active_route_id = route_id
                self.last_best_ms = total_ms
                self._streak = 0
                return True
        else:
            # no cambio; reinicia racha y quizá actualiza mejor tiempo
            self._streak = 0
            if total_ms < (self.last_best_ms or 1e9):
                self.last_best_ms = total_ms
        return False
