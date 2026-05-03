from typing import Dict, Callable
from .status import skill_status
from .report import skill_report
from .alerts import skill_alerts
from .control import skill_control
from .threshold import skill_threshold

SkillFunc = Callable[..., "SkillResult"]

class SkillResult(dict):
    @property
    def text(self): return self.get("text", "")
    @property
    def meta(self): return self.get("meta", {})

def get_registry() -> Dict[str, SkillFunc]:
    return {
        "status": skill_status,
        "report": skill_report,
        "alerts": skill_alerts,
        "control:start": lambda **kw: skill_control(action="start", **kw),
        "control:stop":  lambda **kw: skill_control(action="stop", **kw),
        "threshold": skill_threshold,
    }
