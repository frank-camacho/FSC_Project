from ..schemas import Intent
from ..skills.registry import get_registry

class DialogueManager:
    def __init__(self):
        self.skills = get_registry()

    async def handle(self, intent: Intent, token: str, tenant_id: int):
        name = intent.name
        skill = self.skills.get(name)
        if not skill:
            return {"text": "No entendí bien. ¿Puedes reformularlo?"}

        # Defaults
        device_id = intent.device_id or "machine-1"
        metric = intent.metric or "temp_c"

        return await skill(
            token=token,
            tenant_id=tenant_id,
            device_id=device_id,
            metric=metric,
            threshold=intent.threshold,
            window=intent.window
        )
