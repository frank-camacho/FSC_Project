from ..connectors.platform_api import PlatformAPI
from statistics import mean

async def skill_status(token: str, tenant_id: int, device_id: str, metric: str, **_):
    api = PlatformAPI()
    try:
        data = await api.query_metrics(token=token, device_id=device_id, metric=metric, limit=100)
    finally:
        await api.close()

    points = data.get("points", [])
    if not points:
        return {"text": f"No encuentro datos para {device_id}/{metric}."}

    last = points[-1]
    last_v = last["value"]
    last_t = last["ts"]
    recent = [p["value"] for p in points[-20:]]
    avg = mean(recent) if recent else last_v
    return {"text": f"{device_id}/{metric}: último={last_v:.2f} @ {last_t}, promedio(20)={avg:.2f}."}
