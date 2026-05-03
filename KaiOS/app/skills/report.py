from ..connectors.platform_api import PlatformAPI

async def skill_report(token: str, tenant_id: int, device_id: str, metric: str, **_):
    api = PlatformAPI()
    try:
        data = await api.query_metrics(token=token, device_id=device_id, metric=metric, limit=500)
    finally:
        await api.close()
    points = data.get("points", [])
    if not points:
        return {"text": f"Sin datos para {device_id}/{metric}."}
    vals = [p["value"] for p in points]
    mn, mx = min(vals), max(vals)
    avg = sum(vals)/len(vals)
    return {"text": f"Reporte {device_id}/{metric}: min={mn:.2f}, max={mx:.2f}, promedio={avg:.2f}, n={len(vals)}."}
