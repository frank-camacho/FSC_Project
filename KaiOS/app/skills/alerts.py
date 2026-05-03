from ..connectors.platform_api import PlatformAPI

async def skill_alerts(token: str, tenant_id: int, device_id: str, metric: str, **_):
    api = PlatformAPI()
    try:
        data = await api.query_metrics(token=token, device_id=device_id, metric=metric, limit=300)
    finally:
        await api.close()
    points = data.get("points", [])
    anomalies = [p for p in points if p.get("is_anomaly")]
    if not anomalies:
        return {"text": f"No hay anomalías recientes en {device_id}/{metric}."}
    last = anomalies[-1]
    return {"text": f"{len(anomalies)} anomalías recientes. Última: {last['value']:.2f} @ {last['ts']}."}
