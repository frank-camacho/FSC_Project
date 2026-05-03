from ..connectors.mqtt_client import MQTTClient

_mqtt: MQTTClient | None = None

def _get_mqtt() -> MQTTClient:
    global _mqtt
    if _mqtt is None:
        _mqtt = MQTTClient()
        _mqtt.start()
    return _mqtt

async def skill_control(token: str, tenant_id: int, device_id: str, action: str, **_):
    mqtt = _get_mqtt()
    mqtt.publish_command(tenant_id=tenant_id, device_id=device_id, command=action, payload={})
    return {"text": f"Comando '{action}' enviado a {device_id}. (MQTT)"}
