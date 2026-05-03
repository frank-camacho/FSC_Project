import json
import threading
import time
from typing import Optional, Callable
import paho.mqtt.client as mqtt
from ..config import settings

class MQTTClient:
    def __init__(self):
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        if settings.mqtt_username:
            self.client.username_pw_set(settings.mqtt_username, settings.mqtt_password)
        self.client.on_connect = self._on_connect
        self.client.on_message = self._on_message
        self._callbacks = {}
        self._thread: Optional[threading.Thread] = None

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        # suscripciones si necesitas
        pass

    def _on_message(self, client, userdata, msg):
        cb: Optional[Callable] = self._callbacks.get(msg.topic)
        if cb:
            try:
                payload = json.loads(msg.payload.decode("utf-8"))
            except Exception:
                payload = {"raw": msg.payload}
            cb(topic=msg.topic, payload=payload)

    def start(self):
        self.client.connect(settings.mqtt_host, settings.mqtt_port, 60)
        self._thread = threading.Thread(target=self.client.loop_forever, daemon=True)
        self._thread.start()
        # tiempo de gracia
        time.sleep(0.2)

    def publish_command(self, tenant_id: int, device_id: str, command: str, payload: dict):
        topic = f"tenants/{tenant_id}/devices/{device_id}/commands"
        self.client.publish(topic, json.dumps({"command": command, "payload": payload}), qos=1)
