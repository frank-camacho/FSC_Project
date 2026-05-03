# -*- coding: utf-8 -*-
"""
adapters_ble_bleak.py
Adapter BLE "real" para PhantASM usando Bleak (Windows/macOS/Linux).
Provee una clase BleakRTTAdapter con interfaz compatible con BLEAdapter:
 - rtt_ms(): float   -> último RTT en ms (o 0.0 si no hay muestra)
 - tx(port, value):  -> escribe valor en characteristic TX (opcional)
 - rx_direct/cola   -> no usado por ahora (nos centramos en RTT)

Modo de operación:
- Se conecta a un dispositivo BLE dado por dirección (MAC/UUID según SO).
- Suscribe notificaciones en CHARACTERISTIC_NOTIFY_UUID.
- Para estimar RTT: envía un "ping" corto a CHARACTERISTIC_PING_UUID
  y mide tiempo hasta recibir una notificación (eco) en la characteristic
  de notify. Muchos firmwares devuelven eco en el mismo handle; si el tuyo
  usa otro, ajusta los UUIDs abajo.
"""

import asyncio, threading, time
from typing import Optional, Callable
try:
    from bleak import BleakClient
except ImportError as e:
    raise RuntimeError("Bleak no instalado. Ejecuta: pip install bleak") from e


class BleakRTTAdapter:
    def __init__(
        self,
        address: str,
        notify_uuid: str,
        ping_uuid: Optional[str] = None,
        make_ping_payload: Optional[Callable[[], bytes]] = None,
        loop_interval_ms: float = 50.0,
        connect_timeout_s: float = 10.0
    ):
        """
        address: dirección del dispositivo (MAC en Windows/Linux; UUID en macOS).
        notify_uuid: UUID de characteristic que emite notificaciones (eco).
        ping_uuid: UUID para escribir 'ping' (si None, se escribe sobre notify_uuid).
        make_ping_payload: función que retorna bytes a escribir como ping.
        loop_interval_ms: periodo del bucle interno (envío ping si no hay muestra reciente).
        """
        self.address = address
        self.notify_uuid = notify_uuid
        self.ping_uuid = ping_uuid or notify_uuid
        self.make_ping_payload = make_ping_payload or (lambda: b"\x01")
        self.loop_interval_ms = float(loop_interval_ms)
        self.connect_timeout_s = float(connect_timeout_s)

        self._client: Optional[BleakClient] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

        # Estado de RTT
        self._t_ping = 0.0
        self._rtt_ms = 0.0
        self._last_echo_ts = 0.0

        # Concurrencia
        self._lock = threading.Lock()

    # ---------- API pública compatible ----------
    def rtt_ms(self) -> float:
        with self._lock:
            return float(self._rtt_ms)

    def tx(self, port: str, value: float):
        """Escritura 'genérica': serializa float en 4 bytes little-endian."""
        if not self._client or not self._client.is_connected:
            return
        try:
            v = float(value)
            payload = float_to_le(v)
            uuid = port if is_uuid_like(port) else self.ping_uuid
            asyncio.run(self._client.write_gatt_char(uuid, payload, response=False))
        except Exception:
            pass

    def rx_direct(self, port: str) -> float:
        """No implementado en este MVP (0.0 por defecto)."""
        return 0.0

    # ---------- Ciclo de vida ----------
    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        try:
            if self._client and self._client.is_connected:
                asyncio.run(self._client.disconnect())
        except Exception:
            pass
        self._client = None

    # ---------- Interno ----------
    def _on_notify(self, _handle: int, data: bytearray):
        now = time.perf_counter()
        with self._lock:
            if self._t_ping > 0.0:
                self._rtt_ms = (now - self._t_ping) * 1000.0
                self._t_ping = 0.0
                self._last_echo_ts = now

    def _run_loop(self):
        asyncio.run(self._async_loop())

    async def _async_loop(self):
        # Conectar
        self._client = BleakClient(self.address, timeout=self.connect_timeout_s)
        await self._client.connect()
        await self._client.start_notify(self.notify_uuid, self._on_notify)

        try:
            # bucle: si no hay RTT reciente, enviar ping
            while not self._stop.is_set():
                now = time.perf_counter()
                need_ping = False
                with self._lock:
                    stale = (now - self._last_echo_ts) > 1.0  # 1s sin eco → refrescar
                    idle = (self._t_ping == 0.0)
                    need_ping = stale and idle

                if need_ping:
                    try:
                        payload = self.make_ping_payload()
                        self._t_ping = time.perf_counter()
                        await self._client.write_gatt_char(self.ping_uuid, payload, response=False)
                    except Exception:
                        # si falla, intenta reconectar rápido
                        try:
                            if not self._client.is_connected:
                                await self._client.connect()
                                await self._client.start_notify(self.notify_uuid, self._on_notify)
                        except Exception:
                            pass

                await asyncio.sleep(self.loop_interval_ms / 1000.0)

        finally:
            try:
                await self._client.stop_notify(self.notify_uuid)
            except Exception:
                pass
            try:
                await self._client.disconnect()
            except Exception:
                pass


# ---------- Utilidades simples ----------
def is_uuid_like(s: str) -> bool:
    s = (s or "").strip().lower()
    return len(s) in (4, 8, 36) and all(c in "0123456789abcdef-" for c in s)

def float_to_le(v: float) -> bytes:
    # empaqueta float en 4 bytes (float32 LE) sin dependencias pesadas
    import struct
    return struct.pack("<f", float(v))


# ---------- wiring mínimo para run_phi_program.py ----------
def make_ble_adapter(address: str, notify_uuid: str, ping_uuid: str = None, loop_interval_ms: float = 50.0):
    """
    Fábrica que devuelve una instancia con la misma interfaz que Env.adapters["BLE"] espera.
    Env BLEAdapter (tu VM) usa:
      - rtt_ms()
      - tx(port, value)
      - rx_nonblock() opcional
    """
    # Adaptador “real”
    real = BleakRTTAdapter(
        address=address,
        notify_uuid=notify_uuid,
        ping_uuid=ping_uuid,
        loop_interval_ms=loop_interval_ms,
    )
    real.start()

    # Shim para cumplir la interfaz del runtime (BLEAdapter-like)
    class Shim:
        def rtt_ms(self): return real.rtt_ms()
        def tx(self, port, v): real.tx(port, v)
        def rx_nonblock(self, port): return 0.0  # no usado en este MVP
        def stop(self): real.stop()

    return Shim()
