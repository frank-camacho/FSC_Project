# -*- coding: utf-8 -*-
import os, sys, asyncio, time, csv
from typing import Optional, Iterable
CUR = os.path.dirname(__file__)
SRC = os.path.abspath(os.path.join(CUR, ".."))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from bleak import BleakScanner, BleakClient
from bleak.exc import BleakError

OUT_DIR = "outputs"
OUT_RTT = os.path.join(OUT_DIR, "ble_rtt.csv")

# ------------------------ helpers de descubrimiento ------------------------ #

async def pick_device(target_name: Optional[str], target_addr: Optional[str], scan_timeout: float):
    """Devuelve BLEDevice que matchea EXACTAMENTE por addr o substring por name.
       Si no hay match, devuelve None (sin fallback silencioso)."""
    devs = await BleakScanner.discover(timeout=scan_timeout)

    if target_addr:
        ta = target_addr.strip().upper()
        for d in devs:
            if (d.address or "").upper() == ta:
                return d
        return None

    if target_name:
        tnl = target_name.strip().lower()
        for d in devs:
            nm = (d.name or "")
            if tnl in nm.lower():
                return d
        return None

    # si no se dio target, elegir primero con nombre
    for d in devs:
        if d.name:
            return d
    return devs[0] if devs else None


def iter_chars(services) -> Iterable:
    for s in services:
        for c in s.characteristics:
            yield s, c


def pick_char_by_uuid(services, uuid: str, need_props: Optional[set], prefer_service_uuid: Optional[str] = None):
    cand = []
    u = str(uuid).lower()
    for s, c in iter_chars(services):
        if str(c.uuid).lower() == u:
            cand.append((s, c))
    if not cand:
        return None
    # 1) preferir servicio específico (NUS) si se pide
    if prefer_service_uuid:
        p = prefer_service_uuid.lower()
        for s, c in cand:
            if str(getattr(s, "uuid", "")).lower() == p:
                if not need_props or all(p_ in (c.properties or []) for p_ in need_props):
                    return c
    # 2) filtrar por propiedades requeridas
    if need_props:
        for s, c in cand:
            if all(p_ in (c.properties or []) for p_ in need_props):
                return c
    # 3) fallback: primero
    return cand[0][1]

# ----------------------------- rutina principal --------------------------- #

async def connect_and_measure(dev, mode: str, duration: float, rate_hz: float,
                              char_uuid_rx: Optional[str], char_uuid_tx: Optional[str],
                              connect_timeout: float, log_services: bool):
    import asyncio, time, csv, os
    from bleak.exc import BleakError

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT_RTT, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["mode","seq","t_write","t_recv","rtt_ms","addr","name"])

    print("Connecting to:", dev.name, dev.address)
    period = 1.0 / float(rate_hz)

    # Intenta conectar varias veces SOLO dentro de esta función, con respiración del stack
    max_local_retries = 3
    attempt = 0
    client = None
    while attempt < max_local_retries:
        attempt += 1
        try:
            async with BleakClient(dev, timeout=float(connect_timeout)) as client:
                # “Respira” tras handshake (WinRT a veces tarda en poblar servicios)
                await asyncio.sleep(1.0)

                # Forzar lectura de servicios con reintentos breves
                svcs = None
                for _ in range(4):  # hasta ~4 intentos
                    try:
                        svcs = client.services
                        _ = list(svcs)
                        if svcs is None or len(list(svcs)) == 0:
                            raise AttributeError
                        break
                    except Exception:
                        if hasattr(client, "get_services"):
                            try:
                                svcs = await client.get_services()
                                if svcs:
                                    break
                            except Exception:
                                pass
                        await asyncio.sleep(0.8)

                if not svcs:
                    raise BleakError("No se pudo obtener servicios GATT (WinRT).")

                if log_services:
                    try:
                        print("[GATT] Services / Characteristics disponibles:")
                        for s in svcs:
                            print("  Service:", getattr(s, "uuid", None))
                            for c in s.characteristics:
                                print("    Char:", c.uuid, "| props:", c.properties, "| handle:", getattr(c, "handle", None))
                    except Exception:
                        pass

                # ---- selección robusta de characteristics ----
                rx = None; tx = None
                NUS_SVC = "6e400001-b5a3-f393-e0a9-e50e24dcca9e"

                def iter_chars():
                    for s in svcs:
                        for c in s.characteristics:
                            yield s, c

                def pick_char_by_uuid(uuid, need_props=None, prefer_service_uuid=None):
                    cand = []
                    u = str(uuid).lower()
                    for s, c in iter_chars():
                        if str(c.uuid).lower() == u:
                            cand.append((s, c))
                    if not cand:
                        return None
                    if prefer_service_uuid:
                        p = prefer_service_uuid.lower()
                        for s, c in cand:
                            if str(getattr(s, "uuid", "")).lower() == p:
                                if not need_props or all(p_ in (c.properties or []) for p_ in need_props):
                                    return c
                    if need_props:
                        for s, c in cand:
                            if all(p_ in (c.properties or []) for p_ in need_props):
                                return c
                    return cand[0][1]

                if char_uuid_rx:
                    rx = pick_char_by_uuid(char_uuid_rx, need_props={"write"}, prefer_service_uuid=NUS_SVC)
                if char_uuid_tx:
                    tx = pick_char_by_uuid(char_uuid_tx, need_props={"notify"}, prefer_service_uuid=NUS_SVC)

                if not rx:
                    for s, c in iter_chars():
                        if "write" in (c.properties or []):
                            rx = c; break

                if mode == "notify_echo" and not tx:
                    for s, c in iter_chars():
                        if "notify" in (c.properties or []):
                            tx = c; break

                if not rx:
                    print("No writable characteristic found. Verifica RX con 'Write' (p.ej. NUS RX 6e400002-...).")
                    return
                if mode == "notify_echo" and not tx:
                    print("No notifiable characteristic found; usando mode=write_resp.")
                    mode = "write_resp"

                print("Using RX(write):", getattr(rx, "uuid", None), "| handle:", getattr(rx, "handle", None),
                      "| TX(notify):", getattr(tx, "uuid", None) if tx else None)

                # --- loops de ring ---
                seq = 0
                start = time.time()

                async def ring_write_resp():
                    nonlocal seq
                    while time.time() - start < duration:
                        t0 = time.time()
                        payload = f"{seq}|{t0:.6f}".encode()
                        await client.write_gatt_char(rx, payload, response=True)
                        t1 = time.time()
                        with open(OUT_RTT, "a", newline="", encoding="utf-8") as f:
                            csv.writer(f).writerow([mode, seq, t0, t1, (t1 - t0) * 1000.0, dev.address, dev.name])
                        seq += 1
                        await asyncio.sleep(period)

                async def ring_notify_echo():
                    nonlocal seq
                    async def _cb(sender, data):
                        now = time.time()
                        try:
                            text = data.decode(errors="ignore")
                            s, t0s = text.split("|")
                            s = int(s); t0 = float(t0s)
                            rtt = (now - t0) * 1000.0
                        except Exception:
                            s, t0, rtt = -1, None, None
                        with open(OUT_RTT, "a", newline="", encoding="utf-8") as f:
                            csv.writer(f).writerow([mode, s, t0, now, rtt, dev.address, dev.name])

                    await client.start_notify(tx, _cb)
                    while time.time() - start < duration:
                        t0 = time.time()
                        payload = f"{seq}|{t0:.6f}".encode()
                        try:
                            await client.write_gatt_char(rx, payload, response=False)
                        except Exception:
                            await client.write_gatt_char(rx, payload, response=True)
                        seq += 1
                        await asyncio.sleep(period)
                    await client.stop_notify(tx)

                if mode == "notify_echo":
                    await ring_notify_echo()
                else:
                    await ring_write_resp()

                print("[BLE] RTT written:", OUT_RTT)
                return  # éxito; salimos

        except (asyncio.TimeoutError, BleakError) as e:
            print(f"[WARN] Conexión/servicios fallaron (intento local {attempt}/{max_local_retries}): {e}")
            await asyncio.sleep(1.2)  # respiro
        except Exception as e:
            print(f"[ERROR] {type(e).__name__}: {e}")
            await asyncio.sleep(0.8)

    print("[FAIL] No se pudo completar la medición tras reintentos locales.")


async def run(mode="write_resp", duration=20.0, rate_hz=20,
              target=None, addr=None, char_uuid_rx=None, char_uuid_tx=None,
              timeout=30.0, scan_timeout=10.0, retries=2, quiet=False):

    # Descubre y fija el dispositivo objetivo
    dev = await pick_device(target_name=target, target_addr=addr, scan_timeout=scan_timeout)
    if not dev:
        print("No BLE device found. Use --target \"<name>\" o --addr \"AA:BB:...\" (repite con --scan-timeout mayor).")
        return

    # Reintentos de conexión/control de servicios (WinRT puede tardar)
    last_err = None
    for attempt in range(1, int(retries) + 2):  # p.ej. retries=2 -> 3 intentos
        try:
            await connect_and_measure(dev, mode, duration, rate_hz,
                                      char_uuid_rx, char_uuid_tx,
                                      connect_timeout=timeout,
                                      log_services=(not quiet))
            last_err = None
            break
        except (asyncio.TimeoutError, BleakError) as e:
            last_err = e
            print(f"[WARN] Conexión/servicios fallaron (intento {attempt}): {e}")
            await asyncio.sleep(1.0)  # respiro antes de reintentar
        except Exception as e:
            last_err = e
            print(f"[ERROR] {type(e).__name__}: {e}")
            await asyncio.sleep(0.5)

    if last_err:
        print("[FAIL] No se pudo completar la medición. Último error:", repr(last_err))


# ------------------------------------ CLI --------------------------------- #

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["write_resp","notify_echo"], default="write_resp")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--rate", type=float, default=20.0)
    ap.add_argument("--target", type=str, default=None, help="substring del nombre del periférico (ej. 'KT')")
    ap.add_argument("--addr", type=str, default=None, help="dirección MAC objetivo")
    ap.add_argument("--rx", dest="char_uuid_rx", type=str, default=None, help="UUID characteristic de escritura (RX)")
    ap.add_argument("--tx", dest="char_uuid_tx", type=str, default=None, help="UUID characteristic de notificación (TX)")
    ap.add_argument("--timeout", type=float, default=45.0, help="timeout de conexión (s)")
    ap.add_argument("--scan-timeout", type=float, default=10.0, help="timeout de descubrimiento (s)")
    ap.add_argument("--retries", type=int, default=2, help="reintentos de conexión/servicios")
    ap.add_argument("--quiet", action="store_true", help="no imprimir tabla GATT")
    args = ap.parse_args()

    asyncio.run(
        run(
            mode=args.mode,
            duration=args.duration,
            rate_hz=args.rate,
            target=args.target,
            addr=args.addr,
            char_uuid_rx=args.char_uuid_rx,
            char_uuid_tx=args.char_uuid_tx,
            timeout=args.timeout,
            scan_timeout=args.scan_timeout,
            retries=args.retries,
            quiet=args.quiet,
        )
    )
