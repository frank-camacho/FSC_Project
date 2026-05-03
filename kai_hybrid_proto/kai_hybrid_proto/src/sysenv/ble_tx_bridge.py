# -*- coding: utf-8 -*-
import os, sys, asyncio, csv, base64, time, argparse
from bleak import BleakClient, BleakScanner, BleakError

CUR = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(CUR, "..", ".."))
OUT_DIR = os.path.join(ROOT, "outputs")
TX_QUEUE = os.path.join(OUT_DIR, "phi_tx_queue.csv")
BLE_RTT  = os.path.join(OUT_DIR, "ble_rtt.csv")

os.makedirs(OUT_DIR, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--addr", default=None, help="MAC/Address (opcional; frágil por RPA)")
ap.add_argument("--target", default=None, help="Subcadena del nombre (preferido)")
ap.add_argument("--svc-uuid", dest="svc_uuid", default=None, help="Filtra por UUID de servicio (p.ej. NUS)")
ap.add_argument("--uuid-write", dest="uuid_write", required=True, help="Char UUID para write (ej. NUS RX 6e400002-...)")
ap.add_argument("--notify-uuid", dest="notify_uuid", default=None, help="Char UUID notify (eco → RTT opcional)")
ap.add_argument("--write-without-response", dest="write_without_response", action="store_true")
ap.add_argument("--poll-ms", dest="poll_ms", type=int, default=50)
ap.add_argument("--scan-timeout", dest="scan_timeout", type=float, default=8.0)
ap.add_argument("--retry-sleep", dest="retry_sleep", type=float, default=3.0)
args = ap.parse_args()

def log_rtt(mode, seq, t0, t1, addr, name):
    new_file = not os.path.exists(BLE_RTT) or os.path.getsize(BLE_RTT) == 0
    with open(BLE_RTT, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["mode","seq","t_write","t_recv","rtt_ms","addr","name"])
        w.writerow([mode, int(seq), float(t0), float(t1), (t1-float(t0))*1000.0, addr, name or "bridge"])

async def discover_once():
    devs = await BleakScanner.discover(timeout=args.scan_timeout)
    cand = []
    for d in devs:
        name = d.name or ""
        ok_name = args.target.lower() in name.lower() if args.target else True
        ok_addr = (args.addr and d.address and d.address.upper()==args.addr.upper())
        ok_svc  = True
        try:
            uuids = set(((d.metadata or {}).get("uuids", []) or []))
            ok_svc = (args.svc_uuid in uuids) if args.svc_uuid else True
        except Exception:
            ok_svc = True
        if ok_addr or (ok_name and ok_svc):
            cand.append(d)
    if args.addr:
        for d in cand:
            if d.address.upper()==args.addr.upper():
                return d
    return cand[0] if cand else None

async def connect_loop():
    last_pos = 0  # posición de lectura en la cola CSV
    while True:
        try:
            dev = await discover_once()
            if not dev:
                print("[bridge] No device found (target/svc). Reintentando...")
                await asyncio.sleep(args.retry_sleep)
                continue

            print(f"[bridge] Conectando a: {dev.name} {dev.address}")
            async with BleakClient(dev.address) as client:
                # servicios
                svcs = client.services
                if svcs is None or len(list(svcs)) == 0:
                    if hasattr(client, "get_services"):
                        svcs = await client.get_services()
                    else:
                        raise RuntimeError("Servicios GATT no disponibles.")

                w_char = svcs.get_characteristic(args.uuid_write)
                if w_char is None:
                    raise RuntimeError("uuid-write no encontrada en el periférico.")

                # subscribe opcional para eco/RTT
                if args.notify_uuid:
                    n_char = svcs.get_characteristic(args.notify_uuid)
                    if n_char is None:
                        raise RuntimeError("notify-uuid no encontrada.")
                    async def _cb(_sender, data: bytes):
                        now = time.time()
                        try:
                            txt = data.decode(errors="ignore")
                            seqs, t0s = txt.split("|")
                            log_rtt("notify_echo", seqs, t0s, now, dev.address, dev.name)
                        except Exception:
                            pass
                    await client.start_notify(n_char, _cb)

                print("[bridge] Conectado. Procesando cola…")
                while True:
                    if os.path.exists(TX_QUEUE):
                        with open(TX_QUEUE, "r", encoding="utf-8") as f:
                            f.seek(last_pos)
                            reader = csv.DictReader(f)
                            rows = list(reader)
                            last_pos = f.tell()
                        for row in rows:
                            try:
                                payload = base64.b64decode(row["b64"])
                            except Exception:
                                continue
                            await client.write_gatt_char(
                                w_char, payload,
                                response=(not args.write_without_response)
                            )
                    await asyncio.sleep(args.poll_ms/1000.0)

        except (BleakError, OSError, RuntimeError) as e:
            print(f"[bridge] WARN: {e} → reintento en {args.retry_sleep}s")
            await asyncio.sleep(args.retry_sleep)
        except Exception as e:
            print(f"[bridge] ERROR inesperado: {e} → reintento en {args.retry_sleep}s")
            await asyncio.sleep(args.retry_sleep)

if __name__ == "__main__":
    asyncio.run(connect_loop())
