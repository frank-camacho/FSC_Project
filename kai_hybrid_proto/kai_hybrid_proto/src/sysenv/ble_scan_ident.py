# -*- coding: utf-8 -*-
# kai_hybrid_proto/src/sysenv/ble_scan_ident.py
import os, sys, asyncio, time, csv, json
CUR = os.path.dirname(__file__)
SRC = os.path.abspath(os.path.join(CUR, ".."))
if SRC not in sys.path: sys.path.insert(0, SRC)

from bleak import BleakScanner

OUT_DIR = "outputs"
OUT_DEV_CSV = os.path.join(OUT_DIR, "ble_devices.csv")
OUT_DEV_JSON = os.path.join(OUT_DIR, "ble_devices.json")

async def run_ident(duration=20.0, target_name=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    devices = {}  # addr -> dict
    
    # dentro de run_ident(...)

    def callback(device, advertisement_data):
        if target_name and (not device.name or target_name not in device.name):
            return
        addr = device.address or "unknown"
        now = time.time()
        rssi = getattr(advertisement_data, "rssi", None)
        name = device.name or advertisement_data.local_name
        svcs = list(advertisement_data.service_uuids or [])
        connectable = bool(getattr(advertisement_data, "connectable", False))
        manu = {}
        try:
            md = advertisement_data.manufacturer_data or {}
            for k,v in md.items():
                manu[int(k)] = len(v)
        except Exception:
            pass
        rec = devices.get(addr, {
            "address": addr,
            "name": name,
            "first_seen": now,
            "last_seen": now,
            "adv_count": 0,
            "rssi_min": rssi, "rssi_max": rssi,
            "rssi_last": rssi,
            "service_uuids": set(),
            "manufacturer_ids": set(),
            "connectable": connectable,
            "local_name": advertisement_data.local_name
        })
        rec["last_seen"] = now
        rec["adv_count"] += 1
        rec["connectable"] = rec["connectable"] or connectable
        rec["local_name"] = rec["local_name"] or advertisement_data.local_name
        if rssi is not None:
            rec["rssi_last"] = rssi
            rec["rssi_min"] = rssi if rec["rssi_min"] is None else min(rec["rssi_min"], rssi)
            rec["rssi_max"] = rssi if rec["rssi_max"] is None else max(rec["rssi_max"], rssi)
        for s in svcs: rec["service_uuids"].add(s)
        for mid in manu.keys(): rec["manufacturer_ids"].add(mid)
        devices[addr] = rec

        if target_name and (not device.name or target_name not in device.name):
            return
        addr = device.address or "unknown"
        now = time.time()
        rssi = getattr(advertisement_data, "rssi", None)
        name = device.name or advertisement_data.local_name
        svcs = list(advertisement_data.service_uuids or [])
        manu = {}
        try:
            md = advertisement_data.manufacturer_data or {}
            for k,v in md.items():
                manu[int(k)] = len(v)  # solo tamaño para no inflar
        except Exception:
            pass
        rec = devices.get(addr, {
            "address": addr,
            "name": name,
            "first_seen": now,
            "last_seen": now,
            "adv_count": 0,
            "rssi_min": rssi, "rssi_max": rssi,
            "rssi_last": rssi,
            "service_uuids": set(),
            "manufacturer_ids": set()
        })
        rec["last_seen"] = now
        rec["adv_count"] += 1
        if rssi is not None:
            rec["rssi_last"] = rssi
            rec["rssi_min"] = rssi if rec["rssi_min"] is None else min(rec["rssi_min"], rssi)
            rec["rssi_max"] = rssi if rec["rssi_max"] is None else max(rec["rssi_max"], rssi)
        for s in svcs: rec["service_uuids"].add(s)
        for mid in manu.keys(): rec["manufacturer_ids"].add(mid)
        devices[addr] = rec

    scanner = BleakScanner(detection_callback=callback)
    await scanner.start()
    print(f"[BLE] identifying devices for {duration}s…")
    try:
        await asyncio.sleep(duration)
    finally:
        await scanner.stop()

    # persistir
    rows = []
    for addr, rec in devices.items():
        rows.append({
            "address": addr,
            "name": rec["name"],
            "local_name": rec.get("local_name"),
            "connectable": bool(rec.get("connectable", False)),
            "adv_count": rec["adv_count"],
            "rssi_last": rec["rssi_last"],
            "rssi_min": rec["rssi_min"],
            "rssi_max": rec["rssi_max"],
            "service_uuids": ";".join(sorted(list(rec["service_uuids"]))),
            "manufacturer_ids": ";".join(str(x) for x in sorted(list(rec["manufacturer_ids"]))),
            "first_seen": rec["first_seen"], "last_seen": rec["last_seen"]
        })
    rows.sort(key=lambda r: (not r["connectable"], -(r["adv_count"] or 0)))  # conectables primero

    with open(OUT_DEV_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
            "address","name","adv_count","rssi_last","rssi_min","rssi_max","service_uuids","manufacturer_ids","first_seen","last_seen"
        ])
        w.writeheader(); w.writerows(rows)
    with open(OUT_DEV_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print(f"[BLE] written: {OUT_DEV_CSV} / {OUT_DEV_JSON} (devices: {len(rows)})")

if __name__ == "__main__":
    dur = 20.0
    if len(sys.argv) > 1:
        try: dur = float(sys.argv[1])
        except: pass
    asyncio.run(run_ident(duration=dur))
