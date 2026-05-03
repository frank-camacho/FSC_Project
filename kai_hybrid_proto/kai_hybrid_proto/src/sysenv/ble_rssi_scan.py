# kai_hybrid_proto/src/sysenv/ble_rssi_scan.py
import os, sys
CUR = os.path.dirname(__file__)
SRC = os.path.abspath(os.path.join(CUR, ".."))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import asyncio, csv, time, json
from bleak import BleakScanner
import numpy as np
from ai_core.waveproc import WaveProcessor, WaveCfg

OUT_DIR = "outputs"
OUT_RSSI = os.path.join(OUT_DIR, "ble_rssi.csv")
OUT_ENERGY_CSV = os.path.join(OUT_DIR, "ble_energy.csv")
OUT_ENERGY_PNG = os.path.join(OUT_DIR, "ble_energy.png")
OUT_DEVICES_JSON = os.path.join(OUT_DIR, "ble_devices.json")
OUT_DEVICES_CSV  = os.path.join(OUT_DIR, "ble_devices.csv")

TARGET_NAME = None   # filtra por nombre (opcional)
TARGET_ADDR = None   # filtra por dirección (opcional)
WINDOW = 64

def _norm_name(x): return x if x else ""

async def scan_loop(duration=30.0):
    os.makedirs(OUT_DIR, exist_ok=True)
    # CSV de RSSI
    with open(OUT_RSSI, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["ts", "addr", "name", "rssi", "adv_count"])

    wp = WaveProcessor(WaveCfg(band_edges=(0.10, 0.45), energy_tau=0.25, min_len=16))
    rssi_buf, energies, idxs = [], [], []
    adv_count = 0
    start = time.time()

    # inventario de dispositivos
    devs = {}  # addr -> dict

    def callback(device, advertisement_data):
        nonlocal adv_count, rssi_buf, devs
        name = _norm_name(device.name)
        if TARGET_NAME and (TARGET_NAME not in name): return
        if TARGET_ADDR and (device.address != TARGET_ADDR): return

        ts = time.time()
        rssi = getattr(advertisement_data, "rssi", None)
        if rssi is None: return

        # log rssi
        rssi_buf.append(rssi); adv_count += 1
        with open(OUT_RSSI, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ts, device.address, name, rssi, adv_count])

        # inventario enriquecido
        mfg = getattr(advertisement_data, "manufacturer_data", {}) or {}
        uuids = getattr(advertisement_data, "service_uuids", []) or []
        txp = getattr(advertisement_data, "tx_power", None)
        d = devs.get(device.address, {
            "address": device.address,
            "name": name,
            "seen": 0,
            "last_seen": 0.0,
            "avg_rssi": None,
            "manufacturer_data": {},
            "service_uuids": [],
            "tx_power": txp
        })
        d["seen"] += 1
        d["last_seen"] = ts
        # media móvil simple
        if d["avg_rssi"] is None: d["avg_rssi"] = float(rssi)
        else: d["avg_rssi"] = 0.9 * d["avg_rssi"] + 0.1 * float(rssi)
        # merge manufacturer_data (claves como ints)
        for k, v in mfg.items():
            d["manufacturer_data"][str(k)] = list(v) if hasattr(v, "__iter__") else v
        # merge uuids
        for u in uuids:
            if u not in d["service_uuids"]:
                d["service_uuids"].append(u)
        if txp is not None:
            d["tx_power"] = txp
        devs[device.address] = d

    scanner = BleakScanner(detection_callback=callback)
    await scanner.start()
    print(f"[BLE] scanning for {duration}s…")
    try:
        while time.time() - start < duration:
            await asyncio.sleep(0.2)
            if len(rssi_buf) >= WINDOW:
                w = np.array(rssi_buf[-WINDOW:], dtype=float)
                w = w - np.mean(w)
                e = wp.band_energy(w)
                energies.append(e); idxs.append(len(rssi_buf) - WINDOW)
                if len(energies) % 10 == 0:
                    print(f"[BLE] energy={e:.4f} advs={adv_count} devices={len(devs)}")
    finally:
        await scanner.stop()
        print("[BLE] scan stopped.")

    # guardar energía
    import pandas as pd, matplotlib.pyplot as plt
    pd.DataFrame({"idx": idxs, "energy": energies}).to_csv(OUT_ENERGY_CSV, index=False, encoding="utf-8")
    fig = plt.figure(figsize=(8,3))
    plt.plot(energies); plt.title("BLE wave-band energy")
    plt.xlabel("window index"); plt.ylabel("energy (norm.)")
    fig.tight_layout(); fig.savefig(OUT_ENERGY_PNG, dpi=120)

    # guardar inventario (JSON + CSV)
    with open(OUT_DEVICES_JSON, "w", encoding="utf-8") as f:
        json.dump({"devices": list(devs.values())}, f, indent=2, ensure_ascii=False)
    rows = []
    for d in devs.values():
        rows.append([
            d["address"], d["name"], d["seen"], round(d["avg_rssi"] or 0, 1),
            d.get("tx_power"), ";".join(d["service_uuids"]), json.dumps(d["manufacturer_data"])
        ])
    with open(OUT_DEVICES_CSV, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["address","name","seen","avg_rssi","tx_power","service_uuids","manufacturer_data"])
        csv.writer(f).writerows(rows)

    print(f"[BLE] written: {OUT_RSSI}, {OUT_ENERGY_CSV}, {OUT_ENERGY_PNG}, {OUT_DEVICES_JSON}, {OUT_DEVICES_CSV}")

if __name__ == "__main__":
    dur = 30.0
    if len(sys.argv) > 1:
        try: dur = float(sys.argv[1])
        except: pass
    asyncio.run(scan_loop(duration=dur))
