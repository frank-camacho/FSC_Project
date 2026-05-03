# -*- coding: utf-8 -*-
import csv, os

def last_rtt_ms(csv_path="outputs/ble_rtt.csv"):
    try:
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
            if not rows: 
                return 0.0
            return float(rows[-1].get("rtt_ms", "0") or 0.0)
    except Exception:
        return 0.0
