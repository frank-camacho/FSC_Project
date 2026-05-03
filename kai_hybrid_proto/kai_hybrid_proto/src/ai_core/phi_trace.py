# -*- coding: utf-8 -*-
import csv, os, threading

class Trace:
    def __init__(self, path="outputs/phi_trace.csv"):
        self.path = path
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._lock = threading.Lock()
        self._header_written = False

    def write(self, **kv):
        with self._lock:
            need_header = not self._header_written or not os.path.exists(self.path) or os.path.getsize(self.path) == 0
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(kv.keys()))
                if need_header:
                    w.writeheader()
                    self._header_written = True
                w.writerow(kv)
