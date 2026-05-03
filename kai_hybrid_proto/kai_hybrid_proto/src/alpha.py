import time
from collections import defaultdict, deque

class HotPathActivator:
    def __init__(self, freq_threshold=20, ttl_seconds=60):
        self.freq_threshold = freq_threshold
        self.ttl = ttl_seconds
        self.counts = defaultdict(int)
        self.last_seen = {}
        self.active = {}  # key -> expiry

    def observe(self, key):
        now = time.time()
        self.counts[key] += 1
        self.last_seen[key] = now
        # activar si supera umbral
        if self.counts[key] >= self.freq_threshold:
            self.active[key] = now + self.ttl

    def is_active(self, key):
        now = time.time()
        exp = self.active.get(key)
        if exp is None:
            return False
        if now > exp:
            # expira y limpia conteo
            self.active.pop(key, None)
            self.counts[key] = 0
            return False
        return True
