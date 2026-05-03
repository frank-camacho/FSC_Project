# -*- coding: utf-8 -*-
import random

class IOAdapter:
    def __init__(self, readers=None, writers=None):
        # readers: dict port -> fn()->float
        # writers: dict port -> fn(value)
        self.readers = readers or {}
        self.writers = writers or {}

    def read(self, port: str):
        fn = self.readers.get(port)
        if fn: return float(fn())
        # por defecto un valor fijo o pseudo-aleatorio
        return float(0.0)

    def write(self, port: str, value: float):
        fn = self.writers.get(port)
        if fn: fn(float(value))
        # por defecto, no-op
