import numpy as np
from collections import deque

class SlidingWindow:
    def __init__(self, size: int):
        self.size = size
        self.buf = deque(maxlen=size)

    def push(self, x: float):
        self.buf.append(float(x))

    def ready(self) -> bool:
        return len(self.buf) == self.size

    def window(self) -> np.ndarray:
        return np.array(self.buf, dtype=float)
