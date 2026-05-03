# -*- coding: utf-8 -*-
import re, time, math, collections

# ---- Opcional: wrapper simple de trazas (desactivado si trace_path=None) ----
class Trace:
    def __init__(self, path=None):
        self.path = path
        self.headers = None
        self.file = None
        if path:
            self.file = open(path, "w", encoding="utf-8")
    def write(self, **row):
        if not self.file: return
        if self.headers is None:
            self.headers = list(row.keys())
            self.file.write(",".join(self.headers) + "\n")
        out = []
        for h in self.headers:
            out.append(str(row.get(h, "")))
        self.file.write(",".join(out) + "\n")
        self.file.flush()
    def close(self):
        try:
            if self.file: self.file.close()
        except: pass

# ---------------------------------------------------------------------------

class Env:
    def __init__(self, adapters=None, real_time=True, halt_on_assert=False, trace_path=None):
        # Registros/estado
        self.reg = {f"r{i}": 0.0 for i in range(32)}    # r0..r31
        self.kv = {}                                    # STORE/LOAD
        self.kv_expire = {}                             # expiración para ANCHOR
        self.buf = collections.defaultdict(collections.deque)  # BUF[name]
        self.obs = {"LAT": 0.0, "SNR": 0.0, "TS": 0.0}  # observables
        for i in range(4): self.obs[f"ENE{i}"] = 0.0

        # Configuración/ejecución
        self.adapters = adapters or {}
        self.real_time = real_time
        self.halted = False
        self.labels = {}
        self.ip = 0
        self.code = []

        # Control de aserciones y trazas
        self.halt_on_assert = bool(halt_on_assert)
        self.trace = Trace(trace_path) if trace_path else None

    # helpers
    def get(self, token):
        if token in self.reg: return self.reg[token]
        if token in self.obs: return self.obs[token]
        try:
            return float(token)
        except:
            return token  # literal string / nombre / clave

    def set_reg_or_kv(self, dst, val):
        if dst in self.reg:
            self.reg[dst] = float(val)
            return

# ----------------- Adapters -----------------

class BLEAdapter:
    """
    - rtt_reader(): -> float (ms)
    - tx_fn(port, value)
    - rx_fn(port) -> float
    - push_rx(port, value) -> cola no bloqueante para RX (BLE.RX)
    """
    def __init__(self, rtt_reader=None, tx_fn=None, rx_fn=None):
        self.rtt_reader = rtt_reader
        self.tx_fn = tx_fn
        self.rx_fn = rx_fn
        self.rx_queue = collections.defaultdict(collections.deque)

    def rtt_ms(self):
        try:
            return float(self.rtt_reader() if self.rtt_reader else 0.0)
        except:
            return 0.0

    def tx(self, port, v):
        if self.tx_fn: self.tx_fn(port, float(v))

    def rx_direct(self, port):
        if self.rx_fn:
            try:
                return float(self.rx_fn(port))
            except:
                return 0.0
        return 0.0

    def push_rx(self, port, value):
        self.rx_queue[port].append(float(value))

    def rx_nonblock(self, port):
        q = self.rx_queue[port]
        if q:
            return float(q.popleft())
        return self.rx_direct(port)

class WAVAdapter:
    def __init__(self, set_fn=None, energy_fn=None):
        self.set_fn = set_fn
        self.energy_fn = energy_fn

    def set_band(self, band, freq, bw, amp):
        if self.set_fn: self.set_fn(int(band), float(freq), float(bw), float(amp))

    def energy(self, band):
        try:
            return float(self.energy_fn(int(band)) if self.energy_fn else 0.0)
        except:
            return 0.0

# ----------------- VM -----------------

class PhiVM:
    def __init__(self, env: Env):
        self.e = env
        self.mem = []           # ΦRAM (lista de floats)
        self.mem_size = 0

    @staticmethod
    def parse(src: str):
        code, labels = [], {}
        for idx, line in enumerate(src.splitlines()):
            line = line.split(";")[0].strip()  # rem comentarios
            if not line: continue
            if line.endswith(":"):
                labels[line[:-1]] = len(code); continue
            code.append(line)
        return code, labels

    def load(self, src_text: str):
        self.e.code, self.e.labels = self.parse(src_text)
        self.e.ip = 0; self.e.halted = False

    # ---- utilidades aritméticas / helpers ----
    def _abs(self, x): return abs(float(x))
    def _min(self, a,b): return min(float(a), float(b))
    def _max(self, a,b): return max(float(a), float(b))

    def _clamp(self, x, lo, hi):
        x = float(x); lo = float(lo); hi = float(hi)
        if hi < lo: lo, hi = hi, lo
        return min(max(x, lo), hi)

    def _addr(self, a):
        """
        Resuelve una dirección de memoria desde:
        - registro (rX), número o expresión numérica -> int
        - literal string no permitido (levanta)
        Hace clamp a [0, mem_size-1] para seguridad.
        """
        if self.mem_size <= 0:
            raise ValueError("ΦRAM not initialized. Use MEMINIT N before MLOAD/MSTORE/MEMSIZE.")
        v = self.e.get(a)
        try:
            iv = int(float(v))
        except:
            raise ValueError(f"Invalid memory address token '{a}'")
        if iv < 0: iv = 0
        if iv >= self.mem_size: iv = self.mem_size - 1
        return iv

    def _assert_print(self, ok, ok_msg, fail_msg):
        if ok:
            print(ok_msg)
        else:
            print(fail_msg)
            if getattr(self.e, "halt_on_assert", False):
                self.e.halted = True

    def step(self):
        # GC de ANCHOR TTL
        now_ts = self.e.obs.get("TS", 0.0)
        if self.e.kv_expire:
            expired = [k for k, texp in list(self.e.kv_expire.items()) if now_ts >= texp]
            for k in expired:
                self.e.kv.pop(k, None)
                self.e.kv_expire.pop(k, None)

        if self.e.halted or self.e.ip >= len(self.e.code):
            return False

        line = self.e.code[self.e.ip]; self.e.ip += 1
        op, *rest = re.split(r"\s+", line, maxsplit=1)
        args = []
        if rest:
            args = [a.strip() for a in rest[0].split(",")]
        g = self.e.get; s = self.e.set_reg_or_kv

        # --- Control ---
        if op == "NOP":
            pass
        elif op == "HALT":
            self.e.halted = True
        elif op == "JMP":
            self.e.ip = self.e.labels[args[0]]; return True
        elif op in ("JGT","JLT","JEQ"):
            a,b,label = args; A,B = g(a), g(b)
            cond = (op=="JGT" and A>B) or (op=="JLT" and A<B) or (op=="JEQ" and A==B)
            if cond: self.e.ip = self.e.labels[label]; return True
            
        # --------------- Aritmética ---------------
        elif op == "MOV":
            dst, src = args; s(dst, g(src))
        elif op == "ADD":
            dst,a,b = args; s(dst, g(a)+g(b))
        elif op == "SUB":
            dst,a,b = args; s(dst, g(a)-g(b))
        elif op == "MUL":
            dst,a,b = args; s(dst, g(a)*g(b))
        elif op == "DIV":
            dst,a,b = args; s(dst, g(a)/g(b))
        elif op == "CLAMP":  # CLAMP dst, x, lo, hi
            dst, x, lo, hi = args; s(dst, self._clamp(g(x), g(lo), g(hi)))
        elif op == "MAP":  # MAP dst, x, in_lo, in_hi, out_lo, out_hi
            dst, x, ilo, ihi, olo, ohi = args
            X = float(g(x)); ILO = float(g(ilo)); IHI = float(g(ihi))
            OLO = float(g(olo)); OHI = float(g(ohi))
            if IHI == ILO:
                s(dst, OLO)
            else:
                t = (X - ILO) / (IHI - ILO)
                s(dst, OLO + t * (OHI - OLO))
        elif op == "CHG":  # CHG dst, x
            dst, x = args
            key = f"__chg::{x}"
            X = g(x)
            prev = self.e.kv.get(key, None)
            changed = 1.0 if (prev is None or prev != X) else 0.0
            self.e.kv[key] = X
            s(dst, changed)
        elif op == "LATCH":  # LATCH dst, cond, init
            dst, cond, init = args
            INIT = float(g(init))
            C = float(g(cond))
            prev = float(self.e.reg.get(dst, INIT))
            if C > 0.0:
                s(dst, 1.0)
            else:
                s(dst, prev)
        elif op == "EWMA":
            dst,x,alpha=args
            val=(1-float(g(alpha)))*g(dst)+float(g(alpha))*g(x)
            s(dst,val)
        elif op == "ABS":
            dst, x = args; s(dst, self._abs(g(x)))
        elif op == "MIN":
            dst, a, b = args; s(dst, self._min(g(a), g(b)))
        elif op == "MAX":
            dst, a, b = args; s(dst, self._max(g(a), g(b)))

        # --------------- Tiempo ---------------
        elif op == "WAIT":
            ms = float(g(args[0]))
            if self.e.real_time:
                time.sleep(ms/1000.0)
            self.e.obs["TS"] += ms/1000.0
        elif op == "TICK":
            self.e.obs["TS"] += 0.001

        # --------------- BLE ---------------
        elif op == "BLE.RTT":
            r = args[0]
            val = 0.0
            if "BLE" in self.e.adapters:
                val = self.e.adapters["BLE"].rtt_ms()
            self.e.obs["LAT"] = float(val); s(r, val)

        elif op == "BLE.TX":
            port, reg = args
            port = port.strip('"')
            v = g(reg)
            if "BLE" in self.e.adapters:
                self.e.adapters["BLE"].tx(port, v)

        elif op == "BLE.RX":
            # BLE.RX reg, "port"
            reg, port = args
            port = port.strip('"')
            val = 0.0
            if "BLE" in self.e.adapters:
                val = self.e.adapters["BLE"].rx_nonblock(port)
            s(reg, val)

        # --------------- WAV ---------------
        elif op == "WAV.SET":
            b,f,bw,a = args
            if "WAV" in self.e.adapters:
                self.e.adapters["WAV"].set_band(g(b), g(f), g(bw), g(a))
        elif op == "WAV.ENERGY":
            reg, b = args
            v = 0.0
            if "WAV" in self.e.adapters:
                v = self.e.adapters["WAV"].energy(g(b))
            self.e.obs[f"ENE{int(float(g(b)))}"] = v
            s(reg, v)

        # --------------- ΦRAM (memoria local) ---------------
        elif op == "MEMINIT":
            # MEMINIT N
            N = int(float(g(args[0])))
            if N < 0: N = 0
            self.mem_size = N
            self.mem = [0.0] * N
        elif op == "MEMSIZE":
            # MEMSIZE dst
            dst = args[0]
            s(dst, float(self.mem_size))
        elif op == "MLOAD":
            # MLOAD dst, addr
            dst, addr = args
            iv = self._addr(addr)
            val = self.mem[iv] if self.mem_size > 0 else 0.0
            s(dst, val)
        elif op == "MSTORE":
            # MSTORE addr, src
            addr, src = args
            iv = self._addr(addr)
            val = float(g(src))
            if self.mem_size > 0:
                self.mem[iv] = val

        # --------------- Buffers / KV ---------------
        elif op == "PUSH":
            buf, x = args; self.e.buf[buf].append(g(x))
        elif op == "POP":
            x, buf = args; s(x, self.e.buf[buf].popleft() if self.e.buf[buf] else 0.0)
        elif op == "STORE":
            key, x = args; self.e.kv[key.strip('"')] = g(x)
        elif op == "LOAD":
            x, key = args; s(x, self.e.kv.get(key.strip('"'), 0.0))
        elif op == "ANCHOR":
            key, x, ttl = args
            k = key.strip('"'); val = g(x); t = float(g(ttl))
            self.e.kv[k] = val
            self.e.kv_expire[k] = self.e.obs.get("TS", 0.0) + t

        # --------------- Debug / LOG / ASSERTS ---------------
        # --- Debug / PRINT / ASSERTS ---
        elif op == "PRINT":
            # Consola
            parts = []
            for a in args:
                a = a.strip()
                if a.startswith('"') and a.endswith('"'):
                    parts.append(a.strip('"'))
                else:
                    try:
                        parts.append(str(g(a)))
                    except Exception:
                        parts.append(a)
            msg = " ".join(parts)
            print("[ΦASM]", msg)

            # CSV
            if self.e.trace:
                # Intento básico: extrae pares clave=valor
                row = {}
                toks = msg.split()
                for i in range(0, len(toks)-1, 2):
                    k = toks[i].rstrip("=")
                    v = toks[i+1]
                    row[k] = v
                row["TS"] = str(self.e.obs.get("TS", 0.0))
                self.e.trace.write(**row)

        elif op == "LOG":
            # LOG key=val, "literal", REG, ...
            row = {}
            idx = 0
            for a in args:
                a = a.strip()
                if "=" in a and not a.startswith('"'):
                    k, v = a.split("=", 1)
                    k = k.strip(); v = v.strip()
                    try: row[k] = str(self.e.get(v))
                    except: row[k] = v
                    continue
                if a.startswith('"') and a.endswith('"'):
                    row[f"lit{idx}"] = a.strip('"')
                else:
                    try: row[a] = str(self.e.get(a))
                    except: row[f"arg{idx}"] = a
                idx += 1
            if self.e.trace:
                if "TS" not in row:
                    row["TS"] = str(self.e.obs.get("TS", 0.0))
                self.e.trace.write(**row)

        elif op == "ASSERT_NE":
            a, b = args
            A, B = g(a), g(b)
            ok = (A != B)
            self._assert_print(ok,
                               f"[ΦASM] ASSERT OK: {a} != {b} ({A} != {B})",
                               f"[ΦASM] ASSERT FAIL: {a} != {b} ({A} == {B})")

        elif op == "ASSERT_GT":
            a, b = args[:2]
            A, B = g(a), g(b)
            ok = A > B
            self._assert_print(ok,
                               f"[ΦASM] ASSERT OK: {a} > {b} ({A} > {B})",
                               f"[ΦASM] ASSERT FAIL: {a} > {b} ({A} <= {B})")

        elif op == "ASSERT_LT":
            a, b = args[:2]
            A, B = g(a), g(b)
            ok = A < B
            self._assert_print(ok,
                               f"[ΦASM] ASSERT OK: {a} < {b} ({A} < {B})",
                               f"[ΦASM] ASSERT FAIL: {a} < {b} ({A} >= {B})")

        elif op == "ASSERT_EQ":
            a, b = args[:2]
            A, B = g(a), g(b)
            ok = abs(A - B) < 1e-6
            self._assert_print(ok,
                               f"[ΦASM] ASSERT OK: {a} == {b} ({A} == {B})",
                               f"[ΦASM] ASSERT FAIL: {a} == {b} ({A} != {B})")

        elif op == "ASSERT_GE":
            a, b = args
            A, B = g(a), g(b)
            ok = float(A) >= float(B)
            self._assert_print(ok,
                               f"[ΦASM] ASSERT OK: {a} >= {b} ({A} >= {B})",
                               f"[ΦASM] ASSERT FAIL: {a} >= {b} ({A} < {B})")

        elif op == "ASSERT_LE":
            a, b = args
            A, B = g(a), g(b)
            ok = float(A) <= float(B)
            self._assert_print(ok,
                               f"[ΦASM] ASSERT OK: {a} <= {b} ({A} <= {B})",
                               f"[ΦASM] ASSERT FAIL: {a} <= {b} ({A} > {B})")

        elif op == "ASSERT_BETWEEN":
            x, lo, hi = args
            X, LO, HI = float(g(x)), float(g(lo)), float(g(hi))
            ok = (LO <= X <= HI)
            self._assert_print(ok,
                               f"[ΦASM] ASSERT OK: {x} in [{lo},{hi}] ({X} in [{LO},{HI}])",
                               f"[ΦASM] ASSERT FAIL: {x} in [{lo},{hi}] ({X} not in [{LO},{HI}])")

        elif op == "ASSERT_CLOSE":
            a, b, eps = args
            A, B, EPS = float(g(a)), float(g(b)), float(g(eps))
            ok = (abs(A - B) <= EPS)
            self._assert_print(ok,
                               f"[ΦASM] ASSERT OK: |{a}-{b}| <= {eps} (|{A}-{B}| <= {EPS})",
                               f"[ΦASM] ASSERT FAIL: |{a}-{b}| <= {eps} (|{A}-{B}| = {abs(A-B)} > {EPS})")

        else:
            raise ValueError(f"Opcode desconocido: {op}")

        return True
