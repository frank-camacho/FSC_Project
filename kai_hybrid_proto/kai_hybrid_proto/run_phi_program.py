# -*- coding: utf-8 -*-
"""
run_phi_program.py
Runner para programas fASM (.phi) sobre la VM de phi_asm.

Novedades (B-2):
- Flags BLE reales con Bleak:
    --ble bleak --ble-addr <ADDR> --ble-notify <UUID> [--ble-ping <UUID>] [--ble-interval-ms 50]
- Conserva randwalk: --ble randwalk
- Logging de traza CSV via --trace (usa Trace de phi_asm.Env)
- Impresión periódica con --print-every
"""

import argparse
import sys
import time
import math
import random
from pathlib import Path

# --- Resolver rutas para imports locales (src/ y src/ai_core/) ---
_THIS = Path(__file__).resolve().parent
_CANDIDATES = [
    _THIS,
    _THIS / "src",
    _THIS / "src" / "ai_core",
]
for c in _CANDIDATES:
    p = str(c)
    if p not in sys.path:
        sys.path.insert(0, p)

# --- Importar VM/adapters desde phi_asm (en src/ai_core/phi_asm.py) ---
try:
    from phi_asm import Env, PhiVM, BLEAdapter, WAVAdapter
except Exception:
    from src.ai_core.phi_asm import Env, PhiVM, BLEAdapter, WAVAdapter  # type: ignore


# ==========================
# BLE Adapters
# ==========================

class RandwalkBLEAdapter:
    """
    Adaptador BLE sintético que emula latencia como random-walk alrededor de ~95 ms.
    Interfaz mínima usada por la VM:
      - rtt_ms()
      - tx(port, value) (no-op)
      - rx_nonblock(port) (0.0)
    """
    def __init__(self, base=95.0, sigma=1.5, clamp=(60.0, 160.0)):
        self.v = float(base)
        self.sigma = float(sigma)
        self.lo, self.hi = map(float, clamp)

    def rtt_ms(self) -> float:
        step = random.gauss(0.0, self.sigma)
        self.v = max(self.lo, min(self.hi, self.v + step))
        return self.v

    def tx(self, port, value):
        pass  # no-op sintético

    def rx_nonblock(self, port):
        return 0.0


def make_ble_adapter_from_args(args):
    """
    Devuelve objeto compatible con Env.adapters["BLE"]:

      - rtt_ms()
      - tx(port, value)
      - rx_nonblock(port)

    Soporta:
      --ble randwalk
      --ble bleak  (requiere bleak + adapters_ble_bleak.py)
    """
    if not args.ble:
        return None

    kind = args.ble.strip().lower()
    if kind == "randwalk":
        return RandwalkBLEAdapter()

    if kind == "bleak":
        # añadir rutas por si el archivo se guardó en src/ai_core/
        for c in _CANDIDATES:
            p = str(c)
            if p not in sys.path:
                sys.path.insert(0, p)

        # Carga perezosa del módulo para no requerir bleak cuando no se usa
        bl = None
        err = None
        for modname in ("adapters_ble_bleak", "src.ai_core.adapters_ble_bleak"):
            try:
                bl = __import__(modname, fromlist=['*'])
                break
            except Exception as e:
                err = e
                bl = None
        if bl is None:
            print("[ERR] No se pudo importar adapters_ble_bleak.py. "
                  "Asegúrate de tenerlo (B-1) y haber hecho 'pip install bleak'.")
            if err:
                print(f"      Detalle: {err}")
            raise ImportError("adapters_ble_bleak no disponible")

        if not args.ble_addr or not args.ble_notify:
            raise ValueError("--ble bleak requiere --ble-addr <ADDR> y --ble-notify <UUID>")

        adapter = bl.make_ble_adapter(  # type: ignore[attr-defined]
            address=args.ble_addr,
            notify_uuid=args.ble_notify,
            ping_uuid=(args.ble_ping or args.ble_notify),
            loop_interval_ms=float(args.ble_interval_ms or 50.0),
        )
        return adapter

    raise ValueError(f"Tipo de BLE desconocido: {args.ble}")


# ==========================
# WAV Adapter (impresión + log opcional)
# ==========================

def make_wav_adapter(args):
    """
    Imprime cada set y, si se usa --wav-log, en el futuro podría también volcar un CSV aparte.
    Por ahora, la traza estructurada se hace con LOG y --trace (phi_asm.Trace).
    """
    def _set_fn(band, freq, bw, amp):
        print(f"[WAV] SET band={int(band)} freq={float(freq):.2f} bw={float(bw):.2f} amp={float(amp):f}")

    def _energy_fn(band):
        return 0.0

    return WAVAdapter(set_fn=_set_fn, energy_fn=_energy_fn)


# ==========================
# Runner
# ==========================

def load_program_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Programa no encontrado: {path}")
    return path.read_text(encoding="utf-8")

def run(vm: PhiVM, steps: int = 0, print_every: int = 200):
    """
    Ejecuta la VM:
      steps > 0  → número de instrucciones como presupuesto (aprox, step() por instrucción)
      steps = 0  → bucle continuo hasta Ctrl+C
    """
    i = 0
    try:
        while True:
            alive = vm.step()
            if not alive:
                break
            i += 1
            if print_every > 0 and (i % print_every) == 0:
                lat = vm.e.obs.get("LAT", 0.0)
                route = vm.e.kv.get("route", 0.0)
                ts = vm.e.obs.get("TS", 0.0)
                print(f"[ΦASM] step={i} LAT={lat:.2f}ms route={route:.1f} TS={ts:.2f}")
            if steps and i >= steps:
                break
    except KeyboardInterrupt:
        print("\n[ΦASM] (Ctrl+C) detenido por el usuario.")


def main(program_path: Path,
         steps: int = 0,
         realtime: bool = False,
         print_every: int = 200,
         halt_on_assert: bool = False,
         ble: str | None = None,
         ble_addr: str | None = None,
         ble_notify: str | None = None,
         ble_ping: str | None = None,
         ble_interval_ms: float | None = None,
         trace_path: Path | None = None,
         wav_log: bool = False):

    # Entorno / VM
    env = Env(
        adapters={},
        real_time=bool(realtime),
        halt_on_assert=bool(halt_on_assert),
        trace_path=str(trace_path) if trace_path else None,
    )

    # BLE adapter
    class _Args: pass
    ba = _Args()
    ba.ble = ble
    ba.ble_addr = ble_addr
    ba.ble_notify = ble_notify
    ba.ble_ping = ble_ping
    ba.ble_interval_ms = ble_interval_ms

    ble_adapter = make_ble_adapter_from_args(ba) if ble else None
    if ble_adapter:
        env.adapters["BLE"] = ble_adapter

    # WAV adapter
    env.adapters["WAV"] = make_wav_adapter(_Args())

    # Cargar programa
    vm = PhiVM(env)
    program_text = load_program_text(program_path)
    vm.load(program_text)

    # Ejecutar
    print(f">> Running {program_path} ...")
    run(vm, steps=steps, print_every=print_every)

    # Epílogo
    print("=== ΦASM FIN ===")
    print("KV:", env.kv)
    print("REG:", env.reg)
    print("OBS:", env.obs)

    # Apagar BLE real si existe
    try:
        stop = getattr(ble_adapter, "stop", None)
        if callable(stop):
            stop()
    except Exception:
        pass


# ==========================
# CLI
# ==========================

def build_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program", required=True, help="Ruta a .phi")
    ap.add_argument("--steps", type=int, default=0, help="Cantidad de instrucciones a ejecutar (0 = infinito)")
    ap.add_argument("--realtime", action="store_true", help="WAIT en tiempo real")
    ap.add_argument("--print-every", type=int, default=200, help="Frecuencia de print de estado (en instrucciones)")
    ap.add_argument("--halt-on-assert", action="store_true", help="Detener VM si falla una ASSERT")
    ap.add_argument("--trace", type=Path, default=None, help="CSV de traza estructurada (LOG)")

    # BLE
    ap.add_argument("--ble", choices=["randwalk", "bleak"], default=None, help="Tipo de adapter BLE")
    ap.add_argument("--ble-addr", default=None, help="Dirección/UUID del dispositivo (bleak)")
    ap.add_argument("--ble-notify", default=None, help="Characteristic UUID para notificaciones/eco (bleak)")
    ap.add_argument("--ble-ping", default=None, help="Characteristic UUID para enviar ping (opcional)")
    ap.add_argument("--ble-interval-ms", type=float, default=50.0, help="Periodo del loop interno del adapter bleak")

    # WAV (placeholder para futura persistencia)
    ap.add_argument("--wav-log", action="store_true", help="(Reservado)")

    return ap


if __name__ == "__main__":
    args = build_arg_parser().parse_args()

    try:
        main(
            program_path=Path(args.program),
            steps=int(args.steps or 0),
            realtime=bool(args.realtime),
            print_every=int(args.print_every or 0),
            halt_on_assert=bool(args.halt_on_assert),
            ble=args.ble,
            ble_addr=args.ble_addr,
            ble_notify=args.ble_notify,
            ble_ping=args.ble_ping,
            ble_interval_ms=args.ble_interval_ms,
            trace_path=args.trace,
            wav_log=bool(args.wav_log),
        )
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
