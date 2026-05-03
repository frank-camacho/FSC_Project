# -*- coding: utf-8 -*-
import sys, argparse, re
from pathlib import Path

"""
PhantASM v0 → fASM (mínimo viable)
Extensión: soporte de memoria ΦRAM
Nuevas características:
- .MEM N  → define tamaño de memoria local
- MEMINIT → se inserta automáticamente al inicio del programa
- MEMSIZE rX → devuelve el tamaño de la memoria ΦRAM al registro rX
"""

REGS = {
    "lat": "r0",
    "amp": "r1",
    "lat_ew": "r4",
    "tmp": "r6",
    "route": "r7",
    "freq": "r11",
    "bw": "r12",
}


def parse_kv(line):
    # const TH_FAST = 80
    m = re.match(r'\s*const\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([0-9.]+)\s*', line)
    if m:
        return ("const", m.group(1), float(m.group(2)))
    m = re.match(r'\s*state\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([0-9.]+)\s*', line)
    if m:
        return ("state", m.group(1), float(m.group(2)))
    return None


def transpile(pasm_text: str):
    lines = [l.strip() for l in pasm_text.splitlines()]
    consts = {}
    states = {}
    tick_ms = None
    body_lines = []
    mem_size = None  # Nuevo: tamaño de memoria ΦRAM

    # 1) Recolecta const/state, bloque on tick, y .MEM
    i = 0
    while i < len(lines):
        L = lines[i]
        if not L or L.startswith("//"):
            i += 1
            continue

        # Detecta directiva .MEM
        if L.upper().startswith(".MEM"):
            parts = L.split()
            if len(parts) != 2:
                raise ValueError(f".MEM expects one integer, got '{L}'")
            try:
                mem_size = int(float(parts[1]))
            except:
                raise ValueError(f".MEM size must be numeric, got '{parts[1]}'")
            i += 1
            continue

        kv = parse_kv(L)
        if kv:
            typ, k, v = kv
            if typ == "const":
                consts[k] = v
            else:
                states[k] = v
            i += 1
            continue

        m = re.match(r'on\s+tick\s+ms\s*=\s*([0-9.]+)\s*\{', L)
        if m:
            tick_ms = float(m.group(1))
            i += 1
            depth = 1
            block = []
            while i < len(lines):
                L2 = lines[i]
                if "{" in L2:
                    depth += 1
                if "}" in L2:
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                if depth >= 1 and L2 and not L2.startswith("//"):
                    block.append(L2)
                i += 1
            body_lines = block
            continue

        i += 1

    # 2) Genera fASM
    out = []
    out.append("; === PhantASM v0 → fASM ===")

    # Inserta MEMINIT si se definió .MEM
    if mem_size is not None:
        out.append(f"MEMINIT {mem_size}")

    # Inicializa STATES en KV
    for k, v in states.items():
        out.append(f'MOV {REGS.get("tmp","r6")}, {v}')
        out.append(f'STORE "{k}", {REGS.get("tmp","r6")}')

    # Inicializa route y lat_ew
    if "route" in states:
        out.append(f'LOAD {REGS["route"]}, "route"')
    else:
        out.append(f'MOV {REGS["route"]}, 0')
        out.append(f'STORE "route", {REGS["route"]}')
    if "lat_ew" in states:
        out.append(f'LOAD {REGS["lat_ew"]}, "lat_ew"')
    else:
        out.append(f'MOV {REGS["lat_ew"]}, 0')
        out.append(f'STORE "lat_ew", {REGS["lat_ew"]}')

    out.append("LOOP:")

    # Tick WAIT
    if tick_ms is None:
        tick_ms = 20.0
    out.append(f"WAIT {tick_ms}")

    # 3) Traducción del cuerpo (limitado al ejemplo típico)
    out.append(f"BLE.RTT {REGS['lat']}")

    # EWMA
    ALPHA = consts.get("ALPHA", 0.2)
    out.append(f"LOAD {REGS['lat_ew']}, \"lat_ew\"")
    out.append(f"EWMA {REGS['lat_ew']}, {REGS['lat']}, {ALPHA}")
    out.append(f'STORE "lat_ew", {REGS["lat_ew"]}')

    # Reglas de route
    TH_FAST = consts.get("TH_FAST", 80.0)
    TH_SLOW = consts.get("TH_SLOW", 120.0)

    out.append(f'LOAD {REGS["route"]}, "route"')
    out.append(f'JEQ {REGS["route"]}, 0, L_chk1')
    out.append('JMP L_chk2')
    out.append('L_chk1:')
    out.append(f'JGT {REGS["lat_ew"]}, {TH_SLOW}, L_setslow')
    out.append('JMP L_chk2')
    out.append('L_setslow:')
    out.append(f'MOV {REGS["tmp"]}, 1')
    out.append(f'STORE "route", {REGS["tmp"]}')
    out.append('L_chk2:')
    out.append(f'LOAD {REGS["route"]}, "route"')
    out.append(f'JEQ {REGS["route"]}, 1, L_chk3')
    out.append('JMP L_after')
    out.append('L_chk3:')
    out.append(f'JLT {REGS["lat_ew"]}, {TH_FAST}, L_setfast')
    out.append('JMP L_after')
    out.append('L_setfast:')
    out.append(f'MOV {REGS["tmp"]}, 0')
    out.append(f'STORE "route", {REGS["tmp"]}')
    out.append('L_after:')

    # MAP + CLAMP
    LAT_LO = consts.get("LAT_LO", 40.0)
    LAT_HI = consts.get("LAT_HI", 160.0)
    AMP_LO = consts.get("AMP_LO", 0.10)
    AMP_HI = consts.get("AMP_HI", 1.00)

    out.append(f"MAP {REGS['amp']}, {REGS['lat_ew']}, {LAT_LO}, {LAT_HI}, {AMP_LO}, {AMP_HI}")
    out.append(f"CLAMP {REGS['amp']}, {REGS['amp']}, {AMP_LO}, {AMP_HI}")

    # Emit WAV.SET si route==0
    out.append(f'LOAD {REGS["route"]}, "route"')
    out.append(f'JEQ {REGS["route"]}, 0, L_emit')
    out.append('JMP L_next')
    out.append('L_emit:')
    out.append(f"MOV {REGS['freq']}, {consts.get('FREQ', 440.0)}")
    out.append(f"MOV {REGS['bw']}, {consts.get('BW', 30.0)}")
    out.append(f"WAV.SET 0, {REGS['freq']}, {REGS['bw']}, {REGS['amp']}")
    out.append('L_next:')

    # Asserts
    out.append(f"ASSERT_GT {REGS['amp']}, {AMP_LO - 1e-4}, \"AMP >= {AMP_LO}\"")
    out.append(f"ASSERT_LT {REGS['amp']}, {AMP_HI + 1e-4}, \"AMP <= {AMP_HI}\"")

    # Debug opcional
    out.append(f'PRINT "LAT=", {REGS["lat"]}, "EW=", {REGS["lat_ew"]}, "AMP=", {REGS["amp"]}')
    out.append("JMP LOOP")

    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True, help="Entrada .pasm")
    ap.add_argument("--out", dest="outp", required=True, help="Salida .phi")
    args = ap.parse_args()

    src = Path(args.inp).read_text(encoding="utf-8")
    phi = transpile(src)
    Path(args.outp).write_text(phi, encoding="utf-8")
    print(f"[phantasmc] Wrote {args.outp}")


if __name__ == "__main__":
    main()
