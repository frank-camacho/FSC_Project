# -*- coding: utf-8 -*-
import argparse, subprocess, sys, os
from pathlib import Path
# … imports arriba …
import tempfile, time

def run_transpile_and_execute(src: Path, steps: int, realtime: bool, print_every: int):
    out = src.with_suffix(".phi")
    print(f"[PhantASM] Transpiling {src.name} → {out.name} ...")
    subprocess.run([sys.executable, "phantasmc.py", "--in", str(src), "--out", str(out)], check=True)
    cmd = [sys.executable, "run_phi_program.py", "--program", str(out),
           "--steps", str(steps), "--print-every", str(print_every)]
    if realtime:
        cmd.append("--realtime")
    print(f"[PhantASM] Running {out.name} ...\n")
    subprocess.run(cmd)

def main():
    ap = argparse.ArgumentParser(description="PhantASM launcher (compile+run) + PowerShell alias installer")
    ap.add_argument("--in", dest="inp", help=".pasm source file")
    ap.add_argument("--expr", dest="expr", help="Inline PASM to compile+run")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--print-every", type=int, default=200)
    ap.add_argument("--install-ps-alias", action="store_true")
    ap.add_argument("--make-ps-wrapper", action="store_true")
    args = ap.parse_args()

    if args.install_ps_alias:
        install_ps_alias_to_profile()
    if args.make_ps_wrapper:
        write_ps_wrapper(Path("pasm.ps1"))

    # Inline expr → temp .pasm
    if args.expr:
        with tempfile.NamedTemporaryFile("w", suffix=".pasm", delete=False) as tf:
            tf.write(args.expr)
            tf.flush()
            temp_path = Path(tf.name)
        try:
            run_transpile_and_execute(temp_path, steps=args.steps, realtime=args.realtime, print_every=args.print_every)
        finally:
            try: os.unlink(temp_path)
            except: pass
        return

    if args.inp:
        src = Path(args.inp)
        if not src.exists():
            print(f"[PhantASM] ERROR: not found: {src}")
            sys.exit(1)
        run_transpile_and_execute(src, steps=args.steps, realtime=args.realtime, print_every=args.print_every)
    elif not (args.install_ps_alias or args.make_ps_wrapper):
        print("[PhantASM] Nothing to do. Use --in <file.pasm> or --expr '...'.")

PS_ALIAS_FUNC = r'''
function pasm {
    param(
        [Parameter(Mandatory=$true, Position=0)][string]$In,
        [int]$Steps = 0,
        [switch]$Realtime,
        [int]$PrintEvery = 200
    )
    $argsList = @("phantasm_run.py","--in",$In,"--steps",$Steps,"--print-every",$PrintEvery)
    if ($Realtime) { $argsList += "--realtime" }
    python @argsList
}
'''

def powershell_profile_path():
    # Pregunta a PowerShell por la ruta real del perfil del usuario/host actual
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "$PROFILE.CurrentUserCurrentHost"],
            text=True
        ).strip()
        return Path(out)
    except Exception:
        # Fallbacks comunes
        user = os.environ.get("USERPROFILE") or os.path.expanduser("~")
        p = Path(user) / "Documents" / "PowerShell" / "Microsoft.PowerShell_profile.ps1"
        return p

def ensure_parent(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)

def install_ps_alias_to_profile():
    prof = powershell_profile_path()
    ensure_parent(prof)
    content = ""
    if prof.exists():
        content = prof.read_text(encoding="utf-8", errors="ignore")
    if "function pasm" in content:
        print(f"[PhantASM] PowerShell profile already has 'pasm'. Path: {prof}")
        return
    with prof.open("a", encoding="utf-8") as f:
        f.write("\n# --- PhantASM alias ---\n")
        f.write(PS_ALIAS_FUNC.strip() + "\n")
    print(f"[PhantASM] Installed 'pasm' into PowerShell profile:\n  {prof}")
    print("[PhantASM] Open a NEW PowerShell window (o ejecuta: . $PROFILE) para habilitarlo en esta sesión.")

def write_ps_wrapper(wrapper_path: Path):
    wrapper_path.write_text(PS_ALIAS_FUNC.strip() + "\n", encoding="utf-8")
    print(f"[PhantASM] Wrote wrapper (dot-source para esta sesión): {wrapper_path}")
    print(f"         Actívalo ahora con:\n           . {wrapper_path}")

def run_transpile_and_execute(src: Path, steps: int, realtime: bool, print_every: int):
    out = src.with_suffix(".phi")
    print(f"[PhantASM] Transpiling {src.name} → {out.name} ...")
    subprocess.run([sys.executable, "phantasmc.py", "--in", str(src), "--out", str(out)], check=True)

    cmd = [
        sys.executable, "run_phi_program.py",
        "--program", str(out),
        "--steps", str(steps),
        "--print-every", str(print_every),
    ]
    if realtime:
        cmd.append("--realtime")
    print(f"[PhantASM] Running {out.name} ...\n")
    subprocess.run(cmd)

def main():
    ap = argparse.ArgumentParser(description="PhantASM launcher (compile+run) + PowerShell alias installer")
    ap.add_argument("--in", dest="inp", help=".pasm source file")
    ap.add_argument("--steps", type=int, default=0, help="steps (0 → loop)")
    ap.add_argument("--realtime", action="store_true", help="run realtime")
    ap.add_argument("--print-every", type=int, default=200, help="print every N steps")

    ap.add_argument("--install-ps-alias", action="store_true",
                    help="append function 'pasm' to your PowerShell profile")
    ap.add_argument("--make-ps-wrapper", action="store_true",
                    help="write pasm.ps1 wrapper in the project dir")
    args = ap.parse_args()

    # Opciones de alias/wrapper
    if args.install_ps_alias:
        install_ps_alias_to_profile()
    if args.make_ps_wrapper:
        write_ps_wrapper(Path("pasm.ps1"))

    # Compilar/Ejecutar si se proporcionó --in
    if args.inp:
        src = Path(args.inp)
        if not src.exists():
            print(f"[PhantASM] ERROR: not found: {src}")
            sys.exit(1)
        run_transpile_and_execute(src, steps=args.steps, realtime=args.realtime, print_every=args.print_every)
    elif not (args.install_ps_alias or args.make_ps_wrapper):
        print("[PhantASM] Nothing to do. Use --in <file.pasm> or alias options. -h for help.")

if __name__ == "__main__":
    main()
