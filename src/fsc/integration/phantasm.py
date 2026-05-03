from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
from pathlib import Path
from typing import Any


class PhantasmService:
    """Adapter around the local kai_hybrid_proto VM without requiring packaging changes."""

    def __init__(self, project_root: str | Path) -> None:
        self.project_root = Path(project_root)
        self.proto_root = self.project_root / "kai_hybrid_proto" / "kai_hybrid_proto"
        self.phi_asm_path = self.proto_root / "src" / "ai_core" / "phi_asm.py"
        self.compiler_path = self.proto_root / "phantasmc.py"

    def run_phi_text(self, program_text: str, *, steps: int = 200, realtime: bool = False) -> dict[str, Any]:
        phi_asm = self._load_module("fsc_phantasm_phi_asm", self.phi_asm_path)
        env = phi_asm.Env(adapters={}, real_time=realtime, halt_on_assert=True, trace_path=None)
        vm = phi_asm.PhiVM(env)
        vm.load(program_text)
        captured = io.StringIO()
        executed = 0
        error = ""
        with contextlib.redirect_stdout(captured):
            try:
                while executed < steps and vm.step():
                    executed += 1
            except Exception as exc:
                error = str(exc)
        return {
            "ok": error == "",
            "status": "completed" if error == "" else "error",
            "steps_executed": executed,
            "stdout": captured.getvalue(),
            "error": error,
            "registers": dict(env.reg),
            "kv": dict(env.kv),
            "observables": dict(env.obs),
        }

    def compile_pasm(self, pasm_text: str) -> str:
        compiler = self._load_module("fsc_phantasm_compiler", self.compiler_path)
        return str(compiler.transpile(pasm_text))

    def run_pasm_text(self, pasm_text: str, *, steps: int = 200, realtime: bool = False) -> dict[str, Any]:
        phi_text = self.compile_pasm(pasm_text)
        result = self.run_phi_text(phi_text, steps=steps, realtime=realtime)
        result["compiled_phi"] = phi_text
        return result

    def _load_module(self, name: str, path: Path):
        if not path.exists():
            raise FileNotFoundError(f"PhantASM module not found: {path}")
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load module spec for {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
