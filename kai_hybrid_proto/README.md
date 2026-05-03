# **PhantASM / Kai Hybrid Proto**

> **PhantASM** (ΦASM) is an experimental assembler and execution framework for *flow-based hybrid computing*, designed within the **Kai Hybrid Proto** environment.  
> It explores a new computational paradigm where *quantum-inspired flow states* are used to synchronize and evolve distributed processes across heterogeneous hardware layers.

---

## 🧠 **Project Overview**

PhantASM bridges the gap between **classical flow computation** and **quantum field dynamics**, modeling how information propagates as energy and latency.  
It’s part of a larger research effort to simulate *flow-mediated coupling* between logical or physical qubits.

### Core Components

| Module | Description |
|--------|-------------|
| `phi_asm.py` | Core interpreter (ΦASM Virtual Machine). |
| `phantasmc.py` | Compiler from PhantASM Assembly (`.pasm`) to executable ΦASM (`.phi`). |
| `run_phi_program.py` | Execution environment for ΦASM programs, exposing observables (LAT, SNR, ENE, etc.). |
| `phantasm_run.py` | Launcher / command-line runner with PowerShell integration. |
| `programs/` | Example agents and system tests (self-checks, hybrid flow models). |

---

## ⚙️ **Architecture Overview**

```text
PASM (.pasm source)
     ↓
PhantASM Compiler (phantasmc.py)
     ↓
ΦASM Bytecode (.phi)
     ↓
ΦVM (run_phi_program.py)
     ↓
Observables: LAT, SNR, TS, ENE[0–3], KV-state
```

### Design Principles
- **Flow-based computation:** state evolves continuously over time.  
- **Quantum-inspired coupling:** energy and latency act as dynamic linking parameters.  
- **Hybrid extensibility:** compatible with real sensors (BLE, IoT) or virtual agents.  
- **Minimalism:** transparent execution, measurable state, no hidden abstractions.

---

## 🧩 **Installation**

### Requirements
- Python ≥ 3.10  
- PowerShell (Windows) or Bash (Linux/Mac)  
- Optional: `numpy`, `rich` for enhanced visualization  

### Setup (PowerShell example)
```powershell
python phantasm_run.py --install-ps-alias
# or temporary session alias
python phantasm_run.py --make-ps-wrapper
. .\pasm.ps1
```

---

## ▶️ **Running Programs**

### Standard execution
```powershell
pasm programs\agent_base.pasm -Realtime -Steps 2000
```

### Inline execution (temporary source)
```powershell
pasmx -Expr @'
LOAD r0, 96.79
EW   r4, r0, 0.2
MAP  r1, r0, 40, 160, 0.1, 1.0
ASSERT_IN r1, 0.1, 1.0
PRINT "LAT=", r0, " EW=", r4, " AMP=", r1
'@ -Realtime
```

### Logging
```powershell
pasm programs\agent_base.pasm -Steps 2000 -Realtime |
  Tee-Object -FilePath outputs\agent_base_run.log
```

---

## 🧮 **PhantASM Assembly Language (PASM)**

| Instruction | Description | Example |
|-------------|-------------|---------|
| `LOAD` | Assigns a value to a register | `LOAD r0, 3.14` |
| `EW` | Exponential weighting / smoothing | `EW r4, r0, 0.2` |
| `MAP` | Maps a value between input/output ranges | `MAP r1, r0, 40,160, 0.1,1.0` |
| `ASSERT_IN` | Ensures a register value stays in range | `ASSERT_IN r1, 0.1, 1.0` |
| `PRINT` | Outputs data to console | `PRINT "VAL=", r1` |

**Special Features**
- Real-time observables (`LAT`, `SNR`, `TS`, `ENE#`) are automatically updated.
- The key-value (`KV`) store provides shared memory between runs.
- Assertions can be used as synchronization points for agent self-checks.

---

## 🧠 **Key Concepts**

### Flow Computation
PhantASM models computation as **flow of values** rather than discrete logic steps.  
Registers hold continuous states that can be modulated, weighted, or mapped across time.

### Hybrid Field Agents
A ΦASM program can represent a reactive *agent* within a distributed field.  
Multiple agents may synchronize through shared *latency* (`LAT`) and *energy wave* (`EW`) dynamics.

---

## 📂 **Included Examples**

| Program | Purpose |
|----------|----------|
| `math_selfcheck.phi` | Basic arithmetic validation. |
| `flow_time_selfcheck.phi` | Real-time flow and timing accuracy. |
| `kv_buf_selfcheck.phi` | Validates key-value buffering and anchors. |
| `ble_rtt_gate_selfcheck.phi` | Measures latency between BLE devices. |
| `agent_base.pasm` | Foundational adaptive agent loop. |
| `agent_hybrid.pasm` | Extended hybrid agent model (flow-learning prototype). |

---

## 🔬 **Research Context**

PhantASM is part of the ongoing **Quantum Flux Computing (QΦC)** initiative,  
exploring *flow-mediated coupling between qubits* and potential hybrid classical–quantum bridges.

> **Reference Paper:**  
> *Quantum Flux Computing (QΦC): Flow-Mediated Coupling Between Qubits* (2025)  
> by F. Camacho et al.  
> — internal draft available in `/docs/`.

---

## 🤝 **Contributing**

### Workflow
1. Fork the repository.  
2. Create a feature branch: `feature/docs` or `fix/vm_step`.  
3. Commit changes with clear messages.  
4. Open a Pull Request with a short technical summary.

### Code Style
- Python: PEP8 + NumPy-style docstrings  
- PASM: comments start with `;`  
- All commits and comments in English  

### Collaboration Guidelines
- Avoid changing core opcode semantics without discussion.  
- Use self-contained test `.pasm` files for new features.  
- Prefer clear and documented macros over raw inline expressions.

---

## 📜 **License**

Currently distributed under the **MIT License** (provisional).  
See `/LICENSE` for details once finalized.

---

## 📚 **References**

- Camacho, F. (2025). *Quantum Flux Computing (QΦC) – Flow-Mediated Coupling Between Qubits*.  
- Nielsen & Chuang (2010). *Quantum Computation and Quantum Information*.  
- Gerstner, W., & Kistler, W. (2002). *Spiking Neuron Models: Single Neurons, Populations, Plasticity*.  
- Papers and notes on hybrid computation, flow theory, and field simulation.
