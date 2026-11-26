# HetQ: Heterogeneous Quantum Compiler & Multi-Chip Resource Simulator

**HetQ** (`hetq`) is an open-source quantum compiler, fault-tolerant resource estimator, and interactive web visualizer for **OpenQASM 2.0 and 3.0** circuits.

Instead of forcing every logical qubit onto a single uniform 2D Surface Code grid, `hetq` analyzes each qubit's gate activity and idle windows in the circuit DAG and maps it across a **heterogeneous quantum memory and compute hierarchy of 8 `HardwareTier` values (5 or 6 of which are allocated on `RSA-2048`)**. It also benchmarks any quantum circuit side-by-side across **6 fault-tolerant quantum processor architectures**.

---

## Quick Start (Zero-Setup Windows & macOS Executables + Studio Web UI)

### Option A — Portable Native Executables (`dist/`)
Self-bootstrapping single-file executables are pre-built in [`dist/`](dist/) for both **Windows** and **macOS** (Apple Silicon `arm64` + Intel `x86_64` Universal Binary). On first launch, the executable automatically extracts the embedded `hetq` compiler and Web UI, provisions a Python 3.12 runtime if needed, installs all required dependencies (`qiskit`, `rustworkx`, `numpy`, `scipy`, `networkx`, `matplotlib`, `pyyaml`), and opens **HetQ Compiler Studio** in your browser:

- **Windows (`x86_64`)**: Double-click or run [`dist/HetQ-Windows.exe`](dist/HetQ-Windows.exe)
  ```powershell
  .\dist\HetQ-Windows.exe                          # Auto-installs deps & launches HetQ Compiler Studio Web UI
  .\dist\HetQ-Windows.exe compile examples\rsa_2048.qasm
  .\dist\HetQ-Windows.exe doctor
  ```
- **macOS (`arm64` + `x86_64` Universal Binary)**: Unzip [`dist/HetQ-Mac-Universal.zip`](dist/HetQ-Mac-Universal.zip) and double-click `HetQ Studio.app` or `HetQ-Mac.command` (or run `./dist/HetQ-Mac` in Terminal):
  ```bash
  ./dist/HetQ-Mac                                  # Auto-installs deps & launches HetQ Compiler Studio Web UI
  ./dist/HetQ-Mac compile examples/rsa_2048.qasm
  ./dist/HetQ-Mac doctor
  ```
- **Portable Single-File Python Web UI Launcher (Any OS)**:
  ```bash
  python hetq_studio_launcher.py
  ```
  (To rebuild all executables from source at any time, run `python scripts/build_executables.py`.)

### Option B — Standard Python Package Install

```bash
git clone https://github.com/nimesh08/hetq-compiler.git
cd hetq-compiler
pip install -e .
```

### Launch HetQ Compiler Studio (`hetq studio` / `hetq ui`)

```bash
python -m hetq.cli studio --port 8080
```

Then open **`http://127.0.0.1:8080`** in your browser.
From **HetQ Compiler Studio** you can:
- Browse and load all **136 benchmark circuits** (`RSA-2048`, `FeMoco-152`, `Fermi-Hubbard-200`, `AQFT-1000`, plus all 132 `QASMBench` Small/Medium/Large `.qasm` files) or synthesize custom parametric circuits (`QFT`, `GHZ`, `Grover`, `Cuccaro Adder`, `Ising`, `QAOA`).
- Edit OpenQASM 2.0/3.0 code live with **Split A/B Diff Mode** (`Circuit A` vs `Circuit B` or `Config A` vs `Config B`), inspect all **4 compiler passes (`P1–P4`)**, view scheduled circuit wires and QEC code geometry, and run live `A0–A4` component ablations and multi-core/clock-ratio sweeps.
- Compare physical qubits, code distance, wall-clock runtime, space-time volume, and 4-mode logical fidelity across **6 quantum chip architectures**.

---

## What Goes In & What You Get Out

```mermaid
flowchart LR
    subgraph Input["1. Input"]
        A["OpenQASM 2.0 / 3.0 File<br/>(e.g. examples/rsa_2048.qasm)"]
        B["Target Error Budget<br/>(default: 0.01)"]
        C["Hardware Baseline & Noise Mode"]
    end

    subgraph Compiler["2. HetQ 4-Pass Compiler"]
        P1["Pass 1: CircuitPartitioner (capacity-capped activity ranking)"]
        P2["Pass 2: Adaptive QEC Solver"]
        P3["Pass 3: LookaheadEntanglementScheduler (in-memory qLDPC + token-bucket Bell pre-fetch)"]
        P4["Pass 4: Cross-Tier Pauli Frame Tracker"]
        P1 --> P2 --> P3 --> P4
    end

    subgraph Output["3. Output (JSON / CLI / Web UI)"]
        O1["Physical Qubits per Tier & Code Distance d"]
        O2["Wall-Clock Runtime & Space-Time Volume"]
        O3["4-Mode Survival Fidelity Breakdown"]
        O4["Side-by-Side 6-Chip Architecture Comparison"]
    end

    Input --> Compiler --> Output
```

### Input

1. **Circuit File (`.qasm`)**: Any valid OpenQASM 2.0 or 3.0 file (`qreg`, `cx`, `cz`, `h`, `s`, `t`, `tdg`, `ccx`, `rz`, `rx`, `ry`, `u3`, custom gates, and measurements).
2. **Hardware Architecture (`--baseline`)**: Choose which chip architecture to target (default: `active_heterogeneous_hetq`):
   - `active_heterogeneous_hetq`: Multi-tier heterogeneous architecture (8-core Superconducting Surface Code ALU + Cuccaro/Gidney Adder ASIC + 4 Cultivated Magic-State Factory Units (`4 x 6 = 24 LQ`, `17,304` physical qubits at `d = 19`, coupling 12 early-stage color-code cultivation slots per unit at `p_accept = 0.6158`, `26` effective cycles/slot with 2 grafted surface-code stabilization output streams at `4.0` cycles/unit = `1.00` cycle / `1.10 us` across 4 units = `909,091 |T>/s`) + Rectangular `(3, 19)` Biased-Noise Spin L1 Cache + Active Gross `[[144, 12, 12]]` qLDPC L2 RAM with `11` usable data LQ + `1` intra-module synthesis pivot LQ per module).
   - `passive_hierarchical_qldpc`: Surface Code ALU + uncompressed 2D `STQM` + passive Gross `[[144, 12, 12]]` qLDPC `RAQM` (requires decompressing qubits back to the Surface Code ALU via synchronous cross-code surgery for every gate).
   - `monolithic_surface`: All logical qubits and magic-state factories on a uniform 2D Rotated Surface Code grid (`d = 23` global footprint or `d = 19` equal-distance baseline).
   - `homogeneous_multi_chip_dqc`: Modular Surface Code chiplets linked via an 8-channel WDM `1550 nm` optical crossbar switch (`100 kHz` projected entangled-pair rate; swept from `1 kHz` to `1 MHz` in the Fig. 5 phase diagram).
   - `monolithic_trapped_ion`: All-to-all shuttled `$^{171}\text{Yb}^+$` QCCD trapped-ion architecture.
   - `monolithic_neutral_atom`: Zonated `$^{87}\text{Rb}$` neutral-atom optical tweezer array.
3. **Noise & QEC Mode (`--noise-mode`)**:
   - `adaptive_heterogeneous_qec` *(default)*: Per-window adaptive QEC across Surface, Rectangular Spin, and Gross qLDPC codes.
   - `fixed_uniform_qec`: Fixed uniform CSS QEC across all logical qubits.
   - `physical_noise_no_qec`: Raw unencoded physical qubits under $T_1/T_2$ decoherence and gate depolarizing noise.
   - `noiseless`: Ideal reference execution ($\mathcal{F} = 1.0$).
4. **Target Error Budget (`--target-error`)**: Maximum allowed total logical failure probability across the entire circuit (default: `0.01`, meaning $\ge 99\%$ logical survival fidelity).

### Output

When you compile a circuit via the CLI or Web UI, `hetq` returns:

| Output Metric | Description | Example (`RSA-2048` on `HetQ`) |
| :--- | :--- | :--- |
| **`num_logical_qubits`** | Total algorithmic logical qubits parsed from the `.qasm` circuit | `1,399` |
| **`surface_code_distance`** | Required odd code distance $d$ on the hot superconducting ALU tier | `d = 19` |
| **`total_physical_qubits`** | Total physical data + syndrome + factory + adapter + memory qubits | `84,983` |
| **`monolithic_surface_equivalent_qubits`** | Physical qubits required on a uniform monolithic Surface Code chip (`d = 23` / equal `d = 19`) | `1,504,111` (`1,025,983` at `d = 19`) |
| **`overall_qubit_compression_ratio`** | Physical qubit reduction factor vs. monolithic Surface Code (`d = 23` / equal `d = 19`) | `17.70x` (`12.07x` at `d = 19`) |
| **`l1_spin_cache_qubits_saved`** | Physical modes saved by contracting `145` medium-idle patches to `(3, 19)` spin strips (`8,555` vs `104,545`) | `95,990` (`12.22x` L1 contraction) |
| **`in_memory_pim_offloaded_gates`** | Two-qubit Clifford gates executed directly inside Gross qLDPC RAM via shift automorphisms (`2` cycles) and single-pivot intra-module CNOTs (`12` cycles) | `84.76%` of the two-qubit Clifford gates on `RSA-2048` (`4,905,992,260` of `5,788,017,679`; `80.14%` or `3,931,814,954` cyclic shift automorphisms and `19.86%` or `974,177,306` single-pivot CNOTs) |
| **`async_bell_prefetch_hit_rate`** | Cross-tier transfers served from the discrete-event FIFO circular Bell buffer (`2.20 us` teleportation on hit vs `3,800 us` synchronous surgery, `2 d_max T_RAM`) | `54.17%` on `RSA-2048` (`114,093,562` of `210,632,934` transfers; `100.0%` on `AQFT-1000`; `2.20 us` on hit, `75.57 us` mean effective transfer latency = `50.28x` effective transfer speedup; DAG lookahead horizon `H = 64`, physical shadow adapter storage capacity `B_phys = S_slots = 12`, classical issue queue capacity `B_queue = 128`) |
| **`total_wall_clock_seconds`** | End-to-end fault-tolerant execution time | `44,730.93 s` (`12.43 hours` / `0.5177 days` on 8-core pipeline; `2.9517 days` / `70.84 hours` on single ALU) |
| **`estimated_survival_fidelity`** | Logical survival score from the analytical noise model ($1 - P_{\text{logical}}$) | `0.997184` (`0.99718419` Adaptive, `0.987315` Fixed Uniform, `0.000000` / `1.39e-11` Raw No-QEC, `1.000000` Noiseless) |
| **`chip_comparisons`** | Full breakdown across all 6 quantum chip architectures | 6-row comparison table |

---

## Where Are the Benchmark Circuits (Including `RSA-2048`)?

`.qasm` files for all **136 benchmark workloads** (the 4 utility-scale FTQC workloads plus the 132 circuits from the PNNL `QASMBench` suite) are included in this repository. During the benchmark run, the four utility-scale workloads execute at full published literature scale (`RSA-2048`: `4,388,186` macro and transfer epochs across `7,208` structural gates per epoch = `31,630,044,712` total gates, including `5,788,017,679` Clifford 2Q gates, `26,000,002,050` discrete `T`-equivalents = `6.50e9` Toffolis, `52,658,236` explicit Toffoli adder macro-gates, and `210,632,934` cross-tier RAM transfers across `48` lookups per epoch; `FeMoco-152`: `2,650,000` epochs = `2.12e10` `T`-gates / `5.30e9` Toffolis; `Fermi-Hubbard-200`: `16,129` epochs = `1.00e8` `T`-gates / `2.50e7` Toffolis; `AQFT-1000`: `1` epoch = `2.45e6` `T`-gates), and all 132 `QASMBench` circuits are loaded completely from disk with zero line-truncation sampling (`0` synthetic fallbacks):

### 1. Utility-Scale FTQC Workloads (`examples/` and `benchmarks/utility_scale_ftqc/`)

| Workload | Logical Qubits | File Location in Repo | Description |
| :--- | :---: | :--- | :--- |
| **`RSA-2048`** | `1,399` | [`examples/rsa_2048.qasm`](examples/rsa_2048.qasm)<br/>[`benchmarks/utility_scale_ftqc/rsa_2048.qasm`](benchmarks/utility_scale_ftqc/rsa_2048.qasm) | 2048-bit Shor windowed modular exponentiation at full literature scale (`4,388,186` epochs, `2.60e10` `T`-equivalents = `6.50e9` Toffolis, `5.79e9` two-qubit Clifford gates) with ripple-carry Cuccaro/Gidney adder stages and qLDPC lookup windows |
| **`FeMoco-152`** | `152` | [`examples/femoco_152.qasm`](examples/femoco_152.qasm)<br/>[`benchmarks/utility_scale_ftqc/femoco_152.qasm`](benchmarks/utility_scale_ftqc/femoco_152.qasm) | Reiher/Lee active-space FeMo-cofactor nitrogenase catalytic simulation via qubitized quantum phase estimation (`2,650,000` epochs, `2.12e10` `T`-gates = `5.30e9` Toffolis) |
| **`Fermi-Hubbard-200`** | `200` | [`examples/fermi_hubbard_200.qasm`](examples/fermi_hubbard_200.qasm)<br/>[`benchmarks/utility_scale_ftqc/fermi_hubbard_200.qasm`](benchmarks/utility_scale_ftqc/fermi_hubbard_200.qasm) | $10 \times 10$ spinful 2D Fermi-Hubbard lattice simulation with Hopping, Coulomb interaction, and boundary swap stages (`16,129` epochs, `1.00e8` `T`-gates = `2.50e7` Toffolis) |
| **`AQFT-1000`** | `1,000` | [`examples/aqft_1000.qasm`](examples/aqft_1000.qasm)<br/>[`benchmarks/utility_scale_ftqc/aqft_1000.qasm`](benchmarks/utility_scale_ftqc/aqft_1000.qasm) | 1,000-qubit Approximate Quantum Fourier Transform banded at $k_{\max} = 22$ ($\epsilon = 10^{-6}$) |

### 2. Quick Demo Circuits (`examples/demo_circuits/`)

- [`examples/demo_circuits/ghz_8.qasm`](examples/demo_circuits/ghz_8.qasm): 8-qubit GHZ state preparation
- [`examples/demo_circuits/qft_10.qasm`](examples/demo_circuits/qft_10.qasm): 10-qubit Quantum Fourier Transform
- [`examples/demo_circuits/grover_6.qasm`](examples/demo_circuits/grover_6.qasm): 6-qubit Grover search oracle and diffusion operator
- [`examples/demo_circuits/adder_12.qasm`](examples/demo_circuits/adder_12.qasm): 12-qubit reversible ripple-carry adder

### 3. Full 132-Circuit QASMBench Suite (`benchmarks/qasmbench_data/`)

The circuits are stored under [`small/`](benchmarks/qasmbench_data/small/), [`medium/`](benchmarks/qasmbench_data/medium/), and [`large/`](benchmarks/qasmbench_data/large/). The 132 loaded circuits span `2` to `10,000` logical qubits and are categorized in `results/benchmark_summary.csv` as 40 small + 23 medium + 64 large + 5 NISQ QEC subroutines = 132 (all 132 parsed completely from disk into full `DAGCircuit` instances with zero line-truncation sampling):

- **Small** (40 circuits, 2 to 10 qubits): `deutsch_n2`, `ipea_n2`, `iswap_n2`, `fredkin_n3`, `linearsolver_n3`, `toffoli_n3`, `wstate_n3`, `adder_n4`, `hs4_n4`, `qft_n4`, `variational_n4`, `vqe_uccsd_n4`, `lpn_n5`, `pea_n5`, `shor_n5`, `qaoa_n6`, `simon_n6`, `qpe_n9`, `adder_n10`, `ising_n10`, etc.
- **Medium** (23 circuits, 11 to 27 qubits): `sat_n11`, `cc_n12`, `multiply_n13`, `bv_n14`, `multiplier_n15`, `qf21_n15`, `dnn_n16`, `qft_n18`, `qram_n20`, `knn_n25`, `swap_test_n25`, `ising_n26`, `wstate_n27`, etc.
- **Large** (64 circuits, 28 to 10,000 qubits): `adder_n28`, `dnn_n51`, `adder_n64`, `cc_n64`, `ghz_state_n255`, `cat_n260`, `bv_n280`, `qft_n320`, `swap_test_n361`, `wstate_n380`, `qugan_n395`, `multiplier_n400`, `ising_n420`, `adder_n433`, `random_QAOA_angles_k3_N1000_p1`, `random_QAOA_angles_k3_N10000_p1`, etc.
- **NISQ QEC subroutines** (5 circuits, structurally identified by bipartite ancilla-stabilizer parity-check topology and evaluated unencoded): `qec_sm_n5`, `qec_en_n5`, `error_correctiond3_n5`, `seca_n11`, `qec9xz_n17`.

---

## Using the Interactive Web App (`hetq ui`)

Run the following command to launch the local web server:

```bash
python -m hetq.cli ui --port 8080
```

### What You Can Do in the Web UI

1. **Select a Built-In Circuit**: Use the top-right dropdown (`Circuit Workload`) to switch between `RSA-2048`, `FeMoco-152`, `Fermi-Hubbard-200`, `AQFT-1000`, `Adder-12`, `QFT-10`, `GHZ-8`, and `Grover-6`.
2. **Upload Any `.qasm` File**: Click **"Upload `.qasm` File"** and pick any file from `examples/` (such as `examples/rsa_2048.qasm`) or `benchmarks/qasmbench_data/`. The backend Python compiler runs all 4 passes on your file and updates the entire dashboard in real time.
3. **Live OpenQASM Code Editor**: Click **"Paste / Edit QASM"** to open the interactive code drawer, edit OpenQASM instructions, and click **"Compile & Compare Across 6 Chips"**.
4. **Inspect the 5 Interactive Views**:
   - **6-Chip Architecture Comparison Table**: Compares `HetQ` against Passive Hierarchical qLDPC, Monolithic Surface Code, Multi-Chip Optical DQC, Trapped-Ion QCCD, and Neutral-Atom arrays.
   - **Topological `DAGCircuit` Layer Schedule**: Color-coded by hardware tier (`Superconducting CPU`, `Adder ASIC`, `Rectangular Spin L1 Cache`, `Gross qLDPC RAM PIM`).
   - **Physical QEC Lattice Inspector**: Click any tier tab (`Superconducting CPU`, `Adder ASIC`, `24-LQ Magic Factory`, `Rectangular Spin L1 Cache`, `Gross [[144,12,12]] RAM`, `Deep Spin Cold Storage`) or click a logical qubit row to view its physical data and syndrome qubit layout.
   - **Cross-Modality Bus & Async Pre-Fetch Gantt Timeline**: Interactive timeline rendered directly from the compiled `flow_schedule` showing background Bell-pair generation overlapping compute layers across all 6 hardware lanes (`Superconducting CPU`, `Adder ASIC`, `Cultivated Magic State Factory`, `Compressed Spin L1 Cache`, `Gross qLDPC RAM (PIM)`, and `Async Cross-Code Bell Bus`).
   - **4-Mode Fidelity & Pauli Frame Table**: Displays the $\mathbb{F}_2^{2n}$ $(x_i, z_i)$ Pauli frame bits and survival fidelity for each logical qubit.

---

## Command-Line Interface (CLI) Usage

### 1. Compile a Single `.qasm` File (`hetq compile`)

Compile [`examples/rsa_2048.qasm`](examples/rsa_2048.qasm) and print the full hardware resource breakdown and 4-mode fidelity report:

```bash
python -m hetq.cli compile \
  examples/rsa_2048.qasm \
  --baseline active_heterogeneous_hetq \
  --noise-mode adaptive_heterogeneous_qec \
  --output results/rsa_2048_compiled.json
```

Example output summary:

```json
{
  "circuit_name": "RSA-2048",
  "num_logical_qubits": 1399,
  "baseline": "active_heterogeneous_hetq",
  "code_distance": 19,
  "total_physical_qubits": 84983,
  "monolithic_d23_physical_qubits": 1504111,
  "monolithic_equal_d19_physical_qubits": 1025983,
  "passive_hierarchical_physical_qubits": 184149,
  "l1_spin_cache_physical_qubits": 8555,
  "gross_ram_physical_qubits": 32256,
  "magic_factory_physical_qubits": 17304,
  "adapter_physical_qubits": 9564,
  "wall_clock_seconds": 44730.93,
  "literature_toffoli_equivalent_gates": 6500000000,
  "literature_single_alu_days": 2.9517,
  "literature_multicore_days": 0.5177,
  "selected_fidelity": 0.997184
}
```

### 2. Simulate & Compare Hardware Baselines (`hetq simulate`)

Run [`examples/femoco_152.qasm`](examples/femoco_152.qasm) on a specific baseline (e.g., `monolithic_surface` or `passive_hierarchical_qldpc`):

```bash
python -m hetq.cli simulate \
  examples/femoco_152.qasm \
  --baseline monolithic_surface \
  --noise-mode fixed_uniform_qec
```

### 3. Export a Standalone HTML Dashboard (`hetq visualize`)

Generate a self-contained single-file HTML5 dashboard (`results/quantum_state_visualizer.html`) that works offline in any browser:

```bash
python -m hetq.cli visualize \
  --qasm-file examples/rsa_2048.qasm \
  --output results/quantum_state_visualizer.html
```

### 4. Run the Full 136-Circuit Parallel Benchmark Suite (`hetq benchmark`)

Execute all 132 `QASMBench` circuits + 4 utility-scale FTQC workloads across all 6 hardware baselines and 4 noise modes (`3,264` closed-form compilation + resource-model evaluations) using multi-core multiprocessing:

```bash
python -m hetq.cli benchmark \
  --qasmbench-dir benchmarks/qasmbench_data \
  --output-dir results \
  --workers auto \
  --export-report \
  --generate-figures
```

---

## Summary of Benchmark Results (Utility-Scale FTQC Workloads)

`HetQ` executes and reports **unified full-scale wall-clock timing** across all utility-scale FTQC workloads (`wall_clock_seconds == literature_multicore_seconds` across all 3,264 benchmark configurations):
1. **8-Core Pipelined Surface-Code CPU (`wall_clock_seconds` / `literature_multicore_seconds`)**: Direct full-scale compilation and critical-path execution time at the published non-Clifford gate volumes (`4,388,186` epochs = $2.60 \times 10^{10}$ $T$-equivalents / $6.50 \times 10^9$ Toffolis = **`44,730.93 s` (`12.43 hr` / `0.5177 days`)** for `RSA-2048`; `2,650,000` epochs = $2.12 \times 10^{10}$ $T$-gates / $5.30 \times 10^9$ Toffolis = **`27,303.93 s` (`7.58 hr` / `0.3160 days`)** for `FeMoco-152`; `16,129` epochs = $1.00 \times 10^8$ $T$-gates / $2.50 \times 10^7$ Toffolis = **`424.62 s` (`0.12 hr` / `0.0049 days`)** for `Fermi-Hubbard-200`; `1` epoch = $2.45 \times 10^6$ $T$-gates = **`10.87 s`** for `AQFT-1000`).
2. **Single-ALU Serial Right-Time (`literature_single_alu_seconds`)**: Serial single-ALU execution time normalized to Gidney (2025, `arXiv:2505.15917`) and Q-CTRL (`arXiv:2604.06319`) single-core assumptions (**`2.9517 days` (`70.84 hr`)** for `RSA-2048`, **`1.9739 days` (`47.37 hr`)** for `FeMoco-152`).

| Workload | Logical Qubits | Monolithic Surface Qubits | Passive Hierarchical qLDPC Qubits | **HetQ Physical Qubits** | **Qubit Reduction (vs. Monolithic)** | Monolithic Runtime (8-Core / Single-ALU) | Passive qLDPC Runtime (8-Core / Single-ALU) | **HetQ Runtime (8-Core / Single-ALU)** | **STV Reduction (vs. Monolithic)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RSA-2048`** | `1,399` | `1,504,111` (`d=23`)<br/>`1,025,983` (`d=19`) | `184,149` (`d=19`) | **`84,983` (`d=19`)** | **`17.70x`** (`12.07x` at `d=19`, `2.17x` vs. Passive) | `138,995.00 s` (`38.61 hr` / `1.61 d`)<br/>`3.81 d` (Single-ALU) | `149,973.86 s` (`41.66 hr` / `1.74 d`)<br/>`8.95 d` (Single-ALU) | **`44,730.93 s` (`12.43 hr` / `0.52 d`)**<br/>**`2.95 days` (`70.84 hr`, Single-ALU)** | **`55.00x`** (`7.26x` vs. Passive; `3.11x` 8-Core speedup vs. Monolithic) |
| **`FeMoco-152`** | `152` | `126,896` (`d=19`) | `51,683` (`d=17`) | **`36,245` (`d=17`)** | **`3.50x`** (`1.43x` vs. Passive) | `54,000.00 s` (`15.00 hr` / `0.625 d`)<br/>`2.56 d` (Single-ALU) | `72,243.82 s` (`20.07 hr` / `0.836 d`)<br/>`4.54 d` (Single-ALU) | **`27,303.93 s` (`7.58 hr` / `0.316 d`)**<br/>**`1.97 days` (`47.37 hr`, Single-ALU)** | **`6.93x`** (`3.77x` vs. Passive) |
| **`Fermi-Hubbard-200`** | `200` | `118,862` (`d=17`) | `27,682` (`d=15`) | **`23,466` (`d=17`)** | **`5.07x`** (`1.18x` vs. Passive) | `467.50 s` (`0.13 hr`)<br/>`0.011 d` (Single-ALU) | `2,121.29 s` (`0.59 hr`)<br/>`0.117 d` (Single-ALU) | **`424.62 s` (`0.12 hr`)**<br/>**`0.019 d` (Single-ALU)** | **`5.58x`** (`5.89x` vs. Passive) |
| **`AQFT-1000`** | `1,000` | `725,326` (`d=19`) | `51,473` (`d=15`) | **`41,872` (`d=15`)** | **`17.32x`** (`1.23x` vs. Passive) | `19.42 s`<br/>`0.0003 d` (Single-ALU) | `40.05 s`<br/>`0.0022 d` (Single-ALU) | **`10.87 s`**<br/>**`0.0003 d` (Single-ALU)** | **`30.96x`** (`4.53x` vs. Passive) |

Across the full 136-circuit evaluation suite (`4` utility-scale FTQC workloads + `132` PNNL `QASMBench` circuits = `3,264` total evaluations across `6` hardware baselines and `4` noise modes), `HetQ` reduces the suite-total physical qubit count in Adaptive Heterogeneous QEC mode by **`10.72x`** (`15,683,182 Q` on Google Willow monolithic surface code to `1,463,076 Q` on `HetQ`, vs `2,251,346 Q` on Q-NEXUS, `12,881,744 Q` on memQ DQC, `13,384,326 Q` on Quantinuum H2, and `10,964,646 Q` on QuEra; `1,276,510 Q` vs `13,207,987 Q` or `10.35x` over the 132 `QASMBench` circuits alone). Suite-wide, `HetQ` completes all 136 workloads in **`20.38 hours` (`73,353.97 s`)** (`14.73 minutes` = `883.62 s` across the 132 `QASMBench` circuits plus `20.13 hours` = `72,470.35 s` across the 4 real-world applications), compared to `63.81 hours` on Q-NEXUS, `53.96 hours` on Google Willow, `48.05 hours` on memQ DQC, `363.4 days` on Quantinuum H2, and `222.8 days` on QuEra, while maintaining a suite-wide mean survival fidelity of **`0.998954`** in Adaptive Heterogeneous QEC mode (`0.997557` Fixed Uniform QEC, `0.596776` Raw Physical Noise without QEC, `1.000000` Noiseless).

### External Published `RSA-2048` Literature Comparison (Normalized to $6.50 \times 10^9$ Toffolis)

| Architecture / Published Reference | Logical Qubits | Physical Qubits | Wall-Clock Runtime | Qubit Ratio vs. `HetQ` | Time Ratio vs. `HetQ` (Single-ALU `2.95 d`) | Time Ratio vs. `HetQ` (8-Core `0.52 d`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HetQ`** | **`1,399`** | **`84,983`** | **`2.95 days` (`70.84 hr`, Single-ALU)<br/>`0.52 days` (`12.43 hr` = `44,730.93 s`, 8-Core)** | **`1.00x (Ref)`** | **`1.00x (Ref)`** | **`1.00x (Ref)`** |
| **Google Quantum AI** (Gidney 2025, `arXiv:2505.15917`) | `1,399` | `<1,000,000` (`897,864`) | `<7 days` (`4.96 days`) | `11.77x` (`10.57x`) | `2.37x` (`1.68x`) | `13.52x` (`9.58x`) |
| **Gidney & Ekerå 2019** (`Quantum 5, 433`) | `6,189` | `20,000,000` | `0.33 days` (`8.0 hr`) | `235.34x` | `0.11x` | `0.64x` |
| **Q-CTRL Q-NEXUS B3** (`arXiv:2604.06319`, Single-ALU) | `1,399` | `190,000` | `9.2 days` | `2.24x` | `3.12x` | `17.77x` |
| **Q-CTRL Q-NEXUS B6** (`arXiv:2604.06319`, Dual-ALU) | `1,399` | `250,000` | `4.9 days` | `2.94x` | `1.66x` | `9.46x` |
| **Oratomic, Time-Efficient** (`arXiv:2603.28627`) | `~1,399` | `~102,000` | `97 days` | `1.20x` | `32.86x` | `187.36x` |
| **Oratomic, Space-Efficient** (`arXiv:2603.28627`) | `~1,399` | `11,000–14,000` | `~9,700 days` (`26.6 yr`) | `0.15x` | `3,286.29x` | `18,736.03x` |
| **Alice & Bob, Headline** (`IACR ePrint 2026`, Cat Qubits) | `~1,399` | `22,593` (cat modes) | `3.14 days` | `0.27x` | `1.06x` | `6.07x` |
| **Alice & Bob, Fast** (`IACR ePrint 2026`, Cat Qubits) | `~2,050` | `610,530` (cat modes) | `0.052 days` (`1.25 hr`) | `7.18x` | `0.02x` | `0.10x` |
| **Gouzien & Sangouard 2021** (`arXiv:2103.06159`, Microwave-Memory) | `6,189` | `13,436` (proc. only) | `177 days` | `0.16x` | `59.97x` | `341.88x` |
| **Iceberg Quantum Pinnacle** (`arXiv:2602.11457`, qLDPC) | `~1,399` | `<100,000` | `~30 days` | `1.18x` | `10.16x` | `57.95x` |

### Explicitly Unrolled Qiskit `DAGCircuit` Sweep (`1x` to `64x` = `461,312` `DAGOpNode`s) & Macro-Multiplier Convergence ($M = 4,388,186$ Epochs = $6.50 \times 10^9$ Toffolis)

To verify that `HetQ`'s `84,983`-qubit footprint (`d=19`), strictly monotonic logical error accumulation, and linear time scaling are exact properties of all 4 compiler passes (`compile_dag`) rather than artifacts of template folding, [`scripts/run_dual_mode_benchmarks.py`](scripts/run_dual_mode_benchmarks.py) (cached in [`results/unrolled_and_scaling_verification.json`](results/unrolled_and_scaling_verification.json)) executes both (a) an explicitly unrolled Qiskit `DAGCircuit` sweep up to `64x` (`461,312` individual Qiskit `DAGOpNode`s evaluated at the full `4,388,186`-epoch scale) and (b) a macro-multiplier sweep up to $M = 4,388,186$ epochs ($2.60 \times 10^{10}$ $T$-equivalents = $6.50 \times 10^9$ Toffolis):

| Verification Mode | Scale / Multiplier | Explicit `DAGOpNode`s | Total $T$-Equivalents | Physical Qubits (`d`) | Survival Fidelity | Unified 8-Core Runtime | Lit. Single-ALU Right-Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Explicitly Unrolled Qiskit `DAGCircuit`** | `1x` (`4,388,186` eff. epochs) | `7,208` | $2.600 \times 10^{10}$ | **`84,983` (`d=19`)** | `0.997184` | `44,730.93 s` (`12.43 hr` = `0.5177 d`) | `2.9517 d` |
| **Explicitly Unrolled Qiskit `DAGCircuit`** | `8x` (`4,388,184` eff. epochs) | `57,664` | $2.600 \times 10^{10}$ | **`84,983` (`d=19`)** | `0.995853` | `44,730.93 s` (`12.43 hr` = `0.5177 d`) | `2.9517 d` |
| **Explicitly Unrolled Qiskit `DAGCircuit`** | `32x` (`4,388,192` eff. epochs) | `230,656` | $2.600 \times 10^{10}$ | **`84,983` (`d=19`)** | `0.996357` | `44,730.93 s` (`12.43 hr` = `0.5177 d`) | `2.9517 d` |
| **Explicitly Unrolled Qiskit `DAGCircuit`** | `64x` (`4,388,160` eff. epochs) | `461,312` | $2.600 \times 10^{10}$ | **`84,983` (`d=19`)** | `0.996849` | `44,730.93 s` (`12.43 hr` = `0.5177 d`) | `2.9517 d` |
| **Macro-Multiplier Convergence Sweep** | $M = 60,000$ | `7,208` | $3.555 \times 10^8$ | **`84,983` (`d=19`)** | `0.997350` | `611.61 s` (`0.0071 d`) | `0.0404 d` |
| **Macro-Multiplier Convergence Sweep** | $M = 300,000$ | `7,208` | $1.778 \times 10^9$ | **`84,983` (`d=19`)** | `0.997341` | `3,058.05 s` (`0.0354 d`) | `0.2018 d` |
| **Macro-Multiplier Convergence Sweep** | $M = 1,500,000$ | `7,208` | $8.888 \times 10^9$ | **`84,983` (`d=19`)** | `0.997295` | `15,290.24 s` (`0.1770 d`) | `1.0090 d` |
| **Macro-Multiplier Convergence Sweep** | $M = 4,388,186$ (Full $6.50 \times 10^9$ Toffolis) | `7,208` | $2.600 \times 10^{10}$ | **`84,983` (`d=19`)** | **`0.997184`** | **`44,730.93 s` (`12.43 hr` = `0.5177 d`)** | **`2.9517 days`** |

At $M = 4,388,186$ epochs ($2.60 \times 10^{10}$ $T$-equivalents = $6.50 \times 10^9$ Toffolis), the 8-Core DAG runtime (`44,730.93 s = 12.43 hr = 0.5177 days`) and the Literature Right-Time 8-Core formula (`0.5177 days`) are strictly unified, while the physical qubit footprint (`84,983` physical qubits at `d = 19`) and survival fidelity (`0.997184`) are solved directly by `compile_dag()`.

### Architectural Sub-Component Ablation Study (`RSA-2048`, `1,399` Logical Qubits, Full $6.50 \times 10^9$ Toffolis)

| Ablation Variant | Physical Qubits | Runtime (Days) | Runtime (Hours / Seconds) | Qubit Penalty vs. `A0` | Runtime Slowdown vs. `A0` | STV Gain vs. `d=23` Monolithic | Survival Fidelity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A0_full_hetq_architecture`** | **`84,983`** | **`0.5177 d`** | **`12.43 hr` (`44,730.93 s`)** | **`1.00x`** | **`1.00x`** | **`55.00x`** | **`0.997184`** |
| **`A1_no_1d_spin_compression`** | `180,973` | `0.5178 d` | `12.43 hr` (`44,737.02 s`) | `2.13x` (`+95,990` modes) | `1.00x` | `25.82x` | `0.996904` |
| **`A2_no_in_memory_qldpc_pim`** | `98,147` | `20.8235 d` | `499.76 hr` (`1,799,150.17 s`) | `1.15x` (`+13,164` qubits) | `40.22x` | `1.18x` | `0.995185` |
| **`A3_no_async_bell_prefetch`** | `86,425` | `9.5967 d` | `230.32 hr` (`829,154.54 s`) | `1.02x` (`+1,442` qubits) | `18.54x` | `2.92x` | `0.997046` |
| **`A4_no_lookahead_or_cultivation`** | `398,615` | `20.3475 d` | `488.34 hr` (`1,758,026.79 s`) | `4.69x` (`+313,632` qubits) | `39.30x` | `0.30x` | `0.990554` |

All pre-computed benchmark tables and figures are available in:
- [`results/BENCHMARK_REPORT.md`](results/BENCHMARK_REPORT.md): Comprehensive markdown report of all 3,264 benchmark runs and ablation studies (`A0`-`A4`).
- [`results/benchmark_summary.csv`](results/benchmark_summary.csv): Flat CSV dataset across all 136 circuits, 6 baselines, and 4 noise modes.
- [`results/figures/`](results/figures/): High-resolution `.png` and `.svg` diagnostic plots (`fig1` through `fig8`).

---

## Repository Structure

```text
hetq-compiler/
├── pyproject.toml                         # Package metadata & CLI entry-point (hetq)
├── LICENSE                                # MIT License
├── README.md                              # Documentation & usage guide
├── examples/                              # Ready-to-run OpenQASM 2.0/3.0 circuits
│   ├── rsa_2048.qasm                      # RSA-2048 (1,399 logical qubits)
│   ├── femoco_152.qasm                    # FeMoco-152 (152 logical qubits)
│   ├── fermi_hubbard_200.qasm             # Fermi-Hubbard-200 (200 logical qubits)
│   ├── aqft_1000.qasm                     # AQFT-1000 (1,000 logical qubits)
│   └── demo_circuits/                     # Small demo circuits (ghz_8, qft_10, grover_6, adder_12)
├── benchmarks/
│   ├── utility_scale_ftqc/                # Utility-scale FTQC .qasm circuits
│   └── qasmbench_data/                    # All 132 QASMBench circuits (small/, medium/, large/)
├── hetq/
│   ├── config.py                          # Hardware tier physics, QEC thresholds & bus parameters
│   ├── cli.py                             # CLI (compile, simulate, benchmark, visualize, ui)
│   ├── parser/
│   │   └── openqasm_loader.py             # Qiskit OpenQASM 2.0/3.0 -> DAGCircuit loader
│   ├── qec/
│   │   └── error_correction_codes.py      # Rotated ZXXZ Surface, (3, 19) Spin & Gross [[144,12,12]] BB codes
│   ├── hardware/
│   │   ├── processor_models.py            # 8 hardware tiers & 24-LQ Cultivated Magic Factory
│   │   └── interconnects.py               # Cryo 3D bump-bonds, microwave bus, coax DMA & optical switch
│   ├── memory/
│   │   ├── compressed_spin_cache.py       # Rectangular (3, 19) biased-noise rare-earth spin L1 cache
│   │   ├── in_memory_qldpc_compute.py     # Pivot-mediated intra-module Clifford execution in Gross qLDPC RAM
│   │   └── async_bell_prefetcher.py       # Token-bucket (B = 128) background Bell-pair pre-fetching
│   ├── compiler/
│   │   ├── circuit_partitioner.py         # Pass 1: capacity-capped activity-ranking tier partitioner
│   │   ├── adaptive_qec_solver.py         # Pass 2: Per-window adaptive QEC code & distance solver
│   │   ├── entanglement_scheduler.py      # Pass 3: LookaheadEntanglementScheduler (in-memory qLDPC + Bell pre-fetch)
│   │   ├── pauli_frame_tracker.py         # Pass 4: Symplectic F_2^(2n) cross-tier Pauli frame tracker
│   │   └── pipeline.py                    # End-to-end 4-pass HetQCompiler pipeline
│   ├── simulator/
│   │   └── resource_and_noise_simulator.py# 6-baseline, 4-mode analytical resource and noise estimator (closed-form)
│   ├── benchmarks/
│   │   ├── qasmbench_suite.py             # Benchmark loader & 8-figure Matplotlib generator
│   │   └── parallel_runner.py             # Multi-core parallel benchmark runner
│   └── visualizer/
│       └── state_and_dag_visualizer.py    # Interactive HTML5 Web UI & 6-chip comparison engine
├── results/
│   ├── quantum_state_visualizer.html      # Standalone interactive Web UI
│   ├── BENCHMARK_REPORT.md                # Full benchmark summary report
│   ├── benchmark_summary.csv              # Complete 3,264-run CSV table
│   └── figures/                           # Diagnostic plots (fig1 .. fig8 in .png and .svg)
└── tests/                                 # Pytest suite covering physics, compiler passes & simulator
```

---

## Running the Test Suite

```bash
python -m pytest -v
```

---

## License

Released under the [MIT License](LICENSE).
