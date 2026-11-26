# Heterogeneous Quantum Compiler (`hetq`) - Full Benchmark Report

## 1. Execution Summary
- **Total Workloads Evaluated**: `136` (`QASMBench` Small/Medium/Large + 4 Utility-Scale FTQC workloads)
- **Synthetic Fallback QASMBench Circuits**: `0` (all QASMBench `.qasm` files loaded directly from disk)
- **Architectural Baselines**: `6` (`monolithic_surface`, `monolithic_trapped_ion`, `monolithic_neutral_atom`, `homogeneous_multi_chip_dqc`, `passive_hierarchical_qldpc`, `active_heterogeneous_hetq`)
- **Noise & QEC Modes**: `4` (`noiseless`, `physical_noise_no_qec`, `fixed_uniform_qec`, `adaptive_heterogeneous_qec`)
- **Total Simulation Configurations Executed**: `3264`
- **Parallel CPU Worker Processes**: `1` (Host vCPUs: `20`)
- **Benchmark Suite Wall-Clock Execution Time**: `2129.091 s`

## 2. Flagship Utility-Scale FTQC Results (`Adaptive Heterogeneous QEC` Mode)

### 2A. Full-Scale Utility-Scale Workloads (Unified 8-Core Wall-Clock & Single-ALU Literature Right-Time)

| Workload | Architectural Baseline | Logical Qubits | `d` | Total Physical Qubits | 8-Core Wall-Clock Time (s) | Lit. Single-ALU Time | Lit. 8-Core Time | Survival Fidelity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `aqft_1000` | `monolithic_surface` | 1,000 | 19 | **725,326** | 19.42 s | **0.0003 d** (0.01 hr) | **0.0002 d** (0.01 hr) | 0.999966 |
| `aqft_1000` | `monolithic_trapped_ion` | 1,000 | 19 | **544,246** | 2073.36 s | **0.0240 d** (0.58 hr) | **0.0240 d** (0.58 hr) | 0.992405 |
| `aqft_1000` | `monolithic_neutral_atom` | 1,000 | 17 | **435,598** | 1234.63 s | **0.0143 d** (0.34 hr) | **0.0143 d** (0.34 hr) | 0.996459 |
| `aqft_1000` | `homogeneous_multi_chip_dqc` | 1,000 | 15 | **525,738** | 8.27 s | **0.0002 d** (0.01 hr) | **0.0001 d** (0.00 hr) | 0.999949 |
| `aqft_1000` | `passive_hierarchical_qldpc` | 1,000 | 15 | **51,473** | 40.05 s | **0.0022 d** (0.05 hr) | **0.0005 d** (0.01 hr) | 0.999945 |
| `aqft_1000` | `active_heterogeneous_hetq` | 1,000 | 15 | **41,872** | 10.87 s | **0.0003 d** (0.01 hr) | **0.0001 d** (0.00 hr) | 0.996023 |
| `femoco_152` | `monolithic_surface` | 152 | 19 | **126,896** | 54000.00 s | **2.5641 d** (61.54 hr) | **0.6250 d** (15.00 hr) | 0.999966 |
| `femoco_152` | `monolithic_trapped_ion` | 152 | 19 | **95,216** | 3600103.36 s | **260.2631 d** (6246.31 hr) | **41.6679 d** (1000.03 hr) | 0.993075 |
| `femoco_152` | `monolithic_neutral_atom` | 152 | 17 | **76,208** | 2161668.92 s | **156.2740 d** (3750.58 hr) | **25.0193 d** (600.46 hr) | 0.996838 |
| `femoco_152` | `homogeneous_multi_chip_dqc` | 152 | 17 | **115,431** | 53561.08 s | **3.8721 d** (92.93 hr) | **0.6199 d** (14.88 hr) | 0.999953 |
| `femoco_152` | `passive_hierarchical_qldpc` | 152 | 17 | **51,683** | 72243.82 s | **4.5364 d** (108.87 hr) | **0.8362 d** (20.07 hr) | 0.999953 |
| `femoco_152` | `active_heterogeneous_hetq` | 152 | 17 | **36,245** | 27303.93 s | **1.9739 d** (47.37 hr) | **0.3160 d** (7.58 hr) | 0.998583 |
| `fermi_hubbard_200` | `monolithic_surface` | 200 | 17 | **118,862** | 467.50 s | **0.0108 d** (0.26 hr) | **0.0054 d** (0.13 hr) | 0.999980 |
| `fermi_hubbard_200` | `monolithic_trapped_ion` | 200 | 19 | **111,446** | 34245.28 s | **1.5542 d** (37.30 hr) | **0.3964 d** (9.51 hr) | 0.998088 |
| `fermi_hubbard_200` | `monolithic_neutral_atom` | 200 | 17 | **89,198** | 20405.37 s | **0.9261 d** (22.23 hr) | **0.2362 d** (5.67 hr) | 0.999126 |
| `fermi_hubbard_200` | `homogeneous_multi_chip_dqc` | 200 | 17 | **140,434** | 445.00 s | **0.0202 d** (0.48 hr) | **0.0052 d** (0.12 hr) | 0.999985 |
| `fermi_hubbard_200` | `passive_hierarchical_qldpc` | 200 | 15 | **27,682** | 2121.29 s | **0.1166 d** (2.80 hr) | **0.0246 d** (0.59 hr) | 0.999972 |
| `fermi_hubbard_200` | `active_heterogeneous_hetq` | 200 | 17 | **23,466** | 424.62 s | **0.0193 d** (0.46 hr) | **0.0049 d** (0.12 hr) | 0.999730 |
| `rsa_2048` | `monolithic_surface` | 1,399 | 23 | **1,504,111** | 138995.00 s | **3.8067 d** (91.36 hr) | **1.6087 d** (38.61 hr) | 0.999256 |
| `rsa_2048` | `monolithic_trapped_ion` | 1,399 | 25 | **1,333,351** | 27645308.51 s | **1824.2312 d** (43781.55 hr) | **319.9688 d** (7679.25 hr) | 0.996963 |
| `rsa_2048` | `monolithic_neutral_atom` | 1,399 | 21 | **940,603** | 17002246.07 s | **1121.9274 d** (26926.26 hr) | **196.7853 d** (4722.85 hr) | 0.994522 |
| `rsa_2048` | `homogeneous_multi_chip_dqc` | 1,399 | 19 | **1,182,961** | 118500.00 s | **7.8195 d** (187.67 hr) | **1.3715 d** (32.92 hr) | 0.999245 |
| `rsa_2048` | `passive_hierarchical_qldpc` | 1,399 | 19 | **184,149** | 149973.86 s | **8.9529 d** (214.87 hr) | **1.7358 d** (41.66 hr) | 0.999218 |
| `rsa_2048` | `active_heterogeneous_hetq` | 1,399 | 19 | **84,983** | 44730.93 s | **2.9517 d** (70.84 hr) | **0.5177 d** (12.43 hr) | 0.997184 |

## 4. Ablation Study on `RSA-2048` (`A0`-`A4`)

| Ablation ID | Description | Total Physical Qubits | Runtime (s) | Runtime (Days) | Qubit Overhead vs. Full `hetq` | Slowdown vs. Full `hetq` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `A0_full_hetq_architecture` | Full hetq Architecture (All 4 Contributions Enabled) | 84,983 | 44730.93 s | 0.5177 d | 1.00x | 1.00x |
| `A1_no_1d_spin_compression` | A1: Without Biased-Noise Spin-Cache Contraction (2D STQM Patches) | 180,973 | 44737.02 s | 0.5178 d | 2.13x | 1.00x |
| `A2_no_in_memory_qldpc_pim` | A2: Without In-Memory qLDPC Compute (Passive RAQM Bus Wall) | 98,147 | 1799150.17 s | 20.8235 d | 1.15x | 40.22x |
| `A3_no_async_bell_prefetch` | A3: Without Async Cross-Code Bell Prefetcher (Synchronous Surgery) | 86,425 | 829154.54 s | 9.5967 d | 1.02x | 18.54x |
| `A4_no_lookahead_or_cultivation` | A4: Without Lookahead Flow Scheduler & Magic State Cultivation | 398,615 | 1758026.79 s | 20.3475 d | 4.69x | 39.30x |

## 5. Linear Runtime Scaling & Unrolled Qiskit `DAGCircuit` Verification (`RSA-2048`, `d=19`, `84,983` Physical Qubits)

### 5A. Macro-Multiplier Scaling from Fast Template (`60,000` Epochs) to Full `6.5e9` Toffolis (`4,388,186` Epochs)

| `macro_multiplier` (Epochs) | Logical T-Gates | Physical Qubits (`d=19`) | 8-Core DAG Runtime (s) | 8-Core DAG Runtime (hr / days) | Lit. Single-ALU Time (1 Core) | Lit. 8-Core Time | Survival Fidelity |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `60,000` *(Fast Template)* | `355,500,000` | **84,983** | **611.61 s** | **0.17 hr** (`0.0071 d`) | **0.0404 d** | **0.0071 d** | 0.997350 |
| `300,000` ($5\times$) | `1,777,500,000` | **84,983** | **3,058.05 s** | **0.85 hr** (`0.0354 d`) | **0.2018 d** | **0.0354 d** | 0.997341 |
| `1,500,000` ($25\times$) | `8,887,500,000` | **84,983** | **15,290.24 s** | **4.25 hr** (`0.1770 d`) | **1.0090 d** | **0.1770 d** | 0.997295 |
| `4,388,186` *(Full $6.5\times 10^9$ Toffolis)* | `26,000,002,050` | **84,983** | **44,730.93 s** | **12.43 hr** (`0.5177 d`) | **2.9517 d** (`70.84 hr`) | **0.5177 d** (`12.43 hr`) | **0.997184** |

### 5B. Explicitly Unrolled Qiskit `DAGCircuit` Sweep (`1` to `64` Unrolled Epochs in RAM at Full `4,388,186`-Epoch Scale)

| Unrolled Epochs (`u`) | Explicit Qiskit `DAGOpNode`s | Effective Epochs (`u * remaining_macro`) | Logical T-Gates | Physical Qubits (`d=19`) | 8-Core DAG Runtime (s) | 8-Core DAG Runtime (hr / days) | Survival Fidelity |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `7,208` | `4,388,186` | `26,000,002,050` | **84,983** | **44,730.93 s** | **12.43 hr** (`0.5177 d`) | 0.997184 |
| `2` | `14,416` | `4,388,186` | `26,000,002,050` | **84,983** | **44,730.93 s** | **12.43 hr** (`0.5177 d`) | 0.997064 |
| `4` | `28,832` | `4,388,184` | `25,999,990,200` | **84,983** | **44,730.93 s** | **12.43 hr** (`0.5177 d`) | 0.996237 |
| `8` | `57,664` | `4,388,184` | `25,999,990,200` | **84,983** | **44,730.93 s** | **12.43 hr** (`0.5177 d`) | 0.995853 |
| `16` | `115,328` | `4,388,192` | `26,000,037,600` | **84,983** | **44,730.93 s** | **12.43 hr** (`0.5177 d`) | 0.996069 |
| `32` | `230,656` | `4,388,192` | `26,000,037,600` | **84,983** | **44,730.93 s** | **12.43 hr** (`0.5177 d`) | 0.996357 |
| `64` | `461,312` | `4,388,160` | `25,999,848,000` | **84,983** | **44,730.93 s** | **12.43 hr** (`0.5177 d`) | 0.996849 |
