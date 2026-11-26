"""Unit and edge-case tests for hetq.parser.openqasm_loader."""

from __future__ import annotations

from pathlib import Path
import pytest

from hetq.parser.openqasm_loader import (
    ParsedCircuitDAG,
    build_utility_scale_circuit_dag,
    from_quantum_circuit,
    load_openqasm_file,
    load_openqasm_string,
)


def test_load_sample_qft_file():
    repo_root = Path(__file__).resolve().parents[1]
    qft_path = repo_root / "examples" / "sample_qft_n8.qasm"
    parsed = load_openqasm_file(qft_path)

    assert isinstance(parsed, ParsedCircuitDAG)
    assert parsed.num_qubits == 8
    assert parsed.total_gates > 20
    assert parsed.two_qubit_gates > 0
    assert parsed.t_gate_count > 0
    assert parsed.quantum_circuit is not None
    assert parsed.dag is not None


def test_load_sample_adder_file():
    repo_root = Path(__file__).resolve().parents[1]
    adder_path = repo_root / "examples" / "sample_adder_n10.qasm"
    parsed = load_openqasm_file(adder_path)

    assert parsed.num_qubits == 10
    assert parsed.t_gate_count > 0
    assert parsed.two_qubit_gates > 0
    assert parsed.circuit_depth > 5


def test_load_qasm2_string_with_legacy_gates():
    qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[4];
creg c[4];
u3(0.3, 0.2, 0.1) q[0];
u2(0.1, 0.2) q[1];
u1(0.5) q[2];
cu1(0.25) q[0], q[1];
cx q[1], q[2];
t q[2];
tdg q[3];
measure q -> c;
"""
    parsed = load_openqasm_string(qasm, name="legacy_test", category="unit")
    assert parsed.num_qubits == 4
    assert parsed.total_gates >= 7
    assert parsed.two_qubit_gates == 2
    assert parsed.t_gate_count >= 2


def test_load_single_qubit_and_empty_circuit_edge_cases():
    empty_qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
"""
    empty_dag = load_openqasm_string(empty_qasm, name="empty_2q")
    assert empty_dag.num_qubits == 2
    assert empty_dag.total_gates == 0
    assert empty_dag.two_qubit_gates == 0

    single_qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[1];
h q[0];
t q[0];
rz(0.123) q[0];
"""
    single_dag = load_openqasm_string(single_qasm, name="single_1q")
    assert single_dag.num_qubits == 1
    assert single_dag.total_gates == 3
    assert single_dag.t_gate_count >= 1


@pytest.mark.parametrize(
    "name,expected_qubits",
    [
        ("AQFT-1000", 1000),
        ("FeMoco-152", 152),
        ("Fermi-Hubbard-200", 200),
        ("RSA-2048", 1399),
    ],
)
def test_utility_scale_workloads(name: str, expected_qubits: int):
    parsed = build_utility_scale_circuit_dag(name)
    assert parsed.category == "utility"
    assert parsed.num_qubits == expected_qubits
    assert parsed.total_gates > 20_000
    assert parsed.t_gate_count > 100_000
    assert parsed.dag is not None


def test_qasm2_vqe_uccsd_undeclared_measure_and_creg_normalization():
    """Regression test for QASMBench vqe_uccsd_n4/n6/n8 files declaring qreg reg[N] but measuring q[i] -> c[i]."""
    qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg reg[4];
x reg[0];
x reg[1];
rx(1.5707963267948966) reg[0];
cx reg[0],reg[1];
rz(0.25) reg[1];
cx reg[0],reg[1];
measure q[0] -> c[0];
measure q[1] -> c[1];
measure q[2] -> c[2];
measure q[3] -> c[3];
"""
    parsed = load_openqasm_string(qasm, name="vqe_uccsd_n4", category="small")
    assert parsed.num_qubits == 4
    assert parsed.two_qubit_gates == 2
    assert parsed.total_gates >= 6


def test_qasm2_degenerate_self_two_qubit_gate_sanitization():
    """Regression test for QASMBench QAOA_3SAT containing degenerate cx qr[k],qr[k] lines."""
    qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg qr[4];
creg cr[4];
h qr[0];
cx qr[0],qr[1];
cx qr[2],qr[2];
rz(0.45) qr[2];
cx qr[2],qr[2];
cx qr[1],qr[3];
"""
    parsed = load_openqasm_string(qasm, name="random_QAOA_angles", category="large")
    assert parsed.num_qubits == 4
    assert parsed.two_qubit_gates == 2
    assert parsed.total_gates == 4


def test_openqasm3_syntax_normalization():
    """Verify OpenQASM 3.0 qubit[N]/bit[N] and c[i] = measure q[i] syntax loads cleanly."""
    qasm3 = """OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit[3] c;
h q[0];
cx q[0], q[1];
t q[2];
c[0] = measure q[0];
c = measure q;
"""
    parsed = load_openqasm_string(qasm3, name="qasm3_test", category="unit")
    assert parsed.num_qubits == 3
    assert parsed.two_qubit_gates == 1
    assert parsed.t_gate_count >= 1


def test_ross_selinger_controlled_rotations_toffoli_and_clifford_angles():
    """Verify Clifford pi/2 rotation detection, controlled rotation 2x Rz decomposition, and ccx 6-CNOT / 4-T accounting."""
    qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
rz(1.5707963267948966) q[0];
rz(3.141592653589793) q[1];
cu1(0.333) q[0], q[1];
ccx q[0], q[1], q[2];
"""
    parsed = load_openqasm_string(qasm, name="decomp_check", category="unit", synthesis_epsilon=1.0e-6)
    # rz(pi/2) and rz(pi) have 0 T gates; cu1(0.333) has 2 * 62 = 124 T gates; ccx has 4 T gates + 6 CNOTs
    assert parsed.t_gate_count == 128
    assert parsed.two_qubit_gates == 7
    assert parsed.clifford_two_qubit_gates == 0
    assert parsed.toffoli_adder_gates == 1


def test_structural_nisq_qec_subroutine_detection_and_discrete_rsa2048():
    """Verify QEC subroutine detection is purely structural (name-independent) and RSA-2048 uses discrete T-gates."""
    syndrome_qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[5];
creg c[5];
h q[0];
cx q[0], q[1];
cx q[0], q[2];
cx q[1], q[3];
cx q[2], q[4];
measure q -> c;
"""
    # Even when named 'arbitrary_circuit_xyz', structural detector identifies distance-3 syndrome extraction
    parsed_syn = load_openqasm_string(syndrome_qasm, name="arbitrary_circuit_xyz", category="small")
    assert parsed_syn.is_nisq_qec_subroutine is True

    # Even when named 'qec_sm_n5', a deep non-Clifford circuit is NOT misclassified as a NISQ QEC subroutine
    non_qec_qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[5];
h q[0];
t q[0];
cx q[0], q[1];
t q[1];
cx q[1], q[2];
t q[2];
cx q[2], q[3];
t q[3];
cx q[3], q[4];
t q[4];
"""
    parsed_non_qec = load_openqasm_string(non_qec_qasm, name="qec_sm_n5", category="small")
    assert parsed_non_qec.is_nisq_qec_subroutine is False

    rsa_dag = build_utility_scale_circuit_dag("RSA-2048")
    assert rsa_dag.num_qubits == 1399
    assert rsa_dag.t_gate_count == 26_000_002_050
    assert all(m.op_name != "t_lookup_word" for m in rsa_dag.node_metadata)


def test_openqasm_for_loops_single_multi_nested_and_index_arithmetic():
    """Verify _exact_full_file_gate_census and _normalize_qasm2_text handle single-line, multi-line, nested for-loops, index arithmetic, step ranges, and empty ranges."""
    from hetq.parser.openqasm_loader import _exact_full_file_gate_census, _normalize_qasm2_text

    # 1. Nested single-line for loop
    c_nested_single = _exact_full_file_gate_census(
        ["for int i in [0:1] { for int j in [2:3] { cx q[i], q[j]; } }"],
        ["OPENQASM 2.0;", "qreg q[6];"],
    )
    assert c_nested_single["two_qubit_gates"] == 4
    assert c_nested_single["clifford_two_qubit_gates"] == 4
    assert c_nested_single["circuit_depth"] == 3

    # 2. Nested multi-line for loop with dependent inner bound [i+1:3]
    c_nested_multi = _exact_full_file_gate_census(
        [
            "for int i in [0:2] {",
            "  for int j in [i+1:3] {",
            "    cx q[i], q[j];",
            "    t q[j];",
            "  }",
            "}",
        ],
        ["OPENQASM 3.0;", "qubit[4] q;"],
    )
    # (0,1), (0,2), (0,3), (1,2), (1,3), (2,3) -> 6 CNOTs and 6 T gates
    assert c_nested_multi["two_qubit_gates"] == 6
    assert c_nested_multi["t_gate_count"] == 6

    # 3. Loop index arithmetic q[i+1] in both census and full QASM3 loader
    c_arith = _exact_full_file_gate_census(
        ["for int i in [0:2] { cx q[i], q[i+1]; }"],
        ["OPENQASM 2.0;", "qreg q[4];"],
    )
    assert c_arith["two_qubit_gates"] == 3
    assert c_arith["circuit_depth"] == 3

    qasm3_oneline = 'OPENQASM 3.0; include "stdgates.inc"; qubit[4] q; for int i in [0:2] { cx q[i], q[i+1]; }'
    parsed_oneline = load_openqasm_string(qasm3_oneline, name="qasm3_oneline_loop")
    assert parsed_oneline.num_qubits == 4
    assert parsed_oneline.two_qubit_gates == 3
    assert parsed_oneline.circuit_depth == 3

    # 4. Empty 2-part range [5:2] produces 0 gates in both normalizer and census
    empty_loop_qasm = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[4];\nfor int i in [5:2] { h q[0]; }\n"
    assert "h q[0]" not in _normalize_qasm2_text(empty_loop_qasm)
    parsed_empty_loop = load_openqasm_string(empty_loop_qasm, name="empty_loop")
    assert parsed_empty_loop.total_gates == 0
    c_empty = _exact_full_file_gate_census(["for int i in [5:2] { h q[0]; }"], ["OPENQASM 2.0;", "qreg q[4];"])
    assert c_empty["total_gates"] == 0

    # 5. Negative-step 3-part range [3:-1:0] produces 4 gates
    c_neg_step = _exact_full_file_gate_census(
        ["for int i in [3:-1:0] { h q[i]; }"],
        ["OPENQASM 2.0;", "qreg q[4];"],
    )
    assert c_neg_step["single_qubit_gates"] == 4
    assert c_neg_step["circuit_depth"] == 1

