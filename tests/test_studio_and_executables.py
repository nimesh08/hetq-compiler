"""End-to-end tests for HetQ Compiler Studio (Web UI + API) and Windows/macOS executables."""

from __future__ import annotations

import json
import os
import stat
import struct
import subprocess
import threading
import urllib.request
import zipfile
from pathlib import Path

from hetq.studio.server import (
    HetQStudioEngine,
    create_studio_http_server,
    export_standalone_studio_html,
    find_free_port,
    synthesize_parametric_qasm,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = REPO_ROOT / "dist"


def test_studio_engine_catalog_and_custom_compilation():
    engine = HetQStudioEngine(repo_root=REPO_ROOT)
    cat = engine.list_circuits_payload()
    assert cat["total_count"] >= 79
    assert len(cat["groups"]["utility"]) == 4

    # Verify RSA-2048 full-scale compilation through Studio engine
    rsa_src = engine.get_circuit_source("utility/RSA-2048")
    rsa_res = engine.compile_full_payload(
        {
            "name": "RSA-2048",
            "utility_name": "RSA-2048",
            "qasm_text": rsa_src["qasm_text"],
            "use_utility_scale": True,
        }
    )
    assert rsa_res["summary"]["total_physical_qubits"] == 84983
    assert rsa_res["summary"]["surface_code_distance"] == 19
    assert len(rsa_res["chip_comparisons"]) == 6
    assert len(rsa_res["ablations"]) == 5

    # Verify custom user-written OpenQASM compilation + exact statevector equivalence
    custom_qasm = """OPENQASM 2.0;
include "qelib1.inc";
qreg q[6];
h q[0];
cx q[0], q[1];
t q[1];
ccx q[0], q[1], q[2];
cx q[2], q[4];
rz(0.39269908) q[4];
cx q[4], q[5];
"""
    custom_res = engine.compile_full_payload(
        {
            "name": "user_custom_6q",
            "qasm_text": custom_qasm,
            "verify_statevector": True,
        }
    )
    assert custom_res["circuit_stats"]["num_logical_qubits"] == 6
    assert custom_res["summary"]["statevector_fidelity"] >= 0.999999
    assert len(custom_res["pass1"]["wire_nodes"]) >= 6
    assert len(custom_res["pass4"]["qubit_states"]) == 6


def test_studio_parametric_generators_and_ab_diff():
    engine = HetQStudioEngine(repo_root=REPO_ROOT)
    for tmpl in ("ghz", "qft", "grover", "adder", "ising", "qaoa", "het_register"):
        cname, qasm_str = synthesize_parametric_qasm(tmpl, num_qubits=8, depth=2)
        assert "OPENQASM 2.0;" in qasm_str
        compiled = engine.compile_full_payload({"name": cname, "qasm_text": qasm_str})
        assert compiled["circuit_stats"]["num_logical_qubits"] == 8

    _, qasm_small = synthesize_parametric_qasm("adder", num_qubits=8, depth=2)
    _, qasm_large = synthesize_parametric_qasm("adder", num_qubits=24, depth=4)
    cmp_payload = engine.compare_ab(
        {
            "left": {"name": "adder_8", "qasm_text": qasm_small},
            "right": {"name": "adder_24", "qasm_text": qasm_large},
        }
    )
    diff = cmp_payload["diff"]
    assert diff["delta_logical_qubits"] == 16
    assert diff["delta_physical_qubits"] > 0
    assert diff["qubit_ratio_b_over_a"] > 1.0


def test_studio_http_server_endpoints_and_sweeps(tmp_path: Path):
    port = find_free_port(18880)
    server, _ = create_studio_http_server(host="127.0.0.1", port=port, repo_root=REPO_ROOT)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"

    try:
        # 1. GET /
        with urllib.request.urlopen(f"{base_url}/", timeout=10) as r:
            html = r.read().decode("utf-8")
            assert "<title>HetQ Compiler Studio</title>" in html
            assert "Split A/B" in html

        # 2. GET /api/health
        with urllib.request.urlopen(f"{base_url}/api/health", timeout=10) as r:
            health = json.loads(r.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["circuits_indexed"] >= 79

        # 3. POST /api/compile + /api/sweeps
        req_body = json.dumps(
            {
                "name": "http_test_qft",
                "qasm_text": 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[6];\nh q[0];\ncx q[0], q[1];\nt q[1];\ncx q[1], q[5];\n',
            }
        ).encode("utf-8")
        req_obj = urllib.request.Request(
            f"{base_url}/api/compile",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_obj, timeout=15) as r:
            comp = json.loads(r.read().decode("utf-8"))
            assert comp["circuit_stats"]["num_logical_qubits"] == 6
            assert len(comp["chip_comparisons"]) == 6

        sweep_req = urllib.request.Request(
            f"{base_url}/api/sweeps",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(sweep_req, timeout=20) as r:
            sw = json.loads(r.read().decode("utf-8"))
            assert len(sw["multicore_sweep"]) >= 6
            assert len(sw["clock_ratio_sweep"]) >= 6
    finally:
        server.shutdown()
        server.server_close()

    snap = export_standalone_studio_html(tmp_path / "studio_offline.html", repo_root=REPO_ROOT)
    assert snap.exists() and snap.stat().st_size > 40_000


def test_windows_and_macos_native_executables(tmp_path: Path):
    win_exe = DIST_DIR / "HetQ-Windows.exe"
    mac_bin = DIST_DIR / "HetQ-Mac"
    mac_zip = DIST_DIR / "HetQ-Mac-Universal.zip"
    py_launcher = DIST_DIR / "hetq_studio_launcher.py"

    assert win_exe.exists(), "HetQ-Windows.exe must exist in dist/"
    assert mac_bin.exists(), "HetQ-Mac universal binary must exist in dist/"
    assert mac_zip.exists(), "HetQ-Mac-Universal.zip must exist in dist/"
    assert py_launcher.exists(), "hetq_studio_launcher.py must exist in dist/"

    # 1. Verify Windows PE64 header (MZ + PE\0\0 + AMD64 0x8664)
    pe_bytes = win_exe.read_bytes()
    assert pe_bytes[:2] == b"MZ"
    pe_offset = struct.unpack("<I", pe_bytes[0x3C:0x40])[0]
    assert pe_bytes[pe_offset : pe_offset + 4] == b"PE\x00\x00"
    machine = struct.unpack("<H", pe_bytes[pe_offset + 4 : pe_offset + 6])[0]
    assert machine == 0x8664

    # 2. Verify macOS Universal Binary (0xCAFEBABE with x86_64 + arm64 slices & LC_CODE_SIGNATURE)
    fat = mac_bin.read_bytes()
    fat_magic, nfat = struct.unpack(">II", fat[:8])
    assert fat_magic == 0xCAFEBABE
    assert nfat == 2

    cputypes = []
    for idx in range(2):
        base = 8 + idx * 20
        cputype, cpusub, offset, size, align = struct.unpack(">IIIII", fat[base : base + 20])
        cputypes.append(cputype)
        assert offset % (1 << align) == 0
        slice_bytes = fat[offset : offset + size]
        m_magic, _, _, _, ncmds, _, _, _ = struct.unpack("<IIIIIIII", slice_bytes[:32])
        assert m_magic == 0xFEEDFACF  # MH_MAGIC_64
        cmd_off = 32
        cmds = []
        for _ in range(ncmds):
            cmd_id, cmd_sz = struct.unpack("<II", slice_bytes[cmd_off : cmd_off + 8])
            cmds.append(cmd_id)
            cmd_off += cmd_sz
        if cputype == 0x0100000C:  # CPU_TYPE_ARM64 requires LC_CODE_SIGNATURE (0x1d)
            assert 0x1D in cmds

    assert set(cputypes) == {0x01000007, 0x0100000C}  # x86_64 and arm64

    # 3. Verify macOS zip preserves 0755 executable permissions for Finder / unzip
    with zipfile.ZipFile(mac_zip, "r") as zf:
        names = set(zf.namelist())
        assert "HetQ-Mac" in names
        assert "HetQ-Mac.command" in names
        assert "HetQ Studio.app/Contents/MacOS/HetQ-Mac" in names
        for exec_entry in ("HetQ-Mac", "HetQ-Mac.command", "HetQ Studio.app/Contents/MacOS/HetQ-Mac"):
            zi = zf.getinfo(exec_entry)
            unix_mode = (zi.external_attr >> 16) & 0o777
            assert unix_mode & stat.S_IXUSR, f"{exec_entry} missing +x permission in zip"

    # 4. Execute HetQ-Windows.exe end-to-end in an isolated HETQ_HOME temp folder!
    if os.name == "nt":
        info_out = subprocess.check_output([str(win_exe), "--launcher-info"], text=True)
        info_json = json.loads(info_out.strip())
        assert info_json["platform"] == "windows-x86_64"
        assert info_json["payload_bytes"] > 50_000

        isolated_home = tmp_path / "isolated_hetq_home"
        env = dict(os.environ)
        env["HETQ_HOME"] = str(isolated_home)
        doc_out = subprocess.check_output([str(win_exe), "doctor"], env=env, text=True)
        # Last JSON object in stdout is doctor health report
        json_start = doc_out.find("{")
        assert json_start != -1
        doc_json = json.loads(doc_out[json_start:])
        assert doc_json["status"] == "healthy"
        assert (isolated_home / "venv" / ".deps_ready_stamp").exists()
