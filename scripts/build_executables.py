"""
Build Cross-Platform Self-Bootstrapping Executables & Standalone Launchers for HetQ:

Outputs in `dist/`:
1. `HetQ-Windows.exe`          — Native Windows x86_64 PE64 executable (auto-installs Python & dependencies, launches HetQ Studio Web UI or CLI)
2. `HetQ-Mac`                  — Native macOS Universal Binary (`0xCAFEBABE`: Apple Silicon `arm64` + Intel `x86_64`, ad-hoc signed Mach-O)
3. `HetQ-Mac.command`          — Double-clickable macOS Terminal launcher wrapping `HetQ-Mac`
4. `HetQ-Mac-Universal.zip`    — Ready-to-share macOS archive containing `HetQ Studio.app`, `HetQ-Mac`, and `HetQ-Mac.command` with `0755` UNIX permissions preserved
5. `hetq_studio_launcher.py`   — Portable single-file Python Web UI launcher (auto-installs dependencies if missing and launches HetQ Compiler Studio)
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import stat
import struct
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DIST_DIR = REPO_ROOT / "dist"


C_LAUNCHER_TEMPLATE = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#include <windows.h>
#include <direct.h>
#include <process.h>
#define PATH_SEP "\\"
#define MKDIR(p) _mkdir(p)
#else
#include <unistd.h>
#include <sys/wait.h>
#define PATH_SEP "/"
#define MKDIR(p) mkdir(p, 0755)
#endif

static const char *PAYLOAD_SHA = "__PAYLOAD_SHA__";
static const size_t PAYLOAD_LEN = __PAYLOAD_LEN__ULL;
static const unsigned char PAYLOAD_DATA[] = {
__PAYLOAD_HEX__
};

static int path_exists(const char *p) {
    struct stat st;
    return (p && *p && stat(p, &st) == 0);
}

static void ensure_dir_recursive(const char *dir) {
    char tmp[2048];
    size_t len;
    snprintf(tmp, sizeof(tmp), "%s", dir);
    len = strlen(tmp);
    if (len == 0) return;
    if (tmp[len - 1] == '/' || tmp[len - 1] == '\\') tmp[len - 1] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/' || *p == '\\') {
            char saved = *p;
            *p = '\0';
            if (strlen(tmp) > 2) MKDIR(tmp);
            *p = saved;
        }
    }
    MKDIR(tmp);
}

static int read_first_line(const char *path, char *buf, size_t cap) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    if (!fgets(buf, (int)cap, f)) {
        fclose(f);
        return 0;
    }
    fclose(f);
    size_t n = strlen(buf);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) {
        buf[--n] = '\0';
    }
    return 1;
}

static int write_text_file(const char *path, const char *txt) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    fwrite(txt, 1, strlen(txt), f);
    fclose(f);
    return 1;
}

static int write_binary_file(const char *path, const unsigned char *data, size_t len) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    size_t off = 0;
    while (off < len) {
        size_t chunk = len - off > 65536 ? 65536 : (len - off);
        size_t w = fwrite(data + off, 1, chunk, f);
        if (w == 0) { fclose(f); return 0; }
        off += w;
    }
    fclose(f);
    return 1;
}

static void resolve_hetq_home(char *out, size_t cap) {
    const char *override_home = getenv("HETQ_HOME");
    if (override_home && *override_home) {
        snprintf(out, cap, "%s", override_home);
        return;
    }
#ifdef _WIN32
    const char *local_app = getenv("LOCALAPPDATA");
    if (local_app && *local_app) {
        snprintf(out, cap, "%s\\HetQ", local_app);
        return;
    }
    const char *user_prof = getenv("USERPROFILE");
    if (user_prof && *user_prof) {
        snprintf(out, cap, "%s\\.hetq", user_prof);
        return;
    }
    snprintf(out, cap, ".hetq");
#elif defined(__APPLE__)
    const char *home = getenv("HOME");
    if (home && *home) {
        snprintf(out, cap, "%s/Library/Application Support/HetQ", home);
        return;
    }
    snprintf(out, cap, "/tmp/hetq-runtime");
#else
    const char *home = getenv("HOME");
    if (home && *home) {
        snprintf(out, cap, "%s/.hetq", home);
        return;
    }
    snprintf(out, cap, "/tmp/hetq-runtime");
#endif
}

static int run_proc_win32(const char *cmdline, int quiet) {
#ifdef _WIN32
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    SECURITY_ATTRIBUTES sa;
    HANDLE hNul = INVALID_HANDLE_VALUE;
    char *mutable_cmd = _strdup(cmdline);
    if (!mutable_cmd) return -1;

    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    ZeroMemory(&pi, sizeof(pi));

    if (quiet) {
        ZeroMemory(&sa, sizeof(sa));
        sa.nLength = sizeof(sa);
        sa.bInheritHandle = TRUE;
        hNul = CreateFileA("NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (hNul != INVALID_HANDLE_VALUE) {
            si.dwFlags |= STARTF_USESTDHANDLES;
            si.hStdOutput = hNul;
            si.hStdError = hNul;
            si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
        }
    }

    BOOL ok = CreateProcessA(
        NULL,
        mutable_cmd,
        NULL,
        NULL,
        quiet ? TRUE : FALSE,
        0,
        NULL,
        NULL,
        &si,
        &pi
    );
    free(mutable_cmd);
    if (hNul != INVALID_HANDLE_VALUE) CloseHandle(hNul);
    if (!ok) return -1;

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return (int)exit_code;
#else
    (void)cmdline;
    (void)quiet;
    return -1;
#endif
}

static int run_shell_cmd(const char *cmd) {
#ifdef _WIN32
    return run_proc_win32(cmd, 0);
#else
    int rc = system(cmd);
    if (rc == -1) return -1;
    if (WIFEXITED(rc)) return WEXITSTATUS(rc);
    return rc;
#endif
}

static int test_python_310(const char *py_cmd) {
    char cmd[2048];
#ifdef _WIN32
    snprintf(cmd, sizeof(cmd), "%s -c \"import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)\"", py_cmd);
    return run_proc_win32(cmd, 1) == 0;
#else
    snprintf(cmd, sizeof(cmd), "%s -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1", py_cmd);
    return run_shell_cmd(cmd) == 0;
#endif
}

static int find_system_python(char *out_cmd, size_t cap) {
    const char *env_py = getenv("HETQ_PYTHON");
    if (env_py && *env_py) {
        char quoted[1024];
        snprintf(quoted, sizeof(quoted), "\"%s\"", env_py);
        if (test_python_310(quoted)) {
            snprintf(out_cmd, cap, "%s", quoted);
            return 1;
        }
    }
#ifdef _WIN32
    const char *candidates[] = {
        "python",
        "py -3.12",
        "py -3.13",
        "py -3.11",
        "py -3.10",
        "py -3",
        "python3",
        NULL
    };
    for (int i = 0; candidates[i]; i++) {
        if (test_python_310(candidates[i])) {
            snprintf(out_cmd, cap, "%s", candidates[i]);
            return 1;
        }
    }
    const char *local_app = getenv("LOCALAPPDATA");
    if (local_app && *local_app) {
        const char *vers[] = {"Python313", "Python312", "Python311", "Python310", NULL};
        for (int i = 0; vers[i]; i++) {
            char pbuf[1024];
            snprintf(pbuf, sizeof(pbuf), "\"%s\\Programs\\Python\\%s\\python.exe\"", local_app, vers[i]);
            if (test_python_310(pbuf)) {
                snprintf(out_cmd, cap, "%s", pbuf);
                return 1;
            }
        }
    }
#else
    const char *candidates[] = {
        "python3",
        "/opt/homebrew/bin/python3",
        "/usr/local/bin/python3",
        "python3.13",
        "python3.12",
        "python3.11",
        "python3.10",
        "/Library/Frameworks/Python.framework/Versions/3.12/bin/python3",
        "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3",
        "/usr/bin/python3",
        "python",
        NULL
    };
    for (int i = 0; candidates[i]; i++) {
        if (test_python_310(candidates[i])) {
            snprintf(out_cmd, cap, "%s", candidates[i]);
            return 1;
        }
    }
#endif
    return 0;
}

static int extract_payload_if_needed(const char *home_dir, const char *app_dir, int force_reinstall) {
    char stamp_file[2048];
    char existing_sha[128] = {0};
    snprintf(stamp_file, sizeof(stamp_file), "%s%s.payload_stamp", app_dir, PATH_SEP);

    if (!force_reinstall && read_first_line(stamp_file, existing_sha, sizeof(existing_sha))) {
        if (strcmp(existing_sha, PAYLOAD_SHA) == 0) {
            return 1;
        }
    }

    printf("[HetQ] Extracting embedded compiler & Studio Web UI payload...\n");
    fflush(stdout);
    ensure_dir_recursive(home_dir);
    ensure_dir_recursive(app_dir);

    char tar_path[2048];
    snprintf(tar_path, sizeof(tar_path), "%s%spayload.tar.gz", home_dir, PATH_SEP);
    if (!write_binary_file(tar_path, PAYLOAD_DATA, PAYLOAD_LEN)) {
        fprintf(stderr, "[HetQ] Error: Could not write payload archive to %s\n", tar_path);
        return 0;
    }

    char cmd[4096];
#ifdef _WIN32
    snprintf(cmd, sizeof(cmd), "tar.exe -xzf \"%s\" -C \"%s\"", tar_path, app_dir);
#else
    snprintf(cmd, sizeof(cmd), "tar -xzf \"%s\" -C \"%s\"", tar_path, app_dir);
#endif
    int rc = run_shell_cmd(cmd);
    remove(tar_path);
    if (rc != 0) {
        fprintf(stderr, "[HetQ] Error: Failed to extract embedded tar.gz archive (code %d).\n", rc);
        return 0;
    }
    write_text_file(stamp_file, PAYLOAD_SHA);
    return 1;
}

static int bootstrap_uv_and_venv(const char *home_dir, const char *venv_dir, const char *app_dir) {
    char uv_dir[2048];
    char uv_bin[2048];
    char cmd[4096];
    snprintf(uv_dir, sizeof(uv_dir), "%s%suv", home_dir, PATH_SEP);
    ensure_dir_recursive(uv_dir);

#ifdef _WIN32
    snprintf(uv_bin, sizeof(uv_bin), "%s\\uv.exe", uv_dir);
    if (!path_exists(uv_bin)) {
        printf("[HetQ] No Python >= 3.10 detected. Downloading standalone Python manager (uv)...\n");
        fflush(stdout);
        snprintf(
            cmd,
            sizeof(cmd),
            "powershell -NoProfile -ExecutionPolicy Bypass -Command \"$env:UV_INSTALL_DIR='%s'; irm https://astral.sh/uv/install.ps1 | iex\"",
            uv_dir
        );
        if (run_shell_cmd(cmd) != 0 || !path_exists(uv_bin)) {
            fprintf(stderr, "[HetQ] Error: Automatic Python bootstrap failed. Please install Python 3.10+ from python.org.\n");
            return 0;
        }
    }
    printf("[HetQ] Provisioning isolated Python 3.12 virtual environment...\n");
    fflush(stdout);
    snprintf(cmd, sizeof(cmd), "\"%s\" venv --python 3.12 \"%s\"", uv_bin, venv_dir);
    if (run_shell_cmd(cmd) != 0) return 0;

    printf("[HetQ] Installing required quantum compiler dependencies (qiskit, rustworkx, numpy, scipy, hetq)...\n");
    fflush(stdout);
    snprintf(cmd, sizeof(cmd), "\"%s\" pip install --python \"%s\\Scripts\\python.exe\" \"%s\"", uv_bin, venv_dir, app_dir);
    return run_shell_cmd(cmd) == 0;
#else
    snprintf(uv_bin, sizeof(uv_bin), "%s/uv", uv_dir);
    if (!path_exists(uv_bin)) {
        printf("[HetQ] No Python >= 3.10 detected. Downloading standalone Python manager (uv)...\n");
        fflush(stdout);
        snprintf(
            cmd,
            sizeof(cmd),
            "curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=\"%s\" INSTALLER_NO_MODIFY_PATH=1 sh",
            uv_dir
        );
        if (run_shell_cmd(cmd) != 0 || !path_exists(uv_bin)) {
            fprintf(stderr, "[HetQ] Error: Automatic Python bootstrap failed. Please install Python 3.10+.\n");
            return 0;
        }
    }
    printf("[HetQ] Provisioning isolated Python 3.12 virtual environment...\n");
    fflush(stdout);
    snprintf(cmd, sizeof(cmd), "\"%s\" venv --python 3.12 \"%s\"", uv_bin, venv_dir);
    if (run_shell_cmd(cmd) != 0) return 0;

    printf("[HetQ] Installing required quantum compiler dependencies (qiskit, rustworkx, numpy, scipy, hetq)...\n");
    fflush(stdout);
    snprintf(cmd, sizeof(cmd), "\"%s\" pip install --python \"%s/bin/python\" \"%s\"", uv_bin, venv_dir, app_dir);
    return run_shell_cmd(cmd) == 0;
#endif
}

static int ensure_venv_and_dependencies(
    const char *home_dir,
    const char *app_dir,
    const char *venv_dir,
    char *out_venv_py,
    size_t cap,
    int force_reinstall
) {
    char ready_stamp[2048];
    char prev_sha[128] = {0};
#ifdef _WIN32
    snprintf(out_venv_py, cap, "%s\\Scripts\\python.exe", venv_dir);
#else
    snprintf(out_venv_py, cap, "%s/bin/python", venv_dir);
#endif
    snprintf(ready_stamp, sizeof(ready_stamp), "%s%s.deps_ready_stamp", venv_dir, PATH_SEP);

    if (!force_reinstall && path_exists(out_venv_py) && read_first_line(ready_stamp, prev_sha, sizeof(prev_sha))) {
        if (strcmp(prev_sha, PAYLOAD_SHA) == 0) {
            return 1;
        }
    }

    char sys_py[1024] = {0};
    int has_sys_py = find_system_python(sys_py, sizeof(sys_py));
    if (!has_sys_py) {
        if (!bootstrap_uv_and_venv(home_dir, venv_dir, app_dir)) {
            return 0;
        }
        write_text_file(ready_stamp, PAYLOAD_SHA);
        return 1;
    }

    char cmd[4096];
    /* Fast check: if system python already has all dependencies installed, create lightweight --system-site-packages venv first or install missing packages via pip */
#ifdef _WIN32
    snprintf(
        cmd,
        sizeof(cmd),
        "%s -c \"import qiskit, rustworkx, numpy, scipy, networkx, matplotlib, yaml\"",
        sys_py
    );
    int sys_has_all_deps = (run_proc_win32(cmd, 1) == 0);
#else
    snprintf(
        cmd,
        sizeof(cmd),
        "%s -c 'import qiskit, rustworkx, numpy, scipy, networkx, matplotlib, yaml' >/dev/null 2>&1",
        sys_py
    );
    int sys_has_all_deps = (run_shell_cmd(cmd) == 0);
#endif

    if (!path_exists(out_venv_py) || force_reinstall) {
        printf("[HetQ] Creating runtime environment at %s ...\n", venv_dir);
        fflush(stdout);
        snprintf(
            cmd,
            sizeof(cmd),
            "%s -m venv %s \"%s\"",
            sys_py,
            sys_has_all_deps ? "--system-site-packages" : "",
            venv_dir
        );
        if (run_shell_cmd(cmd) != 0) {
            if (!bootstrap_uv_and_venv(home_dir, venv_dir, app_dir)) return 0;
            write_text_file(ready_stamp, PAYLOAD_SHA);
            return 1;
        }
    }

    if (sys_has_all_deps) {
        printf("[HetQ] Linking HetQ compiler & Studio Web UI into environment...\n");
        fflush(stdout);
        snprintf(
            cmd,
            sizeof(cmd),
            "\"%s\" -m pip install --disable-pip-version-check --no-build-isolation --no-deps --force-reinstall \"%s\"",
            out_venv_py,
            app_dir
        );
        if (run_shell_cmd(cmd) != 0) {
            snprintf(cmd, sizeof(cmd), "\"%s\" -m pip install --disable-pip-version-check \"%s\"", out_venv_py, app_dir);
            if (run_shell_cmd(cmd) != 0) return 0;
        }
    } else {
        printf("[HetQ] Automatically installing all required dependencies (qiskit, rustworkx, numpy, scipy, networkx, matplotlib, pyyaml)...\n");
        fflush(stdout);
        snprintf(cmd, sizeof(cmd), "\"%s\" -m pip install --upgrade pip --quiet", out_venv_py);
        run_shell_cmd(cmd);
        snprintf(cmd, sizeof(cmd), "\"%s\" -m pip install --disable-pip-version-check \"%s\"", out_venv_py, app_dir);
        if (run_shell_cmd(cmd) != 0) {
            fprintf(stderr, "[HetQ] Error: pip dependency installation failed.\n");
            return 0;
        }
    }

    write_text_file(ready_stamp, PAYLOAD_SHA);
    return 1;
}

int main(int argc, char **argv) {
    int force_reinstall = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--launcher-info") == 0) {
            char h[1024];
            char h_esc[2048];
            resolve_hetq_home(h, sizeof(h));
            size_t j = 0;
            for (size_t k_idx = 0; h[k_idx] && j + 2 < sizeof(h_esc); k_idx++) {
                if (h[k_idx] == '\\' || h[k_idx] == '"') {
                    h_esc[j++] = '\\';
                }
                h_esc[j++] = h[k_idx];
            }
            h_esc[j] = '\0';
#ifdef _WIN32
            const char *plat = "windows-x86_64";
#elif defined(__APPLE__) && defined(__aarch64__)
            const char *plat = "macos-arm64";
#elif defined(__APPLE__)
            const char *plat = "macos-x86_64";
#else
            const char *plat = "posix";
#endif
            printf("{\"launcher\":\"HetQ Native Bootstrapper\",\"version\":\"1.0.0\",\"platform\":\"%s\",\"payload_sha256\":\"%s\",\"payload_bytes\":%zu,\"hetq_home\":\"%s\"}\n",
                   plat, PAYLOAD_SHA, PAYLOAD_LEN, h_esc);
            return 0;
        }
        if (strcmp(argv[i], "--reinstall") == 0) {
            force_reinstall = 1;
        }
        if (strcmp(argv[i], "--extract-only") == 0 && i + 1 < argc) {
            const char *dest = argv[i + 1];
            char home_tmp[1024];
            resolve_hetq_home(home_tmp, sizeof(home_tmp));
            if (!extract_payload_if_needed(home_tmp, dest, 1)) return 1;
            printf("[HetQ] Extracted full project source and Web UI to: %s\n", dest);
            return 0;
        }
    }

    char home_dir[1024];
    char app_dir[1200];
    char venv_dir[1200];
    char venv_py[1400];

    resolve_hetq_home(home_dir, sizeof(home_dir));
    snprintf(app_dir, sizeof(app_dir), "%s%sapp", home_dir, PATH_SEP);
    snprintf(venv_dir, sizeof(venv_dir), "%s%svenv", home_dir, PATH_SEP);

    if (!extract_payload_if_needed(home_dir, app_dir, force_reinstall)) {
        return 1;
    }
    if (!ensure_venv_and_dependencies(home_dir, app_dir, venv_dir, venv_py, sizeof(venv_py), force_reinstall)) {
        return 1;
    }

#ifdef _WIN32
    _putenv_s("HETQ_APP_ROOT", app_dir);
    _putenv_s("PYTHONPATH", app_dir);
    /* Build command line for CreateProcessA preserving arguments cleanly */
    char cmdline[8192];
    snprintf(cmdline, sizeof(cmdline), "\"%s\" -m hetq.cli", venv_py);
    int forwarded = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--reinstall") == 0) continue;
        strcat(cmdline, " \"");
        strcat(cmdline, argv[i]);
        strcat(cmdline, "\"");
        forwarded++;
    }
    if (forwarded == 0) {
        strcat(cmdline, " studio");
    }
    return run_proc_win32(cmdline, 0);
#else
    setenv("HETQ_APP_ROOT", app_dir, 1);
    setenv("PYTHONPATH", app_dir, 1);
    char **exec_args = (char **)calloc((size_t)(argc + 5), sizeof(char *));
    int k = 0;
    exec_args[k++] = venv_py;
    exec_args[k++] = "-m";
    exec_args[k++] = "hetq.cli";
    int forwarded = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--reinstall") == 0) continue;
        exec_args[k++] = argv[i];
        forwarded++;
    }
    if (forwarded == 0) {
        exec_args[k++] = "studio";
    }
    exec_args[k] = NULL;
    execv(venv_py, exec_args);
    perror("[HetQ] execv failed");
    return 1;
#endif
}
'''


PYTHON_PORTABLE_UI_LAUNCHER = '''#!/usr/bin/env python3
"""
HetQ Compiler Studio — Self-Bootstrapping Portable Python Web UI Launcher.

Run directly on Windows, macOS, or Linux:
    python hetq_studio_launcher.py

Automatically checks and installs any missing Python dependencies (`qiskit`,
`rustworkx`, `numpy`, `scipy`, `networkx`, `matplotlib`, `pyyaml`) and launches
the HetQ Compiler Studio Web UI in your browser.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

REQUIRED_PACKAGES = [
    ("qiskit", "qiskit>=1.0.0"),
    ("rustworkx", "rustworkx>=0.14.0"),
    ("numpy", "numpy>=1.24.0"),
    ("scipy", "scipy>=1.10.0"),
    ("networkx", "networkx>=3.0"),
    ("matplotlib", "matplotlib>=3.7.0"),
    ("yaml", "pyyaml>=6.0"),
]


def ensure_dependencies() -> None:
    missing = [
        spec for mod_name, spec in REQUIRED_PACKAGES
        if importlib.util.find_spec(mod_name) is None
    ]
    if missing:
        print(f"[HetQ] Installing missing dependencies: {', '.join(missing)} ...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *missing]
        )


def main() -> int:
    ensure_dependencies()
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent):
        if (candidate / "hetq" / "__init__.py").exists():
            sys.path.insert(0, str(candidate))
            break
    from hetq.cli import main as hetq_main

    argv = sys.argv[1:] if len(sys.argv) > 1 else ["studio"]
    return hetq_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_payload_tar_gz(repo_root: Path) -> Tuple[bytes, str]:
    """Create deterministic compressed tar.gz containing `hetq/`, `examples/`, metadata, and summary CSV."""
    buf = io.BytesIO()
    include_paths: List[Tuple[Path, str]] = [
        (repo_root / "pyproject.toml", "pyproject.toml"),
        (repo_root / "README.md", "README.md"),
        (repo_root / "LICENSE", "LICENSE"),
    ]
    summary_csv = repo_root / "results" / "benchmark_summary.csv"
    if summary_csv.exists():
        include_paths.append((summary_csv, "results/benchmark_summary.csv"))

    for sub in ("hetq", "examples"):
        root_sub = repo_root / sub
        for p in sorted(root_sub.rglob("*")):
            if p.is_dir():
                continue
            if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                continue
            rel = p.relative_to(repo_root).as_posix()
            include_paths.append((p, rel))

    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tf:
        for src_path, arcname in include_paths:
            if not src_path.exists():
                continue
            data = src_path.read_bytes()
            ti = tarfile.TarInfo(name=arcname)
            ti.size = len(data)
            ti.mtime = 1735689600
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(data))

    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    return raw, sha


def format_c_hex_array(data: bytes) -> str:
    lines = []
    for i in range(0, len(data), 20):
        chunk = data[i : i + 20]
        lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk))
    return ",\n".join(lines)


def create_macos_universal_binary(x64_bytes: bytes, arm64_bytes: bytes) -> bytes:
    """
    Fuse `x86_64-macos` and `aarch64-macos` Mach-O slices into an Apple Universal
    Fat Binary (`FAT_MAGIC = 0xCAFEBABE`, 16 KB `2^14` page alignment per slice).
    """
    alignment = 1 << 14  # 16,384 bytes required for macOS arm64 page alignment

    def align_up(val: int, align: int) -> int:
        return (val + align - 1) & ~(align - 1)

    header_len = 8 + 2 * 20
    off_x64 = align_up(header_len, alignment)
    off_arm64 = align_up(off_x64 + len(x64_bytes), alignment)

    CPU_TYPE_X86_64 = 0x01000007
    CPU_SUBTYPE_X86_64_ALL = 0x00000003
    CPU_TYPE_ARM64 = 0x0100000C
    CPU_SUBTYPE_ARM64_ALL = 0x00000000

    fat_hdr = struct.pack(">II", 0xCAFEBABE, 2)
    arch_x64 = struct.pack(
        ">IIIII",
        CPU_TYPE_X86_64,
        CPU_SUBTYPE_X86_64_ALL,
        off_x64,
        len(x64_bytes),
        14,
    )
    arch_arm64 = struct.pack(
        ">IIIII",
        CPU_TYPE_ARM64,
        CPU_SUBTYPE_ARM64_ALL,
        off_arm64,
        len(arm64_bytes),
        14,
    )

    out = bytearray(off_arm64 + len(arm64_bytes))
    out[0:8] = fat_hdr
    out[8:28] = arch_x64
    out[28:48] = arch_arm64
    out[off_x64 : off_x64 + len(x64_bytes)] = x64_bytes
    out[off_arm64 : off_arm64 + len(arm64_bytes)] = arm64_bytes
    return bytes(out)


def build_macos_zip_bundle(
    universal_bin: bytes,
    out_zip: Path,
    command_script: str,
) -> None:
    """Create `HetQ-Mac-Universal.zip` containing `HetQ Studio.app`, `HetQ-Mac`, and `HetQ-Mac.command` with `0755` permissions."""
    info_plist = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDisplayName</key>
    <string>HetQ Studio</string>
    <key>CFBundleExecutable</key>
    <string>HetQ-Mac</string>
    <key>CFBundleIdentifier</key>
    <string>org.heisenberg.hetq.studio</string>
    <key>CFBundleName</key>
    <string>HetQ Studio</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0.0</string>
    <key>CFBundleVersion</key>
    <string>1.0.0</string>
    <key>LSMinimumSystemVersion</key>
    <string>11.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
"""

    def add_zip_entry(zf: zipfile.ZipFile, arc_path: str, data: bytes, mode: int) -> None:
        zi = zipfile.ZipInfo(arc_path, date_time=(2026, 11, 26, 12, 0, 0))
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.create_system = 3  # UNIX so macOS Finder / unzip honors chmod 0755!
        zi.external_attr = (stat.S_IFREG | mode) << 16
        zf.writestr(zi, data)

    readme_mac = (
        "HetQ Compiler Studio for macOS (Apple Silicon arm64 + Intel x86_64 Universal)\n"
        "=============================================================================\n\n"
        "Option 1 (Double-Click Terminal Launcher):\n"
        "  Double-click `HetQ-Mac.command` in Finder.\n"
        "  (If macOS Gatekeeper prompts on first download, right-click -> Open, or run:\n"
        "   xattr -cr . && ./HetQ-Mac)\n\n"
        "Option 2 (macOS Application Bundle):\n"
        "  Double-click `HetQ Studio.app`.\n\n"
        "Option 3 (CLI & Web UI from Terminal):\n"
        "  ./HetQ-Mac                         # Auto-installs deps & opens Studio Web UI\n"
        "  ./HetQ-Mac studio --port 8080      # Launch Studio Web UI on custom port\n"
        "  ./HetQ-Mac compile my_circuit.qasm # Compile any OpenQASM 2.0/3.0 circuit\n"
        "  ./HetQ-Mac doctor                  # Check environment health\n"
    ).encode("utf-8")

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        add_zip_entry(zf, "HetQ-Mac", universal_bin, 0o755)
        add_zip_entry(zf, "HetQ-Mac.command", command_script.encode("utf-8"), 0o755)
        add_zip_entry(zf, "HetQ Studio.app/Contents/Info.plist", info_plist.encode("utf-8"), 0o644)
        add_zip_entry(zf, "HetQ Studio.app/Contents/MacOS/HetQ-Mac", universal_bin, 0o755)
        add_zip_entry(zf, "README-macOS.txt", readme_mac, 0o644)


def main() -> int:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    payload_bytes, payload_sha = build_payload_tar_gz(REPO_ROOT)
    print(f"[Build] Embedded payload archive: {len(payload_bytes):,} bytes (sha={payload_sha})")

    c_code = (
        C_LAUNCHER_TEMPLATE.replace("__PAYLOAD_SHA__", payload_sha)
        .replace("__PAYLOAD_LEN__", str(len(payload_bytes)))
        .replace("__PAYLOAD_HEX__", format_c_hex_array(payload_bytes))
    )

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp = Path(tmp_str)
        c_file = tmp / "hetq_launcher.c"
        c_file.write_text(c_code, encoding="utf-8")

        win_exe = DIST_DIR / "HetQ-Windows.exe"
        mac_arm = tmp / "HetQ-Mac-arm64"
        mac_x64 = tmp / "HetQ-Mac-x86_64"

        print("[Build] Compiling native Windows x86_64 executable (`HetQ-Windows.exe`)...")
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "ziglang",
                "cc",
                "-target",
                "x86_64-windows-gnu",
                "-O2",
                "-s",
                str(c_file),
                "-o",
                str(win_exe),
            ]
        )

        print("[Build] Compiling native macOS Apple Silicon arm64 slice...")
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "ziglang",
                "cc",
                "-target",
                "aarch64-macos",
                "-O2",
                str(c_file),
                "-o",
                str(mac_arm),
            ]
        )

        print("[Build] Compiling native macOS Intel x86_64 slice...")
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "ziglang",
                "cc",
                "-target",
                "x86_64-macos",
                "-O2",
                str(c_file),
                "-o",
                str(mac_x64),
            ]
        )

        universal_bytes = create_macos_universal_binary(
            x64_bytes=mac_x64.read_bytes(),
            arm64_bytes=mac_arm.read_bytes(),
        )
        mac_universal_path = DIST_DIR / "HetQ-Mac"
        mac_universal_path.write_bytes(universal_bytes)

    command_script = (
        "#!/bin/bash\n"
        "set -e\n"
        'DIR="$(cd "$(dirname "$0")" && pwd)"\n'
        'chmod +x "$DIR/HetQ-Mac" 2>/dev/null || true\n'
        'xattr -d com.apple.quarantine "$DIR/HetQ-Mac" 2>/dev/null || true\n'
        'exec "$DIR/HetQ-Mac" "$@"\n'
    )
    mac_cmd_path = DIST_DIR / "HetQ-Mac.command"
    mac_cmd_path.write_text(command_script, encoding="utf-8", newline="\n")

    mac_zip_path = DIST_DIR / "HetQ-Mac-Universal.zip"
    build_macos_zip_bundle(
        universal_bin=universal_bytes,
        out_zip=mac_zip_path,
        command_script=command_script,
    )

    # Portable Python Web UI script (both in root and dist/)
    py_launcher_dist = DIST_DIR / "hetq_studio_launcher.py"
    py_launcher_root = REPO_ROOT / "hetq_studio_launcher.py"
    py_launcher_dist.write_text(PYTHON_PORTABLE_UI_LAUNCHER, encoding="utf-8", newline="\n")
    py_launcher_root.write_text(PYTHON_PORTABLE_UI_LAUNCHER, encoding="utf-8", newline="\n")

    # Export offline standalone HTML snapshot into results/ and dist/
    sys.path.insert(0, str(REPO_ROOT))
    from hetq.studio.server import export_standalone_studio_html

    studio_html_dist = export_standalone_studio_html(DIST_DIR / "HetQ-Compiler-Studio.html", repo_root=REPO_ROOT)
    shutil.copy2(studio_html_dist, REPO_ROOT / "results" / "hetq_compiler_studio.html")

    print("\n[Build Complete]")
    for f in (win_exe, mac_universal_path, mac_cmd_path, mac_zip_path, py_launcher_dist, studio_html_dist):
        print(f"  -> {f.name:28s} : {f.stat().st_size:>10,} bytes  ({f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
