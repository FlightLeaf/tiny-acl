"""Offline C99 Host Gate Verification Runner (Gate A — Round 2 Rectification).

Compiles and runs all 5 standalone C99 targets with strict ISO C99 flags
(`-std=c99 -O3 -Wall -Wextra -Werror -pedantic`) using the committed independent
golden headers (zero Python regeneration required!), across both GCC and Clang
(when available), plus a negative compile-time guard test proving mismatched
golden headers are rejected at compile time.

Writes verbatim output to `docs/logs/host_gate_g4_all_raw.log`.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MCU_DIR = ROOT / "firmware" / "tinyacl_mcu"
LOG_PATH = ROOT / "docs" / "logs" / "host_gate_g4_all_raw.log"

CFLAGS = ["-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", "-pedantic"]


def _find_compiler(candidates: list[str]) -> str | None:
    for c in candidates:
        if Path(c).exists():
            return c
        found = shutil.which(c)
        if found:
            return found
    return None


def main() -> None:
    gcc = _find_compiler([r"D:\mingw64\bin\gcc.exe", "gcc"])
    clang = _find_compiler([r"D:\mingw64\bin\clang.exe", r"C:\Program Files\LLVM\bin\clang.exe", "clang"])
    if not gcc:
        raise RuntimeError("GCC compiler not found!")

    compilers = [("GCC", gcc)]
    if clang:
        compilers.append(("Clang", clang))

    targets = [
        (
            "test_d179",
            ["-DTINYACL_MAX_D=179", "-DTINYACL_MAX_K=100", "-DTINYACL_PROTO_BITS=7",
             '-DTINYACL_GOLDEN_HEADER="tinyacl_v3_golden_d179_q7.h"'],
            ["tinyacl_v3.c", "tinyacl_flash_sim.c", "test_host_bitexact.c"],
        ),
        (
            "test_d192",
            ["-DTINYACL_MAX_D=192", "-DTINYACL_MAX_K=100", "-DTINYACL_PROTO_BITS=7",
             '-DTINYACL_GOLDEN_HEADER="tinyacl_v3_golden_d192_q7.h"'],
            ["tinyacl_v3.c", "tinyacl_flash_sim.c", "test_host_bitexact.c"],
        ),
        (
            "test_d192_q15",
            ["-DTINYACL_MAX_D=192", "-DTINYACL_MAX_K=100", "-DTINYACL_PROTO_BITS=15",
             '-DTINYACL_GOLDEN_HEADER="tinyacl_v3_golden_d192_q15.h"'],
            ["tinyacl_v3.c", "tinyacl_flash_sim.c", "test_host_bitexact.c"],
        ),
        (
            "test_bench_nowram",
            ["-DTINYACL_HOST_SIM", "-DTINYACL_BENCH_NO_W_RAM", "-DTINYACL_REQUIRE_EXACT_D",
             "-DTINYACL_MAX_D=179", "-DTINYACL_MAX_K=100", "-DTINYACL_PROTO_BITS=7",
             '-DTINYACL_GOLDEN_HEADER="tinyacl_v3_golden_d179_q7.h"'],
            ["tinyacl_v3.c", "tinyacl_flash_sim.c", "tinyacl_stm32_bench.c", "host_bench_runner.c"],
        ),
        (
            "test_e8_val",
            ["-DTINYACL_HOST_SIM", "-DTINYACL_BENCH_NO_W_RAM", "-DTINYACL_REQUIRE_EXACT_D",
             "-DTINYACL_ENABLE_E8_REAL_STREAM",
             "-DTINYACL_MAX_D=179", "-DTINYACL_MAX_K=100", "-DTINYACL_PROTO_BITS=7",
             '-DTINYACL_GOLDEN_HEADER="tinyacl_v3_golden_d179_q7.h"'],
            ["tinyacl_v3.c", "tinyacl_flash_sim.c", "tinyacl_stm32_bench.c",
             "tinyacl_e8_real_data.c", "host_bench_runner.c"],
        ),
    ]

    log_lines: list[str] = [
        "# Offline C99 Host Gate G4/G7a/E8-Val Verbatim Verification Log (Gate A — Round 2)",
        "# Generated strictly offline from committed independent golden headers (zero Python regeneration).",
        "",
    ]

    for comp_name, comp_bin in compilers:
        ver = subprocess.run([comp_bin, "--version"], capture_output=True, text=True, check=True)
        ver_first = ver.stdout.splitlines()[0] if ver.stdout else comp_bin
        log_lines.append(f"======================================================================")
        log_lines.append(f"COMPILER: {comp_name} ({ver_first})")
        log_lines.append(f"======================================================================")

        for tname, defs, srcs in targets:
            exe = MCU_DIR / f"_tmp_{comp_name.lower()}_{tname}.exe"
            cmd = [comp_bin, *CFLAGS, *defs, f"-I{MCU_DIR}", *[str(MCU_DIR / s) for s in srcs], "-o", str(exe), "-lm"]
            log_lines.append(f"\n>>> [{comp_name} :: {tname}]")
            comp = subprocess.run(cmd, capture_output=True, text=True)
            if comp.returncode != 0:
                print(comp.stdout, comp.stderr, file=sys.stderr)
                raise RuntimeError(f"Compile failed for {comp_name} :: {tname}")
            if comp.stderr.strip():
                raise RuntimeError(f"Unexpected warnings in {comp_name} :: {tname}:\n{comp.stderr}")

            run = subprocess.run([str(exe)], capture_output=True, text=True)
            exe.unlink(missing_ok=True)
            log_lines.append(run.stdout.rstrip())
            if run.returncode != 0:
                print(run.stdout, run.stderr, file=sys.stderr)
                raise RuntimeError(f"Runtime Gate FAILED for {comp_name} :: {tname}")

        # Negative compile-time guard test: mismatched golden MUST fail at compile time!
        neg_cmd = [
            comp_bin, *CFLAGS,
            "-DTINYACL_MAX_D=192", "-DTINYACL_MAX_K=100", "-DTINYACL_PROTO_BITS=15",
            '-DTINYACL_GOLDEN_HEADER="tinyacl_v3_golden_d179_q7.h"',
            f"-I{MCU_DIR}", "-fsyntax-only", str(MCU_DIR / "test_host_bitexact.c"),
        ]
        neg = subprocess.run(neg_cmd, capture_output=True, text=True)
        if neg.returncode == 0:
            raise RuntimeError(f"Negative guard test unexpectedly succeeded on {comp_name}!")
        first_err = next((ln for ln in neg.stderr.splitlines() if "error:" in ln.lower()), neg.stderr.strip())
        log_lines.append(f"\n>>> [{comp_name} :: negative_mismatch_guard] PASS (rejected at compile time: {first_err})")
        log_lines.append("")

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"[Gate A] ALL {len(compilers)} compilers x {len(targets)} targets + negative guards PASSED (0 warnings)!")
    print(f"[Gate A] Verbatim log saved to {LOG_PATH}")


if __name__ == "__main__":
    main()
