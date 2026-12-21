"""Offline C99 Host Gate Verification Runner (Gate A + Gate R56-B2/R3-C Upgrade).

Compiles and runs ALL 8 standalone C99 targets with strict ISO C99 flags
(`-std=c99 -O3 -Wall -Wextra -Werror -pedantic`) using the committed independent
golden headers (zero Python regeneration required!), across BOTH GCC and Clang:
  1. test_d179           (D=179, Q15/Q7,  QA-OAS-Cum c_q'=1.0)
  2. test_d192           (D=192, Q15/Q7,  QA-OAS-Cum c_q'=1.0)
  3. test_d192_q15       (D=192, Q15/Q15, QA-OAS-Cum c_q'=1.0)
  4. test_d192_q7q7      (D=192, Q7/Q7,   QA-OAS-Cum c_q'=1.0, <128 KB mode!)
  5. test_q7_cum_stress  (D=192, Q7/Q7,   T=100 micro-batch stress: Cum 0 retries vs OAS-only >0)
  6. test_q7_single_fail (D=192, Q7/Q7,   T=100 micro-batch stress: legacy single-shot c_q=2 breaks!)
  7. test_bench_nowram   (D=179, Q15/Q7,  Zero-W-RAM Flash XIP benchmark)
  8. test_e8_val         (D=179, Q15/Q7,  10-task real CIFAR-100 E8-Val stream)
Plus 3 compile-time negative mismatch guards (dim/proto mismatch, cov-bits mismatch, cum-mode mismatch).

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
            ["-DTINYACL_MAX_D=179", "-DTINYACL_MAX_K=100", "-DTINYACL_COV_BITS=15",
             "-DTINYACL_PROTO_BITS=7", "-DTINYACL_USE_CUM_WIGNER=1",
             '-DTINYACL_GOLDEN_HEADER="tinyacl_v3_golden_d179_q7.h"'],
            ["tinyacl_v3.c", "tinyacl_flash_sim.c", "test_host_bitexact.c"],
        ),
        (
            "test_d192",
            ["-DTINYACL_MAX_D=192", "-DTINYACL_MAX_K=100", "-DTINYACL_COV_BITS=15",
             "-DTINYACL_PROTO_BITS=7", "-DTINYACL_USE_CUM_WIGNER=1",
             '-DTINYACL_GOLDEN_HEADER="tinyacl_v3_golden_d192_q7.h"'],
            ["tinyacl_v3.c", "tinyacl_flash_sim.c", "test_host_bitexact.c"],
        ),
        (
            "test_d192_q15",
            ["-DTINYACL_MAX_D=192", "-DTINYACL_MAX_K=100", "-DTINYACL_COV_BITS=15",
             "-DTINYACL_PROTO_BITS=15", "-DTINYACL_USE_CUM_WIGNER=1",
             '-DTINYACL_GOLDEN_HEADER="tinyacl_v3_golden_d192_q15.h"'],
            ["tinyacl_v3.c", "tinyacl_flash_sim.c", "test_host_bitexact.c"],
        ),
        (
            "test_d192_q7q7",
            ["-DTINYACL_MAX_D=192", "-DTINYACL_MAX_K=100", "-DTINYACL_COV_BITS=7",
             "-DTINYACL_PROTO_BITS=7", "-DTINYACL_USE_CUM_WIGNER=1",
             '-DTINYACL_GOLDEN_HEADER="tinyacl_v3_golden_d192_q7q7.h"'],
            ["tinyacl_v3.c", "tinyacl_flash_sim.c", "test_host_bitexact.c"],
        ),
        (
            "test_q7_cum_stress",
            ["-DTINYACL_MAX_D=192", "-DTINYACL_MAX_K=100", "-DTINYACL_COV_BITS=7",
             "-DTINYACL_PROTO_BITS=7", "-DTINYACL_USE_CUM_WIGNER=1"],
            ["tinyacl_v3.c", "tinyacl_flash_sim.c", "test_q7_cum_stress.c"],
        ),
        (
            "test_q7_single_fail",
            ["-DTINYACL_MAX_D=192", "-DTINYACL_MAX_K=100", "-DTINYACL_COV_BITS=7",
             "-DTINYACL_PROTO_BITS=7", "-DTINYACL_USE_CUM_WIGNER=0"],
            ["tinyacl_v3.c", "tinyacl_flash_sim.c", "test_q7_cum_stress.c"],
        ),
        (
            "test_bench_nowram",
            ["-DTINYACL_HOST_SIM", "-DTINYACL_BENCH_NO_W_RAM", "-DTINYACL_REQUIRE_EXACT_D",
             "-DTINYACL_MAX_D=179", "-DTINYACL_MAX_K=100", "-DTINYACL_COV_BITS=15",
             "-DTINYACL_PROTO_BITS=7", "-DTINYACL_USE_CUM_WIGNER=1",
             '-DTINYACL_GOLDEN_HEADER="tinyacl_v3_golden_d179_q7.h"'],
            ["tinyacl_v3.c", "tinyacl_flash_sim.c", "tinyacl_stm32_bench.c", "host_bench_runner.c"],
        ),
        (
            "test_e8_val",
            ["-DTINYACL_HOST_SIM", "-DTINYACL_BENCH_NO_W_RAM", "-DTINYACL_REQUIRE_EXACT_D",
             "-DTINYACL_ENABLE_E8_REAL_STREAM",
             "-DTINYACL_MAX_D=179", "-DTINYACL_MAX_K=100", "-DTINYACL_COV_BITS=15",
             "-DTINYACL_PROTO_BITS=7", "-DTINYACL_USE_CUM_WIGNER=1",
             '-DTINYACL_GOLDEN_HEADER="tinyacl_v3_golden_d179_q7.h"'],
            ["tinyacl_v3.c", "tinyacl_flash_sim.c", "tinyacl_stm32_bench.c",
             "tinyacl_e8_real_data.c", "host_bench_runner.c"],
        ),
    ]

    neg_guards = [
        (
            "negative_dim_proto_mismatch",
            ["-DTINYACL_MAX_D=192", "-DTINYACL_MAX_K=100", "-DTINYACL_COV_BITS=15",
             "-DTINYACL_PROTO_BITS=15", "-DTINYACL_USE_CUM_WIGNER=1",
             '-DTINYACL_GOLDEN_HEADER="tinyacl_v3_golden_d179_q7.h"'],
        ),
        (
            "negative_cov_bits_mismatch",
            ["-DTINYACL_MAX_D=192", "-DTINYACL_MAX_K=100", "-DTINYACL_COV_BITS=15",
             "-DTINYACL_PROTO_BITS=7", "-DTINYACL_USE_CUM_WIGNER=1",
             '-DTINYACL_GOLDEN_HEADER="tinyacl_v3_golden_d192_q7q7.h"'],
        ),
        (
            "negative_cum_mode_mismatch",
            ["-DTINYACL_MAX_D=192", "-DTINYACL_MAX_K=100", "-DTINYACL_COV_BITS=7",
             "-DTINYACL_PROTO_BITS=7", "-DTINYACL_USE_CUM_WIGNER=0",
             '-DTINYACL_GOLDEN_HEADER="tinyacl_v3_golden_d192_q7q7.h"'],
        ),
    ]

    log_lines: list[str] = [
        "# Offline C99 Host Gate G4/G7a/R3-C/E8-Val Verbatim Verification Log (Gate R56-B2 + R3-C)",
        "# Generated strictly offline from committed independent golden headers (zero Python regeneration).",
        "",
    ]

    for comp_name, comp_bin in compilers:
        ver = subprocess.run([comp_bin, "--version"], capture_output=True, text=True, check=True)
        ver_first = ver.stdout.splitlines()[0] if ver.stdout else comp_bin
        log_lines.append("======================================================================")
        log_lines.append(f"COMPILER: {comp_name} ({ver_first})")
        log_lines.append("======================================================================")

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

        for gname, defs in neg_guards:
            neg_cmd = [
                comp_bin, *CFLAGS, *defs,
                f"-I{MCU_DIR}", "-fsyntax-only", str(MCU_DIR / "test_host_bitexact.c"),
            ]
            neg = subprocess.run(neg_cmd, capture_output=True, text=True)
            if neg.returncode == 0:
                raise RuntimeError(f"Negative guard {gname} unexpectedly succeeded on {comp_name}!")
            first_err = next((ln for ln in neg.stderr.splitlines() if "error:" in ln.lower()), neg.stderr.strip())
            log_lines.append(f"\n>>> [{comp_name} :: {gname}] PASS (rejected at compile time: {first_err})")
        log_lines.append("")

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"[Gate A + R3-C] ALL {len(compilers)} compilers x {len(targets)} targets + {len(neg_guards)} negative guards PASSED (0 warnings)!")
    print(f"[Gate A + R3-C] Verbatim log saved to {LOG_PATH}")


if __name__ == "__main__":
    main()
