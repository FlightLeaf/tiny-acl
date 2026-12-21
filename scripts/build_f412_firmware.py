"""CLI Build, Stack-Usage Audit & Flash Helper for NUCLEO-F412ZG (`stm32f412_tinyacl`).

Builds any TinyACL v3.0 configuration (`d192_q7q7`, `d192_q15`, `d192_q7`, `d179_q7`,
or `dense_slda_q15`) using STM32CubeIDE's bundled `arm-none-eabi-gcc` (14.3.rel1) with
identical Cortex-M4F flags (`-O3 -mfpu=fpv4-sp-d16 -mfloat-abi=hard --specs=nano.specs`),
audits `.su` per-function stack frames (`< 2,048 B` for all application functions) and
`arm-none-eabi-size` RAM/Flash budgets, and optionally flashes via `STM32_Programmer_CLI`.
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT / "firmware" / "stm32f412_tinyacl"

CONFIGS: Dict[str, Dict[str, object]] = {
    "d192_q7q7": {
        "defs": [
            "TINYACL_MAX_D=192", "TINYACL_MAX_K=100",
            "TINYACL_COV_BITS=7", "TINYACL_PROTO_BITS=7",
            "TINYACL_USE_CUM_WIGNER=1",
            "TINYACL_BENCH_NO_W_RAM", "TINYACL_REQUIRE_EXACT_D",
        ],
        "sram_limit_kb": 128.0,
        "include_dscnn": True,
    },
    "d192_q15": {
        "defs": [
            "TINYACL_MAX_D=192", "TINYACL_MAX_K=100",
            "TINYACL_COV_BITS=15", "TINYACL_PROTO_BITS=15",
            "TINYACL_USE_CUM_WIGNER=1",
            "TINYACL_BENCH_NO_W_RAM", "TINYACL_REQUIRE_EXACT_D",
        ],
        "sram_limit_kb": 256.0,
        "include_dscnn": True,
    },
    "d192_q7": {
        "defs": [
            "TINYACL_MAX_D=192", "TINYACL_MAX_K=100",
            "TINYACL_COV_BITS=15", "TINYACL_PROTO_BITS=7",
            "TINYACL_USE_CUM_WIGNER=1",
            "TINYACL_BENCH_NO_W_RAM", "TINYACL_REQUIRE_EXACT_D",
        ],
        "sram_limit_kb": 256.0,
        "include_dscnn": True,
    },
    "d179_q7": {
        "defs": [
            "TINYACL_MAX_D=179", "TINYACL_MAX_K=100",
            "TINYACL_COV_BITS=15", "TINYACL_PROTO_BITS=7",
            "TINYACL_USE_CUM_WIGNER=1",
            "TINYACL_BENCH_NO_W_RAM", "TINYACL_REQUIRE_EXACT_D",
        ],
        "sram_limit_kb": 256.0,
        "include_dscnn": False,
    },
    "dense_slda_q15": {
        "defs": [
            "TINYACL_MAX_D=192", "TINYACL_MAX_K=100",
            "TINYACL_COV_BITS=15", "TINYACL_PROTO_BITS=15",
            "TINYACL_USE_CUM_WIGNER=1",
            "TINYACL_F4_DENSE_BASELINE_ONLY=1",
            "TINYACL_BENCH_NO_W_RAM", "TINYACL_REQUIRE_EXACT_D",
        ],
        "sram_limit_kb": 256.0,
        "include_dscnn": False,
        "dense_only": True,
    },
    "dense_slda_full_oom": {
        "defs": [
            "TINYACL_MAX_D=192", "TINYACL_MAX_K=100",
            "TINYACL_COV_BITS=15", "TINYACL_PROTO_BITS=15",
            "TINYACL_USE_CUM_WIGNER=1",
            "TINYACL_F4_DENSE_BASELINE_ONLY=1",
            "TINYACL_F4_DENSE_FULL_L=1",
            "TINYACL_BENCH_NO_W_RAM", "TINYACL_REQUIRE_EXACT_D",
        ],
        "sram_limit_kb": 256.0,
        "include_dscnn": False,
        "dense_only": True,
        "expect_oom": True,
    },
}


def find_tool(pattern_list: List[str], name: str) -> Path:
    for pat in pattern_list:
        hits = sorted(glob.glob(pat))
        if hits:
            return Path(hits[-1])
    raise FileNotFoundError(f"Could not locate {name} in STM32CubeIDE install paths.")


def get_toolchain() -> Tuple[Path, Path, Path]:
    gcc = find_tool([
        r"D:\ST\STM32CubeIDE*\STM32CubeIDE\plugins\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.*\tools\bin\arm-none-eabi-gcc.exe",
        r"C:\ST\STM32CubeIDE*\STM32CubeIDE\plugins\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.*\tools\bin\arm-none-eabi-gcc.exe",
    ], "arm-none-eabi-gcc")
    size_bin = gcc.parent / "arm-none-eabi-size.exe"
    prog = find_tool([
        r"D:\ST\STM32CubeIDE*\STM32CubeIDE\plugins\com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.*\tools\bin\STM32_Programmer_CLI.exe",
        r"C:\ST\STM32CubeIDE*\STM32CubeIDE\plugins\com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.*\tools\bin\STM32_Programmer_CLI.exe",
        r"C:\Program Files\STMicroelectronics\STM32Cube\STM32CubeProgrammer\bin\STM32_Programmer_CLI.exe",
    ], "STM32_Programmer_CLI")
    return gcc, size_bin, prog


def collect_sources(cfg: Dict[str, object]) -> Tuple[List[Path], List[Path]]:
    core_src = PROJ / "Core" / "Src"
    hal_src = PROJ / "Drivers" / "STM32F4xx_HAL_Driver" / "Src"
    startup = PROJ / "Core" / "Startup" / "startup_stm32f412zgtx.s"

    dense_only = bool(cfg.get("dense_only", False))
    inc_dscnn = bool(cfg.get("include_dscnn", True))

    user_c = [
        core_src / "stm32f4xx_hal_msp.c",
        core_src / "stm32f4xx_it.c",
        core_src / "syscalls.c",
        core_src / "sysmem.c",
        core_src / "system_stm32f4xx.c",
        core_src / "vcp_printf.c",
    ]
    if dense_only:
        user_c.append(core_src / "tinyacl_f4_dense_baseline.c")
    else:
        user_c.extend([
            core_src / "main.c",
            core_src / "tinyacl_f4_p3_suite.c",
            core_src / "tinyacl_flash_f4.c",
            core_src / "tinyacl_stm32_bench.c",
            core_src / "tinyacl_v3.c",
        ])
        if inc_dscnn:
            user_c.extend([
                core_src / "tiny_dscnn_int8.c",
                core_src / "tiny_dscnn_weights.c",
            ])

    hal_c = sorted(p for p in hal_src.glob("*.c") if not p.name.endswith("_template.c"))
    return user_c, hal_c + [startup]


def run_cmd(cmd: List[str], cwd: Path, allow_fail: bool = False) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 and not allow_fail:
        print("CMD FAILED:", " ".join(cmd), file=sys.stderr)
        print(r.stdout or "", file=sys.stderr)
        print(r.stderr or "", file=sys.stderr)
        raise RuntimeError(f"Command exited {r.returncode}")
    return r


def build_config(cfg_name: str, gcc: Path, size_bin: Path) -> Tuple[Path, str]:
    cfg = CONFIGS[cfg_name]
    out_dir = PROJ / f"build_{cfg_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    user_c, other_srcs = collect_sources(cfg)
    inc_flags = [
        f"-I{PROJ / 'Core' / 'Inc'}",
        f"-I{PROJ / 'Drivers' / 'STM32F4xx_HAL_Driver' / 'Inc'}",
        f"-I{PROJ / 'Drivers' / 'STM32F4xx_HAL_Driver' / 'Inc' / 'Legacy'}",
        f"-I{PROJ / 'Drivers' / 'CMSIS' / 'Device' / 'ST' / 'STM32F4xx' / 'Include'}",
        f"-I{PROJ / 'Drivers' / 'CMSIS' / 'Include'}",
    ]
    def_flags = ["-DUSE_HAL_DRIVER", "-DSTM32F412Zx"] + [f"-D{d}" for d in cfg["defs"]]
    common_flags = [
        "-mcpu=cortex-m4", "-std=gnu11", "-O3",
        "-ffunction-sections", "-fdata-sections",
        "-Wall", "-fstack-usage", "-ftls-model=local-exec",
        "--specs=nano.specs", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard", "-mthumb",
    ]

    objs: List[Path] = []
    su_files: List[Path] = []

    print(f"\n=== [Build F412ZG: {cfg_name}] ===")
    for src in user_c:
        obj = out_dir / (src.stem + ".o")
        cmd = [str(gcc), str(src)] + common_flags + def_flags + inc_flags + ["-c", "-o", str(obj)]
        r = run_cmd(cmd, out_dir)
        if r.stderr.strip():
            print(f"[WARN {src.name}]\n{r.stderr.strip()}")
        objs.append(obj)
        su = out_dir / (src.stem + ".su")
        if su.exists():
            su_files.append(su)

    for src in other_srcs:
        obj = out_dir / (src.stem + ".o")
        if src.suffix == ".s":
            cmd = [str(gcc), "-mcpu=cortex-m4", "-c", "-x", "assembler-with-cpp",
                   "--specs=nano.specs", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard", "-mthumb",
                   str(src), "-o", str(obj)]
        else:
            cmd = [str(gcc), str(src)] + common_flags + def_flags + inc_flags + ["-c", "-o", str(obj)]
        run_cmd(cmd, out_dir)
        objs.append(obj)

    elf = out_dir / f"stm32f412_{cfg_name}.elf"
    map_f = out_dir / f"stm32f412_{cfg_name}.map"
    ld = PROJ / "STM32F412ZGTX_FLASH.ld"
    link_cmd = [
        str(gcc), "-o", str(elf),
    ] + [str(o) for o in objs] + [
        "-mcpu=cortex-m4", f"-T{ld}",
        "--specs=nosys.specs", f"-Wl,-Map={map_f}",
        "-Wl,--gc-sections", "-static", "-u", "_printf_float",
        "-z", "noexecstack", "--specs=nano.specs",
        "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard", "-mthumb",
        "-Wl,--start-group", "-lc", "-lm", "-Wl,--end-group",
    ]
    expect_oom = bool(cfg.get("expect_oom", False))
    r_link = run_cmd(link_cmd, out_dir, allow_fail=expect_oom)
    if expect_oom:
        if r_link.returncode == 0:
            raise RuntimeError(f"{cfg_name} unexpectedly linked (expected RAM overflow!)")
        msg = (r_link.stderr or r_link.stdout).strip()
        print(f"[Expected Linker OOM Confirmed]\n{msg}")
        return elf, msg

    # Size report
    r_sz = run_cmd([str(size_bin), str(elf)], out_dir)
    lines = r_sz.stdout.strip().splitlines()
    print(r_sz.stdout.strip())
    parts = lines[-1].split()
    text_b, data_b, bss_b = int(parts[0]), int(parts[1]), int(parts[2])
    app_flash_kb = (text_b + data_b) / 1024.0
    total_ram_kb = (data_b + bss_b) / 1024.0
    limit_kb = float(cfg["sram_limit_kb"])
    print(f"[Budget Audit] App Flash = {text_b + data_b} B ({app_flash_kb:.2f} KB / 512 KB: {'PASS' if app_flash_kb <= 512.0 else 'FAIL'})")
    print(f"[Budget Audit] Static RAM (incl. 8KB stack, 0B heap) = {data_b + bss_b} B ({total_ram_kb:.2f} KB / {limit_kb:.0f} KB: {'PASS' if total_ram_kb <= limit_kb else 'FAIL'})")
    assert app_flash_kb <= 512.0, f"App Flash overflow: {app_flash_kb:.2f} KB > 512 KB"
    assert total_ram_kb <= limit_kb, f"Static RAM overflow: {total_ram_kb:.2f} KB > {limit_kb:.0f} KB"

    # Parse .su stack usage
    su_rows: List[Tuple[int, str, str]] = []
    for su in su_files:
        for line in su.read_text(encoding="utf-8", errors="replace").splitlines():
            cols = line.split("\t")
            if len(cols) >= 2:
                try:
                    sz = int(cols[1])
                except ValueError:
                    continue
                su_rows.append((sz, su.stem, cols[0]))
    su_rows.sort(reverse=True)
    print("[Stack Usage Audit (.su top 10)]:")
    for sz, mod, loc in su_rows[:10]:
        tag = " [probe-only]" if ("stack_paint_probe" in loc or "stack_scan_probe" in loc) else ""
        print(f"  {sz:5d} B | {mod:24s} | {loc}{tag}")
        if not tag and mod in ("tinyacl_f4_p3_suite", "tinyacl_v3", "tiny_dscnn_int8", "main", "tinyacl_flash_f4"):
            assert sz < 2048, f"Application function exceeds 2048 B stack frame: {sz} B in {loc}"

    summary = (
        f"config={cfg_name}\n"
        f"size_stdout:\n{r_sz.stdout.strip()}\n"
        f"app_flash_bytes={text_b + data_b} ({app_flash_kb:.2f} KB)\n"
        f"static_ram_bytes={data_b + bss_b} ({total_ram_kb:.2f} KB)\n"
        f"top_su:\n" + "\n".join(f"  {sz:5d} B | {mod} | {loc}" for sz, mod, loc in su_rows[:12]) + "\n"
    )
    return elf, summary


F412_STLINK_SN = "066BFF485671664867144117"


def flash_and_capture(elf: Path, prog: Path, port: str, capture_secs: float, log_path: Path | None, sn: str = F412_STLINK_SN) -> str:
    import serial

    print(f"\n[Flash] Programming {elf.name} onto NUCLEO-F412ZG (SN={sn}) via SWD...")
    r = run_cmd([str(prog), "-c", "port=SWD", f"sn={sn}", "mode=UR", "-w", str(elf), "-v"], elf.parent)
    out_txt = r.stdout or ""
    assert "STM32F412" in out_txt, f"SAFETY ABORT: Unexpected target MCU!\n{out_txt[:600]}"
    print(out_txt[-600:] if len(out_txt) > 600 else out_txt)

    # Open VCP BEFORE issuing software reset so zero boot banner lines are missed!
    buf_lines: List[str] = []
    with serial.Serial(port, 115200, timeout=0.5) as ser:
        ser.reset_input_buffer()
        run_cmd([str(prog), "-c", "port=SWD", f"sn={sn}", "-rst"], elf.parent)
        t0 = time.time()
        last_rx = t0
        while (time.time() - t0) < capture_secs:
            line = ser.readline().decode("ascii", errors="replace")
            if line:
                print(line, end="", flush=True)
                buf_lines.append(line)
                last_rx = time.time()
                if "Enter Binary VCP Streaming" in line:
                    # Wait a tiny beat for any trailing lines then finish early
                    time.sleep(0.3)
                    while ser.in_waiting:
                        extra = ser.readline().decode("ascii", errors="replace")
                        if extra:
                            print(extra, end="", flush=True)
                            buf_lines.append(extra)
                    break
            elif (time.time() - last_rx) > 15.0 and buf_lines:
                break
    text = "".join(buf_lines)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(text, encoding="utf-8")
        print(f"\n[Saved] {log_path}")
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=list(CONFIGS.keys()))
    ap.add_argument("--flash", action="store_true")
    ap.add_argument("--port", default="COM8")
    ap.add_argument("--capture-secs", type=float, default=25.0)
    ap.add_argument("--log", type=str, default="")
    ap.add_argument("--summary-out", type=str, default="")
    ap.add_argument("--sn", default=F412_STLINK_SN)
    args = ap.parse_args()

    gcc, size_bin, prog = get_toolchain()
    elf, summary = build_config(args.config, gcc, size_bin)
    if args.summary_out:
        p = Path(args.summary_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(summary, encoding="utf-8")
    if args.flash and not CONFIGS[args.config].get("expect_oom", False):
        flash_and_capture(elf, prog, args.port, args.capture_secs, Path(args.log) if args.log else None, sn=args.sn)
    return 0


if __name__ == "__main__":
    sys.exit(main())
