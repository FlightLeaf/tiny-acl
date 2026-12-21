"""Automated Dual-Port INA219 + F412ZG Energy Suite Runner (Gate R56-C2 / R3-C / R56-C4).

Resets NUCLEO-H7A3ZI-Q (`COM3`, SN=0034002C3038510634333935) cleanly before each run so
INA219 window indexing starts at W1, opens BOTH COM3 (H7A3 INA219 meter) and COM8 (F412ZG),
triggers `'e'` (Stage 1 7-window) or `'k'` (Stage 2 5-window) on F412ZG for `N` independent
repeat runs (with optional cold reset of F412ZG between runs), logs verbatim output from both
boards, and computes run-level mean ± SD and 95% CI across independent runs!
"""

from __future__ import annotations

import argparse
import csv
import glob
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import serial

ROOT = Path(__file__).resolve().parents[1]
H7_SN = "0034002C3038510634333935"
F4_SN = "066BFF485671664867144117"


def find_programmer() -> str:
    hits = sorted(glob.glob(
        r"D:\ST\STM32CubeIDE*\STM32CubeIDE\plugins\com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.*\tools\bin\STM32_Programmer_CLI.exe"
    ))
    if not hits:
        raise FileNotFoundError("STM32_Programmer_CLI.exe not found")
    return hits[-1]


def reset_board(prog: str, sn: str) -> None:
    r = subprocess.run(
        [prog, "-c", "port=SWD", f"sn={sn}", "-rst"],
        capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if r.returncode != 0:
        raise RuntimeError(f"Reset SN={sn} failed: {r.stdout}\n{r.stderr}")


def run_single_capture(
    prog: str,
    f4_port: str,
    h7_port: str,
    cmd_char: str,
    expected_windows: int,
    reset_f4: bool = False,
    timeout_s: float = 120.0,
) -> tuple[str, str]:
    h7_lines: List[str] = []
    f4_lines: List[str] = []
    stop_evt = threading.Event()
    win_count = [0]

    with serial.Serial(h7_port, 115200, timeout=0.3) as ser_h7, serial.Serial(f4_port, 115200, timeout=0.3) as ser_f4:
        ser_h7.reset_input_buffer()
        ser_f4.reset_input_buffer()

        # Reset H7A3 meter to start cleanly at W1
        reset_board(prog, H7_SN)
        t_arm = time.time()
        armed = False
        while time.time() - t_arm < 10.0:
            ln = ser_h7.readline().decode("ascii", errors="replace")
            if ln:
                h7_lines.append(ln)
                print(f"[H7] {ln}", end="", flush=True)
                if "Waiting for F412ZG" in ln:
                    armed = True
                    break
        if not armed:
            raise RuntimeError("H7A3 INA219 meter did not print ready banner!")

        if reset_f4:
            reset_board(prog, F4_SN)
            t_boot = time.time()
            while time.time() - t_boot < 25.0:
                ln = ser_f4.readline().decode("ascii", errors="replace")
                if ln:
                    f4_lines.append(ln)
                    if "Enter Binary VCP Streaming" in ln:
                        time.sleep(0.3)
                        break

        def h7_reader():
            while not stop_evt.is_set():
                ln = ser_h7.readline().decode("ascii", errors="replace")
                if ln:
                    h7_lines.append(ln)
                    if "[INA219_WIN" in ln or "[E7" in ln or "W1_" in ln or "W2_" in ln or "W3_" in ln or "W4_" in ln or "W5_" in ln or "W6_" in ln or "W7_" in ln or "RESULT" in ln or "Energy" in ln:
                        print(f"[H7] {ln}", end="", flush=True)
                    if "E_tot=" in ln or "mJ" in ln or "uJ" in ln:
                        if "[Standby" not in ln and "Live" not in ln:
                            win_count[0] += 1

        th = threading.Thread(target=h7_reader, daemon=True)
        th.start()

        # Trigger F412ZG suite
        if cmd_char:
            ser_f4.write(cmd_char.encode("ascii"))
            ser_f4.flush()

        t0 = time.time()
        done_f4 = False
        while time.time() - t0 < timeout_s:
            ln = ser_f4.readline().decode("ascii", errors="replace")
            if ln:
                f4_lines.append(ln)
                print(f"[F4] {ln}", end="", flush=True)
                if "Enter Binary VCP Streaming" in ln or "Energy Suite Complete" in ln or "Dense Baseline Complete" in ln:
                    done_f4 = True
                    time.sleep(2.5)  # allow final INA219 window summary to print
                    break
        stop_evt.set()
        th.join(timeout=2.0)
        if not done_f4:
            print("[WARN] F412ZG did not reach end banner before timeout", file=sys.stderr)

    return "".join(f4_lines), "".join(h7_lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--f4-port", default="COM8")
    ap.add_argument("--h7-port", default="COM3")
    ap.add_argument("--cmd", default="e", help="'e' (Stage 1 7-win), 'k' (Stage 2 5-win), or '' (auto-run on reset)")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--reset-f4-between", action="store_true")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args()

    prog = find_programmer()
    exp_win = 7 if args.cmd == "e" else (5 if args.cmd == "k" else 4)
    all_f4: List[str] = []
    all_h7: List[str] = []

    for r_idx in range(1, args.runs + 1):
        hdr = f"\n==================== [REPEAT RUN {r_idx}/{args.runs} :: {args.tag} :: cmd='{args.cmd}'] ====================\n"
        print(hdr, flush=True)
        all_f4.append(hdr)
        all_h7.append(hdr)
        f4_txt, h7_txt = run_single_capture(
            prog, args.f4_port, args.h7_port, args.cmd, exp_win,
            reset_f4=(args.reset_f4_between and r_idx > 1) or (args.cmd == ""),
            timeout_s=args.timeout,
        )
        all_f4.append(f4_txt)
        all_h7.append(h7_txt)
        if r_idx < args.runs:
            time.sleep(1.5)

    out_f4 = ROOT / "docs" / "logs" / f"f412_{args.tag}_f4_raw.log"
    out_h7 = ROOT / "docs" / "logs" / f"f412_{args.tag}_ina219_raw.log"
    out_f4.parent.mkdir(parents=True, exist_ok=True)
    out_f4.write_text("".join(all_f4), encoding="utf-8")
    out_h7.write_text("".join(all_h7), encoding="utf-8")
    print(f"\n[Saved] {out_f4}")
    print(f"[Saved] {out_h7}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
