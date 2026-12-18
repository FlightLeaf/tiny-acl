"""Host VCP Streaming Driver for NUCLEO-F412ZG Phase P3 Real-Feature E8-Val (0 B Flash bloat).

Streams real 10-task INT8 features (from committed `tinyacl_e8_real_data.c` or a `.pt` feature dump)
over ST-LINK VCP (USART3, 115200 8N1) to `stm32f412_tinyacl` running in `'s'` streaming mode,
verifying real STM32F412ZG Dual-Sector A/B Flash Ping-Pong, XIP inference, and cold-boot recovery.

Usage:
    python scripts/run_f412_vcp_e8.py --port COM5 --log docs/logs/f412_e8_vcp_stream_raw.log
"""

from __future__ import annotations

import argparse
import re
import struct
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

try:
    import serial
except ImportError:
    serial = None


SYNC = b"TA"
ACK = 0xAC
CMD_INIT = 0x01
CMD_UPDATE_CHUNK = 0x02
CMD_COMMIT_FLASH = 0x03
CMD_PREDICT_BATCH = 0x04
CMD_COLD_RECOVER = 0x05
CMD_GET_INFO = 0x06
CMD_EXIT = 0xFF

ROOT = Path(__file__).resolve().parents[1]


def parse_e8_c_arrays() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[float]]:
    """Parse committed `firmware/tinyacl_mcu/tinyacl_e8_real_data.c` (D=179, K=100, 2000 tr / 1000 te)."""
    c_path = ROOT / "firmware" / "tinyacl_mcu" / "tinyacl_e8_real_data.c"
    h_path = ROOT / "firmware" / "tinyacl_mcu" / "tinyacl_e8_real_data.h"
    txt = c_path.read_text(encoding="utf-8")
    htxt = h_path.read_text(encoding="utf-8")

    def extract_array(name: str, dtype) -> np.ndarray:
        m = re.search(rf"{name}\s*\[[^\]]*\]\s*=\s*\{{(.*?)\}};", txt, re.S)
        if not m:
            raise RuntimeError(f"Could not locate array {name} in {c_path}")
        body = m.group(1).replace("f", "").replace("u", "")
        vals = [float(x) if dtype == np.float32 else int(x) for x in body.replace("\n", " ").split(",") if x.strip()]
        return np.array(vals, dtype=dtype)

    tr_f = extract_array("TINYACL_E8_TRAIN_FEATS_I8", np.int8).reshape(2000, 179)
    tr_s = extract_array("TINYACL_E8_TRAIN_SCALES", np.float32)
    tr_y = extract_array("TINYACL_E8_TRAIN_LABELS", np.uint16)
    te_f = extract_array("TINYACL_E8_TEST_FEATS_I8", np.int8).reshape(1000, 179)
    te_s = extract_array("TINYACL_E8_TEST_SCALES", np.float32)
    te_y = extract_array("TINYACL_E8_TEST_LABELS", np.uint16)

    m_pt = re.search(r"TINYACL_E8_PT_TASK_ACC\s*\[[^\]]*\]\s*=\s*\{(.*?)\};", txt + "\n" + htxt, re.S)
    pt_acc = []
    if m_pt:
        pt_acc = [float(x.replace("f", "").strip()) for x in m_pt.group(1).split(",") if x.strip()]
    return tr_f, tr_s, tr_y, te_f, te_s, te_y, pt_acc


def read_exact(ser, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = ser.read(n - len(buf))
        if not chunk:
            raise TimeoutError(f"Timed out waiting for {n} bytes (got {len(buf)})")
        buf.extend(chunk)
    return bytes(buf)


def main() -> int:
    ap = argparse.ArgumentParser(description="Stream real 10-task E8-Val over VCP to NUCLEO-F412ZG")
    ap.add_argument("--port", required=True, help="ST-LINK VCP COM port (e.g., COM5)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--chunk-size", type=int, default=8, help="Update micro-batch size (1..8)")
    ap.add_argument("--pred-batch", type=int, default=1, help="Predict batch size (use 1 for zero UART RX overrun)")
    ap.add_argument("--log", type=str, default="", help="Optional output log file path")
    args = ap.parse_args()

    if serial is None:
        print("ERROR: pyserial not installed. Run: pip install pyserial")
        return 1

    tr_f, tr_s, tr_y, te_f, te_s, te_y, pt_acc = parse_e8_c_arrays()
    lines: List[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    with serial.Serial(args.port, args.baud, timeout=10.0) as ser:
        time.sleep(0.2)
        ser.reset_input_buffer()
        ser.write(b"s")
        ser.flush()

        # Wait for [VCP_STREAM_READY]
        banner = ser.readline().decode("ascii", errors="replace").strip()
        for _ in range(10):
            if "VCP_STREAM_READY" in banner:
                break
            banner = ser.readline().decode("ascii", errors="replace").strip()
        if "VCP_STREAM_READY" not in banner:
            raise RuntimeError(f"Expected [VCP_STREAM_READY], got: {banner!r}")

        # 1. Query board info
        ser.write(SYNC + bytes([CMD_GET_INFO]))
        resp = read_exact(ser, 19)
        ack, cmd, max_d, max_k, proto_bits, cpu_hz, state_b, ws_b = struct.unpack("<BBHHBIII", resp)
        assert ack == ACK and cmd == CMD_GET_INFO
        log("================ [F412ZG Phase P3: VCP Streaming E8-Val (0 B Flash Bloat)] ================")
        log(f"Target Info: CPU={cpu_hz/1e6:.1f} MHz | MAX_D={max_d} MAX_K={max_k} PROTO=Q{proto_bits} | "
            f"state={state_b} B ({state_b/1024:.2f} KB) | ws={ws_b} B ({ws_b/1024:.2f} KB)")
        if max_d < 179:
            raise RuntimeError(f"Board MAX_D={max_d} < 179")

        # 2. Init TinyACL(D=179, K=100, c_q=2.0)
        ser.write(SYNC + bytes([CMD_INIT]) + struct.pack("<HHf", 179, 100, 2.0))
        ack, cmd, rc = struct.unpack("<BBb", read_exact(ser, 3))
        assert ack == ACK and cmd == CMD_INIT and rc == 0

        aia_list: List[float] = []
        prev_slot, prev_gen = -1, 0
        pp_ok = True
        total_retries = 0

        for t in range(10):
            tr_off = t * 200
            upd_cyc = 0
            for i in range(0, 200, args.chunk_size):
                n_c = min(args.chunk_size, 200 - i)
                pkt = bytearray(SYNC + bytes([CMD_UPDATE_CHUNK]) + struct.pack("<H", n_c))
                for j in range(n_c):
                    idx = tr_off + i + j
                    pkt.extend(struct.pack("<Hf", int(tr_y[idx]), float(tr_s[idx])))
                    pkt.extend(tr_f[idx].tobytes())
                ser.write(pkt)
                ack, cmd, rc, cyc = struct.unpack("<BBbI", read_exact(ser, 7))
                assert ack == ACK and cmd == CMD_UPDATE_CHUNK and rc == 0, f"Update error rc={rc}"
                upd_cyc += cyc

            # Commit to real F412ZG Dual-Sector A/B Flash
            ser.write(SYNC + bytes([CMD_COMMIT_FLASH]))
            ack, cmd, rc, slot, gen, alpha_eff, retries, commit_cyc = struct.unpack("<BBbBIfII", read_exact(ser, 20))
            assert ack == ACK and cmd == CMD_COMMIT_FLASH and rc == 0, f"Commit error rc={rc}"
            if t > 0 and (slot == prev_slot or gen != prev_gen + 1):
                pp_ok = False
            prev_slot, prev_gen = slot, gen
            total_retries += retries

            # Evaluate all seen test samples via Flash XIP (pred_batch=1 avoids polling UART RX overrun)
            n_seen = (t + 1) * 100
            correct = 0
            eval_cyc = 0
            pb = max(1, args.pred_batch)
            for i in range(0, n_seen, pb):
                n_b = min(pb, n_seen - i)
                pkt = bytearray(SYNC + bytes([CMD_PREDICT_BATCH]) + struct.pack("<H", n_b))
                for j in range(n_b):
                    idx = i + j
                    pkt.extend(struct.pack("<f", float(te_s[idx])))
                    pkt.extend(te_f[idx].tobytes())
                ser.write(pkt)
                ack, cmd, rc, cyc = struct.unpack("<BBbI", read_exact(ser, 7))
                assert ack == ACK and cmd == CMD_PREDICT_BATCH and rc == 0, f"Predict error ack={ack:#x} cmd={cmd:#x} rc={rc}"
                eval_cyc += cyc
                preds = np.frombuffer(read_exact(ser, 2 * n_b), dtype=np.int16)
                correct += int(np.sum(preds == te_y[i:i + n_b]))

            acc = 100.0 * correct / n_seen
            aia_list.append(acc)
            pt_ref = pt_acc[t] if t < len(pt_acc) else float("nan")
            diff = abs(acc - pt_ref) if t < len(pt_acc) else 0.0
            log(f"  [F412 E8 T{t}] Slot={'A' if slot == 0 else 'B'} Gen={gen:2d} | alpha={alpha_eff:.3e} ret={retries} | "
                f"Acc={acc:5.2f}% (PT_200b={pt_ref:5.2f}%, d={diff:.2f}) | "
                f"upd={upd_cyc*1e3/cpu_hz:.1f}ms commit={commit_cyc*1e3/cpu_hz:.1f}ms eval={eval_cyc*1e3/cpu_hz:.1f}ms")

        # 3. Cold-boot RAM wipe & Flash recovery test
        ser.write(SYNC + bytes([CMD_COLD_RECOVER]))
        ack, cmd, rc, rslot, rgen = struct.unpack("<BBbBI", read_exact(ser, 8))
        assert ack == ACK and cmd == CMD_COLD_RECOVER and rc == 0 and rslot == prev_slot and rgen == prev_gen

        rec_correct = 0
        pb = max(1, args.pred_batch)
        for i in range(0, 1000, pb):
            n_b = min(pb, 1000 - i)
            pkt = bytearray(SYNC + bytes([CMD_PREDICT_BATCH]) + struct.pack("<H", n_b))
            for j in range(n_b):
                idx = i + j
                pkt.extend(struct.pack("<f", float(te_s[idx])))
                pkt.extend(te_f[idx].tobytes())
            ser.write(pkt)
            ack, cmd, rc, _ = struct.unpack("<BBbI", read_exact(ser, 7))
            assert ack == ACK and cmd == CMD_PREDICT_BATCH and rc == 0, f"Recover predict error rc={rc}"
            preds = np.frombuffer(read_exact(ser, 2 * n_b), dtype=np.int16)
            rec_correct += int(np.sum(preds == te_y[i:i + n_b]))
        rec_acc = 100.0 * rec_correct / 1000.0

        # Exit server cleanly
        ser.write(SYNC + bytes([CMD_EXIT]))
        _ = read_exact(ser, 3)

        aia = float(np.mean(aia_list))
        last_acc = aia_list[-1]
        log(f"[F412 E8 Summary] AIA={aia:.2f}% | Last={last_acc:.2f}% | ColdBootRecovery(Slot {'A' if rslot==0 else 'B'} Gen {rgen})={rec_acc:.2f}% "
            f"({'PASS' if abs(rec_acc - last_acc) < 1e-4 else 'FAIL'}) | 10x PingPong={'PASS' if pp_ok else 'FAIL'} | Retries={total_retries}")

    if args.log:
        out_p = Path(args.log)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[Saved] {out_p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
