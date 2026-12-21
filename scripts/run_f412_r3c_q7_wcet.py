"""Gate R3-C On-Board Silicon Audit: D=192 Q7/Q7 (<128 KB) Single-Sector Flash & Retry WCET.

Connects to NUCLEO-F412ZG running `stm32f412_d192_q7q7` (TINYACL_COV_BITS=7, PROTO_BITS=7,
TINYACL_USE_CUM_WIGNER=1, single 128 KB Flash A/B sector) over ST-LINK VCP (`COM8`, 115200 8N1).
Streams real Tiny-DSCNN INT8 KWS Zero-20 features (4 tasks x 5 novel classes = 1,600 samples
in 200 micro-batches of 8 -> 200 sequential Q7 requantizations) directly onto F412ZG silicon:
  1. QA-OAS-Cum (c_q'=1.0): 20 consolidate checkpoints (DWT latency + retries) + 4x single-128KB-sector
     A/B Flash commits + 1,000-sample Flash-XIP eval + RAM-wipe cold-boot recovery.
  2. OAS-only (c_q=0.0): exact same 200 micro-batches & 20 checkpoints on the exact same F412ZG silicon
     to measure real hardware Cholesky retry counts & P50/P95/WCET consolidate latency spikes.
"""

from __future__ import annotations

import argparse
import csv
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import serial
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from tinyacl.models.backbones import TinyConvBackbone
from scripts.export_tiny_dscnn_int8_c import extract_layers, calibrate_and_quantize, forward_int8_sim

SYNC = b"TA"
ACK = 0xAC
CMD_INIT = 0x01
CMD_UPDATE_CHUNK = 0x02
CMD_COMMIT_FLASH = 0x03
CMD_PREDICT_BATCH = 0x04
CMD_COLD_RECOVER = 0x05
CMD_GET_INFO_EXT = 0x07
CMD_CONSOLIDATE_ONLY = 0x08
CMD_EXIT = 0xFF


def read_exact(ser: serial.Serial, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = ser.read(n - len(buf))
        if not chunk:
            raise TimeoutError(f"Serial timeout waiting for {n} bytes (got {len(buf)})")
        buf.extend(chunk)
    return bytes(buf)


def quantize_feat_i8(f_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-vector INT8 quantization matching tinyacl_f4_p3_suite.c."""
    max_a = np.maximum(np.max(np.abs(f_np), axis=1), 1e-12)
    scales = (max_a / 127.0).astype(np.float32)
    q = np.clip(np.round(f_np / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


@torch.no_grad()
def prepare_kws_zero20_features(
    train_per_class: int = 80,
    test_per_class: int = 50,
    seed: int = 42,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray, np.ndarray]], List[str]]:
    """Extract exact INT8-C99 Tiny-DSCNN features for KWS Zero-20 (4 tasks x 5 novel classes)."""
    blob = torch.load(ROOT / "base-session" / "dataset" / "speech_commands_v2" / "speech_commands_v2_mel32.pt",
                      map_location="cpu", weights_only=False)
    ckpt = torch.load(ROOT / "results" / "e2_v3_kws" / "20261215_150138_speech_commands_v2_tiny_dscnn" / "kws_tiny_dscnn_b15.pt",
                      map_location="cpu", weights_only=False)
    classes = list(blob["classes"])
    base_cls = set(int(c) for c in ckpt["base_classes"])
    novel_cls = [c for c in range(len(classes)) if c not in base_cls]
    assert len(novel_cls) == 20

    X_tr, y_tr = blob["X_train"].float(), blob["y_train"].long()
    X_te, y_te = blob["X_test"].float(), blob["y_test"].long()

    model = TinyConvBackbone(num_classes=35, width_mult=1.0)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    rng_cal = np.random.default_rng(42)
    cal_idx = rng_cal.choice(len(X_tr), size=256, replace=False)
    layers = extract_layers(model)
    s_in, q_layers = calibrate_and_quantize(layers, X_tr[cal_idx])

    rng = np.random.default_rng(seed)
    tr_tasks = []
    te_tasks = []

    def extract_batch(x_t: torch.Tensor) -> np.ndarray:
        outs = []
        for i in range(0, len(x_t), 128):
            xi = torch.clamp(torch.round(x_t[i:i + 128] / s_in), -127.0, 127.0).to(torch.int8)
            fi = F.normalize(forward_int8_sim(xi, q_layers), p=2, dim=1)
            outs.append(fi.numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)

    for t in range(4):
        t_cls = novel_cls[t * 5:(t + 1) * 5]
        tr_idx_list, te_idx_list = [], []
        for c in t_cls:
            c_tr = torch.where(y_tr == c)[0].numpy()
            c_te = torch.where(y_te == c)[0].numpy()
            tr_idx_list.append(rng.choice(c_tr, size=train_per_class, replace=False))
            te_idx_list.append(c_te[:test_per_class])
        tr_idx = np.concatenate(tr_idx_list)
        rng.shuffle(tr_idx)
        te_idx = np.concatenate(te_idx_list)

        tr_f = extract_batch(X_tr[tr_idx])
        te_f = extract_batch(X_te[te_idx])
        tr_q, tr_s = quantize_feat_i8(tr_f)
        te_q, te_s = quantize_feat_i8(te_f)
        tr_tasks.append((tr_q, tr_s, y_tr[tr_idx].numpy().astype(np.uint16)))
        te_tasks.append((te_q, te_s, y_te[te_idx].numpy().astype(np.uint16)))

    return tr_tasks, te_tasks, [classes[c] for c in novel_cls]


def enter_vcp_server(ser: serial.Serial) -> None:
    time.sleep(0.2)
    ser.reset_input_buffer()
    ser.write(b"s")
    ser.flush()
    for _ in range(15):
        line = ser.readline().decode("ascii", errors="replace").strip()
        if "VCP_STREAM_READY" in line:
            return
    raise RuntimeError("Did not receive [VCP_STREAM_READY] from F412ZG")


def query_info_ext(ser: serial.Serial) -> Dict[str, int]:
    ser.write(SYNC + bytes([CMD_GET_INFO_EXT]))
    resp = read_exact(ser, 26)
    ack, cmd, md, mk, cb, pb, uc, sec, hz, sb, wb, spk = struct.unpack("<BBHHBBBBIIII", resp)
    assert ack == ACK and cmd == CMD_GET_INFO_EXT
    return {
        "max_d": md, "max_k": mk, "cov_bits": cb, "proto_bits": pb,
        "use_cum": uc, "slot_sectors": sec, "cpu_hz": hz,
        "state_bytes": sb, "ws_bytes": wb, "stack_peak_8kb": spk,
    }


def eval_xip_test(ser: serial.Serial, te_q: np.ndarray, te_s: np.ndarray, te_y: np.ndarray) -> Tuple[float, float]:
    correct = 0
    total_cyc = 0
    for i in range(len(te_y)):
        pkt = bytearray(SYNC + bytes([CMD_PREDICT_BATCH]) + struct.pack("<Hf", 1, float(te_s[i])))
        pkt.extend(te_q[i].tobytes())
        ser.write(pkt)
        ack, cmd, rc, cyc = struct.unpack("<BBbI", read_exact(ser, 7))
        assert ack == ACK and cmd == CMD_PREDICT_BATCH and rc == 0, f"Predict err rc={rc}"
        pred = struct.unpack("<h", read_exact(ser, 2))[0]
        total_cyc += cyc
        if pred == int(te_y[i]):
            correct += 1
    return 100.0 * correct / len(te_y), total_cyc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM8")
    ap.add_argument("--train-per-class", type=int, default=80)
    ap.add_argument("--test-per-class", type=int, default=50)
    ap.add_argument("--log", default=str(ROOT / "docs" / "logs" / "f412_r3c_q7q7_wcet_vcp_raw.log"))
    ap.add_argument("--csv", default=str(ROOT / "results_summary" / "r56_f412_r3c_q7_wcet.csv"))
    args = ap.parse_args()

    print("[Prep] Extracting exact INT8-C99 Tiny-DSCNN KWS Zero-20 features...", flush=True)
    tr_tasks, te_tasks, novel_names = prepare_kws_zero20_features(args.train_per_class, args.test_per_class)
    print(f"[Prep] Ready: 4 tasks x {len(tr_tasks[0][2])} tr / {len(te_tasks[0][2])} te | classes={novel_names[:5]}...", flush=True)

    lines: List[str] = []
    csv_rows: List[Dict[str, object]] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    with serial.Serial(args.port, 115200, timeout=15.0) as ser:
        enter_vcp_server(ser)
        info = query_info_ext(ser)
        cpu_hz = info["cpu_hz"]
        assert info["cov_bits"] == 7 and info["proto_bits"] == 7 and info["use_cum"] == 1, f"Expected Q7/Q7 CUM=1, got {info}"
        assert info["slot_sectors"] == 1, f"Expected 1x128KB Flash sector, got {info['slot_sectors']}"

        log("================ [Gate R3-C: NUCLEO-F412ZG D=192 Q7/Q7 (<128 KB) Silicon WCET & Single-Sector Flash Audit] ================")
        log(f"Board Info: CPU={cpu_hz/1e6:.1f} MHz | MAX_D={info['max_d']} MAX_K={info['max_k']} | "
            f"Q{info['cov_bits']}_S + Q{info['proto_bits']}_C | CUM={info['use_cum']} | "
            f"FlashSlot={info['slot_sectors']}x128KB | state={info['state_bytes']} B ({info['state_bytes']/1024:.2f} KB) | "
            f"ws={info['ws_bytes']} B ({info['ws_bytes']/1024:.2f} KB) | stack8KB_boot={info['stack_peak_8kb']} B")

        for mode_name, cq_val, do_flash_eval in [
            ("QA-OAS-Cum_cq1.0", 1.0, True),
            ("OAS-only_cq0.0",   0.0, True),
        ]:
            log(f"\n--- [Silicon Stream: {mode_name} (c_q={cq_val:.2f}) | 4 Zero-20 tasks x 50 micro-batches(8) = 200 Q7 requants] ---")
            ser.write(SYNC + bytes([CMD_INIT]) + struct.pack("<HHf", 192, 100, float(cq_val)))
            ack, cmd, rc = struct.unpack("<BBb", read_exact(ser, 3))
            assert ack == ACK and cmd == CMD_INIT and rc == 0

            ckpt_ms: List[float] = []
            ckpt_retries: List[int] = []
            task_accs: List[float] = []
            commit_ms_list: List[float] = []
            prev_slot, prev_gen = -1, 0
            pp_ok = True
            mb_global = 0

            seen_q_list, seen_s_list, seen_y_list = [], [], []

            for t in range(4):
                tr_q, tr_s, tr_y = tr_tasks[t]
                te_q, te_s, te_y = te_tasks[t]
                seen_q_list.append(te_q)
                seen_s_list.append(te_s)
                seen_y_list.append(te_y)

                upd_cyc = 0
                n_tr = len(tr_y)
                for i in range(0, n_tr, 8):
                    n_c = min(8, n_tr - i)
                    pkt = bytearray(SYNC + bytes([CMD_UPDATE_CHUNK]) + struct.pack("<H", n_c))
                    for j in range(n_c):
                        idx = i + j
                        pkt.extend(struct.pack("<Hf", int(tr_y[idx]), float(tr_s[idx])))
                        pkt.extend(tr_q[idx].tobytes())
                    ser.write(pkt)
                    ack, cmd, rc, cyc = struct.unpack("<BBbI", read_exact(ser, 7))
                    assert ack == ACK and cmd == CMD_UPDATE_CHUNK and rc == 0
                    upd_cyc += cyc
                    mb_global += 1

                    # Probe pure consolidate latency & Cholesky retries every 10 micro-batches (20 checkpoints total)
                    if mb_global % 10 == 0:
                        ser.write(SYNC + bytes([CMD_CONSOLIDATE_ONLY]))
                        ack, cmd, rc, a_oas, a_q, a_eff, ret, c_cyc = struct.unpack("<BBbfffII", read_exact(ser, 23))
                        assert ack == ACK and cmd == CMD_CONSOLIDATE_ONLY and rc == 0
                        c_ms = c_cyc * 1e3 / cpu_hz
                        ckpt_ms.append(c_ms)
                        ckpt_retries.append(int(ret))
                        csv_rows.append({
                            "mode": mode_name,
                            "c_q": cq_val,
                            "checkpoint_mb": mb_global,
                            "n_samples": mb_global * 8,
                            "task_id": t,
                            "alpha_oas": f"{a_oas:.6e}",
                            "alpha_quant": f"{a_q:.6e}",
                            "alpha_eff": f"{a_eff:.6e}",
                            "chol_retries": int(ret),
                            "consolidate_ms": round(c_ms, 3),
                        })
                        log(f"  [CKPT mb={mb_global:3d} N={mb_global*8:4d}] a_oas={a_oas:.3e} a_q={a_q:.3e} a_eff={a_eff:.3e} | "
                            f"retries={ret} | consolidate={c_ms:.2f} ms")

                if do_flash_eval:
                    ser.write(SYNC + bytes([CMD_COMMIT_FLASH]))
                    ack, cmd, rc, slot, gen, a_eff, ret, commit_cyc = struct.unpack("<BBbBIfII", read_exact(ser, 20))
                    assert ack == ACK and cmd == CMD_COMMIT_FLASH and rc == 0
                    if t > 0 and (slot == prev_slot or gen != prev_gen + 1):
                        pp_ok = False
                    prev_slot, prev_gen = slot, gen
                    c_ms = commit_cyc * 1e3 / cpu_hz
                    commit_ms_list.append(c_ms)

                    all_te_q = np.concatenate(seen_q_list, axis=0)
                    all_te_s = np.concatenate(seen_s_list, axis=0)
                    all_te_y = np.concatenate(seen_y_list, axis=0)
                    acc, ev_cyc = eval_xip_test(ser, all_te_q, all_te_s, all_te_y)
                    task_accs.append(acc)
                    log(f"  [Task T{t} Single-Sector Flash Commit] Slot={'A' if slot==0 else 'B'} Gen={gen:2d} | "
                        f"commit={c_ms:.1f} ms | ret={ret} | Seen({len(all_te_y)}) XIP Acc={acc:.2f}% | "
                        f"upd({n_tr})={upd_cyc*1e3/cpu_hz:.1f} ms | eval={ev_cyc*1e3/cpu_hz:.1f} ms")

            # Cold-boot RAM wipe & single-sector Flash recovery verification on final task
            ser.write(SYNC + bytes([CMD_COLD_RECOVER]))
            ack, cmd, rc, rslot, rgen = struct.unpack("<BBbBI", read_exact(ser, 8))
            assert ack == ACK and cmd == CMD_COLD_RECOVER and rc == 0 and rslot == prev_slot and rgen == prev_gen
            rec_acc, _ = eval_xip_test(ser, all_te_q, all_te_s, all_te_y)

            arr_ms = np.array(ckpt_ms, dtype=np.float64)
            arr_ret = np.array(ckpt_retries, dtype=np.int64)
            n_fail = int(np.sum(arr_ret > 0))
            log(f"[{mode_name} WCET Summary] Checkpoints={len(arr_ms)} | Fail/RetrySteps={n_fail}/{len(arr_ms)} "
                f"(TotalRetries={int(arr_ret.sum())}, MaxRetries={int(arr_ret.max())})")
            log(f"[{mode_name} Consolidate Latency (F412ZG Silicon)] "
                f"Min={arr_ms.min():.2f} ms | P50={np.percentile(arr_ms, 50):.2f} ms | "
                f"P95={np.percentile(arr_ms, 95):.2f} ms | Max(WCET)={arr_ms.max():.2f} ms")
            log(f"[{mode_name} Accuracy & Single-Sector Flash] AIA={np.mean(task_accs):.2f}% | Last(N=1000)={task_accs[-1]:.2f}% | "
                f"ColdBootRecover={rec_acc:.2f}% ({'PASS' if abs(rec_acc - task_accs[-1]) < 1e-4 else 'FAIL'}) | "
                f"AvgSingleSectorCommit={np.mean(commit_ms_list):.1f} ms | PingPong={'PASS' if pp_ok else 'FAIL'}")

        info_end = query_info_ext(ser)
        log(f"\n[F412ZG Q7/Q7 Full-8KB Stack Peak (post-VCP)] {info_end['stack_peak_8kb']} B / 8192 B "
            f"(free margin = {8192 - info_end['stack_peak_8kb']} B)")

        ser.write(SYNC + bytes([CMD_EXIT]))
        _ = read_exact(ser, 3)

    out_log = Path(args.log)
    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_log.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_csv = Path(args.csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print(f"\n[Saved] {out_log}")
    print(f"[Saved] {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
