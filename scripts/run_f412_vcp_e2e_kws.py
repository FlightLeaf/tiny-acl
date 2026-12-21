"""Gate R56-C1 (Route B): True On-Board End-to-End KWS Registration & Zero-20 Accuracy on NUCLEO-F412ZG.

Streams RAW 32x32x3 symmetric INT8 spectrograms (`TINY_DSCNN_INPUT_SCALE = 3.81935901e-02`)
over ST-LINK VCP (`COM8`, 115200 8N1) directly into STM32F412ZG silicon, where:
  1. The 13-layer BN-folded INT8 Tiny-DSCNN executes ON CHIP (`30.00 KB` Arena overlaid inside
     `ws->L_packed`, `+0 B` extra `.bss`);
  2. The resulting 192-d L2-normalized features update `TinyACL v3.0 (QA-OAS-Cum, Q15/Q15)` ON CHIP
     in micro-batches of 8 (`tinyacl_update_batch_i8`);
  3. Consolidation + Dual-Sector A/B NOR Flash commit executes ON CHIP;
  4. RAM is wiped (`memset(st, 0)`) and restored strictly from Flash (`tinyacl_flash_recover`);
  5. Disjoint official KWS test spectrograms (ZERO training overlap) are classified END-TO-END ON CHIP
     (`Tiny-DSCNN INT8 -> 100-class Flash-XIP head`) and cross-checked against PyTorch INT8 reference!

Modes:
  --mode enroll : Base-15 initial head (15 x 32 = 480 raw train) + 3 unseen keywords
                  (`yes` [33], `stop` [26], `left` [15], 48 distinct official train utterances each),
                  cold-boot recovery after every keyword, evaluated on disjoint official test set
                  (final cold-boot eval on 600 Base-15 + 450 Novel = 1,050 held-out raw spectrograms!).
  --mode zero20 : 4-task KWS Zero-20 incremental stream (4 tasks x 5 unseen keywords x 32 raw train = 640),
                  evaluated end-to-end on-chip on 1,000 held-out official test spectrograms (50/class).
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
from tinyacl.models.quant_sim import quantize_tensor_fixed_point
from scripts.export_tiny_dscnn_int8_c import extract_layers, calibrate_and_quantize, forward_int8_sim

SYNC = b"TA"
ACK = 0xAC
CMD_INIT = 0x01
CMD_COMMIT_FLASH = 0x03
CMD_COLD_RECOVER = 0x05
CMD_GET_INFO_EXT = 0x07
CMD_E2E_STAGE_RAW = 0x10
CMD_E2E_FLUSH_BATCH = 0x11
CMD_E2E_PREDICT_RAW = 0x12
CMD_EXIT = 0xFF

TINY_DSCNN_INPUT_SCALE = 3.81935901e-02


def read_exact(ser: serial.Serial, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = ser.read(n - len(buf))
        if not chunk:
            raise TimeoutError(f"Serial timeout waiting for {n} bytes (got {len(buf)})")
        buf.extend(chunk)
    return bytes(buf)


def enter_vcp_server(ser: serial.Serial) -> None:
    """Idempotently enter binary VCP stream server (works whether at menu or already in server)."""
    old_to = ser.timeout
    ser.timeout = 1.0
    time.sleep(0.15)
    ser.reset_input_buffer()
    # Probe if already inside VCP server via CMD_GET_INFO_EXT
    ser.write(SYNC + bytes([CMD_GET_INFO_EXT]))
    ser.flush()
    probe = ser.read(26)
    if len(probe) == 26 and probe[0] == ACK and probe[1] == CMD_GET_INFO_EXT:
        ser.timeout = old_to
        return
    # Otherwise send 's' at menu and wait for [VCP_STREAM_READY]
    ser.reset_input_buffer()
    ser.write(b"s")
    ser.flush()
    for _ in range(15):
        line = ser.readline().decode("ascii", errors="replace").strip()
        if "VCP_STREAM_READY" in line:
            ser.timeout = old_to
            return
    ser.timeout = old_to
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


def tensor_to_hwc_i8(x_chw: torch.Tensor, s_in: float) -> np.ndarray:
    """Convert [N, 3, 32, 32] FP32 spectrogram to [N, 32, 32, 3] symmetric INT8 HWC."""
    q = torch.clamp(torch.round(x_chw.float() / s_in), -127.0, 127.0).to(torch.int8)
    return q.permute(0, 2, 3, 1).contiguous().numpy()


class PythonTinyACLRef:
    """Exact PyTorch mirror of tinyacl_v3.c (QA-OAS-Cum, Q15/Q15 or Q7/Q7, micro-batch i8) for cross-check."""

    def __init__(self, D: int, K: int, cov_bits: int, proto_bits: int, c_q: float = 1.0):
        self.D = D
        self.K = K
        self.cov_prec = "q15" if cov_bits == 15 else "q7_global"
        self.cov_qmax = 32767.0 if cov_bits == 15 else 127.0
        self.proto_prec = "q15" if proto_bits == 15 else "q7"
        self.c_q = c_q
        self.S = torch.zeros(D, D, dtype=torch.float32)
        self.C = torch.zeros(D, K, dtype=torch.float32)
        self.counts = torch.zeros(K, dtype=torch.float32)
        self.n_total = 0.0
        self.sum_delta2 = 0.0
        self.W = None
        self.bias = None

    @torch.no_grad()
    def update_batch_i8(self, feats_fp: torch.Tensor, labels: torch.Tensor) -> None:
        # Mirror per-sample int8 staging quantization in tinyacl_f4_p3_suite.c
        max_a = feats_fp.abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        sc = max_a / 127.0
        zf = torch.clamp(torch.round(feats_fp / sc), -127.0, 127.0) * sc
        for c in torch.unique(labels):
            ci = int(c.item())
            zc = zf[labels == c]
            mc = float(zc.shape[0])
            mu_b = zc.mean(dim=0)
            sum_b = zc.sum(dim=0)
            diff = zc - mu_b.unsqueeze(0)
            self.S = self.S + diff.T @ diff
            n_old = float(self.counts[ci].item())
            if n_old > 0.0:
                mu_old = self.C[:, ci] / n_old
                dmu = mu_b - mu_old
                self.S = self.S + ((n_old * mc) / (n_old + mc)) * torch.outer(dmu, dmu)
                c_new = self.C[:, ci] + sum_b
            else:
                c_new = sum_b
            self.C[:, ci] = quantize_tensor_fixed_point(c_new, self.proto_prec)
            self.counts[ci] = n_old + mc
        self.n_total += float(zf.shape[0])
        s_max = float(self.S.abs().max().item())
        delta = max(s_max / self.cov_qmax, 1e-12)
        self.sum_delta2 += delta * delta
        self.S = quantize_tensor_fixed_point(self.S, self.cov_prec)

    @torch.no_grad()
    def consolidate(self) -> float:
        Sigma = self.S / max(self.n_total, 1.0)
        p = float(self.D)
        tr_s = float(torch.trace(Sigma).item())
        tr_s2 = float((Sigma * Sigma).sum().item())
        mu = tr_s / p
        num = (1.0 - 2.0 / p) * tr_s2 + tr_s * tr_s
        den = (self.n_total + 1.0 - 2.0 / p) * (tr_s2 - (tr_s * tr_s) / p)
        rho = 1.0 if den <= 1e-12 else max(0.0, min(1.0, num / den))
        alpha_oas = (rho * mu) / max(1.0 - rho, 1e-6)
        alpha_q = self.c_q * (p / 3.0) ** 0.5 * (self.sum_delta2 ** 0.5) / max(self.n_total, 1.0)
        alpha = max(alpha_oas + alpha_q, 1e-6)
        eye = torch.eye(self.D, dtype=torch.float32)
        L = torch.linalg.cholesky(Sigma + alpha * eye)
        seen = self.counts > 0
        M = torch.zeros(self.D, self.K, dtype=torch.float32)
        M[:, seen] = self.C[:, seen] / self.counts[seen].unsqueeze(0)
        self.W = torch.cholesky_solve(M, L)
        self.bias = torch.full((self.K,), -1e9, dtype=torch.float32)
        self.bias[seen] = -0.5 * (M[:, seen] * self.W[:, seen]).sum(dim=0)
        return alpha

    @torch.no_grad()
    def predict(self, feats_fp: torch.Tensor) -> np.ndarray:
        logits = feats_fp @ self.W + self.bias.unsqueeze(0)
        return logits.argmax(dim=1).numpy()


def stream_e2e_train_raw(
    ser: serial.Serial,
    raw_hwc: np.ndarray,
    labels: np.ndarray,
    cpu_hz: int,
    chunk_size: int = 8,
) -> Tuple[float, float]:
    """Stream raw 32x32x3 INT8 spectrograms into F412ZG -> on-chip Tiny-DSCNN -> TinyACL batch_i8."""
    bb_cyc_tot = 0
    upd_cyc_tot = 0
    n = len(labels)
    for i in range(0, n, chunk_size):
        n_c = min(chunk_size, n - i)
        for s_idx in range(n_c):
            pkt = bytearray(SYNC + bytes([CMD_E2E_STAGE_RAW]) + struct.pack("<BH", s_idx, int(labels[i + s_idx])))
            pkt.extend(raw_hwc[i + s_idx].tobytes())
            ser.write(pkt)
            ack, cmd, rc, bb_cyc = struct.unpack("<BBbI", read_exact(ser, 7))
            assert ack == ACK and cmd == CMD_E2E_STAGE_RAW and rc == 0, f"Stage raw err rc={rc}"
            bb_cyc_tot += bb_cyc
        ser.write(SYNC + bytes([CMD_E2E_FLUSH_BATCH]) + struct.pack("<H", n_c))
        ack, cmd, rc, upd_cyc = struct.unpack("<BBbI", read_exact(ser, 7))
        assert ack == ACK and cmd == CMD_E2E_FLUSH_BATCH and rc == 0, f"Flush batch err rc={rc}"
        upd_cyc_tot += upd_cyc
    return bb_cyc_tot * 1e3 / cpu_hz, upd_cyc_tot * 1e3 / cpu_hz


def eval_e2e_predict_raw(
    ser: serial.Serial,
    raw_hwc: np.ndarray,
    labels: np.ndarray,
    cpu_hz: int,
) -> Tuple[np.ndarray, float, float]:
    """Classify raw 32x32x3 INT8 spectrograms end-to-end on F412ZG silicon (Tiny-DSCNN + Flash-XIP head)."""
    n = len(labels)
    preds = np.empty(n, dtype=np.int16)
    bb_cyc_tot = 0
    hd_cyc_tot = 0
    for i in range(n):
        pkt = bytearray(SYNC + bytes([CMD_E2E_PREDICT_RAW]))
        pkt.extend(raw_hwc[i].tobytes())
        ser.write(pkt)
        ack, cmd, rc, pred16, bb_cyc, hd_cyc = struct.unpack("<BBbhII", read_exact(ser, 13))
        assert ack == ACK and cmd == CMD_E2E_PREDICT_RAW and rc == 0, f"E2E predict err rc={rc}"
        preds[i] = pred16
        bb_cyc_tot += bb_cyc
        hd_cyc_tot += hd_cyc
    return preds, bb_cyc_tot * 1e3 / (cpu_hz * n), hd_cyc_tot * 1e3 / (cpu_hz * n)


def commit_and_cold_recover(ser: serial.Serial, cpu_hz: int) -> Tuple[int, int, float, int, float]:
    ser.write(SYNC + bytes([CMD_COMMIT_FLASH]))
    ack, cmd, rc, slot, gen, a_eff, retries, commit_cyc = struct.unpack("<BBbBIfII", read_exact(ser, 20))
    assert ack == ACK and cmd == CMD_COMMIT_FLASH and rc == 0, f"Commit err rc={rc}"
    # Immediately wipe RAM state and recover strictly from Flash
    ser.write(SYNC + bytes([CMD_COLD_RECOVER]))
    ack, cmd, rc, rslot, rgen = struct.unpack("<BBbBI", read_exact(ser, 8))
    assert ack == ACK and cmd == CMD_COLD_RECOVER and rc == 0 and rslot == slot and rgen == gen, "Cold recover mismatch!"
    return slot, gen, a_eff, retries, commit_cyc * 1e3 / cpu_hz


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["enroll", "zero20"])
    ap.add_argument("--port", default="COM8")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log", default="")
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    blob = torch.load(ROOT / "base-session" / "dataset" / "speech_commands_v2" / "speech_commands_v2_mel32.pt",
                      map_location="cpu", weights_only=False)
    ckpt = torch.load(ROOT / "results" / "e2_v3_kws" / "20261215_150138_speech_commands_v2_tiny_dscnn" / "kws_tiny_dscnn_b15.pt",
                      map_location="cpu", weights_only=False)
    classes = list(blob["classes"])
    base_cls = [int(c) for c in ckpt["base_classes"]]
    novel_cls = [c for c in range(len(classes)) if c not in set(base_cls)]

    X_tr, y_tr = blob["X_train"].float(), blob["y_train"].long()
    X_te, y_te = blob["X_test"].float(), blob["y_test"].long()

    # Exact PyTorch INT8-C99 backbone mirror for independent verification
    model = TinyConvBackbone(num_classes=35, width_mult=1.0)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    rng_cal = np.random.default_rng(42)
    cal_idx = rng_cal.choice(len(X_tr), size=256, replace=False)
    s_in, q_layers = calibrate_and_quantize(extract_layers(model), X_tr[cal_idx])
    assert abs(s_in - TINY_DSCNN_INPUT_SCALE) < 1e-8

    def pt_extract_l2(x_chw: torch.Tensor) -> torch.Tensor:
        outs = []
        for i in range(0, len(x_chw), 128):
            xi = torch.clamp(torch.round(x_chw[i:i + 128] / s_in), -127.0, 127.0).to(torch.int8)
            outs.append(F.normalize(forward_int8_sim(xi, q_layers), p=2, dim=1))
        return torch.cat(outs, dim=0)

    lines: List[str] = []
    csv_rows: List[Dict[str, object]] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    rng = np.random.default_rng(args.seed)

    with serial.Serial(args.port, 115200, timeout=20.0) as ser:
        enter_vcp_server(ser)
        info = query_info_ext(ser)
        cpu_hz = info["cpu_hz"]
        assert info["max_d"] == 192, f"Expected MAX_D=192, got {info}"

        log(f"================ [Gate R56-C1 Route B: NUCLEO-F412ZG True On-Board End-to-End KWS ({args.mode})] ================")
        log(f"Target Silicon: CPU={cpu_hz/1e6:.1f} MHz | D={info['max_d']} K={info['max_k']} | "
            f"Q{info['cov_bits']}_S + Q{info['proto_bits']}_C | CUM={info['use_cum']} | "
            f"FlashSlot={info['slot_sectors']}x128KB | state={info['state_bytes']} B | ws={info['ws_bytes']} B | "
            f"stack8KB_pre={info['stack_peak_8kb']} B")
        log("Data Hygiene: Official SpeechCommands v2 train/test split; ZERO test utterances used during update; "
            "RAW 32x32x3 INT8 spectrograms run end-to-end through on-chip Tiny-DSCNN INT8 + TinyACL v3.0 + Flash-XIP.")

        ser.write(SYNC + bytes([CMD_INIT]) + struct.pack("<HHf", 192, 100, 1.0))
        ack, cmd, rc = struct.unpack("<BBb", read_exact(ser, 3))
        assert ack == ACK and cmd == CMD_INIT and rc == 0
        pt_ref = PythonTinyACLRef(192, 100, info["cov_bits"], info["proto_bits"], c_q=1.0)

        if args.mode == "enroll":
            # 3 iconic unseen voice commands (strictly outside Base-15!)
            enroll_words = [(33, "yes"), (26, "stop"), (15, "left")]
            for cid, cname in enroll_words:
                assert cid not in base_cls and classes[cid] == cname

            # Disjoint test sets:
            #   - Quick intermediate eval: 150 Base-15 (10/cls) + 50/enrolled novel word
            #   - Final post-enrollment cold-boot eval: 600 Base-15 (40/cls) + 450 Novel (150/cls) = 1,050 held-out!
            base_te_quick_idx = np.concatenate([torch.where(y_te == c)[0].numpy()[:10] for c in base_cls])
            base_te_full_idx = np.concatenate([torch.where(y_te == c)[0].numpy()[:40] for c in base_cls])

            # --- Step 0: Build genuine Base-15 initial head (15 x 32 = 480 official train utterances) ---
            base_tr_idx = np.concatenate([rng.choice(torch.where(y_tr == c)[0].numpy(), size=32, replace=False) for c in base_cls])
            rng.shuffle(base_tr_idx)
            log(f"\n[Step 0: Base-15 Init] Streaming {len(base_tr_idx)} distinct official Base-15 train spectrograms (32/cls)...")
            raw_b0 = tensor_to_hwc_i8(X_tr[base_tr_idx], s_in)
            y_b0 = y_tr[base_tr_idx].numpy().astype(np.uint16)
            bb_ms, upd_ms = stream_e2e_train_raw(ser, raw_b0, y_b0, cpu_hz, chunk_size=8)
            slot, gen, a_eff, ret, com_ms = commit_and_cold_recover(ser, cpu_hz)

            # Mirror in Python ref (exact same chunk-8 order!)
            f_b0 = pt_extract_l2(X_tr[base_tr_idx])
            for i in range(0, len(y_b0), 8):
                pt_ref.update_batch_i8(f_b0[i:i + 8], y_tr[base_tr_idx[i:i + 8]])
            pt_ref.consolidate()

            # Evaluate pre-enrollment Base-15 on 300 disjoint official test spectrograms (20/cls)
            base_te_pre_idx = np.concatenate([torch.where(y_te == c)[0].numpy()[:20] for c in base_cls])
            raw_te0 = tensor_to_hwc_i8(X_te[base_te_pre_idx], s_in)
            y_te0 = y_te[base_te_pre_idx].numpy()
            preds0, avg_bb0, avg_hd0 = eval_e2e_predict_raw(ser, raw_te0, y_te0, cpu_hz)
            pt_preds0 = pt_ref.predict(pt_extract_l2(X_te[base_te_pre_idx]))
            acc0 = 100.0 * float(np.mean(preds0 == y_te0))
            pt_acc0 = 100.0 * float(np.mean(pt_preds0 == y_te0))
            match0 = 100.0 * float(np.mean(preds0 == pt_preds0))
            log(f"  [Step 0 PASS] Slot={'A' if slot==0 else 'B'} Gen={gen} | alpha={a_eff:.3e} ret={ret} | "
                f"train_bb={bb_ms/1e3:.1f}s train_upd={upd_ms:.1f}ms commit={com_ms:.1f}ms | "
                f"Pre-Enroll Base-15 Held-Out(N={len(y_te0)}) = {acc0:.2f}% (PT={pt_acc0:.2f}%, pred_match={match0:.2f}%) | "
                f"e2e_infer={avg_bb0:.2f}+{avg_hd0:.3f} ms")
            csv_rows.append({
                "stage": "Step0_Base15_Init", "enrolled_word": "Base-15", "train_samples": len(y_b0),
                "flash_slot": "A" if slot == 0 else "B", "flash_gen": gen, "chol_retries": ret,
                "commit_ms": round(com_ms, 1), "test_n": len(y_te0),
                "base15_acc": round(acc0, 2), "novel_recall": "", "seen_acc": round(acc0, 2),
                "pt_seen_acc": round(pt_acc0, 2), "pred_exact_match_pct": round(match0, 2),
            })

            # --- Steps 1..3: Sequentially enroll 3 brand-new keywords (48 distinct train utterances each) ---
            enrolled_so_far: List[Tuple[int, str]] = []
            for step_i, (cid, cname) in enumerate(enroll_words, start=1):
                c_tr_pool = torch.where(y_tr == cid)[0].numpy()
                c_tr_idx = rng.choice(c_tr_pool, size=48, replace=False)
                assert len(np.unique(c_tr_idx)) == 48
                log(f"\n[Step {step_i}: Enroll New Keyword '{cname}' (id={cid})] 48 distinct official train utterances "
                    f"(first 8 train indices: {c_tr_idx[:8].tolist()})...")

                raw_k = tensor_to_hwc_i8(X_tr[c_tr_idx], s_in)
                y_k = y_tr[c_tr_idx].numpy().astype(np.uint16)
                bb_ms, upd_ms = stream_e2e_train_raw(ser, raw_k, y_k, cpu_hz, chunk_size=8)
                slot, gen, a_eff, ret, com_ms = commit_and_cold_recover(ser, cpu_hz)

                f_k = pt_extract_l2(X_tr[c_tr_idx])
                for i in range(0, 48, 8):
                    pt_ref.update_batch_i8(f_k[i:i + 8], y_tr[c_tr_idx[i:i + 8]])
                pt_ref.consolidate()
                enrolled_so_far.append((cid, cname))

                is_final = (step_i == len(enroll_words))
                b_idx = base_te_full_idx if is_final else base_te_quick_idx
                n_per_nov = 150 if is_final else 50
                nov_idx_list = [torch.where(y_te == nc)[0].numpy()[:n_per_nov] for nc, _ in enrolled_so_far]
                eval_idx = np.concatenate([b_idx] + nov_idx_list)

                raw_ev = tensor_to_hwc_i8(X_te[eval_idx], s_in)
                y_ev = y_te[eval_idx].numpy()
                preds, avg_bb, avg_hd = eval_e2e_predict_raw(ser, raw_ev, y_ev, cpu_hz)
                pt_preds = pt_ref.predict(pt_extract_l2(X_te[eval_idx]))

                n_b = len(b_idx)
                base_acc = 100.0 * float(np.mean(preds[:n_b] == y_ev[:n_b]))
                nov_acc = 100.0 * float(np.mean(preds[n_b:] == y_ev[n_b:]))
                seen_acc = 100.0 * float(np.mean(preds == y_ev))
                pt_seen_acc = 100.0 * float(np.mean(pt_preds == y_ev))
                match_pct = 100.0 * float(np.mean(preds == pt_preds))

                per_word = []
                for nc, nname in enrolled_so_far:
                    m = (y_ev == nc)
                    per_word.append(f"{nname}={100.0 * float(np.mean(preds[m] == nc)):.1f}%")
                e2e_enroll_s = (bb_ms + upd_ms + com_ms) / 1e3
                log(f"  [Step {step_i} '{cname}' Cold-Boot Verified] Slot={'A' if slot==0 else 'B'} Gen={gen} | "
                    f"alpha={a_eff:.3e} ret={ret} | enroll_compute={e2e_enroll_s:.2f}s "
                    f"(bb={bb_ms/1e3:.2f}s + upd={upd_ms:.1f}ms + commit={com_ms:.1f}ms)")
                log(f"  [Step {step_i} Held-Out E2E (N={len(y_ev)})] Base-15={base_acc:.2f}% | NovelAvg={nov_acc:.2f}% "
                    f"({', '.join(per_word)}) | OverallSeen={seen_acc:.2f}% (PT={pt_seen_acc:.2f}%, match={match_pct:.2f}%) | "
                    f"e2e_infer={avg_bb:.2f}+{avg_hd:.3f} ms")
                csv_rows.append({
                    "stage": f"Step{step_i}_Enroll_{cname}", "enrolled_word": cname, "train_samples": 48,
                    "flash_slot": "A" if slot == 0 else "B", "flash_gen": gen, "chol_retries": ret,
                    "commit_ms": round(com_ms, 1), "test_n": len(y_ev),
                    "base15_acc": round(base_acc, 2), "novel_recall": round(nov_acc, 2),
                    "seen_acc": round(seen_acc, 2), "pt_seen_acc": round(pt_seen_acc, 2),
                    "pred_exact_match_pct": round(match_pct, 2),
                })

        else:
            # --- Mode zero20: 4-task KWS Zero-20 on-board E2E incremental stream (1,000 held-out final eval) ---
            seen_te_idx_list: List[np.ndarray] = []
            task_accs: List[float] = []
            pt_accs: List[float] = []
            for t in range(4):
                t_cls = novel_cls[t * 5:(t + 1) * 5]
                t_names = [classes[c] for c in t_cls]
                tr_idx = np.concatenate([rng.choice(torch.where(y_tr == c)[0].numpy(), size=32, replace=False) for c in t_cls])
                rng.shuffle(tr_idx)
                te_idx = np.concatenate([torch.where(y_te == c)[0].numpy()[:50] for c in t_cls])
                seen_te_idx_list.append(te_idx)

                log(f"\n[Zero-20 Task T{t}: {t_names}] Streaming {len(tr_idx)} raw train spectrograms (32/cls)...")
                raw_tr = tensor_to_hwc_i8(X_tr[tr_idx], s_in)
                y_tr_t = y_tr[tr_idx].numpy().astype(np.uint16)
                bb_ms, upd_ms = stream_e2e_train_raw(ser, raw_tr, y_tr_t, cpu_hz, chunk_size=8)
                slot, gen, a_eff, ret, com_ms = commit_and_cold_recover(ser, cpu_hz)

                f_tr = pt_extract_l2(X_tr[tr_idx])
                for i in range(0, len(tr_idx), 8):
                    pt_ref.update_batch_i8(f_tr[i:i + 8], y_tr[tr_idx[i:i + 8]])
                pt_ref.consolidate()

                # Evaluate intermediate tasks on 20/cls, and FINAL task T3 on ALL 1,000 held-out test spectrograms (50/cls)!
                if t < 3:
                    ev_idx = np.concatenate([arr[:20 * 5] for arr in seen_te_idx_list])
                    # pick 20/cls evenly from each seen class
                    ev_idx = np.concatenate([torch.where(y_te == c)[0].numpy()[:20] for c in novel_cls[:(t + 1) * 5]])
                else:
                    ev_idx = np.concatenate(seen_te_idx_list)
                    assert len(ev_idx) == 1000

                raw_ev = tensor_to_hwc_i8(X_te[ev_idx], s_in)
                y_ev = y_te[ev_idx].numpy()
                preds, avg_bb, avg_hd = eval_e2e_predict_raw(ser, raw_ev, y_ev, cpu_hz)
                pt_preds = pt_ref.predict(pt_extract_l2(X_te[ev_idx]))
                acc = 100.0 * float(np.mean(preds == y_ev))
                pt_acc = 100.0 * float(np.mean(pt_preds == y_ev))
                match_pct = 100.0 * float(np.mean(preds == pt_preds))
                task_accs.append(acc)
                pt_accs.append(pt_acc)
                log(f"  [Zero-20 T{t} Cold-Boot Verified] Slot={'A' if slot==0 else 'B'} Gen={gen} | alpha={a_eff:.3e} ret={ret} | "
                    f"E2E Acc(N={len(y_ev)}) = {acc:.2f}% (PT={pt_acc:.2f}%, pred_match={match_pct:.2f}%) | "
                    f"commit={com_ms:.1f}ms | infer={avg_bb:.2f}+{avg_hd:.3f} ms")
                csv_rows.append({
                    "stage": f"Zero20_T{t}", "enrolled_word": "+".join(t_names), "train_samples": len(tr_idx),
                    "flash_slot": "A" if slot == 0 else "B", "flash_gen": gen, "chol_retries": ret,
                    "commit_ms": round(com_ms, 1), "test_n": len(y_ev),
                    "base15_acc": "", "novel_recall": round(acc, 2),
                    "seen_acc": round(acc, 2), "pt_seen_acc": round(pt_acc, 2),
                    "pred_exact_match_pct": round(match_pct, 2),
                })
            log(f"\n[Zero-20 E2E Summary] AIA={np.mean(task_accs):.2f}% (PT={np.mean(pt_accs):.2f}%) | "
                f"Last(N=1000 held-out raw spectrograms)={task_accs[-1]:.2f}% (PT={pt_accs[-1]:.2f}%)")

        info_end = query_info_ext(ser)
        log(f"\n[F412ZG Full-8KB Stack Peak (post E2E VCP)] {info_end['stack_peak_8kb']} B / 8192 B "
            f"(free margin = {8192 - info_end['stack_peak_8kb']} B)")

        ser.write(SYNC + bytes([CMD_EXIT]))
        _ = read_exact(ser, 3)

    default_log = ROOT / "docs" / "logs" / (
        "f412_stage2_real_enroll_kws_raw.log" if args.mode == "enroll" else "f412_stage2_zero20_e2e_acc_raw.log"
    )
    default_csv = ROOT / "results_summary" / (
        "r56_f412_stage2_real_enroll_kws.csv" if args.mode == "enroll" else "r56_f412_stage2_zero20_e2e_acc.csv"
    )
    out_log = Path(args.log) if args.log else default_log
    out_csv = Path(args.csv) if args.csv else default_csv
    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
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
