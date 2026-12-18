"""Export trained Tiny-DSCNN (80 KB INT8 Flash) to zero-dependency C99 weights + golden test vectors.

Performs:
  1. Exact BatchNorm2d folding into Conv2d weights/biases.
  2. Symmetric per-output-channel INT8 weight quantization ([-127, +127]).
  3. Real-data activation scale calibration (INT8 input, UINT8 post-ReLU hidden layers, zp=0).
  4. Full Base-15 KWS test-set accuracy verification comparing FP32 vs exact integer-MAC C99 model.
  5. Exports `tiny_dscnn_weights.h` and `tiny_dscnn_weights.c` (~97 KB total Flash) with 2 real
     KWS (32x32x3) raw spectrograms and their exact PyTorch reference 192-d L2-normalized features.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinyacl.models.backbones import TinyConvBackbone


def fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold eval-mode BatchNorm2d exactly into Conv2d (w_folded, b_folded)."""
    w = conv.weight.detach().float()
    b = conv.bias.detach().float() if conv.bias is not None else torch.zeros(w.shape[0])
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    inv_std = gamma / torch.sqrt(var + bn.eps)
    w_f = w * inv_std.view(-1, 1, 1, 1)
    b_f = beta + (b - mean) * inv_std
    return w_f, b_f


def extract_layers(model: TinyConvBackbone) -> List[Dict[str, object]]:
    """Extract all 13 Conv+BN+ReLU layers in sequential order."""
    layers: List[Dict[str, object]] = []
    # 0: stem
    w_f, b_f = fold_conv_bn(model.stem[0], model.stem[1])
    layers.append({
        "name": "stem", "kind": "conv3x3", "stride": 1,
        "in_ch": 3, "out_ch": w_f.shape[0], "w_f": w_f, "b_f": b_f,
    })
    for idx, blk in enumerate(model.blocks):
        w_dw, b_dw = fold_conv_bn(blk.dw, blk.bn1)
        layers.append({
            "name": f"b{idx}_dw", "kind": "dw3x3", "stride": blk.dw.stride[0],
            "in_ch": w_dw.shape[0], "out_ch": w_dw.shape[0], "w_f": w_dw, "b_f": b_dw,
        })
        w_pw, b_pw = fold_conv_bn(blk.pw, blk.bn2)
        layers.append({
            "name": f"b{idx}_pw", "kind": "pw1x1", "stride": 1,
            "in_ch": w_pw.shape[1], "out_ch": w_pw.shape[0], "w_f": w_pw, "b_f": b_pw,
        })
    return layers


@torch.no_grad()
def calibrate_and_quantize(
    layers: List[Dict[str, object]],
    x_calib: torch.Tensor,
) -> Tuple[float, List[Dict[str, object]]]:
    """Calibrate input & post-ReLU UINT8 scales and quantize weights per-channel INT8."""
    # Symmetric INT8 input scale (99.95% percentile to avoid single outlier saturation)
    in_max = float(torch.quantile(x_calib.abs().flatten(), 0.9995).item())
    s_in = max(in_max, 1e-5) / 127.0

    # Quantize input as C99 will see it
    x_q = torch.clamp(torch.round(x_calib / s_in), -127.0, 127.0)
    cur_scale = s_in
    cur_x_q = x_q

    q_layers: List[Dict[str, object]] = []
    for li, lyr in enumerate(layers):
        w_f: torch.Tensor = lyr["w_f"]  # [C_out, C_in_g, kH, kW]
        b_f: torch.Tensor = lyr["b_f"]
        w_max = w_f.abs().amax(dim=(1, 2, 3)).clamp(min=1e-8)
        s_w = w_max / 127.0
        w_q = torch.clamp(torch.round(w_f / s_w.view(-1, 1, 1, 1)), -127.0, 127.0)

        # Simulate exact integer MAC on calibration batch
        kind = lyr["kind"]
        stride = int(lyr["stride"])
        if kind == "conv3x3":
            acc = F.conv2d(cur_x_q, w_q, bias=None, stride=stride, padding=1)
        elif kind == "dw3x3":
            acc = F.conv2d(cur_x_q, w_q, bias=None, stride=stride, padding=1, groups=int(lyr["in_ch"]))
        else:
            acc = F.conv2d(cur_x_q, w_q, bias=None, stride=1, padding=0)

        y_fp = acc * (cur_scale * s_w).view(1, -1, 1, 1) + b_f.view(1, -1, 1, 1)
        y_relu = F.relu(y_fp)

        is_last = (li == len(layers) - 1)
        if not is_last:
            a_max = float(torch.quantile(y_relu.flatten(), 0.9999).item())
            s_out = max(a_max, 1e-6) / 255.0
            m_c = (cur_scale * s_w) / s_out
            b_c = b_f / s_out
            y_scaled = acc * m_c.view(1, -1, 1, 1) + b_c.view(1, -1, 1, 1)
            cur_x_q = torch.clamp(torch.floor(F.relu(y_scaled) + 0.5), 0.0, 255.0)
            cur_scale = s_out
        else:
            s_out = 1.0
            m_c = cur_scale * s_w
            b_c = b_f
            cur_x_q = y_relu

        q_layers.append({
            **lyr,
            "w_q": w_q.to(torch.int8),
            "s_w": s_w.float(),
            "m_c": m_c.float(),
            "b_c": b_c.float(),
            "s_out": float(s_out),
        })
    return float(s_in), q_layers


@torch.no_grad()
def forward_int8_sim(x_i8: torch.Tensor, q_layers: List[Dict[str, object]]) -> torch.Tensor:
    """Exact bit-equivalent Python mirror of the C99 integer-MAC Tiny-DSCNN forward pass."""
    cur = x_i8.float()
    for li, lyr in enumerate(q_layers):
        w_q = lyr["w_q"].float()
        kind = lyr["kind"]
        stride = int(lyr["stride"])
        if kind == "conv3x3":
            acc = F.conv2d(cur, w_q, bias=None, stride=stride, padding=1)
        elif kind == "dw3x3":
            acc = F.conv2d(cur, w_q, bias=None, stride=stride, padding=1, groups=int(lyr["in_ch"]))
        else:
            acc = F.conv2d(cur, w_q, bias=None, stride=1, padding=0)
        y = acc * lyr["m_c"].view(1, -1, 1, 1) + lyr["b_c"].view(1, -1, 1, 1)
        y = F.relu(y)
        if li < len(q_layers) - 1:
            cur = torch.clamp(torch.floor(y + 0.5), 0.0, 255.0)
        else:
            cur = y
    feat = cur.mean(dim=(2, 3))
    return feat


def fmt_i8_array(name: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1).astype(np.int8)
    lines = [f"const int8_t {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), 20):
        lines.append("    " + ", ".join(str(int(v)) for v in flat[i:i + 20]) + ",")
    lines.append("};")
    return "\n".join(lines)


def fmt_f32_array(name: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1).astype(np.float32)
    lines = [f"const float {name}[{len(flat)}] = {{"]
    for i in range(0, len(flat), 8):
        lines.append("    " + ", ".join(f"{float(v):.8e}f" for v in flat[i:i + 8]) + ",")
    lines.append("};")
    return "\n".join(lines)


def main() -> int:
    ckpt_path = ROOT / "results" / "e2_v3_kws" / "20261215_150138_speech_commands_v2_tiny_dscnn" / "kws_tiny_dscnn_b15.pt"
    kws_cache = ROOT / "base-session" / "dataset" / "speech_commands_v2" / "speech_commands_v2_mel32.pt"

    print(f"[Export] Loading checkpoint: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    elif isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    model = TinyConvBackbone(num_classes=35, width_mult=1.0)
    model.load_state_dict(state)
    model.eval()

    print(f"[Export] Loading KWS cached spectrograms: {kws_cache}")
    blob = torch.load(kws_cache, map_location="cpu", weights_only=False)
    X_train = blob["X_train"].float()
    y_train = blob["y_train"].long()
    X_test = blob["X_test"].float()
    y_test = blob["y_test"].long()

    # Calibrate on 256 deterministic training samples across all classes
    rng = np.random.default_rng(42)
    cal_idx = rng.choice(len(X_train), size=256, replace=False)
    layers = extract_layers(model)
    s_in, q_layers = calibrate_and_quantize(layers, X_train[cal_idx])

    # Evaluate on Base-15 KWS test set (same protocol as E1: 96.56% FP32)
    base_mask = y_test < 15
    X_te15 = X_test[base_mask]
    y_te15 = y_test[base_mask]

    with torch.no_grad():
        fp_feat = model.extract_features(X_te15)
        fp_pred = model.fc(fp_feat).argmax(dim=1)
        fp_acc = 100.0 * float((fp_pred == y_te15).float().mean().item())

        X_te15_i8 = torch.clamp(torch.round(X_te15 / s_in), -127.0, 127.0).to(torch.int8)
        q_feat = forward_int8_sim(X_te15_i8, q_layers)
        q_pred = model.fc(q_feat).argmax(dim=1)
        q_acc = 100.0 * float((q_pred == y_te15).float().mean().item())

        fp_norm = F.normalize(fp_feat, p=2, dim=1)
        q_norm = F.normalize(q_feat, p=2, dim=1)
        cos_sim = float((fp_norm * q_norm).sum(dim=1).mean().item())

    print(f"[Verify] Base-15 KWS Test (N={len(y_te15)}): FP32={fp_acc:.2f}% | Folded-INT8-C99={q_acc:.2f}% "
          f"(drop={fp_acc - q_acc:+.2f} pp) | Mean Feat CosSim={cos_sim:.6f}")

    # Pick 2 real KWS test samples (one base word, one novel word) as on-board bit-exact golden inputs
    idx_base = int(torch.where(y_test == 0)[0][0].item())
    idx_novel = int(torch.where(y_test == 20)[0][0].item())
    golden_idxs = [idx_base, idx_novel]
    golden_x = X_test[golden_idxs]
    golden_y = [int(y_test[i].item()) for i in golden_idxs]
    golden_i8_chw = torch.clamp(torch.round(golden_x / s_in), -127.0, 127.0).to(torch.int8)
    # Convert to HWC [2, 32, 32, 3] for zero-copy C99 input
    golden_i8_hwc = golden_i8_chw.permute(0, 2, 3, 1).contiguous().numpy()
    golden_feat_norm = F.normalize(forward_int8_sim(golden_i8_chw, q_layers), p=2, dim=1).numpy()

    # Prepare HWC weight layouts for C99:
    #   conv3x3: [C_out, 3, 3, C_in]
    #   dw3x3  : [C_out, 3, 3]
    #   pw1x1  : [C_out, C_in]
    total_w_bytes = 0
    total_sb_bytes = 0
    c_body: List[str] = [
        "/* Auto-generated by scripts/export_tiny_dscnn_int8_c.py from kws_tiny_dscnn_b15.pt */",
        "#include \"tiny_dscnn_weights.h\"",
        "",
    ]
    h_decls: List[str] = []

    for lyr in q_layers:
        nm = lyr["name"]
        kind = lyr["kind"]
        wq = lyr["w_q"]  # [C_out, C_in_g, kH, kW]
        if kind == "conv3x3":
            w_arr = wq.permute(0, 2, 3, 1).contiguous().numpy()  # [C_out, 3, 3, C_in]
        elif kind == "dw3x3":
            w_arr = wq[:, 0, :, :].contiguous().numpy()          # [C_out, 3, 3]
        else:
            w_arr = wq[:, :, 0, 0].contiguous().numpy()          # [C_out, C_in]
        mc_arr = lyr["m_c"].numpy()
        bc_arr = lyr["b_c"].numpy()

        total_w_bytes += w_arr.size
        total_sb_bytes += (mc_arr.size + bc_arr.size) * 4

        h_decls.append(f"extern const int8_t tiny_dscnn_{nm}_w[{w_arr.size}];")
        h_decls.append(f"extern const float  tiny_dscnn_{nm}_m[{mc_arr.size}];")
        h_decls.append(f"extern const float  tiny_dscnn_{nm}_b[{bc_arr.size}];")

        c_body.append(fmt_i8_array(f"tiny_dscnn_{nm}_w", w_arr))
        c_body.append(fmt_f32_array(f"tiny_dscnn_{nm}_m", mc_arr))
        c_body.append(fmt_f32_array(f"tiny_dscnn_{nm}_b", bc_arr))
        c_body.append("")

    c_body.append(fmt_i8_array("TINY_DSCNN_GOLDEN_INPUT_HWC", golden_i8_hwc))
    c_body.append(fmt_f32_array("TINY_DSCNN_GOLDEN_FEAT_L2", golden_feat_norm))
    c_body.append(f"const uint16_t TINY_DSCNN_GOLDEN_LABELS[2] = {{ {golden_y[0]}u, {golden_y[1]}u }};")

    header_txt = "\n".join([
        "/* Auto-generated by scripts/export_tiny_dscnn_int8_c.py (kws_tiny_dscnn_b15.pt) */",
        "#ifndef TINY_DSCNN_WEIGHTS_H",
        "#define TINY_DSCNN_WEIGHTS_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define TINY_DSCNN_INPUT_SCALE    ({s_in:.8e}f)",
        "#define TINY_DSCNN_NUM_GOLDEN     (2u)",
        f"#define TINY_DSCNN_WEIGHT_BYTES   ({total_w_bytes}u)",
        f"#define TINY_DSCNN_META_BYTES     ({total_sb_bytes}u)",
        f"#define TINY_DSCNN_TOTAL_FLASH_B  ({total_w_bytes + total_sb_bytes}u)",
        f"/* Calibrated KWS Base-15 Test Acc: FP32={fp_acc:.2f}%, INT8-C99={q_acc:.2f}%, Feat CosSim={cos_sim:.6f} */",
        "",
        *h_decls,
        "",
        "extern const int8_t   TINY_DSCNN_GOLDEN_INPUT_HWC[2 * 32 * 32 * 3];",
        "extern const float    TINY_DSCNN_GOLDEN_FEAT_L2[2 * 192];",
        "extern const uint16_t TINY_DSCNN_GOLDEN_LABELS[2];",
        "",
        "#endif /* TINY_DSCNN_WEIGHTS_H */",
        "",
    ])

    for out_dir in [
        ROOT / "firmware" / "stm32f412_tinyacl" / "Core",
    ]:
        (out_dir / "Inc" / "tiny_dscnn_weights.h").write_text(header_txt, encoding="utf-8")
        (out_dir / "Src" / "tiny_dscnn_weights.c").write_text("\n".join(c_body) + "\n", encoding="utf-8")

    print(f"[Export] Weights={total_w_bytes} B ({total_w_bytes/1024:.2f} KB) + Scales/Bias={total_sb_bytes} B ({total_sb_bytes/1024:.2f} KB) "
          f"= {total_w_bytes + total_sb_bytes} B ({(total_w_bytes + total_sb_bytes)/1024:.2f} KB) Flash!")
    print("[Export] Written -> firmware/stm32f412_tinyacl/Core/{Inc,Src}/tiny_dscnn_weights.{h,c}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
