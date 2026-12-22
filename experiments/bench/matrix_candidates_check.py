"""矩阵类算子候选微基准：lm_head+CE 只在监督位置计算，以及代表性层耗时。

用法：
  python -B matrix_candidates_check.py --mode cpu
  ASCEND_RT_VISIBLE_DEVICES=<卡号> python -u -B matrix_candidates_check.py --mode npu
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import measure  # noqa: E402


def tiny_equivalence():
    torch.manual_seed(0)
    sequence, dim, vocab = 12, 16, 32
    hidden = (torch.randn(sequence, dim) * 0.1).requires_grad_()
    weight = (torch.randn(vocab, dim) * 0.1).requires_grad_()
    labels = torch.full((sequence,), -100, dtype=torch.long)
    labels[3], labels[7], labels[9] = 5, 1, 11

    logits = hidden[:-1] @ weight.T
    loss_ref = F.cross_entropy(logits.float(), labels[1:])
    grad_h_ref, grad_w_ref = torch.autograd.grad(loss_ref, (hidden, weight))

    shift_labels = labels[1:]
    positions = (shift_labels != -100).nonzero(as_tuple=True)[0]
    hidden_sel = hidden[:-1][positions]
    logits_sel = hidden_sel @ weight.T
    loss_cand = F.cross_entropy(logits_sel.float(), shift_labels[positions])
    grad_h_cand, grad_w_cand = torch.autograd.grad(loss_cand, (hidden, weight))

    loss_diff = (loss_ref - loss_cand).abs().item()
    grad_h_diff = (grad_h_ref - grad_h_cand).abs().max().item()
    grad_w_diff = (grad_w_ref - grad_w_cand).abs().max().item()
    print(f"[CPU微小] loss_diff={loss_diff:.3e} grad_h_max_diff={grad_h_diff:.3e} grad_w_max_diff={grad_w_diff:.3e}")
    passed = loss_diff <= 1e-6 and grad_h_diff <= 1e-6 and grad_w_diff <= 1e-6
    return passed


def npu_check(rows=800, dim=3584, vocab=152064, supervised=6):
    import torch_npu  # noqa: F401

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    generator = torch.Generator(device="cpu").manual_seed(17)
    # 控制随机数大小，避免交叉熵溢出；权重和隐藏状态都用 BF16。
    hidden_base = (torch.randn(rows, dim, generator=generator) * 0.05).to(device=device, dtype=torch.bfloat16)
    weight_chunks = []
    chunk = 8192
    for start in range(0, vocab, chunk):
        count = min(chunk, vocab - start)
        block = (torch.randn(count, dim, generator=generator) * 0.02).to(device=device, dtype=torch.bfloat16)
        weight_chunks.append(block)
    weight_base = torch.cat(weight_chunks, dim=0)
    del weight_chunks
    labels = torch.full((rows,), -100, dtype=torch.long, device=device)
    positions_valid = torch.linspace(10, rows - 11, supervised).long().to(device)
    labels[positions_valid] = torch.randint(0, vocab, (supervised,), generator=generator).to(device)
    shift_labels = labels[1:]
    positions = (shift_labels != -100).nonzero(as_tuple=True)[0]
    selected_labels = shift_labels[positions]
    print(f"[NPU] rows={rows} dim={dim} vocab={vocab} supervised={supervised} selected={positions.numel()}")

    def run_full(backward):
        h = hidden_base.detach().requires_grad_(backward)
        w = weight_base.detach().requires_grad_(backward)
        logits = F.linear(h, w)
        loss = F.cross_entropy(logits[:-1].float(), labels[1:])
        if not backward:
            return loss
        grads = torch.autograd.grad(loss, (h, w))
        return loss, *grads

    def run_supervised(backward):
        h = hidden_base.detach().requires_grad_(backward)
        w = weight_base.detach().requires_grad_(backward)
        hidden_sel = h[:-1][positions]
        logits = F.linear(hidden_sel, w)
        loss = F.cross_entropy(logits.float(), selected_labels)
        if not backward:
            return loss
        grads = torch.autograd.grad(loss, (h, w))
        return loss, *grads

    # 正确性对照：loss 和两项梯度。
    loss_ref, gh_ref, gw_ref = run_full(True)
    loss_cand, gh_cand, gw_cand = run_supervised(True)
    torch.npu.synchronize()
    loss_diff = (loss_ref.float() - loss_cand.float()).abs().item()
    loss_rel = loss_diff / max(float(loss_ref.float().abs().item()), 1e-12)
    gh_ref_f, gh_cand_f = gh_ref.float(), gh_cand.float()
    gh_diff = (gh_ref_f - gh_cand_f).abs().max().item()
    gh_rel = ((gh_ref_f - gh_cand_f).norm() / gh_ref_f.norm().clamp_min(1e-12)).item()
    gw_rel = ((gw_ref.float() - gw_cand.float()).norm() / gw_ref.float().norm().clamp_min(1e-12)).item()
    print(f"[数值] loss ref={loss_ref.item():.6f} cand={loss_cand.item():.6f} abs={loss_diff:.3e} rel={loss_rel:.3e}")
    print(f"[数值] grad_hidden max_abs_diff={gh_diff:.3e} rel_l2={gh_rel:.3e} grad_weight rel_l2={gw_rel:.3e}")
    del gh_ref, gh_cand, gw_ref, gw_cand, gh_ref_f, gh_cand_f
    torch.npu.empty_cache()

    sync = torch.npu.synchronize
    result = {}
    for label, ref_fn, cand_fn in (
        ("lm_head_ce_fwd", lambda: run_full(False), lambda: run_supervised(False)),
        ("lm_head_ce_fwd_bwd", lambda: run_full(True), lambda: run_supervised(True)),
    ):
        res = measure({"reference": ref_fn, "supervised_only": cand_fn}, sync, torch.npu)
        result[label] = res
        print(f"[计时] {label} speedup={res['speedups']['supervised_only']:.3f}x")
        for name, data in res["implementations"].items():
            print(f"  {name}: median={data['median_ms']:.4f} ms peak_inc={data['memory']['peak_increase_bytes']/1024/1024:.2f} MiB")

    # 代表性层耗时（合成张量，不含嵌入/通信/优化器），用于量级对照。
    layers = 28
    x = (torch.randn(rows, dim, generator=generator) * 0.05).to(device=device, dtype=torch.bfloat16)
    inter = 18944
    wg = (torch.randn(inter, dim, generator=generator) * 0.02).to(device=device, dtype=torch.bfloat16)
    wu = (torch.randn(inter, dim, generator=generator) * 0.02).to(device=device, dtype=torch.bfloat16)
    wd = (torch.randn(dim, inter, generator=generator) * 0.02).to(device=device, dtype=torch.bfloat16)

    def mlp_fwd():
        with torch.no_grad():
            return F.linear(F.silu(F.linear(x, wg)) * F.linear(x, wu), wd)

    def mlp_fwd_bwd():
        xg = x.detach().requires_grad_()
        params = [w.detach().requires_grad_() for w in (wg, wu, wd)]
        out = F.linear(F.silu(F.linear(xg, params[0])) * F.linear(xg, params[1]), params[2])
        loss = out.float().square().mean()
        return torch.autograd.grad(loss, (xg, *params))

    q = (torch.randn(1, 28, rows, 128, generator=generator) * 0.05).to(device=device, dtype=torch.bfloat16)
    k = (torch.randn(1, 28, rows, 128, generator=generator) * 0.05).to(device=device, dtype=torch.bfloat16)
    v = (torch.randn(1, 28, rows, 128, generator=generator) * 0.05).to(device=device, dtype=torch.bfloat16)

    def attn_fwd():
        with torch.no_grad():
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def attn_fwd_bwd():
        leaves = [t.detach().requires_grad_() for t in (q, k, v)]
        out = F.scaled_dot_product_attention(*leaves, is_causal=True)
        loss = out.float().square().mean()
        return torch.autograd.grad(loss, leaves)

    for label, op in (("mlp_layer_fwd", mlp_fwd), ("mlp_layer_fwd_bwd", mlp_fwd_bwd),
                      ("sdpa_layer_fwd", attn_fwd), ("sdpa_layer_fwd_bwd", attn_fwd_bwd)):
        res = measure({"reference": op}, sync, torch.npu)
        median = res["implementations"]["reference"]["median_ms"]
        print(f"[层] {label} median={median:.4f} ms  x{layers}层={median * layers:.2f} ms")
    return loss_rel <= 0.02 and gh_rel <= 0.02 and gw_rel <= 0.02


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu", "npu", "all"), default="all")
    args = parser.parse_args()
    results = []
    if args.mode in ("cpu", "all"):
        results.append(tiny_equivalence())
    if args.mode in ("npu", "all"):
        results.append(npu_check())
    print(f"[总结果] {'PASS' if all(results) else 'FAIL'}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
