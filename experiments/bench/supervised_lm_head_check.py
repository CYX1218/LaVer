"""验证 LaverForConditionalGeneration 的监督位置 lm_head+CE 优化。

- --mode cpu：CPU 小张量上比较原版位移 CE 与 _supervised_causal_lm_loss 的 loss/梯度，
  并检查形状异常/全 -100 时回退与开关读取；
- --mode npu：NPU 代表性形状 [800,3584]->[152064] 上做同样数值对照与计时。
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def _setup_paths():
    repo_root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo_root / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))


def reference_loss(hidden, weight, labels):
    logits = F.linear(hidden, weight).float()
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return F.cross_entropy(shift_logits.view(-1, weight.shape[0]), shift_labels.view(-1).to(shift_logits.device))


def cpu_check():
    from llamafactory.model.laver import modeling_laver

    print(f"[源码] {modeling_laver.__file__}")
    os.environ["LAVER_SUPERVISED_LM_HEAD_ENABLE"] = "0"
    assert not modeling_laver._supervised_lm_head_enabled()
    os.environ["LAVER_SUPERVISED_LM_HEAD_ENABLE"] = "1"
    assert modeling_laver._supervised_lm_head_enabled()
    os.environ["LAVER_SUPERVISED_LM_HEAD_ENABLE"] = "0"

    torch.manual_seed(0)
    batch, seq, dim, vocab = 2, 12, 16, 32
    hidden0 = torch.randn(batch, seq, dim) * 0.1
    weight0 = torch.randn(vocab, dim) * 0.1
    labels = torch.full((batch, seq), -100, dtype=torch.long)
    labels[0, [3, 7, 10]] = torch.tensor([5, 1, 11])
    labels[1, [2, 9]] = torch.tensor([7, 3])

    hidden_ref = hidden0.clone().requires_grad_()
    weight_ref = weight0.clone().requires_grad_()
    loss_ref = reference_loss(hidden_ref, weight_ref, labels)
    gh_ref, gw_ref = torch.autograd.grad(loss_ref, (hidden_ref, weight_ref))

    hidden_cand = hidden0.clone().requires_grad_()
    weight_cand = nn.Parameter(weight0.clone())
    head = lambda x: F.linear(x, weight_cand)
    loss_cand = modeling_laver._supervised_causal_lm_loss(head, hidden_cand, labels)
    gh_cand, gw_cand = torch.autograd.grad(loss_cand, (hidden_cand, weight_cand))
    loss_diff = (loss_ref - loss_cand).abs().item()
    gh_diff = (gh_ref - gh_cand).abs().max().item()
    gw_diff = (gw_ref - gw_cand).abs().max().item()
    print(f"[CPU] loss diff={loss_diff:.3e} grad_hidden diff={gh_diff:.3e} grad_weight diff={gw_diff:.3e}")

    fallback_all_ignored = modeling_laver._supervised_causal_lm_loss(
        head, hidden0, torch.full((batch, seq), -100, dtype=torch.long)
    )
    fallback_short = modeling_laver._supervised_causal_lm_loss(
        head, hidden0[:, :1, :], labels[:, :1]
    )
    fallback_shape = modeling_laver._supervised_causal_lm_loss(head, hidden0, labels[:1])
    print(f"[CPU] 回退检查 all_ignored={fallback_all_ignored is None} "
          f"short={fallback_short is None} shape={fallback_shape is None}")
    passed = (
        loss_diff <= 1e-6
        and gh_diff <= 1e-7
        and gw_diff <= 1e-7
        and fallback_all_ignored is None
        and fallback_short is None
        and fallback_shape is None
    )
    print(f"[CPU结论] {'PASS' if passed else 'FAIL'}")
    return passed


def npu_check(rows=800, dim=3584, vocab=152064, supervised=6):
    import torch_npu  # noqa: F401
    from llamafactory.model.laver import modeling_laver
    from common import measure

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    generator = torch.Generator(device="cpu").manual_seed(17)
    hidden_base = (torch.randn(rows, dim, generator=generator) * 0.05).to(device=device, dtype=torch.bfloat16)
    chunks = []
    chunk = 8192
    for start in range(0, vocab, chunk):
        count = min(chunk, vocab - start)
        chunks.append((torch.randn(count, dim, generator=generator) * 0.02).to(device=device, dtype=torch.bfloat16))
    weight_base = torch.cat(chunks, dim=0)
    del chunks
    labels = torch.full((rows,), -100, dtype=torch.long, device=device)
    valid = torch.linspace(10, rows - 11, supervised).long().to(device)
    labels[valid] = torch.randint(0, vocab, (supervised,), generator=generator).to(device)

    # 数值对照：参考路径和优化路径使用相同初值、独立叶子张量。
    hidden_ref = hidden_base.detach().requires_grad_()
    weight_ref = weight_base.detach().requires_grad_()
    loss_ref = reference_loss(hidden_ref.unsqueeze(0), weight_ref, labels.unsqueeze(0))
    gh_ref, gw_ref = torch.autograd.grad(loss_ref, (hidden_ref, weight_ref))

    hidden_cand = hidden_base.detach().requires_grad_()
    weight_cand = weight_base.detach().requires_grad_()
    head = lambda x: F.linear(x, weight_cand)
    loss_cand = modeling_laver._supervised_causal_lm_loss(head, hidden_cand.unsqueeze(0), labels.unsqueeze(0))
    gh_cand, gw_cand = torch.autograd.grad(loss_cand, (hidden_cand, weight_cand))
    torch.npu.synchronize()
    loss_rel = abs(float(loss_ref.float().item()) - float(loss_cand.float().item())) / max(abs(float(loss_ref.float().item())), 1e-12)
    gh_rel = ((gh_ref.float() - gh_cand.float()).norm() / gh_ref.float().norm().clamp_min(1e-12)).item()
    gw_rel = ((gw_ref.float() - gw_cand.float()).norm() / gw_ref.float().norm().clamp_min(1e-12)).item()
    print(f"[NPU] loss ref={loss_ref.item():.6f} cand={loss_cand.item():.6f} rel={loss_rel:.3e}")
    print(f"[NPU] grad_hidden rel_l2={gh_rel:.3e} grad_weight rel_l2={gw_rel:.3e}")
    del gh_ref, gh_cand, gw_ref, gw_cand
    torch.npu.empty_cache()

    hidden_for_bench = hidden_base.detach()
    weight_for_bench = weight_base.detach()

    def full_loss_and_grad():
        h = hidden_for_bench.clone().requires_grad_()
        w = weight_for_bench.detach().requires_grad_()
        loss = reference_loss(h.unsqueeze(0), w, labels.unsqueeze(0))
        torch.autograd.grad(loss, (h, w))
        return loss

    def supervised_loss_and_grad():
        h = hidden_for_bench.clone().requires_grad_()
        w = weight_for_bench.detach().requires_grad_()
        head_fn = lambda x: F.linear(x, w)
        loss = modeling_laver._supervised_causal_lm_loss(head_fn, h.unsqueeze(0), labels.unsqueeze(0))
        torch.autograd.grad(loss, (h, w))
        return loss

    def ref_fwd():
        return reference_loss(hidden_for_bench.unsqueeze(0), weight_for_bench, labels.unsqueeze(0))

    def cand_fwd():
        return modeling_laver._supervised_causal_lm_loss(
            lambda x: F.linear(x, weight_for_bench), hidden_for_bench.unsqueeze(0), labels.unsqueeze(0)
        )

    fwd = measure({"reference": ref_fwd, "supervised_only": cand_fwd}, torch.npu.synchronize, torch.npu)
    print(f"[计时] fwd speedup={fwd['speedups']['supervised_only']:.3f}x")
    for name, data in fwd["implementations"].items():
        print(f"  {name}: median={data['median_ms']:.4f} ms peak_inc={data['memory']['peak_increase_bytes']/1024/1024:.2f} MiB")

    fb = measure({"reference": full_loss_and_grad, "supervised_only": supervised_loss_and_grad},
                 torch.npu.synchronize, torch.npu)
    print(f"[计时] fwd_bwd speedup={fb['speedups']['supervised_only']:.3f}x")
    for name, data in fb["implementations"].items():
        print(f"  {name}: median={data['median_ms']:.4f} ms peak_inc={data['memory']['peak_increase_bytes']/1024/1024:.2f} MiB")

    passed = loss_rel <= 0.02 and gh_rel <= 0.02 and gw_rel <= 0.02
    print(f"[NPU结论] {'PASS' if passed else 'FAIL'}")
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu", "npu", "all"), default="all")
    args = parser.parse_args()
    _setup_paths()
    results = []
    if args.mode in ("cpu", "all"):
        results.append(cpu_check())
    if args.mode in ("npu", "all"):
        results.append(npu_check())
    print(f"[总结果] {'PASS' if all(results) else 'FAIL'}")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
