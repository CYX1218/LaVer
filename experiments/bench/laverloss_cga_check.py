"""LaverLoss 接入融合归一化/后处理的单卡 NPU 验证脚本。

用法：
  ASCEND_RT_VISIBLE_DEVICES=<卡号> python experiments/bench/laverloss_cga_check.py --mode all
"""

import argparse
import os
import sys
from pathlib import Path

import torch


def _setup_paths():
    repo_root = Path(__file__).resolve().parents[2]
    laver_src = repo_root / "src"
    sys.path.insert(0, str(laver_src))
    os.environ.setdefault("LAVER_ASCEND_CGA_LIB_DIR", str(Path(__file__).resolve().parent / "cases"))


def _disable_all_reduce_for_single_rank():
    # 单进程测试没有分布式进程组；world_size=1 时 SUM all_reduce 是恒等操作。
    torch.distributed.all_reduce = lambda *args, **kwargs: None


def _make_loss(dim, image_token_id, device):
    from llamafactory.model.laver.modeling_laver import LaverLoss

    return LaverLoss(
        out_dim=dim,
        image_token_id=image_token_id,
        image_end_id=image_token_id,
        warmup_teacher_temp=0.04,
        teacher_temp=0.04,
        student_temp=0.1,
        center_momentum=0.9,
        lambda1=1.0,
        lambda2=1.0,
        warmup_teacher_temp_steps=1000,
        teacher_temp_steps=1000,
    ).to(device)


def _set_enabled(value):
    os.environ["LAVER_ASCEND_CGA_ENABLE"] = "1" if value else "0"


def unit_check(device, rows, dim):
    import torch_npu  # noqa: F401
    from llamafactory.model.laver import ascend_cga
    from llamafactory.model.laver import modeling_laver

    _disable_all_reduce_for_single_rank()
    print(f"[LaVer源码] {modeling_laver.__file__}")
    print(f"[算子开关] enabled={ascend_cga.enabled()} lib_dir={ascend_cga._library_dir()}")
    image_token_id = 151665
    generator = torch.Generator(device="cpu").manual_seed(17)
    student_base = torch.randn((1, rows, dim), generator=generator).to(device=device, dtype=torch.bfloat16)
    teacher_base = torch.randn((1, rows, dim), generator=generator).to(device=device, dtype=torch.bfloat16)
    teacher_before = teacher_base.detach().clone()
    input_ids = torch.full((1, rows), image_token_id, dtype=torch.long, device=device)
    student_mask = torch.ones((1, rows), dtype=torch.bool, device=device)

    _set_enabled(False)
    loss_ref_fn = _make_loss(dim, image_token_id, device)
    student_ref = student_base.detach().clone().requires_grad_()
    loss_ref, sim_ref = loss_ref_fn(student_ref, teacher_base, student_mask, input_ids, 0, 1.0, 1.0)
    grad_ref = torch.autograd.grad(loss_ref, student_ref)[0]
    center_ref = loss_ref_fn.center_patch.detach().clone()
    torch.npu.synchronize()

    _set_enabled(True)
    ascend_cga.STATS["calls"] = 0
    loss_fused_fn = _make_loss(dim, image_token_id, device)
    student_fused = student_base.detach().clone().requires_grad_()
    loss_fused, sim_fused = loss_fused_fn(student_fused, teacher_base, student_mask, input_ids, 0, 1.0, 1.0)
    grad_fused = torch.autograd.grad(loss_fused, student_fused)[0]
    center_fused = loss_fused_fn.center_patch.detach().clone()
    torch.npu.synchronize()
    calls = ascend_cga.STATS["calls"]
    _set_enabled(False)

    loss_diff = (loss_fused.float() - loss_ref.float()).abs().item()
    sim_diff = abs(float(sim_fused) - float(sim_ref))
    grad_diff = (grad_fused.float() - grad_ref.float()).abs().max().item()
    center_diff = (center_fused.float() - center_ref.float()).abs().max().item()
    teacher_unchanged = torch.equal(teacher_base, teacher_before)
    print(f"[单元] loss ref={loss_ref.item():.8g} fused={loss_fused.item():.8g} diff={loss_diff:.3e} dtype={loss_ref.dtype}/{loss_fused.dtype}")
    print(f"[单元] avg_similarity ref={sim_ref:.8g} fused={sim_fused:.8g} diff={sim_diff:.3e}")
    print(f"[单元] student_grad max_abs_diff={grad_diff:.3e} ref_max={grad_ref.float().abs().max().item():.8g}")
    print(f"[单元] center_patch max_abs_diff={center_diff:.3e} teacher_unchanged={teacher_unchanged} fused_calls={calls}")
    passed = (
        calls >= 1
        and bool(torch.isfinite(loss_fused).item())
        and bool(torch.isfinite(grad_fused).all().item())
        and loss_diff <= 1e-4
        and sim_diff <= 1e-4
        and grad_diff <= 1e-4
        and center_diff <= 1e-7
        and teacher_unchanged
        and loss_ref.dtype == loss_fused.dtype
    )
    print(f"[单元结论] {'PASS' if passed else 'FAIL'}")
    return passed


def step_check(device, rows, dim):
    import torch_npu  # noqa: F401
    from llamafactory.model.laver import ascend_cga
    from llamafactory.model.laver import modeling_laver

    _disable_all_reduce_for_single_rank()
    image_token_id = 151665
    generator = torch.Generator(device="cpu").manual_seed(23)
    features = torch.randn((1, rows, dim), generator=generator).to(device=device, dtype=torch.bfloat16)
    teacher_base = torch.randn((1, rows, dim), generator=generator).to(device=device, dtype=torch.bfloat16)
    teacher_before = teacher_base.detach().clone()
    input_ids = torch.full((1, rows), image_token_id, dtype=torch.long, device=device)
    student_mask = torch.ones((1, rows), dtype=torch.bool, device=device)

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Sequential(
                torch.nn.Linear(dim, 512, bias=False),
                torch.nn.GELU(),
                torch.nn.Linear(512, dim, bias=False),
            )

        def forward(self, x):
            return self.mlp(x)

    torch.manual_seed(31)
    head_ref = Head().to(device=device, dtype=torch.bfloat16)
    head_fused = Head().to(device=device, dtype=torch.bfloat16)
    head_fused.load_state_dict(head_ref.state_dict())

    def run(head, enabled):
        _set_enabled(enabled)
        ascend_cga.STATS["calls"] = 0
        loss_fn = _make_loss(dim, image_token_id, device)
        optimizer = torch.optim.SGD(head.parameters(), lr=1e-4)
        student_logits = head(features)
        loss, similarity = loss_fn(student_logits, teacher_base, student_mask, input_ids, 0, 1.0, 1.0)
        loss.backward()
        grad_norm = torch.sqrt(sum(p.grad.float().pow(2).sum() for p in head.parameters() if p.grad is not None))
        before = {name: p.detach().clone() for name, p in head.named_parameters()}
        optimizer.step()
        updates = {name: (p.detach() - before[name]).float() for name, p in head.named_parameters()}
        calls = ascend_cga.STATS["calls"]
        torch.npu.synchronize()
        return {
            "loss": loss.detach(),
            "similarity": similarity,
            "grad_norm": grad_norm.detach(),
            "updates": updates,
            "center_patch": loss_fn.center_patch.detach().clone(),
            "calls": calls,
        }

    ref = run(head_ref, False)
    fused = run(head_fused, True)
    _set_enabled(False)

    loss_diff = (fused["loss"].float() - ref["loss"].float()).abs().item()
    sim_diff = abs(float(fused["similarity"]) - float(ref["similarity"]))
    grad_norm_diff = (fused["grad_norm"].float() - ref["grad_norm"].float()).abs().item()
    grad_norm_rel = grad_norm_diff / max(float(ref["grad_norm"].abs().item()), 1e-12)
    update_abs = max((fused["updates"][k] - ref["updates"][k]).abs().max().item() for k in ref["updates"])
    ref_sq = sum((ref["updates"][k].double() ** 2).sum().item() for k in ref["updates"])
    diff_sq = sum(((fused["updates"][k] - ref["updates"][k]).double() ** 2).sum().item() for k in ref["updates"])
    update_rel_l2 = (diff_sq / max(ref_sq, 1e-30)) ** 0.5
    update_ref_max = max(ref["updates"][k].abs().max().item() for k in ref["updates"])
    center_diff = (fused["center_patch"].float() - ref["center_patch"].float()).abs().max().item()
    teacher_unchanged = torch.equal(teacher_base, teacher_before)
    print(f"[单步] loss ref={ref['loss'].item():.8g} fused={fused['loss'].item():.8g} diff={loss_diff:.3e}")
    print(f"[单步] similarity ref={ref['similarity']:.8g} fused={fused['similarity']:.8g} diff={sim_diff:.3e}")
    print(f"[单步] grad_norm ref={ref['grad_norm'].item():.8g} fused={fused['grad_norm'].item():.8g} rel={grad_norm_rel:.3e}")
    print(f"[单步] update max_abs_diff={update_abs:.3e} ref_max={update_ref_max:.3e} rel_l2={update_rel_l2:.3e}")
    print(f"[单步] center_patch diff={center_diff:.3e} teacher_unchanged={teacher_unchanged} fused_calls={fused['calls']}/{ref['calls']}")
    passed = (
        fused["calls"] == 1
        and ref["calls"] == 0
        and bool(torch.isfinite(fused["loss"]).item())
        and bool(torch.isfinite(fused["grad_norm"]).item())
        and loss_diff <= 1e-3
        and sim_diff <= 1e-4
        and grad_norm_rel <= 2e-2
        and update_rel_l2 <= 2e-2
        and center_diff <= 1e-7
        and teacher_unchanged
    )
    print(f"[单步结论] {'PASS' if passed else 'FAIL'}")
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("unit", "step", "all"), default="all")
    parser.add_argument("--rows", type=int, default=729)
    parser.add_argument("--hidden", type=int, default=3584)
    args = parser.parse_args()
    _setup_paths()
    if not torch.npu.is_available():
        print("需要 NPU 环境", file=sys.stderr)
        return 2
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    results = []
    if args.mode in ("unit", "all"):
        results.append(unit_check(device, args.rows, args.hidden))
    if args.mode in ("step", "all"):
        results.append(step_check(device, args.rows, args.hidden))
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
