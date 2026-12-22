"""单卡代表性形状 profiling：Qwen2.5-7B 形状的 28 层语言模型 + lm_head+CE。

说明：完整 7B Stage2（学生+教师+梯度+优化器）单卡显存可能不足，这里用「28 层共享
一套随机权重」构造与 Qwen2.5-7B 相同形状/算子组合的合成学生和教师前向/反向：
- q/k/v/o 投影使用 GQA 形状：28 查询头、4 KV 头、head_dim 128；
- MLP 使用 Qwen2.5-7B 形状 3584 -> 18944 -> 3584 + SwiGLU；
- 注意力使用 SDPA + 图像双向/文本因果的显式加性 mask（对应 Stage2 的显式 mask 路径）；
- 文本损失使用原始全序列 lm_head + CrossEntropyLoss；
- 教师分支 no_grad 前向。

输出：分段耗时（关闭 profiler）、峰值显存、kernel 级热点表和 profiler trace。
"""

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        xf = x.float()
        variance = xf.pow(2).mean(dim=-1, keepdim=True)
        xf = xf * torch.rsqrt(variance + self.eps)
        return self.weight * xf.to(dtype)


class Qwen2Layer(nn.Module):
    def __init__(self, dim, intermediate, heads, kv_heads, head_dim, device, dtype):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.groups = heads // kv_heads
        factory = {"device": device, "dtype": dtype}
        self.q_proj = nn.Linear(dim, heads * head_dim, bias=False, **factory)
        self.k_proj = nn.Linear(dim, kv_heads * head_dim, bias=False, **factory)
        self.v_proj = nn.Linear(dim, kv_heads * head_dim, bias=False, **factory)
        self.o_proj = nn.Linear(dim, heads * head_dim, bias=False, **factory)
        self.gate_proj = nn.Linear(dim, intermediate, bias=False, **factory)
        self.up_proj = nn.Linear(dim, intermediate, bias=False, **factory)
        self.down_proj = nn.Linear(intermediate, dim, bias=False, **factory)
        self.input_layernorm = RMSNorm(dim).to(device=device, dtype=dtype)
        self.post_attention_layernorm = RMSNorm(dim).to(device=device, dtype=dtype)

    def forward(self, x, mask):
        batch, seq, dim = x.shape
        normed = self.input_layernorm(x)
        q = self.q_proj(normed).view(batch, seq, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(normed).view(batch, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(normed).view(batch, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        k = k.unsqueeze(2).expand(batch, self.kv_heads, self.groups, seq, self.head_dim).reshape(
            batch, self.heads, seq, self.head_dim
        )
        v = v.unsqueeze(2).expand(batch, self.kv_heads, self.groups, seq, self.head_dim).reshape(
            batch, self.heads, seq, self.head_dim
        )
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attn = attn.transpose(1, 2).reshape(batch, seq, self.heads * self.head_dim)
        x = x + self.o_proj(attn)
        normed = self.post_attention_layernorm(x)
        mlp = self.down_proj(F.silu(self.gate_proj(normed)) * self.up_proj(normed))
        return x + mlp


def build_mask(seq_len, image_tokens, device):
    causal = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))
    mask = torch.where(causal, torch.zeros(seq_len, seq_len, dtype=torch.float32),
                       torch.full((seq_len, seq_len), float("-inf"), dtype=torch.float32))
    # 图像块内部双向可见（Stage2 的图像全注意力 mask）
    mask[:image_tokens, :image_tokens] = 0.0
    return mask.view(1, 1, seq_len, seq_len).to(device=device, dtype=torch.bfloat16)


def cfg():
    return {
        "rows": 800,
        "image_tokens": 729,
        "dim": 3584,
        "intermediate": 18944,
        "layers": 28,
        "heads": 28,
        "kv_heads": 4,
        "head_dim": 128,
        "vocab": 152064,
        "supervised_tokens": 6,
    }


def run_profile(device, trace_root: Path):
    from torch_npu import profiler
    import torch_npu  # noqa: F401

    params = cfg()
    seq = params["rows"]
    mask = build_mask(seq, params["image_tokens"], device)
    torch.manual_seed(17)
    base_hidden = (torch.randn((1, seq, params["dim"]), device=device, dtype=torch.bfloat16) * 0.05)

    student = Qwen2Layer(params["dim"], params["intermediate"], params["heads"],
                         params["kv_heads"], params["head_dim"], device, torch.bfloat16)
    teacher = Qwen2Layer(params["dim"], params["intermediate"], params["heads"],
                         params["kv_heads"], params["head_dim"], device, torch.bfloat16)
    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad_(False)
    lm_head = nn.Linear(params["dim"], params["vocab"], bias=False, device=device, dtype=torch.bfloat16)

    labels = torch.full((seq,), -100, dtype=torch.long, device=device)
    valid = torch.linspace(10, seq - 11, params["supervised_tokens"]).long().to(device)
    labels[valid] = torch.randint(0, params["vocab"], (params["supervised_tokens"],), device=device)

    def zero_grads():
        student.zero_grad(set_to_none=True)
        lm_head.zero_grad(set_to_none=True)

    def student_forward(backward: bool):
        zero_grads()
        h = base_hidden.detach().clone().requires_grad_(backward)
        if not backward:
            with torch.no_grad():
                for _ in range(params["layers"]):
                    h = student(h, mask)
                logits = lm_head(h[0])
                loss = F.cross_entropy(logits[:-1].float(), labels[1:])
                return loss
        for _ in range(params["layers"]):
            h = student(h, mask)
        logits = lm_head(h[0])
        loss = F.cross_entropy(logits[:-1].float(), labels[1:])
        loss.backward()
        return loss.detach()

    def teacher_forward():
        with torch.no_grad():
            h = base_hidden.detach().clone()
            for _ in range(params["layers"]):
                h = teacher(h, mask)
            return h

    def timed(name, fn, repeats=3):
        times = []
        peak = 0
        loss_value = None
        for _ in range(repeats):
            torch.npu.synchronize()
            torch.npu.reset_peak_memory_stats(device)
            start = time.perf_counter()
            out = fn()
            torch.npu.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
            peak = max(peak, torch.npu.max_memory_allocated(device))
            if isinstance(out, torch.Tensor) and out.dim() == 0:
                loss_value = float(out.detach().float().item())
        times.sort()
        median = times[len(times) // 2]
        print(f"[分段] {name}: median={median:.2f} ms min={times[0]:.2f} ms max={times[-1]:.2f} ms "
              f"peak_alloc={peak / 1024 ** 3:.2f} GiB loss={loss_value}")
        return {"median_ms": median, "min_ms": times[0], "max_ms": times[-1],
                "peak_allocated_bytes": peak, "loss": loss_value}

    # 预热一次，避免首次分配/编译影响。
    student_forward(True)
    zero_grads()
    teacher_forward()
    torch.npu.synchronize()

    results = {"config": params}
    results["student_fwd"] = timed("student_fwd", lambda: student_forward(False))
    results["student_fwd_bwd"] = timed("student_fwd_bwd", lambda: student_forward(True))
    results["teacher_fwd"] = timed("teacher_fwd", teacher_forward)

    zero_grads()
    trace_dir = trace_root / "trace"
    trace_dir.mkdir(parents=True, exist_ok=True)
    print(f"[trace] {trace_dir}")
    with profiler.profile(
        activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
        on_trace_ready=profiler.tensorboard_trace_handler(str(trace_dir)),
        profile_memory=False,
    ) as session:
        with torch.profiler.record_function("Student28FwdBwd"):
            student_forward(True)
            torch.npu.synchronize()
        with torch.profiler.record_function("Teacher28Fwd"):
            teacher_forward()
            torch.npu.synchronize()
    zero_grads()

    kernels = []
    top = []
    kernel_csv = list(trace_dir.rglob("kernel_details.csv"))
    if kernel_csv:
        agg = defaultdict(lambda: [0, 0.0])
        with open(kernel_csv[0], newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                name = row.get("Name", "")
                try:
                    duration = float(row.get("Duration(us)", 0))
                except ValueError:
                    continue
                agg[name][0] += 1
                agg[name][1] += duration
        total = sum(value[1] for value in agg.values())
        kernels = sorted(
            ({"name": name, "count": count, "total_us": dur, "share": dur / total if total else 0.0}
             for name, (count, dur) in agg.items()),
            key=lambda item: item["total_us"], reverse=True,
        )
        print(f"[kernel] 总设备时长 {total / 1000:.2f} ms，Top 20：")
        for item in kernels[:20]:
            top.append(item)
            print(f"  {item['count']:5d} x {item['name']:55s} {item['total_us']/1000:8.2f} ms "
                  f"({item['share']*100:5.1f}%)")
    results["kernels_top"] = top
    results["profile_files"] = [p.relative_to(trace_root).as_posix() for p in trace_dir.rglob("*trace*.json")]
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    import torch_npu  # noqa: F401

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    started = time.strftime("%Y%m%dT%H%M%S")
    out_dir = args.out_dir or (Path(__file__).resolve().parent / "results" / f"single-card-profile-{started}")
    out_dir.mkdir(parents=True, exist_ok=True)
    results = run_profile(device, out_dir)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[汇总] {summary_path}")


if __name__ == "__main__":
    main()
