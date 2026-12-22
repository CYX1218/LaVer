DESCRIPTION = "LaVer RMSNorm 参考计算"
DEFAULT_SHAPE = (800, 3584)
EPSILON = 1e-6

# 预期值用对应的数学算式独立算出，保留九位小数。
EXAMPLES = (
    ("manual", [3.0, 4.0], [1.0, 1.0], [0.848528103, 1.131370805]),
    ("zeros", [0.0, 0.0], [1.0, 1.0], [0.0, 0.0]),
    ("weighted", [3.0, -4.0], [2.0, 0.5], [1.697056207, -0.565685402]),
)


def rms_norm(hidden_states, weight, epsilon):
    # 运算顺序与 LaVer 的 Qwen2_5RMSNorm.forward() 一致。
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.float()
    variance = hidden_states.pow(2).mean(dim=-1, keepdim=True)
    hidden_states = hidden_states * (variance + epsilon).rsqrt()
    return weight * hidden_states.to(input_dtype)


def check(device):
    import torch

    from common import compare_tensors

    dtype = torch.float32
    checks = []
    for name, inputs, weights, expected_values in EXAMPLES:
        hidden_states = torch.tensor(inputs, dtype=dtype, device=device)
        weight = torch.tensor(weights, dtype=dtype, device=device)
        actual = rms_norm(hidden_states, weight, EPSILON)
        expected = torch.tensor(expected_values, dtype=dtype, device=device)
        checks.append({
            "name": name,
            "input": inputs,
            "weight": weights,
            "epsilon": EPSILON,
            "shape": list(hidden_states.shape),
            "dtype": str(actual.dtype),
            "device": str(actual.device),
            **compare_tensors(actual, expected, atol=1e-6, rtol=0.0),
        })
    return checks


def fused_rms_norm(hidden_states, weight, epsilon):
    import torch_npu

    return torch_npu.npu_rms_norm(hidden_states, weight, epsilon=epsilon)[0]


def make_workload(device, dtype, shape):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(17)
    hidden_states = torch.randn(shape, generator=generator).to(device, dtype=dtype).requires_grad_()
    weight = (0.75 + 0.5 * torch.rand(shape[-1], generator=generator)).to(device, dtype=dtype).requires_grad_()
    # 按行数缩放，方便在权重梯度接近零时比较绝对误差。
    upstream = (torch.randn(shape, generator=generator) / shape[0] ** 0.5).to(device, dtype=dtype)
    return hidden_states, weight, upstream


def training_results(implementation, workload):
    import torch

    hidden_states, weight, upstream = workload
    output = implementation(hidden_states, weight, EPSILON)
    gradients = torch.autograd.grad(output, (hidden_states, weight), grad_outputs=upstream)
    return (output, *gradients)


def _workload_variants(workload):
    import torch

    hidden_states, _, _ = workload
    device, dtype = hidden_states.device, hidden_states.dtype
    rows, hidden_size = hidden_states.shape
    yield "default", workload

    def make(shape, seed, non_contiguous=False):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        if non_contiguous:
            base = torch.randn((shape[0], shape[1] * 2), generator=generator).to(device, dtype=dtype)
            hidden = base[:, ::2].requires_grad_()
        else:
            hidden = torch.randn(shape, generator=generator).to(device, dtype=dtype).requires_grad_()
        weight = (0.75 + 0.5 * torch.rand(hidden_size, generator=generator)).to(device, dtype=dtype).requires_grad_()
        upstream = (torch.randn(shape, generator=generator) / shape[0] ** 0.5).to(device, dtype=dtype)
        return hidden, weight, upstream

    yield f"shape_729x{hidden_size}", make((729, hidden_size), 17 + 729)
    yield f"shape_1x{hidden_size}", make((1, hidden_size), 17 + 1)
    yield f"shape_{rows}x{hidden_size}_noncontiguous", make((rows, hidden_size), 17 + rows, non_contiguous=True)


def compare_implementations(workload):
    import torch

    from common import compare_tensors

    # 原版在乘权重前转回 BF16，融合版的舍入位置可能不同。
    if workload[0].dtype == torch.bfloat16:
        tolerances = [(0.0078125, 0.015625), (0.0005, 0.02), (0.015625, 0.02)]
    else:
        tolerances = [(2e-5, 2e-5)] * 3
    checks = []
    for label, variant in _workload_variants(workload):
        reference = training_results(rms_norm, variant)
        fused = training_results(fused_rms_norm, variant)
        for suffix, actual, expected, (atol, rtol) in zip(
            ("output", "input_grad", "weight_grad"), fused, reference, tolerances, strict=True
        ):
            checks.append({
                "name": f"{label}/{suffix}",
                "shape": list(actual.shape),
                "dtype": str(actual.dtype),
                "device": str(actual.device),
                "non_contiguous_input": bool(label.endswith("noncontiguous")),
                **compare_tensors(actual, expected, atol=atol, rtol=rtol, include_values=False),
            })
    return checks


def benchmark_operations(workload, with_fused):
    implementations = {"reference": rms_norm}
    if with_fused:
        implementations["fused"] = fused_rms_norm

    def forward(implementation):
        import torch

        with torch.no_grad():
            return implementation(workload[0], workload[1], EPSILON)

    return {
        "forward": {name: (lambda impl=impl: forward(impl)) for name, impl in implementations.items()},
        "forward_backward": {
            name: (lambda impl=impl: training_results(impl, workload)) for name, impl in implementations.items()
        },
    }
