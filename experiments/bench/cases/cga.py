import ctypes
from pathlib import Path

DESCRIPTION = "LaVer Stage2 Gram 矩阵与 CGA 损失原版基线"
DEFAULT_SHAPE = (729, 3584)
STUDENT_TEMP = 0.1

# 预期值按 [2, 2] 特征手算，学生特征先除以 student_temp 再逐行归一化。
EXAMPLES = (
    ("directional", [1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], 1.0, 0.5),
    ("clamped", [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0], 1.0, 0.0),
    ("angle", [3.0, 4.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], 1.0, 0.32),
    ("temp_scaled", [0.3, 0.4, 0.0, 0.1], [1.0, 0.0, 0.0, 1.0], 0.1, 0.32),
)


def normalize_pair(student_patch, teacher_patch, student_temp=STUDENT_TEMP):
    import torch.nn.functional as F

    # 与 LaverLoss.forward() 一致：学生先除以学生温度，再分别 L2 归一化。
    student_norm = F.normalize(student_patch / student_temp, dim=-1, p=2)
    teacher_norm = F.normalize(teacher_patch, dim=-1, p=2)
    return student_norm, teacher_norm


def gram_pair(student_norm, teacher_norm):
    import torch

    matrix_student = torch.matmul(student_norm, student_norm.transpose(0, 1))
    matrix_teacher = torch.matmul(teacher_norm, teacher_norm.transpose(0, 1))
    return matrix_student, matrix_teacher


def cga_postprocess(matrix_student, matrix_teacher):
    import torch.nn.functional as F

    return F.relu(matrix_student - matrix_teacher).square().mean()


def cga_loss(student_patch, teacher_patch, student_temp=STUDENT_TEMP):
    student_norm, teacher_norm = normalize_pair(student_patch, teacher_patch, student_temp)
    matrix_student, matrix_teacher = gram_pair(student_norm, teacher_norm)
    return cga_postprocess(matrix_student, matrix_teacher)


def training_result(student_patch, teacher_patch):
    import torch

    loss = cga_loss(student_patch, teacher_patch)
    grad = torch.autograd.grad(loss, student_patch)[0]
    return loss, grad


LIBRARY_PATH = Path(__file__).with_name("libcga_postprocess.so")
NORMALIZE_LIBRARY_PATH = Path(__file__).with_name("libcga_normalize.so")
BLOCK_DIM = 16
_LIBRARY = None
_NORMALIZE_LIBRARY = None
_WORKSPACES = {}
_FUSED_AUTOGRAD = None
_FUSED_NORMALIZE_AUTOGRAD = None


def _load_library():
    global _LIBRARY
    if _LIBRARY is None:
        if not LIBRARY_PATH.is_file():
            raise RuntimeError(
                f"未找到 {LIBRARY_PATH}；请先在 BDS-1 上运行 cases/build_cga_postprocess.sh 编译融合算子。"
            )
        library = ctypes.CDLL(str(LIBRARY_PATH))
        library.launch_cga_postprocess_forward.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_void_p,
        ]
        library.launch_cga_postprocess_backward.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_void_p,
        ]
        _LIBRARY = library
    return _LIBRARY


def _current_stream_pointer(device):
    import torch
    import torch_npu

    raw_stream = getattr(torch_npu._C, "_npu_getCurrentRawStream", None)
    if raw_stream is not None:
        return ctypes.c_void_p(int(raw_stream(device.index)))
    return ctypes.c_void_p(torch.npu.current_stream(device).npu_stream)


def _workspace_for(device, stream_pointer):
    import torch

    key = (device.type, device.index, stream_pointer.value)
    workspace = _WORKSPACES.get(key)
    if workspace is None:
        workspace = torch.empty((BLOCK_DIM,), dtype=torch.float32, device=device)
        _WORKSPACES[key] = workspace
    return workspace


def _fused_supported(matrix_student, matrix_teacher):
    import torch

    return (
        matrix_student.device.type == "npu"
        and matrix_student.dtype == torch.bfloat16
        and matrix_teacher.dtype == torch.bfloat16
        and matrix_student.shape == matrix_teacher.shape
        and matrix_student.is_contiguous()
        and matrix_teacher.is_contiguous()
    )


def fused_postprocess_forward(matrix_student, matrix_teacher):
    import torch

    if not _fused_supported(matrix_student, matrix_teacher):
        return cga_postprocess(matrix_student, matrix_teacher)
    output = torch.empty((), dtype=matrix_student.dtype, device=matrix_student.device)
    stream = _current_stream_pointer(matrix_student.device)
    workspace = _workspace_for(matrix_student.device, stream)
    _load_library().launch_cga_postprocess_forward(
        matrix_student.data_ptr(),
        matrix_teacher.data_ptr(),
        workspace.data_ptr(),
        output.data_ptr(),
        matrix_student.numel(),
        stream,
    )
    return output


def _get_fused_autograd():
    global _FUSED_AUTOGRAD
    if _FUSED_AUTOGRAD is None:
        import torch

        class _CgaPostprocess(torch.autograd.Function):
            @staticmethod
            def forward(ctx, matrix_student, matrix_teacher):
                output = torch.empty((), dtype=matrix_student.dtype, device=matrix_student.device)
                stream = _current_stream_pointer(matrix_student.device)
                workspace = _workspace_for(matrix_student.device, stream)
                _load_library().launch_cga_postprocess_forward(
                    matrix_student.data_ptr(),
                    matrix_teacher.data_ptr(),
                    workspace.data_ptr(),
                    output.data_ptr(),
                    matrix_student.numel(),
                    stream,
                )
                ctx.save_for_backward(matrix_student, matrix_teacher)
                return output

            @staticmethod
            def backward(ctx, grad_output):
                matrix_student, matrix_teacher = ctx.saved_tensors
                grad_student = torch.empty_like(matrix_student)
                grad = grad_output.contiguous()
                if grad.dtype != torch.bfloat16:
                    grad = grad.to(torch.bfloat16)
                stream = _current_stream_pointer(matrix_student.device)
                _load_library().launch_cga_postprocess_backward(
                    matrix_student.data_ptr(),
                    matrix_teacher.data_ptr(),
                    grad.data_ptr(),
                    grad_student.data_ptr(),
                    matrix_student.numel(),
                    stream,
                )
                return grad_student, None

        _FUSED_AUTOGRAD = _CgaPostprocess
    return _FUSED_AUTOGRAD


def fused_postprocess(matrix_student, matrix_teacher):
    if not _fused_supported(matrix_student, matrix_teacher):
        return cga_postprocess(matrix_student, matrix_teacher)
    return _get_fused_autograd().apply(matrix_student, matrix_teacher)


def _load_normalize_library():
    global _NORMALIZE_LIBRARY
    if _NORMALIZE_LIBRARY is None:
        if not NORMALIZE_LIBRARY_PATH.is_file():
            raise RuntimeError(
                f"未找到 {NORMALIZE_LIBRARY_PATH}；请先在 BDS-1 上运行 cases/build_cga_postprocess.sh 编译融合算子。"
            )
        library = ctypes.CDLL(str(NORMALIZE_LIBRARY_PATH))
        library.launch_cga_normalize_forward.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_void_p,
        ]
        library.launch_cga_normalize_backward.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_void_p,
        ]
        _NORMALIZE_LIBRARY = library
    return _NORMALIZE_LIBRARY


def _normalize_supported(student_patch, teacher_patch):
    import torch

    rows, dim = student_patch.shape if student_patch.dim() == 2 else (0, 0)
    return (
        student_patch.device.type == "npu"
        and student_patch.device == teacher_patch.device
        and student_patch.dtype == torch.bfloat16
        and teacher_patch.dtype == torch.bfloat16
        and student_patch.shape == teacher_patch.shape
        and student_patch.dim() == 2
        and rows > 0
        and 0 < dim <= 4096
        and dim % 64 == 0
        and student_patch.is_contiguous()
        and teacher_patch.is_contiguous()
        and not teacher_patch.requires_grad
    )


def fused_normalize_forward(student_patch, teacher_patch):
    import torch

    if not _normalize_supported(student_patch, teacher_patch):
        return normalize_pair(student_patch, teacher_patch)
    student_out = torch.empty_like(student_patch)
    teacher_out = torch.empty_like(teacher_patch)
    rows, dim = student_patch.shape
    _load_normalize_library().launch_cga_normalize_forward(
        student_patch.data_ptr(),
        teacher_patch.data_ptr(),
        student_out.data_ptr(),
        teacher_out.data_ptr(),
        rows,
        dim,
        ctypes.c_float(1.0 / STUDENT_TEMP),
        _current_stream_pointer(student_patch.device),
    )
    return student_out, teacher_out


def _get_fused_normalize_autograd():
    global _FUSED_NORMALIZE_AUTOGRAD
    if _FUSED_NORMALIZE_AUTOGRAD is None:
        import torch

        class _CgaNormalize(torch.autograd.Function):
            @staticmethod
            def forward(ctx, student_patch, teacher_patch):
                rows, dim = student_patch.shape
                student_out = torch.empty_like(student_patch)
                teacher_out = torch.empty_like(teacher_patch)
                _load_normalize_library().launch_cga_normalize_forward(
                    student_patch.data_ptr(),
                    teacher_patch.data_ptr(),
                    student_out.data_ptr(),
                    teacher_out.data_ptr(),
                    rows,
                    dim,
                    ctypes.c_float(1.0 / STUDENT_TEMP),
                    _current_stream_pointer(student_patch.device),
                )
                ctx.save_for_backward(student_patch)
                ctx.mark_non_differentiable(teacher_out)
                return student_out, teacher_out

            @staticmethod
            def backward(ctx, grad_student_norm, grad_teacher_norm):
                student_patch, = ctx.saved_tensors
                grad_student = torch.empty_like(student_patch)
                grad = grad_student_norm.contiguous()
                if grad.dtype != torch.bfloat16:
                    grad = grad.to(torch.bfloat16)
                rows, dim = student_patch.shape
                _load_normalize_library().launch_cga_normalize_backward(
                    student_patch.data_ptr(),
                    grad.data_ptr(),
                    grad_student.data_ptr(),
                    rows,
                    dim,
                    ctypes.c_float(1.0 / STUDENT_TEMP),
                    _current_stream_pointer(student_patch.device),
                )
                return grad_student, None

        _FUSED_NORMALIZE_AUTOGRAD = _CgaNormalize
    return _FUSED_NORMALIZE_AUTOGRAD


def fused_normalize(student_patch, teacher_patch):
    if not _normalize_supported(student_patch, teacher_patch):
        return normalize_pair(student_patch, teacher_patch)
    return _get_fused_normalize_autograd().apply(student_patch, teacher_patch)


def _complete_loss_fused(student_patch, teacher_patch):
    student_norm, teacher_norm = fused_normalize(student_patch, teacher_patch)
    matrix_student, matrix_teacher = gram_pair(student_norm, teacher_norm)
    return fused_postprocess(matrix_student, matrix_teacher)


def _complete_loss_fused_forward(student_patch, teacher_patch):
    student_norm, teacher_norm = fused_normalize_forward(student_patch, teacher_patch)
    matrix_student, matrix_teacher = gram_pair(student_norm, teacher_norm)
    return fused_postprocess_forward(matrix_student, matrix_teacher)


def check(device):
    import torch

    from common import compare_tensors

    dtype = torch.float32
    checks = []
    for name, student_values, teacher_values, student_temp, expected_value in EXAMPLES:
        student = torch.tensor(student_values, dtype=dtype, device=device).reshape(2, 2)
        teacher = torch.tensor(teacher_values, dtype=dtype, device=device).reshape(2, 2)
        actual = cga_loss(student, teacher, student_temp)
        expected = torch.tensor(expected_value, dtype=dtype, device=device)
        checks.append({
            "name": name,
            "student": student_values,
            "teacher": teacher_values,
            "student_temp": student_temp,
            "shape": list(student.shape),
            "dtype": str(actual.dtype),
            "device": str(actual.device),
            **compare_tensors(actual, expected, atol=1e-5, rtol=0.0),
        })
    checks.append(_gradient_check())
    return checks


def _gradient_check():
    import torch

    from common import compare_tensors

    generator = torch.Generator(device="cpu").manual_seed(7)
    student = torch.randn((3, 4), generator=generator, dtype=torch.float64).requires_grad_()
    teacher = torch.randn((3, 4), generator=generator, dtype=torch.float64)
    loss = cga_loss(student, teacher)
    analytic = torch.autograd.grad(loss, student)[0]
    numeric = torch.zeros_like(student)
    epsilon = 1e-6
    with torch.no_grad():
        for i in range(student.shape[0]):
            for j in range(student.shape[1]):
                plus = student.detach().clone()
                minus = student.detach().clone()
                plus[i, j] += epsilon
                minus[i, j] -= epsilon
                numeric[i, j] = (cga_loss(plus, teacher) - cga_loss(minus, teacher)) / (2 * epsilon)
    return {
        "name": "student_grad_finite_difference",
        "shape": list(student.shape),
        "dtype": str(analytic.dtype),
        "device": str(analytic.device),
        **compare_tensors(analytic, numeric, atol=1e-6, rtol=1e-4, include_values=False),
    }


def make_workload(device, dtype, shape):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(17)
    student_patch = torch.randn(shape, generator=generator).to(device=device, dtype=dtype).requires_grad_()
    teacher_patch = torch.randn(shape, generator=generator).to(device=device, dtype=dtype)
    return student_patch, teacher_patch


def _variant_workloads(workload):
    import torch

    rows, hidden_size = workload[0].shape
    device, dtype = workload[0].device, workload[0].dtype
    for label, shape, seed in (
        ("two_images", (2 * rows, hidden_size), 101),
        ("unaligned", (rows + 1, hidden_size), 102),
    ):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        student = torch.randn(shape, generator=generator).to(device=device, dtype=dtype).requires_grad_()
        teacher = torch.randn(shape, generator=generator).to(device=device, dtype=dtype)
        yield label, (student, teacher)


def _boolean_check(name, passed, detail):
    return {
        "name": name,
        "status": "PASS" if passed else "FAIL",
        "max_abs_error": None,
        "max_rel_error": None,
        "mean_abs_error": None,
        "atol": None,
        "rtol": None,
        "error": None if passed else detail,
        "detail": detail,
    }


def compare_implementations(workload):
    import torch

    from common import compare_tensors

    student_patch, teacher_patch = workload
    student_before = student_patch.detach().clone()
    teacher_before = teacher_patch.detach().clone()
    loss, grad = training_result(student_patch, teacher_patch)

    checks = [
        _boolean_check("default/loss_finite", bool(torch.isfinite(loss).item()), f"loss={loss.detach().item():.8g}"),
        _boolean_check(
            "default/student_grad",
            bool(
                torch.isfinite(grad).all().item()
                and grad.shape == student_patch.shape
                and grad.dtype == student_patch.dtype
                and grad.device == student_patch.device
            ),
            f"shape={list(grad.shape)} dtype={grad.dtype} device={grad.device} "
            f"max_abs={grad.detach().abs().max().item():.8g}",
        ),
        _boolean_check(
            "default/teacher_no_grad",
            (not teacher_patch.requires_grad) and teacher_patch.grad is None,
            f"requires_grad={teacher_patch.requires_grad} grad={teacher_patch.grad}",
        ),
        {
            "name": "default/student_unchanged",
            "shape": list(student_patch.shape),
            "dtype": str(student_patch.dtype),
            "device": str(student_patch.device),
            **compare_tensors(student_patch.detach(), student_before, atol=0.0, rtol=0.0, include_values=False),
        },
        {
            "name": "default/teacher_unchanged",
            "shape": list(teacher_patch.shape),
            "dtype": str(teacher_patch.dtype),
            "device": str(teacher_patch.device),
            **compare_tensors(teacher_patch.detach(), teacher_before, atol=0.0, rtol=0.0, include_values=False),
        },
    ]
    for label, variant in _variant_workloads(workload):
        variant_student, variant_teacher = variant
        variant_loss, variant_grad = training_result(variant_student, variant_teacher)
        checks.append(_boolean_check(
            f"{label}/loss_and_grad_finite",
            bool(
                torch.isfinite(variant_loss).item()
                and torch.isfinite(variant_grad).all().item()
                and variant_grad.shape == variant_student.shape
                and not variant_teacher.requires_grad
            ),
            f"rows={variant_student.shape[0]} loss={variant_loss.detach().item():.8g} "
            f"grad_max_abs={variant_grad.detach().abs().max().item():.8g}",
        ))

    with torch.no_grad():
        student_norm, teacher_norm = normalize_pair(student_patch.detach(), teacher_patch.detach())
        student_gram, teacher_gram = gram_pair(student_norm, teacher_norm)

    student_ref = student_gram.detach().requires_grad_()
    loss_ref = cga_postprocess(student_ref, teacher_gram.detach())
    grad_ref = torch.autograd.grad(loss_ref, student_ref)[0]
    student_fused = student_gram.detach().requires_grad_()
    loss_fused = fused_postprocess(student_fused, teacher_gram.detach())
    grad_fused = torch.autograd.grad(loss_fused, student_fused)[0]
    checks.append({
        "name": "fused/postprocess_loss",
        "shape": list(student_gram.shape),
        "dtype": str(loss_fused.dtype),
        "device": str(loss_fused.device),
        **compare_tensors(loss_fused, loss_ref, atol=1e-5, rtol=0.02, include_values=False),
    })
    checks.append({
        "name": "fused/postprocess_student_grad",
        "shape": list(grad_fused.shape),
        "dtype": str(grad_fused.dtype),
        "device": str(grad_fused.device),
        **compare_tensors(grad_fused, grad_ref, atol=5e-9, rtol=0.02, include_values=False),
    })

    with torch.no_grad():
        normalize_student_ref, normalize_teacher_ref = normalize_pair(
            student_patch.detach(), teacher_patch.detach()
        )
        normalize_student_fused, normalize_teacher_fused = fused_normalize_forward(
            student_patch.detach(), teacher_patch.detach()
        )
    for label, actual, expected in (
        ("student", normalize_student_fused, normalize_student_ref),
        ("teacher", normalize_teacher_fused, normalize_teacher_ref),
    ):
        checks.append({
            "name": f"fused/normalize_{label}_output",
            "shape": list(actual.shape),
            "dtype": str(actual.dtype),
            "device": str(actual.device),
            **compare_tensors(actual, expected, atol=5e-4, rtol=0.02, include_values=False),
        })

    generator = torch.Generator(device="cpu").manual_seed(19)
    grad_normalize = torch.randn(student_patch.shape, generator=generator).to(
        device=student_patch.device, dtype=student_patch.dtype
    )
    normalize_ref_student = student_patch.detach().clone().requires_grad_()
    normalize_ref_output, _ = normalize_pair(normalize_ref_student, teacher_patch.detach())
    grad_normalize_ref = torch.autograd.grad(
        (normalize_ref_output * grad_normalize).sum(), normalize_ref_student
    )[0]
    normalize_fused_student = student_patch.detach().clone().requires_grad_()
    normalize_fused_output, normalize_fused_teacher = fused_normalize(
        normalize_fused_student, teacher_patch.detach()
    )
    grad_normalize_fused = torch.autograd.grad(
        (normalize_fused_output * grad_normalize).sum(), normalize_fused_student
    )[0]
    checks.append(_boolean_check(
        "fused/normalize_teacher_no_grad",
        not normalize_fused_teacher.requires_grad,
        f"requires_grad={normalize_fused_teacher.requires_grad}",
    ))
    checks.append({
        "name": "fused/normalize_student_grad",
        "shape": list(grad_normalize_fused.shape),
        "dtype": str(grad_normalize_fused.dtype),
        "device": str(grad_normalize_fused.device),
        **compare_tensors(grad_normalize_fused, grad_normalize_ref, atol=2e-3, rtol=0.02, include_values=False),
    })

    complete_ref_student = student_patch.detach().clone().requires_grad_()
    complete_ref_loss = cga_loss(complete_ref_student, teacher_patch.detach())
    complete_ref_grad = torch.autograd.grad(complete_ref_loss, complete_ref_student)[0]
    complete_fused_student = student_patch.detach().clone().requires_grad_()
    complete_fused_loss = _complete_loss_fused(complete_fused_student, teacher_patch.detach())
    complete_fused_grad = torch.autograd.grad(complete_fused_loss, complete_fused_student)[0]
    checks.append({
        "name": "fused/complete_loss",
        "shape": list(student_patch.shape),
        "dtype": str(complete_fused_loss.dtype),
        "device": str(complete_fused_loss.device),
        **compare_tensors(complete_fused_loss, complete_ref_loss, atol=1e-5, rtol=0.02, include_values=False),
    })
    checks.append({
        "name": "fused/complete_student_grad",
        "shape": list(complete_fused_grad.shape),
        "dtype": str(complete_fused_grad.dtype),
        "device": str(complete_fused_grad.device),
        **compare_tensors(complete_fused_grad, complete_ref_grad, atol=1e-9, rtol=0.05, include_values=False),
    })
    return checks


def benchmark_operations(workload, with_fused):
    import torch

    student_patch, teacher_patch = workload
    with torch.no_grad():
        student_norm, teacher_norm = normalize_pair(student_patch, teacher_patch)
        student_gram, teacher_gram = gram_pair(student_norm, teacher_norm)
    student_norm_leaf = student_norm.detach().requires_grad_()
    teacher_norm_detached = teacher_norm.detach()
    student_gram_leaf = student_gram.detach().requires_grad_()
    teacher_gram_detached = teacher_gram.detach()

    def normalize_forward():
        with torch.no_grad():
            return normalize_pair(student_patch, teacher_patch)

    def normalize_fused_forward():
        with torch.no_grad():
            return fused_normalize_forward(student_patch, teacher_patch)

    def gram_forward():
        with torch.no_grad():
            return gram_pair(student_norm_leaf, teacher_norm_detached)

    def postprocess_forward():
        with torch.no_grad():
            return cga_postprocess(student_gram_leaf, teacher_gram_detached)

    def postprocess_forward_backward():
        loss = cga_postprocess(student_gram_leaf, teacher_gram_detached)
        return loss, torch.autograd.grad(loss, student_gram_leaf)[0]

    def postprocess_fused_forward():
        with torch.no_grad():
            return fused_postprocess_forward(student_gram_leaf, teacher_gram_detached)

    def postprocess_fused_forward_backward():
        loss = fused_postprocess(student_gram_leaf, teacher_gram_detached)
        return loss, torch.autograd.grad(loss, student_gram_leaf)[0]

    def complete_forward():
        with torch.no_grad():
            return cga_loss(student_patch, teacher_patch)

    def complete_forward_backward():
        return training_result(student_patch, teacher_patch)

    def complete_fused_forward():
        with torch.no_grad():
            return _complete_loss_fused_forward(student_patch, teacher_patch)

    def complete_fused_forward_backward():
        loss = _complete_loss_fused(student_patch, teacher_patch)
        return loss, torch.autograd.grad(loss, student_patch)[0]

    normalize = {"reference": normalize_forward}
    postprocess = {"reference": postprocess_forward}
    postprocess_backward = {"reference": postprocess_forward_backward}
    complete = {"reference": complete_forward}
    complete_backward = {"reference": complete_forward_backward}
    if with_fused:
        normalize["fused"] = normalize_fused_forward
        postprocess["fused"] = postprocess_fused_forward
        postprocess_backward["fused"] = postprocess_fused_forward_backward
        complete["fused"] = complete_fused_forward
        complete_backward["fused"] = complete_fused_forward_backward
    return {
        "normalize_fwd": normalize,
        "gram_matmul_fwd": {"reference": gram_forward},
        "postprocess_fwd": postprocess,
        "postprocess_fwd_bwd": postprocess_backward,
        "complete_fwd": complete,
        "complete_fwd_bwd": complete_backward,
    }
