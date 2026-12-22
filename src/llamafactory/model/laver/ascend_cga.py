"""Ascend C 归一化与 CGA 后处理算子在 LaverLoss 中的最小接入封装。

环境变量：
- LAVER_ASCEND_CGA_ENABLE=1：启用融合分支（默认关闭，走原版 PyTorch）
- LAVER_ASCEND_CGA_LIB_DIR：包含 libcga_normalize.so 与 libcga_postprocess.so 的目录
"""

import ctypes
import os
from pathlib import Path

import torch

BASIC_ENV = "LAVER_ASCEND_CGA_ENABLE"
LIB_DIR_ENV = "LAVER_ASCEND_CGA_LIB_DIR"
POSTPROCESS_BLOCK_DIM = 16

_LIBRARIES = {}
_WORKSPACES = {}
STATS = {"calls": 0}


def enabled():
    return os.environ.get(BASIC_ENV, "0").strip().lower() in ("1", "true", "yes")


def _library_dir():
    directory = os.environ.get(LIB_DIR_ENV)
    if directory:
        return Path(directory)
    return Path(__file__).resolve().parent / "ascend_kernels"


def _load_library(filename):
    library = _LIBRARIES.get(filename)
    if library is not None:
        return library
    path = _library_dir() / filename
    if not path.is_file():
        raise RuntimeError(
            f"启用 {BASIC_ENV}=1 但未找到 {path}；请设置 {LIB_DIR_ENV}，"
            "或在 BDS-1 上用 experiments/bench/cases/build_cga_postprocess.sh 编译对应 .so。"
        )
    library = ctypes.CDLL(str(path))
    if filename == "libcga_normalize.so":
        library.launch_cga_normalize_forward.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_void_p,
        ]
        library.launch_cga_normalize_backward.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_void_p,
        ]
    else:
        library.launch_cga_postprocess_forward.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_void_p,
        ]
        library.launch_cga_postprocess_backward.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_void_p,
        ]
    _LIBRARIES[filename] = library
    return library


def _current_stream_pointer(device):
    import torch_npu

    raw_stream = getattr(torch_npu._C, "_npu_getCurrentRawStream", None)
    if raw_stream is not None:
        return ctypes.c_void_p(int(raw_stream(device.index)))
    return ctypes.c_void_p(torch.npu.current_stream(device).npu_stream)


def _log_fused_call(name):
    if os.environ.get("LAVER_CGA_OPS_VERBOSE", "0") != "1":
        return
    rank = 0
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
    except Exception:
        pass
    print(f"[ascend_cga] {name} engaged rank={rank} calls={STATS['calls']}", flush=True)


def _workspace_for(device, stream_pointer):
    key = (device.type, device.index, stream_pointer.value)
    workspace = _WORKSPACES.get(key)
    if workspace is None:
        workspace = torch.empty((POSTPROCESS_BLOCK_DIM,), dtype=torch.float32, device=device)
        _WORKSPACES[key] = workspace
    return workspace


def supported(student_patch, teacher_patch):
    if student_patch.device.type != "npu" or teacher_patch.device != student_patch.device:
        return False
    if student_patch.dtype != torch.bfloat16 or teacher_patch.dtype != torch.bfloat16:
        return False
    if student_patch.dim() != 2 or student_patch.shape != teacher_patch.shape:
        return False
    if not student_patch.is_contiguous() or not teacher_patch.is_contiguous():
        return False
    if teacher_patch.requires_grad:
        return False
    rows, dim = student_patch.shape
    return rows > 0 and 0 < dim <= 4096 and dim % 64 == 0


def should_use(student_patch, teacher_patch):
    return enabled() and supported(student_patch, teacher_patch)


class _CgaNormalize(torch.autograd.Function):
    """LaverLoss 传入的 student_patch 已经除以 student_temp 并在 BF16 舍入；
    因此这里按传入张量原样归一化（student_scale=1），温度缩放的梯度由外部
    PyTorch 除法节点负责。"""

    @staticmethod
    def forward(ctx, student_patch, teacher_patch):
        student_out = torch.empty_like(student_patch)
        teacher_out = torch.empty_like(teacher_patch)
        rows, dim = student_patch.shape
        stream = _current_stream_pointer(student_patch.device)
        _load_library("libcga_normalize.so").launch_cga_normalize_forward(
            student_patch.data_ptr(),
            teacher_patch.data_ptr(),
            student_out.data_ptr(),
            teacher_out.data_ptr(),
            rows,
            dim,
            ctypes.c_float(1.0),
            stream,
        )
        ctx.save_for_backward(student_patch)
        ctx.mark_non_differentiable(teacher_out)
        STATS["calls"] += 1
        return student_out, teacher_out

    @staticmethod
    def backward(ctx, grad_student_norm, grad_teacher_norm):
        if grad_student_norm is None:
            return None, None
        student_patch, = ctx.saved_tensors
        grad_student = torch.empty_like(student_patch)
        grad = grad_student_norm.contiguous()
        if grad.dtype != torch.bfloat16:
            grad = grad.to(torch.bfloat16)
        rows, dim = student_patch.shape
        _load_library("libcga_normalize.so").launch_cga_normalize_backward(
            student_patch.data_ptr(),
            grad.data_ptr(),
            grad_student.data_ptr(),
            rows,
            dim,
            ctypes.c_float(1.0),
            _current_stream_pointer(student_patch.device),
        )
        return grad_student, None


class _CgaPostprocess(torch.autograd.Function):
    @staticmethod
    def forward(ctx, matrix_student, matrix_teacher):
        output = torch.empty((), dtype=matrix_student.dtype, device=matrix_student.device)
        stream = _current_stream_pointer(matrix_student.device)
        workspace = _workspace_for(matrix_student.device, stream)
        _load_library("libcga_postprocess.so").launch_cga_postprocess_forward(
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
        _load_library("libcga_postprocess.so").launch_cga_postprocess_backward(
            matrix_student.data_ptr(),
            matrix_teacher.data_ptr(),
            grad.data_ptr(),
            grad_student.data_ptr(),
            matrix_student.numel(),
            _current_stream_pointer(matrix_student.device),
        )
        return grad_student, None


def cga_gram_loss(student_patch, teacher_patch):
    """输入已缩放并对齐原版舍入的 student_patch 与 teacher_patch（BF16 连续），
    返回 (loss_gram, matrix_student)。"""
    student_norm, teacher_norm = _CgaNormalize.apply(student_patch, teacher_patch)
    matrix_student = torch.matmul(student_norm, student_norm.transpose(0, 1))
    matrix_teacher = torch.matmul(teacher_norm, teacher_norm.transpose(0, 1))
    loss_gram = _CgaPostprocess.apply(matrix_student, matrix_teacher)
    _log_fused_call("normalize+postprocess")
    return loss_gram, matrix_student
