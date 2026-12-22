# LaVer 算子测试

本目录用来检查 LaVer 的 RMSNorm 并在一张昇腾 NPU 上比较原版和现成融合算子，同时测量 Stage2 的 Gram 矩阵与 CGA 损失原版分段基线。RMSNorm 先按一组数字整体的大小做缩放，再乘上各自的权重；用能手算的例子验证原版后，再比较两种实现。

## 本地运行

在 PowerShell 中进入 Git 克隆根目录。可以先用 `python` 列出用例，这条命令只需要 Python。

```powershell
python -B experiments/bench/run_bench.py --list
```

执行检查时，激活能导入 PyTorch 的 Python 环境。`-B` 让 Python 跳过生成字节码缓存文件。

```powershell
$benchPython = (Get-Command python).Source
& $benchPython -B -c "import sys, torch; print(sys.executable); print(torch.__version__)"
& $benchPython -B experiments/bench/run_bench.py --case rms_norm --device cpu --mode check
```

## 怎么读结果

程序会检查三组数据。

| 名称 | 输入和权重 | 预期结果 |
| --- | --- | --- |
| `manual` | 输入 `[3, 4]`，权重 `[1, 1]` | 约 `[0.848528, 1.131371]` |
| `zeros` | 输入 `[0, 0]`，权重 `[1, 1]` | `[0, 0]` |
| `weighted` | 输入 `[3, -4]`，权重 `[2, 0.5]` | 约 `[1.697056, -0.565685]` |

以第一组为例，先平方得到 `9` 和 `16`，两者平均为 `12.5`。加上防止除零的 `0.000001` 后开平方，用 `3` 和 `4` 分别除以这个数。缩放后的结果逐项乘权重，得到表中的预期值。程序使用 FP32 计算，允许 `0.000001` 的绝对误差。

看到 `[汇总] PASS  3/3` 表示三组都通过。`[结果]` 给出本次生成的 `summary.json`，可以用编辑器打开查看。每次运行创建独立结果目录。想换目录可添加 `--out-dir <目录>`。若检查发现差异，输出会显示原输入、预期值、实际值和原因，退出码为 `1`。全部通过的退出码为 `0`，可在 PowerShell 运行 `$LASTEXITCODE` 查看。

每条检查会打印三个误差。最大绝对误差和平均绝对误差是实际值与预期值之差的绝对值的最大值和平均值。最大相对误差按 `|实际-预期| / max(|预期|, 1e-12)` 逐项计算再取最大值，只作报告参考；是否 PASS 仍由 `assert_close` 的 `atol + rtol * |预期|` 规则决定，因此接近零的预期值可能让最大相对误差显得很大，这是正常的。

## CGA 原版基线与后处理融合候选

`cga` 用例检查并测量 LaVer Stage2 的 Gram 矩阵与 CGA 损失：`reference` 是原版 PyTorch 实现，`fused` 把归一化（`cases/cga_normalize.asc` → `libcga_normalize.so`）和后处理（`cases/cga_postprocess.asc` → `libcga_postprocess.so`）换成 Ascend C 核函数。

- 输入为学生特征和教师特征 `[P, D]`，默认 `P=729`（SigLIP2 单图图像块数）、`D=3584`（Qwen2.5-7B 隐藏维），BF16，固定种子 17。学生特征需要梯度，教师特征不需要梯度，与 Stage2 教师分支在 `torch.no_grad()` 下计算一致。
- 公式与 `LaverLoss.forward()` 一致：学生特征先除以 `student_temp=0.1`，学生和教师分别按行做 L2 归一化；各算 Gram 矩阵 `G = x @ x.T`；损失为 `mean(relu(G_student - G_teacher)^2)`。Gram 矩阵是每行（每个图像块）与所有其他行两两点积得到的相似度方阵。
- `check`：4 组 `[2, 2]` 手算样例（含 `student_temp` 缩放）和 1 组 CPU FP64 有限差分梯度校验；NPU 还检查默认形状的 loss 和学生梯度有限、教师无梯度、输入未被修改，两图（`2P` 行）和 `P+1` 行两组附加形状，以及 `fused` 相对 `reference` 的归一化输出/梯度、后处理 loss/梯度、完整 CGA loss/学生特征梯度。
- `bench` 分段：`normalize_fwd`（两次归一化）、`gram_matmul_fwd`（两次矩阵乘）、`postprocess_fwd` 和 `postprocess_fwd_bwd`（差值→ReLU→平方→平均）、`complete_fwd` 和 `complete_fwd_bwd`（完整 CGA 前向和前向加学生梯度）。归一化、后处理和完整段同时有 `reference` 与 `fused` 两个实现，报告给出 `speedups.fused`；矩阵乘段只有 `reference`。
- 融合候选只接受 NPU 上连续的 BF16 张量：后处理要求两张等形状连续矩阵；归一化还要求 `D` 是 64 的倍数且不超过 4096、教师输入不需要梯度。其他 dtype/布局/形状自动回退原版实现。归一化前向核按行计算平方和、`Rsqrt` 和缩放，反向核按 `(g - y*(y·g))/norm/student_temp` 计算学生特征梯度，教师无梯度；后处理前向由分块归约主核和标量汇总核完成，反向一个核写出对 `student_gram` 的梯度。`fused` 相对 `reference` 的差守在 BF16 舍入容差内。
- 在 BDS-1 上首次使用或修改 `.asc` 核函数后，需要先编译两个库：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd experiments/bench
bash cases/build_cga_postprocess.sh
```

## 三种模式

| 模式 | 要回答的问题 | 产物 |
| --- | --- | --- |
| `check` | 算得对吗？ | CPU 检查三组小样例。NPU 还对比融合版的输出、输入梯度和权重梯度，并覆盖默认输入、`729` 行、`1` 行和非连续输入四组形状。 |
| `bench` | 原版和候选算得对以后，各花多少时间、用了多少显存？ | 预热后的多轮计时和峰值显存记录，写入 `summary.json`。CPU 模式只测原版，用来确认计时程序可运行。 |
| `profile` | 时间主要花在设备计算、数据搬运还是等待上？ | 一小段性能时间线，写到本次结果目录的 `trace/`。每段会标记原版或融合版及前向、前反向。 |

正式计时和时间线采集会分开运行，避免采集本身的开销影响速度比较。

## BDS-1 单卡运行

在服务器检查 `npu-smi info`，选一张空闲的物理卡。下面命令会提示输入卡号。脚本进程内只看到一张卡，因此显示为 `npu:0`，报告中另记所选物理卡号。

```bash
cd experiments/bench
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
read -r -p '输入已确认空闲的物理卡号: ' bench_card
export ASCEND_RT_VISIBLE_DEVICES="$bench_card"
bench_python=/data1/zhangteng/envs/laver-npu/bin/python
timeout --kill-after=10s 100s env -u PYTHONPATH PYTHONNOUSERSITE=1 "$bench_python" -u -B run_bench.py --case rms_norm --device npu --mode bench
timeout --kill-after=10s 100s env -u PYTHONPATH PYTHONNOUSERSITE=1 "$bench_python" -u -B run_bench.py --case rms_norm --device npu --mode profile
bash cases/build_cga_postprocess.sh
timeout --kill-after=10s 100s env -u PYTHONPATH PYTHONNOUSERSITE=1 "$bench_python" -u -B run_bench.py --case cga --device npu --mode bench
timeout --kill-after=10s 100s env -u PYTHONPATH PYTHONNOUSERSITE=1 "$bench_python" -u -B run_bench.py --case cga --device npu --mode profile
```

NPU 两种模式会先验证正确性。默认输入由用例决定：`rms_norm` 为 `[800, 3584]` 的 BF16 特征，`cga` 为 `[729, 3584]` 的 BF16 学生、教师特征，均由固定种子生成。可以用 `--rows`、`--hidden-size`、`--dtype fp32` 改对照形状或精度。RMSNorm 正确性检查除默认形状外，还会用同样的特征宽度测试 `729` 行、`1` 行和列步长为 2 的非连续输入；CGA 则测试两图（`2P` 行）和 `P+1` 行。检查名称中的前缀标明对应形状。RMSNorm 的 `forward` 是前向、`forward_backward` 是前向加输入和权重梯度；CGA 的分段名称见上文。时间以毫秒给出，`speedups` 给出每个非 `reference` 实现相对原版的加速比（原版耗时除以候选耗时），终端按 `[对照] <阶段> <候选名> 加速比=...` 逐项打印；只有原版时没有该字段。`peak_increase_bytes` 是同样输入已在 NPU 上之后，PyTorch 分配器记录到的额外显存峰值。`environment.cann_version` 从 `ASCEND_TOOLKIT_HOME`、`ASCEND_HOME_PATH` 或默认安装路径的 `ascend_toolkit_install.info` 读取 `version=` 记录，未知时为 `null`。

Windows 可用前文的 `$benchPython` 运行 `--case cga --device cpu --mode check` 核对公式和梯度，或用 `--device cpu --mode bench --rows 16 --hidden-size 32` 检查计时程序。这是测试工具本身的本地检查，NPU 的耗时和结果请看单卡报告。
