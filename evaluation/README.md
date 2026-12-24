# LaVer 昇腾（Ascend NPU）标准化多模态评测框架

本目录提供面向华为昇腾（Ascend NPU，`CANN` + `torch_npu`）的多模态大语言模型标准化评测工具集，基于 [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) 插件化构建，完整覆盖立项申请书必考的 **8 个核心指标集** 与 CVPR 2026 论文 Table 1 的 **17 个主流多模态基准**。

模型底层加载、模板编码及 Qwen2.5 SDPA 双向视觉注意力补丁与训练侧交接规范（[`docs/ASCEND_PROGRESS_AND_HANDOVER.md`](../docs/ASCEND_PROGRESS_AND_HANDOVER.md) 和 [`docs/minimal_npu_infer.py`](../docs/minimal_npu_infer.py)）严格保持一致。

---

## 一、 目录结构

```text
evaluation/
├── laver_eval/
│   ├── __init__.py
│   ├── benchmarks.py          # 8/17 基准注册表、申请书别名映射与论文 Table 8 参考基线
│   ├── npu_runtime.py         # torch_npu / HCCL 多卡初始化与软硬件指纹采集
│   └── vlm_adapter.py         # LaVerAscendVLM / Qwen2_5VLAscendVLM 模型转接头（自动识别模型家族）
├── scripts/
│   ├── setup_eval_env.sh      # 一键安装 VLMEvalKit 与评测依赖（不破坏已有 torch_npu）
│   ├── run_smoke_npu.sh       # 单卡一致性体检 + 10 样本快速冒烟测试
│   └── run_grant_eval_npu.sh  # 多卡 HCCL 分布式基准评测 + 自动生成结题验收报告
├── tests/                     # 本地 CPU 可运行的自动化单元测试
├── requirements-eval.txt      # 评测附加轻量依赖
├── verify_npu_consistency.py  # 单卡 SDPA vs Eager 精度一致性与 4D 双向视觉掩码自检
├── run_eval.py                # 昇腾原生分布式评测主驱动入口
└── summarize_results.py       # Baseline vs LaVer 指标自动核算与 Markdown/CSV 报表生成
```

---

## 二、 覆盖基准测试集（Suites）

| 套件名称 (`--suite`) | 包含基准数量 | 适用场景与涵盖数据集 |
| :--- | :---: | :--- |
| **`smoke4`** | 4 | **单卡快速冒烟**：`POPE`、`OCRBench`、`ChartQA_TEST`、`MMVP`（配合 `--max-samples 10` 约 3 分钟跑完闭环） |
| **`grant_core8`** | 8 | **课题结题必考核心集**：<br>• 视觉中心（6 项）：`CV-Bench-2D`（兼容旧别名 `CVBench`）、`MMVP`、`OCRBench`、`TextVQA_VAL`、`ChartQA_TEST`（申请书 `ChatVQA`）、`AI2D_TEST`<br>• 幻觉检测（2 项）：`HallusionBench`（申请书 `HulluBench`）、`POPE` |
| **`paper_full17`** | 17 | **论文 Table 1 全量集**：在 `grant_core8` 基础上增加 `GQA_TestDev_Balanced`、`MMBench_DEV_EN`、`SEEDBench_IMG`、`MME`、`RealWorldQA`、`MMMU_DEV_VAL`、`MMStar`、`ScienceQA_TEST`、`MathVista_MINI` |

---

## 三、 快速复现教程（昇腾服务器 `BDS-1`）

### 1. 初始化评测环境（仅首次执行）

建议在数据盘建立独立的评测工作目录（默认 `/data1/zhangteng/eval_workspace`），避免塞满 `/home` 或干扰训练目录：

```bash
# 在仓库根目录执行，默认复用 /data1/zhangteng/envs/laver-unified-candidate 环境
bash evaluation/scripts/setup_eval_env.sh
```

> **离线数据集说明**：`VLMEvalKit` 默认将评测 TSV 数据集下载并缓存在 `$LMUData`（脚本默认设为 `/data1/zhangteng/eval_workspace/LMUData`）。若服务器无外网，可在有网机器提前下载对应 `.tsv` 文件拷入该目录，`VLMEvalKit` 会直接本地读取。

### 2. 单卡 3 分钟体检与冒烟测试（必做门禁）

在开多卡跑长任务前，先选 1 张空闲昇腾卡（例如物理 0 号卡），依次验证单题推理、`SDPA vs Eager` 算子一致性、4D 双向视觉掩码生效状态，以及 4 个数据集各 10 道题的端到端批卷流程：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 bash evaluation/scripts/run_smoke_npu.sh \
  /data1/zhangteng/experiments/mindspeed-mm/stage3-fsdp.20261211.5GJEgZ/stage3-hf
```

### 3. 多卡分布式正式评测与一键出表

使用 4 张或 8 张昇腾卡并发运行 `grant_core8`（或将 `SUITE` 改为 `paper_full17` 跑全量 17 个基准）：

```bash
# 示例 1：4 卡并发评测申请书必考 8 个基准（支持断点续评 --reuse）
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
NPROC_PER_NODE=4 \
SUITE=grant_core8 \
MODEL_NAME=LaVer_Ascend_7B \
  bash evaluation/scripts/run_grant_eval_npu.sh \
  /data1/zhangteng/experiments/mindspeed-mm/stage3-fsdp.20261211.5GJEgZ/stage3-hf
```

如果训练侧产出了同配方的昇腾 `Baseline` 学生 HF 权重，使用同样命令（设置 `MODEL_NAME=Baseline_Ascend_7B` 和 `IMAGE_FULL_ATTN=false`）跑完一遍后，传入 `BASELINE_DIR` 即可一键生成实测对比验收表：

```bash
/data1/zhangteng/envs/laver-unified-candidate/bin/python evaluation/summarize_results.py \
  --laver-dir /data1/zhangteng/eval_workspace/outputs/LaVer_Ascend_7B_grant_core8/LaVer_Ascend_7B \
  --baseline-dir /data1/zhangteng/eval_workspace/outputs/Baseline_Ascend_7B_grant_core8/Baseline_Ascend_7B
```

> 若训练侧使用的是 `MindSpeed-MM` FSDP2 原生训练，评测前先按交接文档用 `scripts/export_mindspeed_student.py` 将 DCP 权重导出为 HuggingFace 学生目录即可直接传入上述脚本。

### 4. 公开开源标杆模型直通校准（如 `Qwen2.5-VL-7B-Instruct`）

`run_eval.py` 支持 `--model-family auto|laver|qwen2_5_vl`（默认 `auto` 自动识别 `config.json`）：传入官方 `Qwen2.5-VL-3B/7B-Instruct` 权重目录时会自动切换至昇腾原生 `Qwen2_5VLAscendVLM` 适配器（避开上游 `VLMEvalKit` 对 `nvidia-smi` 与 `flash_attention_2` 的硬编码依赖，同时完整保留官方 `Qwen2VLPromptMixin` 与 `OCRBench` 分辨率规则），可用于校验评测判分环境或横向对标同规模开源标杆：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 \
NPROC_PER_NODE=4 \
SUITE=grant_core8 \
MODEL_NAME=Qwen2_5_VL_7B_Ascend \
  bash evaluation/scripts/run_grant_eval_npu.sh \
  /data1/zhangteng/eval_workspace/models/Qwen2.5-VL-7B-Instruct
```

---

## 四、 输出产物说明

每次评测完成后，输出目录（`$WORK_DIR/$MODEL_NAME/`）下会自动生成：

1. **`eval_manifest.json`**：完整可复现溯源清单（记录模型路径、Git Commit、CANN / `torch_npu` / `transformers` / `vlmeval` 版本、`effective_image_full_attn` 开关状态、解码参数及各基准推理吞吐率）。
2. **`summary_report.md` & `summary_metrics.csv`**：自动汇总各基准得分、论文 Table 1 同口径总均分、百分制总均分，并自动核验立项申请书关键指标：
   - **视觉中心任务相对提升率**（对标基础目标 `+5%` / 挑战目标 `+20%`）；
   - **幻觉错误率相对下降幅度**（对标基础目标 `-3%` / 挑战目标 `-5%`）。

---

## 五、 常见问题排障

- **Stage 2 导出的学生权重如何开启混合注意力？**
  部分基于 Stage 1 模板导出的学生 `config.json` 中 `image_full_attn` 默认为 `false`。评测 Stage 2 / Stage 3 LaVer 模型时，可通过环境变量 `IMAGE_FULL_ATTN=true`（或 `run_eval.py --image-full-attn`）显式开启图像双向注意力，并在 `eval_manifest.json` 中核对 `"effective_image_full_attn": true`。
- **服务器完全离线时判分卡在 OpenAI API 连接？**
  本框架默认启用 `--judge-mode rule`（强制 `exact_matching` 离线规则匹配，零外部 API 依赖）。如需使用本地部署的开源大模型作为 Judge，可在空闲卡启动 OpenAI 兼容服务后设置 `OPENAI_API_BASE`、`OPENAI_API_KEY` 并传入 `JUDGE_MODE=api --judge-model <模型名>`。
- **多卡 HCCL 端口或超时问题？**
  同一台机器并行跑多个任务时，可通过 `MASTER_PORT=29600` 修改通信端口；超大数据集可通过 `--dist-timeout 7200` 延长同步超时时间。
