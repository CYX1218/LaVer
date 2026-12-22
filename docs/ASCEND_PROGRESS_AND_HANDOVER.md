# LaVer 昇腾迁移与评测交接

更新于 2026-12-22。训练配置与模型实现在 `examples/train_full/laver/`、`scripts/` 和 `src/llamafactory/`。评测维护者在 [`evaluation/`](../evaluation/README.md) 接入 VLMEvalKit，复用 [`load_runtime()` 和 `answer_image()`](minimal_npu_infer.py)。服务器路径供持有相同目录的执行环境引用。评测侧在自己的机器运行时，通过获准的存储渠道取得权重，将 `--checkpoint` 改为本机 HF 目录。

## 迁移进度

| 模块 | 已验证范围 | 待验收 |
| --- | --- | --- |
| NPU 环境 | CANN 8.5.0，TorchNPU 2.7.1.post2。基础组合有单卡前后向、双卡恢复、四卡训练和八卡 Stage 3 短训记录。12 月 20 日在统一候选环境跑通两条训练路径。 | 代表性长训、跨卡数性能和稳定性。 |
| Stage 1 | 训练连接器、冻结视觉塔和语言骨干。SigLIP2/CLIP × Qwen2.5/SmolLM2 四种组合均完成装配、短训和权重重载。基础组合完成 HF 与 MindSpeed-MM 的四卡短训及恢复。 | 正式数据规模的训练和模型质量。 |
| Stage 2 | 视觉双向/文本因果注意力、位置编码、遮挡建模、CGA 和 EMA 教师已接入。四种组合已完成各自短训及 Stage 3 交接。HF 已修复视觉头初始化及续训调度恢复，并复验；MM 经恢复审计另修复了流式 dataloader 快照计数。 | 固化正式配方与长训、全量精度验收。 |
| Stage 3 | Stage 2 学生权重接续、HF 导出重载已验证。基础组合 HF/ZeRO-3 和 MM/FSDP2 完成四卡固定子集训练及恢复检查。 | 长训收敛、吞吐及任务准确度。 |
| MindSpeed-MM 26.1.0 | `llamafactory-cli train` 按 YAML 中的 `trainer_backend` 选择 `hf` 或 `mindspeed_mm`。后者复用 LaVer 的模型和组批，走原生 FSDP2，`loss_type: raw` 用模型返回的总损失。覆盖 DCP 保存、恢复和学生 HF 交接。12 月 21 日流式状态修复在 CPU 用例和四卡 Stage 3 上复验。 | Megatron TP/PP 路径、长训吞吐及推理性能验收。 |
| Ascend C 算子 | 可选 CGA 归一化和 Gram 后处理 Vector 核放在 [`experiments/bench/cases/`](../experiments/bench/cases)，包括源码和编译脚本。算子独立前后向有单卡对照，Stage 2 有四卡短训启用记录。监督位置 `lm_head + CE` 另有可选实现和短训记录。 | 两次 Gram 矩阵乘当前用 `torch.matmul`，Cube 矩阵算子及完整训练端到端收益尚待交付验收。 |
| 推理与评测 | BDS-1 曾用同一份 MM Stage 3 HF 权重在三个环境各完成一次单卡图文生成，同一题 token 逐项一致。该题生成错误，记录只证明生成通路。 | 本次最小脚本的独立上卡复跑、VLMEvalKit 数据集接入及 Table 1 质量对照。 |

### 上游对照与训练入口

- **Fir-lat/LaVer** 的精确比较基点为 `9985be9d8479d455222e65a37c541c41d2b28ae4`。本项目把只用于训练的 Stage 2 师生模块与 LLaVA 学生生成路径分开，增加多视觉塔/语言骨干、NPU 运行配置和两类训练后端。来源、论文引用和 Apache-2.0 许可随源码保留。 [Fir-lat/LaVer 基线](https://github.com/Fir-lat/LaVer/commit/9985be9)
- **LLaMA-Factory** 提供 CLI、模板、图像插件、模型加载器、HF Trainer 与导出底座。此处以 Fir-lat 固定快照做精确差异比较。项目内新改集中在 `launcher.py`、`model/loader.py`、`data/mm_plugin.py`、`train/sft/{workflow,trainer}.py` 和 `train/callbacks.py`。 [LLaMA-Factory 上游](https://github.com/hiyouga/LlamaFactory)
- **MindSpeed-MM** 使用 BDS-1 上的 `26.1.0` 源码 `bff20da59a90b68ce6ea3699e16c7fb6f96ad10f`，配合 MindSpeed `26.1.0_core_r0.12.1` 的 `94f0aa052730478d85186cb0d14b3d34d1c0002d`。LaVer 侧的 [`train/mindspeed_mm`](../src/llamafactory/train/mindspeed_mm) 含 `workflow.py`（组装模型、数据和 Trainer）、`model_fsdp.py`（分片和图像掩码）、`stage2.py`（EMA 及训练状态）、`dataloader.py`（流式及快照恢复）。第三方安装目录单独管理。 [MindSpeed-MM 26.1.0 FSDP2 说明](https://github.com/Ascend/MindSpeed-MM/blob/26.1.0/docs/zh/features/fsdp2.md)

从 [`laver_1.yaml` / `laver_2.yaml` / `laver_3.yaml`](../examples/train_full/laver) 复制配方，填入本地模型、数据与新输出路径，使用 `llamafactory-cli train <配置.yaml>`。HF 路线使用配方中的 DeepSpeed 配置。配置 MM 时移除 HF 的 `deepspeed`，设 `trainer_backend: mindspeed_mm`，在 `mindspeed_mm` 下指定 `model.attn_implementation: sdpa`、`features.loss_cfg.loss_type: raw`、`parallel.fully_shard_parallel_size` 和 `parallel.fsdp_plan`。保留 Stage 2 的 `use_laver: true`、`image_full_attn: true` 和视觉损失/EMA 调度。数据注册在 [`data/dataset_info.json`](../data/dataset_info.json)，仓库内的上游演示数据由使用者另行取得。

## 推理所需源码

评测环境使用这个源码树的 `src/llamafactory` 和对应的 `requirements.txt`。HF checkpoint 用来存放参数、配置及预处理文件。LLaVA 学生模型内仍有本 fork 的连接器、语言骨干和 RoPE，因此通过本仓库加载器选择模型类。

| 路径 | 推理职责 |
| --- | --- |
| [`docs/minimal_npu_infer.py`](minimal_npu_infer.py)、[`chat/hf_engine.py`](../src/llamafactory/chat/hf_engine.py)、[`hparams/`](../src/llamafactory/hparams) | 加载单卡学生模型，按模板组建 `input_ids`、`attention_mask` 和 `pixel_values`，调用 `generate()` 并解码新增 token。 |
| [`model/loader.py`](../src/llamafactory/model/loader.py)、[`model/patcher.py`](../src/llamafactory/model/patcher.py)、[`model/model_utils/attention.py`](../src/llamafactory/model/model_utils/attention.py) | 读取本地 tokenizer、processor 和 config，选取本 fork 的模型类、精度、KV cache 和注意力实现。 |
| [`model/llava/configuration_llava.py`](../src/llamafactory/model/llava/configuration_llava.py)、[`model/llava/modeling_llava.py`](../src/llamafactory/model/llava/modeling_llava.py) | HF 学生主入口 `LlavaForConditionalGeneration`，包括视觉塔、两层 `LlavaMultiModalProjector`、图像特征插入、`get_rope_index()`、`prepare_inputs_for_generation()` 和 `lm_head`。 |
| [`model/llava/processing_llava.py`](../src/llamafactory/model/llava/processing_llava.py)、[`model/llava/image_processing_llava_fast.py`](../src/llamafactory/model/llava/image_processing_llava_fast.py)、[`data/mm_plugin.py`](../src/llamafactory/data/mm_plugin.py)、[`data/template.py`](../src/llamafactory/data/template.py) | 本地图像处理入口与模板，`LlavaPlugin` 根据实际处理后的 patch 网格展开占位符。HF processor 的配置与模型配套。 |
| [`model/qwen2_5/configuration_qwen2_5.py`](../src/llamafactory/model/qwen2_5/configuration_qwen2_5.py)、[`model/qwen2_5/modeling_qwen2_5.py`](../src/llamafactory/model/qwen2_5/modeling_qwen2_5.py) | Qwen2.5 骨干、Q/K 多轴旋转和 `_update_causal_mask_image_full_attn()`。 |
| [`model/model_utils/language.py`](../src/llamafactory/model/model_utils/language.py)、[`model/model_utils/llama_rope.py`](../src/llamafactory/model/model_utils/llama_rope.py)、[`model/model_utils/visual.py`](../src/llamafactory/model/model_utils/visual.py)、[`scripts/assemble_stage1_init.py`](../scripts/assemble_stage1_init.py) | 根据配置构造 Qwen/Llama、生成 Llama 图像注意力掩码、视觉塔配置和基座装配。`llama_rope.py` 是 Stage 2 的 Llama 三轴实现。评测已有学生 HF 权重时可直接加载。 |
| [`model/laver/`](../src/llamafactory/model/laver)、[`data/collator.py`](../src/llamafactory/data/collator.py) | Stage 2 完整恢复、`LaverConfig`、视觉头、EMA、MIM/CGA 与训练组批。加载器导入其中的自定义类。评测学生路径选择 `use_laver=False`。 |

**Mixed Attention。** 启用 `image_full_attn` 后，文本维持因果可见性，图像 patch 在视觉块内可双向访问，padding 继续屏蔽。Qwen 走自定义 4D mask，SmolLM2/Llama 由 `language.py` 生成相应掩码。最小示例在 Qwen SDPA 的多 token prefill 保留显式掩码，避开全 1 padding mask 被优化为纯因果的情况。缓存逐 token 解码复用 prefill 的 KV，后续步骤不再重复送图。

**2D-RoPE。** Qwen 分支在 `get_rope_index()` 使用 `[time, height, width]` 三轴位置。静态图的时间维固定，二维空间由行列表示，文本位置在三轴同步递增。Qwen 核心在 `modeling_qwen2_5.py` 应用多轴旋转，生成阶段继续用 `rope_deltas`。SmolLM2 的 Stage 2 有三轴适配，Stage 1/3 LLaVA 学生当前使用原生 Llama 一维 RoPE。

**视觉塔与注意力后端。** `get_image_features()` 调用配置选定的 SigLIP2 或 CLIP，连接器将 patch 特征映射到语言维度并替换 `<image>` 位置的 embedding。NPU 推理默认 `--attention sdpa`，排障可使用 `--attention eager`（配置值 `flash_attn: disabled`）。保留上游 `flash_attention_2` 的兼容代码。当前已验的 Mixed Attention 推理路径使用显式掩码的 SDPA。`torch_npu.npu_fusion_attention` 的直接调用在本 fork 的这条推理路径尚无验收记录。

## 权重格式与请求规范

- **HF/DeepSpeed。** 评测用 config、tokenizer、processor、safetensors 和分片索引放在同一个目录。HF checkpoint 可能同时带有 ZeRO 优化器/调度器/RNG 等续训状态。Stage 3 学生可直接加载完整 HF 导出。HF Stage 2 的完整导出恢复时仍走 LaVer 类，评测请选已导出的学生 HF 或其 Stage 3 后继。
- **MindSpeed-MM/FSDP2。** 训练中保存的是 PyTorch DCP（迭代目录内有 `.metadata` 和 `*.distcp`）。[`scripts/export_mindspeed_student.py`](../scripts/export_mindspeed_student.py) 按匹配的 HF 学生模板从 DCP 的 `model.*` 取张量，输出完整学生 safetensors 和配套文件。使用同一模型组合、词表和连接器的 Stage 1/3 HF 模板。原训练态须保留原 DCP，学生导出只携带推理所需权重。
- **Stage 2 辅助状态。** `vision_head`、`teacher_vision_head`、`teacher_model` 及 `laver_loss` 的中心缓冲随训练状态保存。只给学生生成时，仅保留视觉塔、连接器、学生语言骨干和 `lm_head`。论文的 `e_[MASK]` 在当前代码是复用图像 token 的 embedding，随机遮挡位置仅在 Stage 2 学生训练前向中替换。推理时输入真实图像特征，沿用 checkpoint 里的 tokenizer 和 `<image>` ID。
- **Prompt。** Stage 1/3 生成用注册模板 `llava`，形如 `USER: <image>\n问题 ASSISTANT:`，包含模板默认系统提示。输入一个 `<image>` 即可，省略时 HF 引擎在首条用户消息开头补入。Stage 2 `laver` 训练模板对应训练时的视觉起止标记和 `<|image_pad|>`；推理请求使用学生模板。
- **图像。** `LlavaPlugin` 按相同 checkpoint 的 processor 读图、转 RGB、缩放及归一化，默认原图像素范围是 `32×32` 到 `768×768`，像素上下限与视觉塔最终输入大小分别生效。SigLIP2 处理后为 `384×384`、patch 14、729 个视觉位置；CLIP 以短边 336 缩放并中心裁剪 `336×336`、patch 14、576 个视觉位置（丢弃 CLS）。BDS-1 的 Qwen 导出 `<image>` ID 为 `151665`，其他组合随 tokenizer 读取。

有新的 MM DCP 时，在 Linux 评测机器使用 Python 3.11 和匹配 PyTorch 环境导出。下面的 DCP 和输出目录是未来产物的路径模板，`--template` 是已核对存在的基础组合学生导出。

```bash
/data1/zhangteng/envs/laver-unified-candidate/bin/python scripts/export_mindspeed_student.py \
  --checkpoint /path/to/run/checkpoint/iter_0000002 \
  --template /data1/zhangteng/assets/stage1_init/siglip2-qwen2.5-7b \
  --output /path/to/new/stage2-student-hf
```

## BDS-1 资源清单

以下为 2026-12-22 只读核对。服务器主源码为 `/data1/zhangteng/LaVer`。CANN 加载脚本是 `/usr/local/Ascend/ascend-toolkit/set_env.sh`，实际指向 `/usr/local/Ascend/cann-8.5.0/set_env.sh`，驱动版本文件显示 `26.1.0`。项目使用的三个独立 Python 环境如下，均有可执行的 `bin/python`。

| 环境绝对路径 | Python | torch | torch_npu | transformers | 其他 |
| --- | --- | --- | --- | --- | --- |
| `/data1/zhangteng/envs/laver-npu` | 3.11.6 | 2.7.1+cpu | 2.7.1.post2 | 4.56.2 | DeepSpeed 0.15.4、PEFT 0.17.1 |
| `/data1/zhangteng/envs/laver-mindspeed-mm-26.1.0` | 3.11.6 | 2.7.1+cpu | 2.7.1.post2 | 4.57.0 | MindSpeed 0.12.1、PEFT 0.19.1 |
| `/data1/zhangteng/envs/laver-unified-candidate` | 3.11.6 | 2.7.1+cpu | 2.7.1.post2 | 4.57.0 | 同时含 DeepSpeed 0.15.4、MindSpeed 0.12.1 和 PEFT 0.19.1 |

`torch` 的 `+cpu` 是安装包标记，昇腾设备由 `torch_npu` 提供。MM 包的安装元数据报 `0.1`，项目使用的源码分支和提交见上游对照。环境表反映 BDS-1 的实际安装组合，适配其他 CANN 或驱动版本时需单独验证。

| 本地资源 | 绝对路径 |
| --- | --- |
| 语言基座 Qwen2.5-7B-Instruct | `/data1/zhangteng/assets/base_models/Qwen2.5-7B-Instruct` |
| 视觉基座 SigLIP2 SO400M/14@384 | `/data1/zhangteng/assets/base_models/siglip2-so400m-patch14-384` |
| 视觉基座 CLIP ViT-L/14@336 | `/data1/zhangteng/assets/base_models/clip-vit-large-patch14-336` |
| 语言基座 SmolLM2-1.7B-Instruct | `/data1/zhangteng/assets/base_models/SmolLM2-1.7B-Instruct` |
| SigLIP2 + Qwen Stage 1 装配起点 | `/data1/zhangteng/assets/stage1_init/siglip2-qwen2.5-7b` |
| CLIP + Qwen Stage 1 装配起点 | `/data1/zhangteng/assets/stage1_init/clip-l14-336-qwen2.5-7b` |
| CLIP + SmolLM2 Stage 1 装配起点 | `/data1/zhangteng/assets/stage1_init/clip-l14-336-smollm2-1.7b` |

| 分组 | Checkpoint 绝对路径 | 当前用途 |
| --- | --- | --- |
| LaVer / MM-FSDP2 Stage 3 | `/data1/zhangteng/experiments/mindspeed-mm/stage3-fsdp.20261211.5GJEgZ/stage3-hf` | HF 9 个分片齐全，791 个张量键，已有单卡图文生成记录。评测接入首选。 |
| LaVer / HF Stage 3 | `/data1/zhangteng/logs/laver/unified-final-check.20261220.ufinal01/stage3/hf-stage3` | HF 4 个分片齐全，791 个张量键，统一环境短训产物，可供第二个权重做评测联调。 |
| LaVer / MM Stage 2 学生 | `/data1/zhangteng/logs/laver/unified-fourcard.20261220.fuajJM/mm-stage2-student` | HF 5 个分片齐全，791 个张量键。导出配置中的图像双向开关为 false，复现 Stage 2 的混合注意力时传 `--image-full-attn`。 |
| LaVer / HF Stage 2 完整模型 | `/data1/zhangteng/logs/laver/unified-final-check.20261220.ufinal01/stage2/hf-stage2` | HF 7 个分片齐全，1141 个张量键含 350 个 Stage 2 辅助键。选择上面的学生导出再做文本生成。 |
| 历史 HF 后端对照 | `/data1/zhangteng/logs/siglip2-qwen-cli-replay.20261207.TFDOLE/stage3_4card` | 历史单题生成对照使用过。当前索引仍在，分片已不完整。该权重曾接续 LaVer Stage 2。 |
| Baseline（同配方无 LaVer Stage 2 的已训图文模型） | 暂无已核实的完整路径 | Qwen 底座可作纯文本参照。上述装配起点可以用于加载联调，正式 Baseline 需要独立训练并记录配方。 |

## 单卡命令与 VLMEvalKit 对接

在有权使用 NPU 与权重的 Linux 机器、从本仓库根目录执行。选择一块空闲物理卡，`ASCEND_RT_VISIBLE_DEVICES` 会把它映射成脚本中的 `npu:0`。以下 `--image` 是本机图片路径模板。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
ASCEND_RT_VISIBLE_DEVICES=0 /data1/zhangteng/envs/laver-unified-candidate/bin/python \
  docs/minimal_npu_infer.py \
  --checkpoint /data1/zhangteng/experiments/mindspeed-mm/stage3-fsdp.20261211.5GJEgZ/stage3-hf \
  --image /path/to/one-image.jpg --question '请用一句话描述这张图片。'
```

脚本标准输出为 `generate()` 产生的文本。接入 VLMEvalKit 时，每个进程调用一次 `load_runtime()`；每条图片和问题调用 `answer_image()`。同一评测的模型路径、源码 commit、数据版本、prompt、图像处理配置、解码参数和评分程序应一起记录。首轮可先覆盖 VQA、OCR、图表和幻觉检测的小样本，再扩大数据规模。当前只读发布轮核对了权重完整性和历史单卡证据，这份新脚本的推理仍待单卡实跑。

已在本地记录和 BDS-1 的新旧项目目录（`/data1/zhangteng`、`/data/models/zhangteng`）检索历史评测文件，未找到可归属 LaVer Table 1 的 VLMEvalKit 修改文件或模型接入类。旧记录中的独立 POPE 冒烟脚本没有接入 VLMEvalKit，因此本次无可提取的 Table 1 补丁。论文数据集规模、VLMEvalKit 版本和评测配置应另行复核。 [LaVer 论文与公开评测说明](https://github.com/Fir-lat/LaVer#evaluation)
