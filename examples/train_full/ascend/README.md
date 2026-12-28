# 昇腾四卡训练交接

本目录保存四卡 HF / DeepSpeed 训练用到的两套配方。每个 YAML 对应一个阶段、一次作业。运行前先在 BDS-1 的分配作业内加载 CANN，激活已验证的 LaVer 环境，从当前 Git 工作树安装项目或确认 `llamafactory-cli` 指向同一环境。训练入口把本次工作树的 src 放在 Python 搜索路径首位。保留原始数据和 HF 权重在服务器。

| 配方名 | 起点和数据 | 更新步数 | 每卡微批 × 累积 |
|---|---|---|---|
| `{laver,baseline}-stage1` | 初始模型，53,760 条图文 | 1,680 | 4 × 2 |
| `{laver,baseline}-stage2` | 本组 Stage1 学生，76,800 条图文配方 | 2,400 | 1 × 8 |
| `{laver,baseline}-stage3` | 本组 Stage2 学生，76,800 条指令配方 | 2,400 | 2 × 4 |
| `{laver,baseline}-full-stage1` | 初始模型，558,128 条全量对齐数据 | 17,441 | 4 × 2 |

每次更新名义批量为 32。周末 Stage2 有一条 23 轮异常记录在转换时被过滤。全量 Stage1 单独使用一套数据根和输出根。每阶段都用 `stage: sft`，阶段含义由权重起点、冻结范围、模板和辅助训练开关共同决定。Stage1 使用 ZeRO-2，Stage2/3 使用 ZeRO-3，沿用仓库 [DeepSpeed 配置](../../deepspeed/)。

## 配置数据与权重

1. 设置 `LAVER_INIT` 为组装好的 SigLIP2 + Qwen2.5-7B 初始模型目录，包含权重、配置、分词器和图像处理器。两组从同一初始目录出发。
2. `LAVER_DATA_ROOT` 下面按 `stage1`、`stage2`、`stage3` 分目录。每个阶段目录需包含原始服务器注册表 `dataset_info.json` 和该阶段的 `subset.jsonl`。如在新机器重建，按本目录的 [注册表示例](dataset_info.json) 取对应条目，保留指向本阶段目录的相对文件名。文件中的图片路径也须可读。整个训练数据和服务器路径映射单独交接。
3. `LAVER_RUN_ROOT` 设为新的绝对路径，生成目录为 `$LAVER_RUN_ROOT/<组名>/stageN`。在同一套实验中复用这个根。选用无空格、无逗号的路径。不同数据规模要使用不同的输出根。
4. 仓库根目录的 [data/dataset_info.json](../../../data/dataset_info.json) 供通用示例使用。四卡入口显式传入阶段注册表目录。

```bash
# 在仓库根目录执行。先按所在机器修改路径，也可加载私下交接的环境文件。
export LAVER_INIT=/mnt/models/stage1_init
export LAVER_DATA_ROOT=/mnt/data/weekend
export LAVER_RUN_ROOT=/mnt/outputs/paired-run-01

bash scripts/run_ascend_4card.sh laver-stage1 --check
```

默认只做文件预检，检查模型配置、注册表、数据文件、DeepSpeed 配置和输出目录是否可用。预检通过会显示 `Preflight OK`。需要提前完成上一个阶段的 HF 权重导出，才能预检 Stage2/3。请另行确认权重分片齐全、环境版本和卡分配。运行前用 `npu-smi info` 核对调度器分配的四张卡，在独立作业中设定运行时长、进程上限和重启次数。启动脚本把 HF、数据集和模型加载设为离线模式。

```bash
# 按调度器分配设置四个设备 ID、空闲端口和可用 HCCL 端口段。
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export MASTER_PORT=29550 HCCL_IF_BASE_PORT=29600
bash scripts/run_ascend_4card.sh laver-stage1 --train
```

等上阶段完成并核对权重后，再分别执行 `laver-stage2` 和 `laver-stage3`。对照组把配方名前缀换为 `baseline`。全量 Stage1 选用 `laver-full-stage1` 或 `baseline-full-stage1`。脚本拒绝写入已存在的阶段目录。续训时保留原作业目录，明确核对检查点和后端的恢复方式。历史配置中的作业调度、守护进程和固定卡号由新环境的调度器负责。

## 交接时要检查什么

- 周末配方中 LaVer 的 `image_full_attn` 和 `use_2d_rope` 三阶段均开启，`use_laver` 仅 Stage2 开启。Baseline 三项均关闭。调整实验时显式填写两个注意力与位置开关。留空时由加载器读取权重已存设置。图像块数量始终为 729。通过按行列编号得到的图像位置轴唯一值数是 1、27、27，顺序编号是 729、729、729。
- Stage2 学生导出后由 Stage3 的 llava 模型加载。核对导出配置和真实位置编号，旧权重可能没有 `llava_patch_positions` 标记。多模态样本截断时保留能放下的完整图文提示并优先裁剪答案。输入本身超限或监督为空的边界仍需逐批检查。
- 本入口将两个实验算子开关显式设为 0，适合做精度对照。评测使用 [evaluation](../../../evaluation/README.md) 的现有入口。两组固定相同题单和解码设置，先核对图像注意力和位置编码再比较分数。
- [各批权重及历史补丁](../../../docs/TRAINING_PROVENANCE.md) 记录了这批配方对应的实验。新代码修复了 SDPA 图像双向掩码，重跑的注意力行为会与部分历史微批有差异。
