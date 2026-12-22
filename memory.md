# 项目协作进度

- 2026-12-22，训练侧整理昇腾迁移源码、现有训练配方、CGA 算子源码、DCP 学生导出工具和单卡图文生成示例。上游许可与署名保留，权重、数据集、凭据、运行日志和虚拟环境由运行机器单独管理。
- Codex 在用户授权下只读复核 BDS-1，确认三个 Python 环境、四个底座模型目录、两份完整的 LaVer Stage 3 HF 导出和一份 Stage 2 学生 HF 导出。历史 HF 后端对照的分片已不完整，未确认已训好的无 LaVer Stage 2 Baseline，未发现可归属 Table 1 的旧 VLMEvalKit 补丁。
- 评测侧维护 [`evaluation/`](evaluation/README.md)。先用[交接文档](docs/ASCEND_PROGRESS_AND_HANDOVER.md)列出的完整 Stage 3 权重复跑[单卡示例](docs/minimal_npu_infer.py)，再用相同加载逻辑接入 VLMEvalKit。正式训练、评测精度和算子端到端性能仍待验收。
