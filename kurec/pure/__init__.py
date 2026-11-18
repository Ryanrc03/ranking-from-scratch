"""KuaiRand-Pure full-funnel line (docs/FUNNEL_PURE.zh-CN.md).

Shared by every stage: data (csv -> parquet, time split), snapshot (ground truth, seen pairs, event pointers),
evaluate (snapshot evaluator), runlog (run directories).
Stages: recall/ (popularity, CF, two-tower, channel merging), rank/ (coarse and fine ranking), rerank/.
"""
