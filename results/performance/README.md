# 模型场景主核 MFU

这里保存 2026-12-04 在 Ascend 950DT、CANN 9.3.0、CATLASS DSL 2.2.1 上的实测结果。`all-shapes.csv` 按 `(B,S1,S2)` 去重。`context-mfu.csv` 保存同卡独立测量的 35 个长 Prefill 形状，含与主网格重合的 17 个点。[汇总及波动点](full-summary.json)

| 采样 | 范围 |
|---|---|
| Prefill 细扫 | `B=1`，`S1=1K/4K/8K`，`S2=1K..128K`，步长 1K |
| Decode 细扫 | `S1=6`，`B=1..20`，`S2=1K..1M` 的二次幂 |
| 模型网格 | `B=1..20`，`S1=6/1K/4K/8K`，`S2=1K/10K/100K/1M` |
| 长上下文加密 | 四组 Prefill 和两组 Decode 在 `512K..1M` 每 64K 采样。另覆盖长 Prefill 页表边界 |

`1K=1024`，`1M=1048576`。每个形状的两种实现使用同一组设备输入和同一物理卡。NPU event 标记调用区间，`msprof task_time` 给出该区间内 attention `MIX_AIC` 主核的时间，按同流、Task ID 与时间戳和 `op_summary` 交叉核对。分块执行时累加同次调用中的 attention 主核时间。CSV 同时保留主核发射数、event 时长及 `aic_mac_ratio`。

令 `P = B × Σᵢ min(2048, max(0, S2−S1+i))`，其中 `i=1..S1`。主核 `MFU(%) = 100 × P × 2 × 64 × (576+512) / (432×10¹² × 主核秒数)`。本次去重后的 939 个形状有 6 个 `S2=1M` Prefill 点在复测后相对 IQR 仍超过 10%，图中使用空心菱形。相对 IQR 为 `(Q3−Q1)/中位数`。

在装有 NumPy、Matplotlib 和中文字体的机器上，可从仓库根目录根据发布 CSV 重新绘图。

```bash
python benchmarks/sampling/plot.py results/performance/all-shapes.csv \
    --context results/performance/context-mfu.csv --output artifacts/plots
```
