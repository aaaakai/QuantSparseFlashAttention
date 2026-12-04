# 发布验证记录

| 记录 | 比较对象与覆盖范围 |
|---|---|
| [repository-smoke.json](repository-smoke.json) | 2026-12-04 在 950DT 上复验本仓库入口。`(B,S1,S2)=(1,6,1024)` 的改输入图重放通过两次完整输出核对，QSFA 与 AscendC 均通过该形状的严格双标杆 L2。ATK 与工程 L2 均通过 2/2。`msprof` 完成 2 个 Prefill 和 1 个 Decode 形状的同输入对测 |
| [strict.jsonl](strict.jsonl) | 11 个 Decode 形状，按记录中的 query 行抽样。分别将 QSFA 和 AscendC 输出对照 FP64 高标杆及 BF16 低标杆。QSFA 为 9/11，AscendC 为 11/11 |
| [graph.jsonl](graph.jsonl) | 12 个 Decode 形状，固定输入缓冲区捕获 `npugraph_ex`，原位修改输入后重放。共 24 次完整输出核对 |
| [edge.jsonl](edge.jsonl) | 12 组 Decode 边界输入，覆盖异常索引、共享或重映射页、空行及单 head 大幅值，发布前后完整 BF16 输出逐元素相同 |
| [other-span-checks.jsonl](other-span-checks.jsonl) | 5 个 `S1=7/1024/4096/8192` 的跨形状补测，完整输出与上一发布实现逐元素相同 |

严格 L2 以 CPU FP64 计算数学输出，低标杆取 `kv_quant_sparse_flash_attention_v2` 上游 pytest 的 `compute_cpu` 结果并舍入 BF16。工程 L2 比较相对高标杆的 MARE、MERE 和 RMSE，三个比值门限分别为 2.0、1.2、1.2。每条记录含抽样行、三项误差与判定。[具体判据](../../guard/precision_standard.py)

发布时的 274 个 Decode 性能形状还与上一版进行了完整 BF16 比较，全部逐元素相同。939 形状性能测量使用 QSFA 与 AscendC 同输入抽行容差校验。早期版本的固定形状模型网格已验证 320 个形状可入图，本发布的 Decode 路径另有上表列出的 12 个重放用例。
