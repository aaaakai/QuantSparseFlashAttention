# Quant Sparse Flash Attention

QSFA 在 Ascend 950DT 上对 BF16 Query 和分页 FP8 KV 执行稀疏注意力。Prefill 和 Decode 使用同一个 PyTorch 接口，可在 eager 模式下调用，也可捕获为 ACL Graph。

## 算子介绍

算子按稀疏索引读取 KV，将 NoPE 部分反量化到 BF16，计算 QK，再以 128 个 KV 为一块更新 online softmax。NoPE 和 RoPE 共同参与 QK，只有 512 维 NoPE 值参与 PV。模型接口使用右对齐的因果掩码，`sinks=None` 表示每个 head 有一个 logit 和 value 均为零的 sink。

令 $I_i$ 为第 $i$ 行实际可见的稀疏索引，$z_{ijh}=\mathrm{scale}\,q_{ih}^{T}k_j$。模型输出为

$$
O_{ih}=\frac{\sum_{j\in I_i}\exp(z_{ijh})v_j}{1+\sum_{j\in I_i}\exp(z_{ijh})}.
$$

空行输出为零。Prefill 从 S1=1024 起在适用形状上让多个 PV tile 在 L0C 中连续累加。接近 TopK 门槛时，物理尾页的实际填充量会影响最前面的 Query，算子将这部分 Query 单独计算。短 KV 的 Decode 用一个 Vector 核生成 BF16 小页池和稀疏索引对应的物理地址。长 KV 的 Decode 使用连续累加。对工作量较大的长 KV Prefill，算子按当前设备页表读取物理 KV 页，在临时缓冲区按序列的逻辑页号排列，记录的行距为 896 字节。每组最多四条序列，下一组在同一 stream 上复用缓冲区。图重放会重新读取页表与 KV 内容。遇到稀疏空洞或运行最大值的变化超出这一分支的数值范围时，相关核心以逐 tile BF16 权重重算。实现见[算子入口](operator/qsfa.py)、[在线更新](operator/qsfa_native_online.py)和[逐块流水](operator/qsfa_online_pipeline.py)。

### 特性与约束

| 项目 | 取值 |
|---|---|
| 设备与软件 | Ascend 950DT，CANN 9.3.0，Python 3.11，`ascend-catlass-dsl` 2.2.1，PyTorch 和 `torch_npu` |
| Query / KV head | 64 / 1 |
| Query / 输出 | BF16 TND，head 维度分别为 576 和 512 |
| KV | `quant_mode=2`，PA_BBND，每页 128 个 token，页表宽度 1–8192 |
| KV 记录 | 656 字节，依次为 512 个 E4M3FN NoPE 字节、64 个 BF16 RoPE、4 个 FP32 scale，每个 scale 对应 128 个 NoPE 值 |
| 稀疏索引 | 每行最多 2048 项，有效逻辑索引在前，尾部填 `-1` |

## 快速开始

在仓库根目录选择 CANN 安装位置和运行环境。示例运行 `(B,S1,S2)=(1,6,1024)`，输出形状为 `[6,64,512]`。图模式示例还会修改输入并核对重放输出。

```bash
export QSFA_CANN_ROOT=/path/to/cann-9.3.0
export QSFA_PYTHON=/path/to/python3.11
export ASCEND_RT_VISIBLE_DEVICES=0
source ./target_env.sh
"$QSFA_PYTHON" examples/model_attention.py
"$QSFA_PYTHON" examples/model_attention.py --graph
```

## 接口

```python
import torch
import torch_npu
from qsfa_model_op import QSFAModelAttention, model_graph_backend

with torch.inference_mode():
    y = torch.ops.qsfa.model_attention.default(q, kv, indices, table, kv_lengths, 576**-0.5)
    model = QSFAModelAttention(scale=576**-0.5).eval()
    compiled = torch.compile(model, backend=model_graph_backend(), fullgraph=True, dynamic=False)
    y_graph = compiled(q, kv, indices, table, kv_lengths)
```

### 输入与输出

令 $T=B\times S1$。所有张量须连续且位于同一张 NPU。

| 参数 | 类型和形状 | 含义 |
|---|---|---|
| `q` | BF16 `[T,64,576]` | 同一 batch 中各序列具有相同的 Query 长度 |
| `kv` | UINT8 或 E4M3FN `[P,128,1,656]` | 按上述字节布局编码的物理 KV cache |
| `indices` | INT32 `[T,2048]` 或 `[T,1,2048]` | 每个 Query 的稀疏逻辑 token 编号 |
| `table` | INT32 `[B,pages_per_seq]` | 映射逻辑页到物理页 |
| `kv_lengths` | INT32 `[B]` | 各序列的实际有效 KV 长度，尾页可以只填一部分 |
| `scale` | Python `float` | QK 缩放，一般取 $1/\sqrt{576}$ |
| 返回值 | BF16 `[T,64,512]` | 每个 Query、每个 head 的 attention 输出 |

ACL Graph 按输入形状捕获。在同一张图中可原位更新 Q、KV、索引、页表和 `kv_lengths`。需要保留某次重放的输出时先复制。显式 Query 偏移、ragged 输入和可选 LSE 使用底层 `qsfa.run`。[模型接口](aclgraph/qsfa_model_op.py) · [图重放验证](aclgraph/verify_model_grid.py)

## 精度测试

模型集含 72 个 Prefill 和 24 个 Decode。另有 30 个变长用例，覆盖非 2 的幂的 S1、S2，区间内部长度、部分有效尾页、短 KV 引起的空 Query 行，以及有效 TopK 跨过 128 和 2048 的位置。其中 28 个用例的 S1 和 S2 同时为非 2 的幂。另用 10 组用例检查同一 batch 内各序列独立的有效 KV 长度。每例运行完整形状，在选定 Query 行检查全部 64 个 head、每个 head 的 512 个输出。双标杆分别是独立 CPU FP64 数学输出和上游 pytest `compute_cpu` 的在线 softmax 输出舍入 BF16。相对高标杆的 MARE、MERE、RMSE 误差比门限依次为 2.0、1.2、1.2。[模型集](guard/model_96.json) · [变长集](guard/model_lengths.json) · [逐例结果](results/validation/README.md)

```bash
source ./env.sh
bash run.sh artifacts/model-96 guard/model_96.json
bash run.sh artifacts/variable guard/model_lengths.json
QSFA_MODEL_MANIFEST=guard/model_lengths.json "$QSFA_PYTHON" -m pytest -q guard/check_upstream_accuracy.py
"$QSFA_PYTHON" guard/check_mixed_lengths.py artifacts/mixed.json
"$QSFA_PYTHON" guard/check_shared_pages.py artifacts/shared-pages.json
"$QSFA_PYTHON" aclgraph/verify_model_grid.py --case 3,1023,1151 --case 6,3819,5857 --output artifacts/graph
```

双标杆看护需要 `atk` CLI 和 `openpyxl`。用 `GUARD_ATK_ENV` 可指定独立的 ATK 安装环境。CANN AscendC 对照需要可用的 C++17 编译器、V2 头文件和 CANN 运行库。

## 性能

`msprof` 记录同卡同输入的 QSFA 和 CANN AscendC。每次调用累加所有 attention 主核的设备耗时，取多次热测的中位数。单形状主核 MFU 为有效 FLOPs 除以 `432 TFLOP/s × 主核秒数`。每个有效 Query–KV 对计 `2 × 64 × (576 + 512)` FLOPs。跨形状汇总使用总有效 FLOPs、各形状主核中位耗时之和。[实测汇总与图](results/performance/README.md)

```bash
source ./env.sh
"$QSFA_PYTHON" benchmarks/sampling/measure_manifest.py guard/model_96.json artifacts/perf-model --trials 7
"$QSFA_PYTHON" benchmarks/sampling/measure_manifest.py guard/model_lengths.json artifacts/perf-variable --trials 7
"$QSFA_PYTHON" benchmarks/sampling/measure_manifest.py benchmarks/workloads/shuffled-prefill.json artifacts/perf-shuffled --page-order shuffled --trials 21
```
