# QuantSparseFlashAttention

QSFA 是一个面向昇腾 NPU 的量化稀疏注意力推理算子。它使用 CATLASS DSL 从分页 FP8 KV cache 按稀疏索引读取 token，接收 BF16 query，输出 BF16 attention。模型可通过同一个 PyTorch 算子调用 Prefill 和 Decode，也可将它捕获到固定形状的 ACL Graph 中。

## 快速开始

已验证环境为 Linux、Ascend 950DT、CANN 9.3.0、Python 3.11 和 `ascend-catlass-dsl` 2.2.1。请使用与设备及 CANN 匹配、已安装 `torch`、`torch_npu`、CATLASS DSL 和 NumPy 的 Python 环境。ACL Graph 还使用 `npugraph_ex`。

```bash
git clone https://github.com/aaaakai/QuantSparseFlashAttention.git
cd QuantSparseFlashAttention
export QSFA_CANN_ROOT=/path/to/cann-9.3.0  # 内含 set_env.sh、include/、lib64/
export ASCEND_RT_VISIBLE_DEVICES=0
source ./target_env.sh
"$QSFA_PYTHON" examples/model_attention.py
"$QSFA_PYTHON" examples/model_attention.py --graph
```

在 `source` 之前可通过 `QSFA_PYTHON` 选择解释器，通过 `QSFA_CATLASS_SITE` 指向单独安装的 CATLASS Python 包。示例运行 `B=1, S1=6, S2=1024`，输出形状为 `[6, 64, 512]`。`--graph` 还会修改 query 并核对设备图重放的完整结果。[可执行示例](examples/model_attention.py)

## 模型接入

```python
import torch
import torch_npu
from qsfa_model_op import QSFAModelAttention, model_graph_backend

with torch.inference_mode():
    # 导入 qsfa_model_op 后即可从 forward 直接调用已注册的算子。
    y = torch.ops.qsfa.model_attention.default(q, kv, indices, table, kv_lengths, 576**-0.5)

    model = QSFAModelAttention(scale=576**-0.5).eval()
    compiled = torch.compile(model, backend=model_graph_backend(), fullgraph=True, dynamic=False)
    y_graph = compiled(q, kv, indices, table, kv_lengths)
```

模型入口使用 `quant_mode=2`、因果掩码和 packed top-k。令 `T=B×S1`，同一 batch 中各序列具有相同的 query 长度。所有输入张量须连续且位于同一 NPU 上。

| 参数 | 类型与形状 | 含义 |
|---|---|---|
| `q` | BF16 `[T,64,576]` | 64 个 query head，每头 512 个 NoPE 维度和 64 个 RoPE 维度 |
| `kv` | 打包的 `uint8` 或 `float8_e4m3fn` `[P,128,1,656]` | `P` 个物理页，每页 128 个 token。每条记录依次存放 512 个 FP8 值、64 个 BF16 RoPE 值、4 个 FP32 scale，共 656 字节 |
| `indices` | int32 `[T,2048]` 或 `[T,1,2048]` | 每行填入因果可见的逻辑 token 索引，有效项在前，余位填 `-1` |
| `table` | int32 `[B,pages_per_seq]` | 从每个序列的逻辑页映射到 KV cache 的物理页 |
| `kv_lengths` | int32 `[B]` | 各序列当前有效的 KV 长度 |
| `scale` | Python `float` | softmax 缩放系数，示例取 `1/√576` |
| 返回值 | BF16 `[T,64,512]` | attention 输出 |

`sinks=None` 与 CANN V2 的 Torch 模型语义一致，每个 head 有一个 logit 和 value 都为零的 sink。模型接口返回单个输出张量。需要显式 query 偏移、ragged 输入或 softmax LSE 时，可使用底层 `qsfa.run`。捕获模型图时按形状分别编译，保留输入缓冲区并原位更新 Q、KV、索引、页表和 KV 长度。需要保留某次重放的输出时请先复制。[模型调度实现](aclgraph/qsfa_model_op.py) · [底层接口](operator/qsfa.py) · [手动捕获接口](aclgraph/qsfa_aclgraph.py)

## 验证与复现

以下命令从仓库根目录执行。CANN AscendC 标杆在首次调用时使用 `g++` 编译 C++17 桥接库，需要 V2 头文件和 `libopapi`、`libascendcl`、`libnnopbase`。性能采集使用 CANN 的 `msprof`，绘图使用 Matplotlib。ATK 看护还需要可执行的 `atk` CLI 和 `openpyxl`。如 ATK 单独安装，可用 `GUARD_ATK_ENV` 指向其环境目录。

```bash
# 入图校验。省略 --case 会验证 320 个模型形状。
source ./target_env.sh
"$QSFA_PYTHON" aclgraph/verify_model_grid.py --case 1,6,1024 --output artifacts/graph

# 双标杆精度。高标杆为 CPU FP64，低标杆为上游 pytest compute_cpu 输出舍入到 BF16。
source ./env.sh
"$QSFA_PYTHON" guard/check_decode_l2.py --output artifacts/decode-l2.jsonl
bash run.sh artifacts/atk-smoke guard/smoke.json
bash run.sh artifacts/atk-model guard/model_96.json

# 同输入比较 QSFA 和 CANN，分别运行 3 个冒烟形状或全部 939 个形状。
bash run_performance.sh smoke artifacts/perf-smoke
bash run_performance.sh full artifacts/perf-full
"$QSFA_PYTHON" benchmarks/sampling/plot.py artifacts/perf-full/all-shapes.csv \
    --context artifacts/perf-full/context-mfu.csv --output artifacts/perf-full
```

每次测量使用新的输出路径。`guard/model_96.json` 包含 96 个代表性模型用例，每例运行完整形状，再对选中 query 行的全部 head 和输出维度做检查。ATK 与工程 L2 各自判定，失败会以非零状态退出并留下逐例记录。Decode 专项的 11 个形状中，当前发布算子严格 L2 通过 9 个，AscendC 通过 11 个。QSFA 超阈值的两个形状为 `S1=6, S2=512K, B=8/16`。[逐例严格 L2 结果](results/validation/strict.jsonl) · [验证覆盖范围](results/validation/README.md)

## 950DT 实测性能

2026-12-04 的采样覆盖 665 个 Prefill 和 274 个 Decode 形状。两种实现使用同卡、同输入，各预热 2 次，再交替热测 7 次。峰值候选和高波动点各复测 21 次。下表按形状等权统计，逐形状加速比为 AscendC 主核耗时除以 QSFA 主核耗时。

| 场景 | QSFA 主核 MFU 中位数 | AscendC 主核 MFU 中位数 | 加速比中位数 | QSFA 主核峰值及形状 `(B,S1,S2)` |
|---|---:|---:|---:|---|
| Prefill | 85.32% | 44.41% | 1.89× | 90.23% · `(7,8192,10240)` |
| Decode | 58.98% | 30.59% | 1.81× | 74.21% · `(16,6,4096)` |

[逐形状 CSV](results/performance/all-shapes.csv) · [采样范围、MFU 公式与波动说明](results/performance/README.md)

<details>
<summary>查看 Prefill 和 Decode 主核 MFU 图</summary>

![Prefill 主核 MFU，对比同形状 CANN AscendC](results/performance/prefill-mfu.png)

![Decode 主核 MFU，对比同形状 CANN AscendC](results/performance/decode-mfu.png)

</details>

## 工程目录

| 路径 | 内容 |
|---|---|
| [`operator/`](operator/) | CATLASS 内核、形状分发、KV 预解码、长 Prefill 和 Decode 专用路径 |
| [`aclgraph/`](aclgraph/) | PyTorch 算子注册、Meta 实现、图捕获与重放验证 |
| [`reference/`](reference/) | AscendC V2 调用桥与参考实现 |
| [`guard/`](guard/) | FP64 数学标杆、pytest 同精度标杆、ATK 用例与 L2 判据 |
| [`tests/`](tests/) | 测试输入构造、通用低层接口精度测试 |
| [`benchmarks/`](benchmarks/) | 模型场景、msprof 采集、任务匹配、MFU 统计及绘图 |
| [`results/`](results/) | 发布版本的性能结果与逐例验证记录 |

仓库随附 CANN Open Software License Agreement Version 2.0。第三方参考代码保留原版权声明及许可证。[LICENSE](LICENSE) · [标杆代码许可证](guard/pytest_source/LICENSE)
