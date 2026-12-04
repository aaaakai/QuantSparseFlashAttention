# 模型精度

每个形状运行完整 QSFA。在抽查的每个 Query 行比较全部 64 个 head 和 512 个输出。独立高标杆在 CPU 使用 FP64 计算，同精度标杆采用上游 pytest 逐 128 KV 的在线 softmax，最后舍入到 BF16。三项误差比 MARE、MERE、RMSE 的门限分别为 2.0、1.2、1.2。

| 测试集 | 形状 | Query 行 | 工程双标杆 L2 | ATK | 上游 pytest |
|---|---:|---:|---:|---:|---:|
| 模型 | 96 | 628 | 96/96 | 96/96 | 96/96 |
| 变长 | 30 | 154 | 30/30 | 30/30 | 30/30 |

另用 10 组测试检查同一 batch 内不同的有效 KV 长度，共抽查 201 行。测试打乱物理页映射，在最后一页的无效区域写入哨兵，覆盖空因果行、部分有效 tile 和长度跨越 TopK 的情况。其中一组 B=8、S1=4097，各序列的有效 KV 长度从 1025 到 477773，覆盖了长 KV 对齐搬运分支。每组均通过 FP64/BF16 双标杆与上游 `check_result`。

ACL Graph 在全部 96 个模型形状和 30 个变长形状上分别捕获并重放。测试原位修改 Q、页表和每个序列的有效 KV 长度，每个形状两次比较完整 BF16 输出，252 次均与 eager 逐元素相等。另验证了 6 组稀疏输入和 5 组数值边界。

[模型双标杆与 pytest](model-96-accuracy.json) · [变长双标杆与 pytest](variable-accuracy.json) · [同批不同长度](mixed.json) · [ACL Graph](graph-lengths.jsonl) · [稀疏输入](sparse.json) · [数值边界](range.json)


同一组物理 KV 页也可以被多个逻辑页复用。另测 B=8、S1=4097、S2=277771，仅分配 17 个物理页，页表包含共享映射、-1 和越界页号。初始输入、原位修改映射、原位修改 KV 三次重放的完整输出均与 eager 一致，每次抽查 24 个 Query 行对照双标杆与 pytest。见[共享页验证](shared-pages.json)。

## 复测两个清单的图重放

在仓库根目录执行以下命令。每个形状单独捕获，随后在相同的输入缓冲区上重放。

```bash
source ./env.sh
"$QSFA_PYTHON" - <<'PY'
import json
import subprocess
import sys
from pathlib import Path

args = [sys.executable, 'aclgraph/verify_model_grid.py', '--output', 'artifacts/graph-126']
for name in ('model_96', 'model_lengths'):
    for item in json.loads(Path(f'guard/{name}.json').read_bytes()):
        shape = item['strategy']['case_spec']
        args.extend(['--case', ','.join(str(shape[k]) for k in ('B', 'S1', 'S2'))])
subprocess.run(args, check=True)
PY
```
