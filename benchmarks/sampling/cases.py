"""Historical scan, model grid and 64 Ki-token long-context refinement."""
import json
from pathlib import Path

MODEL_K = (1024, 10240, 102400, 1048576)
PREFILL_Q = (1024, 4096, 8192)
NEAR_PAIRS = ((20,8192), (1,8192), (8,8192), (20,4096), (16,6), (1,6))


def historical():
    dense = {(1,q,k*1024) for q in PREFILL_Q for k in range(1,129)}
    decode = {(b,6,1024<<i) for b in range(1,21) for i in range(11)}
    model = {(b,q,k) for b in range(1,21) for q in (6,*PREFILL_Q) for k in MODEL_K}
    return dense,decode,model


def near():
    return {(b,q,k) for b,q in NEAR_PAIRS for k in range(524288,1048577,65536)}


def build():
    dense, decode, model = historical()
    todo = dense | decode | model | near()
    groups = {}
    def add(name, group):
        cases = sorted(todo.intersection(group))
        if cases:
            groups[name] = cases
            todo.difference_update(cases)
    # Keep the near-1M series on one card per (B,S1), including the endpoints.
    for b,q in NEAR_PAIRS:
        add(f'near-b{b:02d}-q{q:04d}', [s for s in near() if s[:2]==(b,q)])
    # Model cases with large batches go first, to identify capacity issues early.
    for q in reversed(PREFILL_Q):
        size={8192:4,4096:7,1024:10}[q]
        for upper in range(20,0,-size):
            add(f'model-q{q:04d}-b{upper:02d}',[s for s in model-dense if s[1]==q and upper-size<s[0]<=upper])
    for q in reversed(PREFILL_Q):
        for part in range(2):
            add(f'dense-q{q:04d}-{part}',[s for s in dense if s[1]==q and (s[2]//1024-1)//64==part])
    for bottom in range(1,21,5):
        add(f'decode-b{bottom:02d}',[s for s in decode|model if s[1]==6 and bottom<=s[0]<bottom+5])
    assert not todo
    ordered = [s for cases in groups.values() for s in cases]
    assert len(set(ordered))==len(ordered)==921
    assert len(dense|decode|model)==875 and len(near())==54
    return groups


if __name__=='__main__':
    path=Path(__file__).resolve().parent/'manifest.json'
    path.write_text(json.dumps(build(),indent=1)+'\n')


def context_cases():
    """Same-card page-table boundary and long-prefill samples."""
    lengths = (10240, 102400, 114688, 131072, 131200, 163840, 196608, 196736,
               229376, 262144, 524288, 786432, 983040, 1048576)
    boundary = {(20, span, k) for span in (4096, 8192) for k in lengths}
    boundary.update(((15, 4096, 102400), (8, 8192, 102400), (15, 4096, 131072),
                     (8, 8192, 131072), (16, 4096, 1048576), (8, 8192, 1048576), (1, 8192, 1048576)))
    return boundary
