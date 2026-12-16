"""vl-experts.py T K [N_CALLS [HOT]]: vLLM's sm120 expert GEMM (moe_sm120.bmm) alone at Inkling 2 Mini's shape, as
ggml/expertsbench_test.go times ggml's: 128 NVFP4 experts of 2,304 rows by K, T tokens each routed to 8 of them
(uniform, seed 7), N_CALLS calls with their own routing, timed by CUDA events, best of 4. Run with /root/vv2/bin/python. A 4th argument, HOT, routes every token to experts 0..HOT-1 and draws the rest."""
import sys, random, torch
from vllm.models.inkling2.nvidia.ops.moe_sm120 import bmm
from vllm.models.inkling2.nvidia.ops.trtllm_bmm import ExpertPlan, _TILES

T, K = int(sys.argv[1]), int(sys.argv[2])
HOT = int(sys.argv[4]) if len(sys.argv) > 4 else 0
NC = int(sys.argv[3]) if len(sys.argv) > 3 else 200
E, N, TOPK = 128, 2304, 8
tile = next(t for mx, t in _TILES if T <= mx)
rows = T * TOPK
max_ctas = min(E, rows) + (rows - min(E, rows)) // tile
plan = ExpertPlan(tile, max_ctas, (0, 0))
dev = "cuda"
w = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
ws = torch.full((E, N, K // 16), 1.0, device=dev).to(torch.float8_e4m3fn)
act = torch.randint(0, 256, (plan.rows, K // 2), dtype=torch.uint8, device=dev)
acts = torch.full((plan.rows * K // 16,), 1.0, device=dev).to(torch.float8_e4m3fn).view(plan.rows, K // 16)
rs = torch.ones(plan.rows, dtype=torch.float32, device=dev)
ones = torch.ones(E, dtype=torch.float32, device=dev)
rng = random.Random(7)
tiles, used = [], 0
for _ in range(NC):
    cnt = [0] * E
    for _ in range(T):
        for e in list(range(HOT)) + [HOT + x for x in rng.sample(range(E - HOT), TOPK - HOT)]:
            cnt[e] += 1
    te, ends = [], []
    for e, c in enumerate(cnt):
        while c > 0:
            n = min(c, tile)
            ends.append(len(te) * tile + n)
            te.append(e)
            c -= n
    used += len(te)
    v = torch.zeros(2 * max_ctas + 2, dtype=torch.int32)
    v[: len(te)] = torch.tensor(te, dtype=torch.int32)
    v[max_ctas : max_ctas + len(ends)] = torch.tensor(ends, dtype=torch.int32)
    v[2 * max_ctas] = len(te)
    tiles.append(v.to(dev))
bmm(act, acts, rs, w, ws, ones, tiles[0], plan, 0)
torch.cuda.synchronize()
best = 1e9
for _ in range(4):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for i in range(NC):
        bmm(act, acts, rs, w, ws, ones, tiles[i], plan, 0)
    b.record()
    torch.cuda.synchronize()
    best = min(best, a.elapsed_time(b))
print("vLLM T=%d K=%d hot %d tile %d: %.1f us a call (%d calls, %.1f tiles a call, best of 4)" % (T, K, HOT, tile, best * 1000 / NC, NC, used / NC))
