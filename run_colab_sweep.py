import subprocess
import sys
from pathlib import Path


def run(cmd):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    p = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
rc = run(["nvcc", "-O3", "-arch=sm_75", "-std=c++17", "/content/solver_gpu.cu", "-o", "/content/solver_gpu"])
if rc != 0:
    print(f"NVCC FAILED WITH RC={rc}", flush=True)
    sys.exit(rc)

Path("/content/results").mkdir(parents=True, exist_ok=True)

# Focused Round 2: push the 5 exact-value off-by-2 candidates using Round 1 witnesses as warm-starts
TARGETS = [
    # (m, n, target_weight, init_weight, budget_sec, warm_start, seed)
    (20, 22, 193, 192, 90, "/content/w_20_22.txt", 101),
    (18, 20, 164, 162, 90, "/content/w_18_20.txt", 102),
    (19, 21, 179, 177, 90, "/content/w_19_21.txt", 103),
    (16, 18, 139, 137, 75, "/content/w_16_18.txt", 104),
    (21, 23, 210, 207, 90, "/content/w_21_23.txt", 105),
]

for m, n, tgt, init_w, sec, warm, seed in TARGETS:
    out_file = f"/content/results/z_{m}_{n}_3_3_r2.txt"
    print(f"\n================ ROUND 2: {m}x{n} -> {tgt} ({sec}s) ================", flush=True)
    cmd = [
        "/content/solver_gpu", str(m), str(n), str(tgt), str(sec), out_file,
        "--blocks", "128", "--threads", "128", "--init-weight", str(init_w), "--seed", str(seed)
    ]
    if warm and Path(warm).exists():
        cmd += ["--warm-start", warm]
    run(cmd)
    if Path(out_file).exists():
        run(["python3", "/content/verify_zarankiewicz.py", out_file, "--s", "3", "--t", "3"])

print("\n=== ROUND 2 COMPLETE ===", flush=True)
