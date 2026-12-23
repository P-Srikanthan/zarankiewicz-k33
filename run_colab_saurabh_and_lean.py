import subprocess
import sys
from pathlib import Path


def run(cmd, cwd=None):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    p = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=cwd
    )
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
rc = run(["nvcc", "-O3", "-arch=sm_75", "-std=c++17", "/content/solver_gpu.cu", "-o", "/content/solver_gpu"])
if rc != 0:
    sys.exit(rc)

Path("/content/results").mkdir(parents=True, exist_ok=True)

# Target all remaining Saurabh (2026) cases + nearby rectangular cases
TARGETS = [
    # (m, n, target_weight, init_weight, budget_sec, warm_start, seed)
    (13, 19, 126, 117, 45, None, 201),       # Saurabh 2026: >= 118
    (14, 19, 134, 125, 45, None, 202),       # Saurabh 2026: >= 126
    (14, 20, 140, 128, 60, None, 203),       # Saurabh 2026: >= 126 (huge gap!)
    (16, 19, 146, 141, 45, "/content/w_16_19.txt", 204),  # Saurabh 2026: >= 136 (we have 142!)
    (16, 20, 154, 144, 45, "/content/w_16_19.txt", 205),  # Rectangular neighbor
    (17, 20, 162, 152, 45, "/content/w_17_19.txt", 206),  # Rectangular neighbor
]

for m, n, tgt, init_w, sec, warm, seed in TARGETS:
    out_file = f"/content/results/z_{m}_{n}_3_3.txt"
    print(f"\n================ TARGET {m}x{n} -> {tgt} ({sec}s) ================", flush=True)
    cmd = [
        "/content/solver_gpu", str(m), str(n), str(tgt), str(sec), out_file,
        "--blocks", "128", "--threads", "128", "--init-weight", str(init_w), "--seed", str(seed)
    ]
    if warm and Path(warm).exists():
        cmd += ["--warm-start", warm]
    run(cmd)
    if Path(out_file).exists():
        run(["python3", "/content/verify_zarankiewicz.py", out_file, "--s", "3", "--t", "3"])

# Now install Lean 4 via elan and formally verify ALL featured witnesses!
print("\n================ INSTALLING LEAN 4 & VERIFYING ALL WITNESSES ================", flush=True)
rc = run(["bash", "-lc", "curl -sSf https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain leanprover/lean4:v4.19.0"])
if rc != 0:
    print("Lean 4 install failed!", flush=True)
    sys.exit(rc)

# Collect all best witnesses to formally verify in Lean 4
witness_files = [
    ("w_17_19_e150", "/content/w_17_19.txt"),
    ("w_16_18_e137", "/content/w_16_18.txt"),
    ("w_19_21_e177", "/content/w_19_21.txt"),
    ("w_13_19", "/content/results/z_13_19_3_3.txt"),
    ("w_14_19", "/content/results/z_14_19_3_3.txt"),
    ("w_14_20", "/content/results/z_14_20_3_3.txt"),
    ("w_16_19", "/content/results/z_16_19_3_3.txt"),
    ("w_16_20", "/content/results/z_16_20_3_3.txt"),
    ("w_17_20", "/content/results/z_17_20_3_3.txt"),
]

lean_defs = []
for name, fpath in witness_files:
    p = Path(fpath)
    if not p.exists():
        continue
    rows = [
        line.strip() for line in p.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    m = len(rows)
    n = len(rows[0])
    w = sum(r.count("1") for r in rows)
    masks = ", ".join(f"0b{r}" for r in rows)
    lean_defs.append(
        f"def {name} : List Nat := [{masks}]\n"
        f"theorem {name}_valid : IsWitness {m} {n} {w} {name} := by\n"
        f"  apply checkWitnessSound\n"
        f"  native_decide\n"
    )

lean_src = """/-
Formally verified K_{3,3}-free Zarankiewicz witnesses in Lean 4.
-/

namespace Zarankiewicz

def popcount : Nat -> Nat
  | 0 => 0
  | n + 1 =>
    let k := n + 1
    (k % 2) + popcount (k / 2)
termination_by n => n

def rowWeightList (rows : List Nat) : Nat :=
  rows.foldl (fun acc r => acc + popcount r) 0

def allWithinWidth (n : Nat) (rows : List Nat) : Bool :=
  rows.all (fun r => r < (1 <<< n))

def checkTriplesAux (r1 r2 : Nat) : List Nat -> Bool
  | [] => true
  | r3 :: rest =>
    (popcount (r1 &&& r2 &&& r3) <= 2) && checkTriplesAux r1 r2 rest

def checkPairsAux (r1 : Nat) : List Nat -> Bool
  | [] => true
  | r2 :: rest =>
    checkTriplesAux r1 r2 rest && checkPairsAux r1 rest

def checkAvoidK33 : List Nat -> Bool
  | [] => true
  | r1 :: rest =>
    checkPairsAux r1 rest && checkAvoidK33 rest

def checkWitness (m n w : Nat) (rows : List Nat) : Bool :=
  (rows.length == m) &&
  allWithinWidth n rows &&
  (rowWeightList rows == w) &&
  checkAvoidK33 rows

def IsWitness (m n w : Nat) (rows : List Nat) : Prop :=
  rows.length = m ∧
  allWithinWidth n rows = true ∧
  rowWeightList rows = w ∧
  checkAvoidK33 rows = true

theorem checkWitnessSound (m n w : Nat) (rows : List Nat)
    (h : checkWitness m n w rows = true) : IsWitness m n w rows := by
  unfold checkWitness at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  exact ⟨h.1.1.1, h.1.1.2, h.1.2, h.2⟩

/-- Column-deletion upper bound arithmetic: 18*e <= 19*143 => e <= 150. -/
theorem upper_17_19_of_column_deletions (e : Nat) (h : 18 * e <= 19 * 143) : e <= 150 := by
  omega

/-- Column-deletion upper bound arithmetic for (16, 18): 17*e <= 18*132 => e <= 139. -/
theorem upper_16_18_of_column_deletions (e : Nat) (h : 17 * e <= 18 * 132) : e <= 139 := by
  omega

/-- Column-deletion upper bound arithmetic for (19, 21): 20*e <= 21*171 => e <= 179. -/
theorem upper_19_21_of_column_deletions (e : Nat) (h : 20 * e <= 21 * 171) : e <= 179 := by
  omega

""" + "\n".join(lean_defs) + "\nend Zarankiewicz\n"

lean_dir = Path("/content/results/lean_verify")
lean_dir.mkdir(parents=True, exist_ok=True)
lean_file = lean_dir / "ZarankiewiczWitnesses.lean"
lean_file.write_text(lean_src, encoding="utf-8")

rc = run(["bash", "-lc", "export PATH=\"$HOME/.elan/bin:$PATH\" && lean --version && lean /content/results/lean_verify/ZarankiewiczWitnesses.lean"])
if rc == 0:
    print("\n=== ALL WITNESSES FORMALLY VERIFIED IN LEAN 4.19.0! ===", flush=True)
else:
    print(f"\n=== LEAN 4 VERIFICATION FAILED (rc={rc}) ===", flush=True)
    sys.exit(rc)
