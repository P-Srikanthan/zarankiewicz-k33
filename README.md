# Zarankiewicz Numbers $z(m, n; 3, 3)$ - Exact Value, Improved Bounds, CUDA GPU Solver & Lean 4.19.0 Proofs

Companion repository for **"The Zarankiewicz number $z(17, 19; 3, 3)$ and improved bounds on nearby cases"**  
by Shreyas Narayanan, Prahalad Srikanthan, and Abhishek Sekar.

## Key Results (All Verified in Python + Lean 4.19.0)

| Case $(m, n)$ | Verified Bound | Comparison | Witness File | Lean 4 Theorem |
|---|---|---|---|---|
| $(17, 19)$ | **$z(17, 19; 3, 3) = 150$** (exact) | Matches Davies (2026) UB | `witnesses/z_17_19_3_3_e150.txt` | `w_17_19_e150_valid` |
| $(13, 19)$ | **$z(13, 19; 3, 3) \ge 120$** | **$+2$** over Saurabh (2026) ($118$) | `witnesses/z_13_19_3_3.txt` | `w_13_19_valid` |
| $(14, 19)$ | **$z(14, 19; 3, 3) \ge 128$** | **$+2$** over Saurabh (2026) ($126$) | `witnesses/z_14_19_3_3.txt` | `w_14_19_valid` |
| $(14, 20)$ | **$z(14, 20; 3, 3) \ge 131$** | **$+5$** over Saurabh (2026) ($126$) | `witnesses/z_14_20_3_3.txt` | `w_14_20_valid` |
| $(16, 18)$ | **$137 \le z(16, 18; 3, 3) \le 139$** | **$+1$** over Saurabh (2026) ($136$) | `witnesses/z_16_18_3_3.txt` | `w_16_18_e137_valid` |
| $(16, 19)$ | **$z(16, 19; 3, 3) \ge 142$** | **$+6$** over Saurabh (2026) ($136$) | `witnesses/z_16_19_3_3_e142.txt` | `w_16_19_valid` |
| $(19, 21)$ | **$177 \le z(19, 21; 3, 3) \le 179$** | **$+1$** over Davies row-deletion LB ($176$) | `witnesses/z_19_21_3_3.txt` | `w_19_21_e177_valid` |
| $(16, 20), (17, 20)$ | $\ge 147$, $\ge 155$ | Verified GPU witnesses | `witnesses/z_16_20_3_3.txt`, `z_17_20_3_3.txt` | `w_16_20_valid`, `w_17_20_valid` |
| $(18, 20), (20, 22), (21, 23)$ | $162 \le z \le 164$, $192 \le z \le 193$, $207 \le z \le 210$ | Off-by-two diagonal bounds | `witnesses/z_18_20_3_3.txt`, `z_20_22_3_3.txt`, `z_21_23_3_3.txt` | - |

## Repository Structure

- `main_arxiv.tex` - arXiv-ready LaTeX manuscript
- `lean_verify/ZarankiewiczWitnesses.lean` - Lean 4.19.0 formal proofs for all featured witnesses and column-deletion arithmetic
- `solver_gpu.cu` - CUDA C++ parallel-tempering bitmask solver (16,384 concurrent GPU replicas)
- `verify_zarankiewicz.py` - Independent two-path verifier (row bitmasks + column support sets + SHA-256)
- `zarankiewicz_colab_gpu.ipynb` - Google Colab GPU notebook
- `witnesses/` - Verified $0/1$ witness matrices

## Quick Verification

```bash
# Python independent verification
python3 verify_zarankiewicz.py witnesses/z_17_19_3_3_e150.txt --s 3 --t 3
python3 verify_zarankiewicz.py witnesses/z_13_19_3_3.txt --s 3 --t 3
python3 verify_zarankiewicz.py witnesses/z_14_19_3_3.txt --s 3 --t 3
python3 verify_zarankiewicz.py witnesses/z_14_20_3_3.txt --s 3 --t 3
python3 verify_zarankiewicz.py witnesses/z_16_18_3_3.txt --s 3 --t 3
python3 verify_zarankiewicz.py witnesses/z_16_19_3_3_e142.txt --s 3 --t 3
python3 verify_zarankiewicz.py witnesses/z_19_21_3_3.txt --s 3 --t 3

# Lean 4.19.0 formal verification
lean lean_verify/ZarankiewiczWitnesses.lean
```

## Building & Running the CUDA Solver (Google Colab GPU / Linux with `nvcc`)

```bash
nvcc -O3 -arch=sm_75 -std=c++17 solver_gpu.cu -o solver_gpu
./solver_gpu 17 19 150 15 out.txt --blocks 64 --threads 128 --init-weight 145 --seed 42
```
