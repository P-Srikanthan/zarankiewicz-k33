# The Zarankiewicz number $z(17,19;3,3)$ and nearby extremal matrices

Companion repository for the paper by Shreyas Narayanan, Prahalad Srikanthan, and Abhishek Sekar. [Paper (PDF)](main_arxiv.pdf) · [LaTeX source](main_arxiv.tex)

## Results

The number $z(m,n;3,3)$ is the maximum number of ones in an $m \times n$ binary matrix that contains no all-ones $3 \times 3$ submatrix. The 150-one witness attains the upper bound obtained by deleting columns and using Davies’s exact value $z(17,18;3,3)=143$. [Davies’s paper](https://hexagonmath.org/2611.01224v1)

The table gives the bounds used in the manuscript and two additional witness bounds. A single number denotes an exact value. The comparison column uses earlier benchmarks, including Saurabh’s lower bounds. [Saurabh’s paper](https://arxiv.org/abs/2608.26603)

| Size | Bounds on $z(m,n;3,3)$ | Comparison | Witness file | Lean 4 theorem |
|---|---|---|---|---|
| $17 \times 19$ | **150** | Meets the column-deletion upper bound | [150 ones](witnesses/z_17_19_3_3_e150.txt) | `w_17_19_e150_valid` |
| $13 \times 19$ | **120** | $+2$ over Saurabh’s 118 | [120 ones](witnesses/z_13_19_3_3.txt) | `w_13_19_valid` |
| $14 \times 19$ | [128, 129] | $+2$ over Saurabh’s 126 | [128 ones](witnesses/z_14_19_3_3.txt) | `w_14_19_valid` |
| $14 \times 20$ | [131, 135] | $+5$ over Saurabh’s 126 | [131 ones](witnesses/z_14_20_3_3.txt) | `w_14_20_valid` |
| $16 \times 18$ | **137** | $+1$ over Saurabh’s 136 | [137 ones](witnesses/z_16_18_3_3.txt) | `w_16_18_e137_valid` |
| $16 \times 19$ | [142, 143] | $+6$ over Saurabh’s 136 | [142 ones](witnesses/z_16_19_3_3_e142.txt) | `w_16_19_valid` |
| $19 \times 21$ | **177** | $+1$ over the row-deletion bound of 176 | [177 ones](witnesses/z_19_21_3_3.txt) | `w_19_21_e177_valid` |
| $18 \times 20$ | [162, 163] | | [162 ones](witnesses/z_18_20_3_3.txt) | |
| $20 \times 22$ | [192, 193] | | [192 ones](witnesses/z_20_22_3_3.txt) | |
| $21 \times 23$ | [207, 208] | | [207 ones](witnesses/z_21_23_3_3.txt) | |
| $16 \times 20$ | $\ge 147$ | Additional witness | [147 ones](witnesses/z_16_20_3_3.txt) | `w_16_20_valid` |
| $17 \times 20$ | $\ge 155$ | Additional witness | [155 ones](witnesses/z_17_20_3_3.txt) | `w_17_20_valid` |

Fedorenko proved the exact value 120 for $13 \times 19$. Wei proved the exact value 137 for $16 \times 18$ and the upper bound 143 for $16 \times 19$. Davies gave a second proof at $16 \times 18$, proved the exact value 177 for $19 \times 21$, and supplied the upper bounds for $18 \times 20$ and $21 \times 23$. The paper gives the row and column selections that recover the 177-one witness from Davies’s $22 \times 23$ matrix. [Fedorenko](https://doi.org/10.5281/zenodo.23637633) · [Wei](https://doi.org/10.5281/zenodo.24553293) · [Davies’s archive](https://github.com/jasondavies/zarankiewicz-numbers/tree/b33dcd207d62331adc02e1cb6ef0021094ebd40b)

## Verification

The [Python verifier](verify_zarankiewicz.py) checks row triples with bit masks and column triples with support sets. It also reports a SHA-256 checksum. Use Python 3.10 or later to check any matrix in [`witnesses/`](witnesses/).

```bash
# Python independent verification
python3 verify_zarankiewicz.py witnesses/z_17_19_3_3_e150.txt --s 3 --t 3
python3 verify_zarankiewicz.py witnesses/z_13_19_3_3.txt --s 3 --t 3
python3 verify_zarankiewicz.py witnesses/z_14_19_3_3.txt --s 3 --t 3
python3 verify_zarankiewicz.py witnesses/z_14_20_3_3.txt --s 3 --t 3
python3 verify_zarankiewicz.py witnesses/z_16_18_3_3.txt --s 3 --t 3
python3 verify_zarankiewicz.py witnesses/z_16_19_3_3_e142.txt --s 3 --t 3
python3 verify_zarankiewicz.py witnesses/z_19_21_3_3.txt --s 3 --t 3
```

The [Lean 4.19.0 file](lean_verify/ZarankiewiczWitnesses.lean) contains the named checks listed in the table and the arithmetic for the 150-one upper bound, given the published bound on column deletions. The remaining witnesses can be checked with the Python verifier.

```bash
lean lean_verify/ZarankiewiczWitnesses.lean
```

## CUDA solver

Build the [standalone CUDA solver](solver_gpu.cu) on a Tesla T4 or compatible GPU with `nvcc`. The [Colab notebook](zarankiewicz_colab_gpu.ipynb) embeds its own version of the solver.

```bash
nvcc -O3 -arch=sm_75 -std=c++17 solver_gpu.cu -o solver_gpu
./solver_gpu 17 19 150 15 out.txt --blocks 64 --threads 128 --init-weight 145 --seed 42
```
