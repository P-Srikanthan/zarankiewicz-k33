// solver_gpu.cu
// High-throughput CUDA Parallel-Tempering + Simulated Annealing solver
// for K_{3,3}-free Zarankiewicz matrices z(m, n; 3, 3) with m, n <= 32.
//
// Compile on Google Colab GPU (T4: sm_75, L4: sm_89, A100: sm_80):
//   nvcc -O3 -std=c++17 solver_gpu.cu -o solver_gpu
//
// Example usage:
//   ./solver_gpu 18 20 164 120 out_18_20.txt --seed 42 --blocks 128 --threads 128
//   ./solver_gpu 24 24 241 600 out_24_24.txt --seed 7 --warm-start init.txt

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#define MAX_M 32

// Fast xorshift64* PRNG per GPU thread
struct RNG {
    uint64_t s;
    __device__ __forceinline__ RNG(uint64_t seed) {
        s = seed ? seed : 0x9e3779b97f4a7c15ULL;
        next();
        next();
    }
    __device__ __forceinline__ uint64_t next() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    __device__ __forceinline__ uint32_t next_u32(uint32_t bound) {
        return (uint32_t)(next() % bound);
    }
    __device__ __forceinline__ float next_f32() {
        return (float)(next() >> 40) * (1.0f / 16777216.0f);
    }
};

// Compute full objective V(A) = sum_{i<j<k} C(|R_i & R_j & R_k|, 3)
__host__ __device__ int compute_violations(const uint32_t* R, int m) {
    int total = 0;
    for (int i = 0; i < m - 2; ++i) {
        uint32_t ri = R[i];
        for (int j = i + 1; j < m - 1; ++j) {
            uint32_t rij = ri & R[j];
            if (!rij) continue;
            for (int k = j + 1; k < m; ++k) {
                uint32_t rijk = rij & R[k];
#ifdef __CUDA_ARCH__
                int c = __popc(rijk);
#else
                int c = __builtin_popcount(rijk);
#endif
                if (c >= 3) {
                    total += (c * (c - 1) * (c - 2)) / 6;
                }
            }
        }
    }
    return total;
}

// Delta in V(A) when REMOVING bit c from row r (assumes bit c is currently 1 in R[r])
__device__ __forceinline__ int delta_remove(const uint32_t* R, int m, int r, int c) {
    uint32_t bit = 1u << c;
    int idx[MAX_M];
    int cnt = 0;
    for (int i = 0; i < m; ++i) {
        if (i != r && (R[i] & bit)) {
            idx[cnt++] = i;
        }
    }
    uint32_t rr = R[r];
    int delta = 0;
    for (int a = 0; a < cnt - 1; ++a) {
        uint32_t base = rr & R[idx[a]];
        if (__popc(base) < 3) continue;
        for (int b = a + 1; b < cnt; ++b) {
            int u = __popc(base & R[idx[b]]);
            if (u >= 3) {
                delta -= ((u - 1) * (u - 2)) >> 1;
            }
        }
    }
    return delta;
}

// Delta in V(A) when ADDING bit c to row r (assumes bit c is currently 0 in R[r])
__device__ __forceinline__ int delta_add(const uint32_t* R, int m, int r, int c) {
    uint32_t bit = 1u << c;
    int idx[MAX_M];
    int cnt = 0;
    for (int i = 0; i < m; ++i) {
        if (i != r && (R[i] & bit)) {
            idx[cnt++] = i;
        }
    }
    uint32_t rr = R[r];
    int delta = 0;
    for (int a = 0; a < cnt - 1; ++a) {
        uint32_t base = rr & R[idx[a]];
        if (__popc(base) < 2) continue;
        for (int b = a + 1; b < cnt; ++b) {
            int u = __popc(base & R[idx[b]]);
            if (u >= 2) {
                delta += (u * (u - 1)) >> 1;
            }
        }
    }
    return delta;
}

// Pick the k-th set bit in a 32-bit mask
__device__ __forceinline__ int nth_set_bit(uint32_t mask, int k) {
    while (k > 0) {
        mask &= (mask - 1);
        --k;
    }
    return __ffs(mask) - 1;
}

// Pick a random 1-entry that participates in a forbidden K_{3,3} submatrix.
// Returns true if found, writing (r_out, c_out).
__device__ __forceinline__ bool pick_violating_entry(
    const uint32_t* R, int m, RNG& rng, int& r_out, int& c_out
) {
    int start_i = rng.next_u32(m);
    for (int di = 0; di < m; ++di) {
        int i = (start_i + di) % m;
        uint32_t ri = R[i];
        int start_j = rng.next_u32(m);
        for (int dj = 0; dj < m; ++dj) {
            int j = (start_j + dj) % m;
            if (j <= i) continue;
            uint32_t rij = ri & R[j];
            if (__popc(rij) < 3) continue;
            for (int k = j + 1; k < m; ++k) {
                uint32_t rijk = rij & R[k];
                int cnt = __popc(rijk);
                if (cnt >= 3) {
                    int which = rng.next_u32(3);
                    r_out = (which == 0) ? i : (which == 1 ? j : k);
                    c_out = nth_set_bit(rijk, rng.next_u32(cnt));
                    return true;
                }
            }
        }
    }
    return false;
}

struct ReplicaState {
    uint32_t R[MAX_M];
    int weight;
    int viol;
    uint64_t rng_state;
};

__global__ void init_replicas_kernel(
    ReplicaState* states,
    int num_replicas,
    int m,
    int n,
    int init_weight,
    const uint32_t* warm_R,
    int has_warm,
    uint64_t base_seed
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_replicas) return;

    RNG rng(base_seed ^ (uint64_t)(tid + 1) * 0x9e3779b97f4a7c15ULL);
    uint32_t R[MAX_M];
    uint32_t col_mask = (n == 32) ? 0xFFFFFFFFu : ((1u << n) - 1u);

    int w = 0;
    if (has_warm && (tid % 2 == 0)) {
        for (int i = 0; i < m; ++i) {
            R[i] = warm_R[i] & col_mask;
            w += __popc(R[i]);
        }
        // Perturb slightly so replicas diverge
        int kicks = 1 + (tid % 6);
        for (int k = 0; k < kicks && w > 0; ++k) {
            int r1 = rng.next_u32(m);
            if (!R[r1]) continue;
            int c1 = nth_set_bit(R[r1], rng.next_u32(__popc(R[r1])));
            R[r1] ^= (1u << c1);
            int r2 = rng.next_u32(m);
            uint32_t free_mask = (~R[r2]) & col_mask;
            if (!free_mask) { R[r1] ^= (1u << c1); continue; }
            int c2 = nth_set_bit(free_mask, rng.next_u32(__popc(free_mask)));
            R[r2] ^= (1u << c2);
        }
    } else {
        // Balanced random initialization: distribute init_weight evenly across rows
        for (int i = 0; i < m; ++i) R[i] = 0u;
        int base_rw = init_weight / m;
        int rem_rw = init_weight % m;
        for (int i = 0; i < m; ++i) {
            int rw = base_rw + (i < rem_rw ? 1 : 0);
            for (int k = 0; k < rw; ++k) {
                uint32_t free_mask = (~R[i]) & col_mask;
                if (!free_mask) break;
                int c = nth_set_bit(free_mask, rng.next_u32(__popc(free_mask)));
                R[i] |= (1u << c);
                ++w;
            }
        }
    }

    // Top up to init_weight randomly (roughly balanced across rows)
    while (w < init_weight) {
        int r = rng.next_u32(m);
        uint32_t free_mask = (~R[r]) & col_mask;
        if (!free_mask) continue;
        int c = nth_set_bit(free_mask, rng.next_u32(__popc(free_mask)));
        R[r] |= (1u << c);
        ++w;
    }
    while (w > init_weight) {
        int r = rng.next_u32(m);
        if (!R[r]) continue;
        int c = nth_set_bit(R[r], rng.next_u32(__popc(R[r])));
        R[r] ^= (1u << c);
        --w;
    }

    for (int i = 0; i < m; ++i) states[tid].R[i] = R[i];
    states[tid].weight = w;
    states[tid].viol = compute_violations(R, m);
    states[tid].rng_state = rng.s;
}

__global__ void anneal_step_kernel(
    ReplicaState* states,
    int num_replicas,
    int m,
    int n,
    int target_weight,
    int steps_per_launch,
    float t_min,
    float t_max,
    int* found_flag,
    int* best_weight_global,
    uint32_t* best_R_global
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_replicas) return;

    // Geometric temperature ladder across threads in each block
    int lane = threadIdx.x;
    int ladder_size = blockDim.x;
    float frac = (ladder_size > 1) ? ((float)lane / (float)(ladder_size - 1)) : 0.0f;
    float temp = t_min * powf(t_max / t_min, frac);
    float inv_temp = 1.0f / temp;

    uint32_t R[MAX_M];
    for (int i = 0; i < m; ++i) R[i] = states[tid].R[i];
    int w = states[tid].weight;
    int viol = states[tid].viol;
    RNG rng(states[tid].rng_state);
    uint32_t col_mask = (n == 32) ? 0xFFFFFFFFu : ((1u << n) - 1u);

    for (int step = 0; step < steps_per_launch; ++step) {
        // If admissible (viol == 0), record and greedily try to add a 1
        if (viol == 0) {
            int prev = atomicMax(best_weight_global, w);
            if (w > prev) {
                // Save best matrix (host will re-verify)
                for (int i = 0; i < m; ++i) best_R_global[i] = R[i];
                if (w >= target_weight) {
                    atomicExch(found_flag, 1);
                    break;
                }
            }
            if (w < target_weight) {
                // Try a few random 0-entries to find a 0-violation addition; otherwise pick lowest-delta
                int best_r = -1, best_c = -1, best_d = 1000000;
                for (int tries = 0; tries < 24; ++tries) {
                    int r = rng.next_u32(m);
                    uint32_t fm = (~R[r]) & col_mask;
                    if (!fm) continue;
                    int c = nth_set_bit(fm, rng.next_u32(__popc(fm)));
                    int d = delta_add(R, m, r, c);
                    if (d < best_d) {
                        best_d = d;
                        best_r = r;
                        best_c = c;
                        if (d == 0) break;
                    }
                }
                if (best_r >= 0) {
                    R[best_r] |= (1u << best_c);
                    w += 1;
                    viol += best_d;
                    continue;
                }
            }
        }

        // Propose a fixed-weight swap: remove (r1, c1), add (r2, c2)
        // 90% of the time, target an entry directly inside a forbidden K_{3,3} submatrix!
        int r1 = -1, c1 = -1, d1 = 0;
        if (viol > 0 && rng.next_f32() < 0.90f && pick_violating_entry(R, m, rng, r1, c1)) {
            d1 = delta_remove(R, m, r1, c1);
        } else {
            int rt = rng.next_u32(m);
            if (R[rt]) {
                r1 = rt;
                c1 = nth_set_bit(R[rt], rng.next_u32(__popc(R[rt])));
                d1 = delta_remove(R, m, r1, c1);
            }
        }
        if (r1 < 0) continue;

        // Temporarily remove (r1, c1)
        R[r1] ^= (1u << c1);

        // Pick (r2, c2) != (r1, c1) among 0-entries (best of 8 samples for high move quality)
        int r2 = -1, c2 = -1, d2 = 1000000;
        for (int tries = 0; tries < 8; ++tries) {
            int rt = rng.next_u32(m);
            uint32_t fm = (~R[rt]) & col_mask;
            if (rt == r1) fm &= ~(1u << c1);
            if (!fm) continue;
            int ct = nth_set_bit(fm, rng.next_u32(__popc(fm)));
            int dt = delta_add(R, m, rt, ct);
            if (dt < d2) {
                r2 = rt; c2 = ct; d2 = dt;
                if (dt == 0) break;
            }
        }
        if (r2 < 0) {
            R[r1] ^= (1u << c1);
            continue;
        }

        int delta = d1 + d2;
        bool accept = (delta <= 0);
        if (!accept) {
            float p = expf(-(float)delta * inv_temp);
            if (rng.next_f32() < p) accept = true;
        }

        if (accept) {
            R[r2] |= (1u << c2);
            viol += delta;
        } else {
            R[r1] ^= (1u << c1);
        }
    }

    for (int i = 0; i < m; ++i) states[tid].R[i] = R[i];
    states[tid].weight = w;
    states[tid].viol = viol;
    states[tid].rng_state = rng.s;
}

// Parallel tempering replica exchange between adjacent temperatures in each block
__global__ void replica_exchange_kernel(
    ReplicaState* states,
    int num_replicas,
    int m,
    float t_min,
    float t_max,
    int parity
) {
    int block_start = blockIdx.x * blockDim.x;
    int lane = threadIdx.x;
    int ladder_size = blockDim.x;
    if ((lane & 1) != parity) return;
    if (lane + 1 >= ladder_size) return;
    int i = block_start + lane;
    int j = i + 1;
    if (j >= num_replicas) return;

    // Only swap replicas working at the same weight
    if (states[i].weight != states[j].weight) return;

    float frac_i = (float)lane / (float)(ladder_size - 1);
    float frac_j = (float)(lane + 1) / (float)(ladder_size - 1);
    float ti = t_min * powf(t_max / t_min, frac_i);
    float tj = t_min * powf(t_max / t_min, frac_j);

    int vi = states[i].viol;
    int vj = states[j].viol;
    float log_acc = ((1.0f / ti) - (1.0f / tj)) * (float)(vi - vj);

    RNG rng(states[i].rng_state);
    bool do_swap = (log_acc >= 0.0f) || (rng.next_f32() < expf(log_acc));
    states[i].rng_state = rng.s;

    if (do_swap) {
        for (int r = 0; r < m; ++r) {
            uint32_t tmp = states[i].R[r];
            states[i].R[r] = states[j].R[r];
            states[j].R[r] = tmp;
        }
        states[i].viol = vj;
        states[j].viol = vi;
    }
}

static bool load_warm_start(const std::string& path, int m, int n, uint32_t* out_R) {
    std::ifstream in(path);
    if (!in) return false;
    memset(out_R, 0, sizeof(uint32_t) * MAX_M);
    std::string line;
    int r = 0;
    while (std::getline(in, line) && r < m) {
        std::string s;
        for (char ch : line) {
            if (ch == '0' || ch == '1') s.push_back(ch);
            else if (ch == '#') break;
        }
        if (s.empty()) continue;
        uint32_t mask = 0;
        int lim = std::min((int)s.size(), n);
        for (int c = 0; c < lim; ++c) {
            if (s[c] == '1') mask |= (1u << (n - 1 - c));
        }
        out_R[r++] = mask;
    }
    return r > 0;
}

static void save_matrix(const std::string& path, const uint32_t* R, int m, int n, int weight) {
    std::ofstream out(path);
    out << "# m=" << m << " n=" << n << " s=3 t=3 weight=" << weight << "\n";
    for (int i = 0; i < m; ++i) {
        for (int c = n - 1; c >= 0; --c) {
            out << ((R[i] >> c) & 1u ? '1' : '0');
        }
        out << "\n";
    }
}

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr,
            "Usage: %s <m> <n> <target_weight> <seconds> <out_file> "
            "[--seed S] [--blocks B] [--threads T] [--init-weight W] [--warm-start FILE]\n",
            argv[0]);
        return 1;
    }

    int m = atoi(argv[1]);
    int n = atoi(argv[2]);
    int target_weight = atoi(argv[3]);
    double budget_sec = atof(argv[4]);
    std::string out_file = argv[5];

    if (m < 3 || n < 3 || m > 32 || n > 32) {
        fprintf(stderr, "Error: m and n must be in [3, 32]\n");
        return 1;
    }

    uint64_t seed = 42;
    int blocks = 64;
    int threads = 128;
    int init_weight = target_weight - 4;
    std::string warm_path;

    for (int i = 6; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (a == "--blocks" && i + 1 < argc) blocks = atoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
        else if (a == "--init-weight" && i + 1 < argc) init_weight = atoi(argv[++i]);
        else if (a == "--warm-start" && i + 1 < argc) warm_path = argv[++i];
    }

    int num_replicas = blocks * threads;
    printf("Zarankiewicz CUDA Solver: %dx%d, target=%d, init=%d, budget=%.1fs, replicas=%d (%dx%d), seed=%llu\n",
           m, n, target_weight, init_weight, budget_sec, num_replicas, blocks, threads,
           (unsigned long long)seed);

    uint32_t h_warm[MAX_M];
    int has_warm = 0;
    if (!warm_path.empty()) {
        has_warm = load_warm_start(warm_path, m, n, h_warm) ? 1 : 0;
        printf("Warm start %s: %s\n", warm_path.c_str(), has_warm ? "loaded" : "FAILED");
    }

    ReplicaState* d_states = nullptr;
    uint32_t* d_warm = nullptr;
    uint32_t* d_best_R = nullptr;
    int* d_found = nullptr;
    int* d_best_w = nullptr;

    cudaMalloc(&d_states, sizeof(ReplicaState) * num_replicas);
    cudaMalloc(&d_warm, sizeof(uint32_t) * MAX_M);
    cudaMalloc(&d_best_R, sizeof(uint32_t) * MAX_M);
    cudaMalloc(&d_found, sizeof(int));
    cudaMalloc(&d_best_w, sizeof(int));

    cudaMemcpy(d_warm, h_warm, sizeof(uint32_t) * MAX_M, cudaMemcpyHostToDevice);
    int zero = 0;
    cudaMemcpy(d_found, &zero, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_best_w, &zero, sizeof(int), cudaMemcpyHostToDevice);

    init_replicas_kernel<<<blocks, threads>>>(
        d_states, num_replicas, m, n, init_weight, d_warm, has_warm, seed);
    cudaDeviceSynchronize();

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    int last_saved_w = 0;
    int iter = 0;
    const int steps_per_launch = 2500;
    const float t_min = 0.05f;
    const float t_max = 1.40f;

    while (true) {
        anneal_step_kernel<<<blocks, threads>>>(
            d_states, num_replicas, m, n, target_weight,
            steps_per_launch, t_min, t_max,
            d_found, d_best_w, d_best_R);

        replica_exchange_kernel<<<blocks, threads>>>(
            d_states, num_replicas, m, t_min, t_max, iter & 1);
        cudaDeviceSynchronize();
        ++iter;

        // Every 25 iterations (~20s), re-initialize half the blocks from scratch/warm-start
        // to escape deep local minima without losing progress in the other half.
        if (iter % 25 == 0) {
            int half_blocks = blocks / 2;
            if (half_blocks > 0) {
                init_replicas_kernel<<<half_blocks, threads>>>(
                    d_states + (size_t)half_blocks * threads,
                    half_blocks * threads, m, n, init_weight, d_warm, has_warm,
                    seed + (uint64_t)iter * 1000003ULL);
                cudaDeviceSynchronize();
            }
        }

        int h_best_w = 0, h_found = 0;
        cudaMemcpy(&h_best_w, d_best_w, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_found, d_found, sizeof(int), cudaMemcpyDeviceToHost);

        clock_gettime(CLOCK_MONOTONIC, &t1);
        double elapsed = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);

        if (h_best_w > last_saved_w) {
            uint32_t h_best_R[MAX_M];
            cudaMemcpy(h_best_R, d_best_R, sizeof(uint32_t) * MAX_M, cudaMemcpyDeviceToHost);
            // Independent host verification before saving!
            int check_v = compute_violations(h_best_R, m);
            int check_w = 0;
            for (int i = 0; i < m; ++i) check_w += __builtin_popcount(h_best_R[i]);
            if (check_v != 0 || check_w < h_best_w) {
                // Race-free fallback: scan device states on host for the best viol==0 state
                std::vector<ReplicaState> h_states(num_replicas);
                cudaMemcpy(h_states.data(), d_states, sizeof(ReplicaState) * num_replicas, cudaMemcpyDeviceToHost);
                for (int idx = 0; idx < num_replicas; ++idx) {
                    if (h_states[idx].viol == 0 && h_states[idx].weight > last_saved_w) {
                        int cv = compute_violations(h_states[idx].R, m);
                        int cw = 0;
                        for (int i = 0; i < m; ++i) cw += __builtin_popcount(h_states[idx].R[i]);
                        if (cv == 0 && cw > check_w) {
                            check_v = 0;
                            check_w = cw;
                            memcpy(h_best_R, h_states[idx].R, sizeof(uint32_t) * MAX_M);
                        }
                    }
                }
            }
            if (check_v == 0 && check_w > last_saved_w) {
                last_saved_w = check_w;
                save_matrix(out_file, h_best_R, m, n, check_w);
                printf("[%.2fs] NEW VERIFIED WITNESS: %dx%d weight=%d (saved to %s)\n",
                       elapsed, m, n, check_w, out_file.c_str());
                fflush(stdout);
            }
        }

        if (h_found && last_saved_w >= target_weight) {
            printf("[%.2fs] TARGET %d REACHED!\n", elapsed, target_weight);
            break;
        }
        if (elapsed >= budget_sec) {
            printf("[%.2fs] Budget finished. Best verified weight=%d (iterations=%d)\n",
                   elapsed, last_saved_w, iter);
            break;
        }
    }

    cudaFree(d_states);
    cudaFree(d_warm);
    cudaFree(d_best_R);
    cudaFree(d_found);
    cudaFree(d_best_w);
    return 0;
}
