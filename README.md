# CUDA GEMM Optimization

A hands-on FP32 GEMM study on Tesla T4, from naive global loads to two-level double buffering. Computes row-major C = A × B.

## Implementations

| Variant | Block (x × y) | Output tile | Optimization |
|---|---|---|---|
| V1 | 32 × 32 | 32 × 32 | One result per thread |
| V2 | 32 × 32 | 32 × 32 | Shared memory, BK=32 |
| V3 | 256 × 1 | 128 × 128 | 8 × 8 thread tile, BK=8 |
| V4 | 256 × 1 | 128 × 128 | float4 and transposed A tile |
| V5 | 16 × 16 | 128 × 128 | Shared-memory and register double buffering |

## Build and run

Requires a CUDA-capable GPU and nvcc with C++17 support. For Tesla T4:

~~~sh
nvcc -std=c++17 -O3 -lineinfo -arch=sm_75 gemm_bench.cu -o gemm_bench
./gemm_bench 4096
~~~

All variants are checked against an exact CPU reference at 128 × 128. Eight timed launches per variant alternate forward and reverse version order after warm-up. Sizes must be multiples of 128. Change the architecture flag for a different GPU.

Profile one launch, e.g. V5 at 8192:

~~~sh
ncu --section SchedulerStats --section WarpStateStats --section InstructionStats --section LaunchStats ./gemm_bench 8192 5
cuobjdump --dump-sass gemm_bench
~~~

This consolidated source is a study implementation assembled from the session's experiments; it has not yet been compiled or run as a single file. The historical measurements below are from the separate Colab programs and may differ on rerun.

## Historical Tesla T4 results

4096³, medians from separate benchmark runs:

| Variant | Duration (ms) | TFLOP/s |
|---|---:|---:|
| V1 | 211.840 | 0.649 |
| V2 | 138.234 | 0.994 |
| V3 | 39.140 | 3.511 |
| V4 | 32.706 | 4.202 |
| V5 | 31.325 | 4.387 |

V2 to V3: shared load instructions decreased from 2,684,354,560 to 134,217,728 (95%). V3/V4 interleaved 4096³ profiling showed global load requests falling from 33,554,432 to 8,388,608 and stores from 524,288 to 131,072. Both had 671,088,640 shared load wavefronts and 268,435,456 shared load bank conflicts. SASS inspection showed 128-bit shared loads in both builds.

V4/V5 interleaved 8192³ comparison:

| Metric | V4 | V5 |
|---|---:|---:|
| Median duration (ms) | 272.006 | 259.720 |
| Registers/thread | 128 | 128 |
| Static shared memory/block (KiB) | 8 | 16 |
| Executed instructions | 18,995,183,616 | 19,029,295,104 |
| MIO throttle cycles/issued instruction (approx.) | 3.8 | 4.9 |
| Warp cycles/issued instruction | 10.92 | 10.82 |

V5 reduced median duration by 4.52%. It prefetches a subsequent K tile into temporary registers, computes the current tile, publishes the next tile into an alternate shared slot, then switches slots. Two register fragment slots alternate as well. The first tile is primed before the loop; the final fragment is accumulated before exiting. These aggregate counters do not isolate the precise latency reduction attributable to prefetch.

The FlashAttention-3 paper, Algorithm 1, uses a related producer/consumer circular shared-memory buffer for K/V tiles.

## Learning references

- Course examples: https://gitee.com/hellofss/cuda_code
- FlashAttention-3: https://arxiv.org/abs/2407.08608
