
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<bool V4>
__global__ void gemm(const float* A, const float* B, float* C, int n) {
    __shared__ __align__(16) float As[1024], Bs[1024];

    const int t = threadIdx.x;
    const int row0 = 128 * blockIdx.y;
    const int col0 = 128 * blockIdx.x;
    const int ty = 8 * (t / 16);
    const int tx = 8 * (t % 16);
    float acc[8][8] = {};

    for (int k = 0; k < n; k += 8) {
        if constexpr (V4) {
            int ar = t / 2, ac = 4 * (t % 2);
            float4 a = *reinterpret_cast<const float4*>(
                A + (row0 + ar) * n + k + ac);
            As[(ac + 0) * 128 + ar] = a.x;
            As[(ac + 1) * 128 + ar] = a.y;
            As[(ac + 2) * 128 + ar] = a.z;
            As[(ac + 3) * 128 + ar] = a.w;

            int br = t / 32, bc = 4 * (t % 32);
            *reinterpret_cast<float4*>(Bs + br * 128 + bc) =
                *reinterpret_cast<const float4*>(
                    B + (k + br) * n + col0 + bc);
        } else {
            #pragma unroll
            for (int p = t; p < 1024; p += 256) {
                As[p] = A[(row0 + p / 8) * n + k + p % 8];
                Bs[p] = B[(k + p / 128) * n + col0 + p % 128];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a[8], b[8];
            if constexpr (V4) {
                #pragma unroll
                for (int j = 0; j < 8; j += 4) {
                    float4 av = *reinterpret_cast<const float4*>(As + i * 128 + ty + j);
                    float4 bv = *reinterpret_cast<const float4*>(Bs + i * 128 + tx + j);
                    a[j] = av.x; a[j+1] = av.y; a[j+2] = av.z; a[j+3] = av.w;
                    b[j] = bv.x; b[j+1] = bv.y; b[j+2] = bv.z; b[j+3] = bv.w;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    a[j] = As[(ty + j) * 8 + i];
                    b[j] = Bs[i * 128 + tx + j];
                }
            }

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    acc[r][c] = fmaf(a[r], b[c], acc[r][c]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float* dst = C + (row0 + ty + r) * n + col0 + tx;
        if constexpr (V4) {
            #pragma unroll
            for (int c = 0; c < 8; c += 4) {
                *reinterpret_cast<float4*>(dst + c) =
                    make_float4(acc[r][c], acc[r][c+1], acc[r][c+2], acc[r][c+3]);
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) dst[c] = acc[r][c];
        }
    }
}



__global__ void gemm_v1(const float* A, const float* B, float* C, int n) {
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    float acc = 0;
    for (int k = 0; k < n; ++k) acc = fmaf(A[y*n+k], B[k*n+x], acc);
    C[y*n+x] = acc;
}

__global__ void gemm_v2(const float* A, const float* B, float* C, int n) {
    __shared__ float As[32][32], Bs[32][32];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    float acc = 0;
    for (int k = 0; k < n; k += 32) {
        As[threadIdx.y][threadIdx.x] = A[y*n+k+threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(k+threadIdx.y)*n+x];
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 32; ++i)
            acc = fmaf(As[threadIdx.y][i], Bs[i][threadIdx.x], acc);
        __syncthreads();
    }
    C[y*n+x] = acc;
}

__global__ void gemm_v5(const float* A, const float* B, float* C, int n) {
    __shared__ __align__(16) float As[2][1024], Bs[2][1024];
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int row0 = blockIdx.y * 128, col0 = blockIdx.x * 128;
    int ty = threadIdx.y * 8, tx = threadIdx.x * 8;
    int ar = tid / 2, ac = 4 * (tid % 2);
    int br = tid / 32, bc = 4 * (tid % 32);
    float acc[8][8] = {};
    __align__(16) float af[2][8], bf[2][8];

    auto load_a = [&](int k) {
        return *reinterpret_cast<const float4*>(A + (row0+ar)*n+k+ac);
    };
    auto load_b = [&](int k) {
        return *reinterpret_cast<const float4*>(B + (k+br)*n+col0+bc);
    };
    auto store = [&](int slot, float4 a, float4 b) {
        As[slot][(ac+0)*128+ar] = a.x;
        As[slot][(ac+1)*128+ar] = a.y;
        As[slot][(ac+2)*128+ar] = a.z;
        As[slot][(ac+3)*128+ar] = a.w;
        *reinterpret_cast<float4*>(Bs[slot]+br*128+bc) = b;
    };
    auto fragment = [&](int tile, int k, int slot) {
        #pragma unroll
        for (int j = 0; j < 8; j += 4) {
            *reinterpret_cast<float4*>(af[slot]+j) =
                *reinterpret_cast<const float4*>(As[tile]+k*128+ty+j);
            *reinterpret_cast<float4*>(bf[slot]+j) =
                *reinterpret_cast<const float4*>(Bs[tile]+k*128+tx+j);
        }
    };
    auto multiply = [&](int slot) {
        #pragma unroll
        for (int r = 0; r < 8; ++r)
            #pragma unroll
            for (int c = 0; c < 8; ++c)
                acc[r][c] = fmaf(af[slot][r], bf[slot][c], acc[r][c]);
    };

    // Prime the first shared tile and register fragment.
    store(0, load_a(0), load_b(0));
    __syncthreads();
    fragment(0, 0, 0);
    int read_slot = 0;
    for (int next_k = 8; next_k <= n; next_k += 8) {
        bool has_next = next_k < n;
        float4 a, b;
        if (has_next) {
            a = load_a(next_k);
            b = load_b(next_k);
        }
        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            fragment(read_slot, k+1, (k+1)&1);
            multiply(k&1);
        }
        if (has_next) {
            // All threads passed the previous handoff before this slot is reused.
            store(read_slot^1, a, b);
            __syncthreads();
            read_slot ^= 1;
            fragment(read_slot, 0, 0);
        }
        multiply(1);
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float* dst = C + (row0+ty+r)*n+col0+tx;
        #pragma unroll
        for (int c = 0; c < 8; c += 4)
            *reinterpret_cast<float4*>(dst+c) =
                make_float4(acc[r][c], acc[r][c+1], acc[r][c+2], acc[r][c+3]);
    }
}

void launch(int version, const float* a, const float* b, float* c, int n) {
    dim3 small(n/32, n/32), large(n/128, n/128);
    switch (version) {
        case 1: gemm_v1<<<small, dim3(32,32)>>>(a,b,c,n); break;
        case 2: gemm_v2<<<small, dim3(32,32)>>>(a,b,c,n); break;
        case 3: gemm<false><<<large,256>>>(a,b,c,n); break;
        case 4: gemm<true><<<large,256>>>(a,b,c,n); break;
        case 5: gemm_v5<<<large,dim3(16,16)>>>(a,b,c,n); break;
    }
    check(cudaGetLastError());
}

void run(int n, int only) {
    size_t count = size_t(n)*n, bytes = count*sizeof(float);
    std::vector<float> a(count), b(count);
    for (size_t i = 0; i < count; ++i) {
        a[i] = (int(i%13)-6)*0.125f;
        b[i] = (int(i%17)-8)*0.125f;
    }
    float *da, *db, *dc;
    check(cudaMalloc(&da,bytes));
    check(cudaMalloc(&db,bytes));
    check(cudaMalloc(&dc,bytes));
    check(cudaMemcpy(da,a.data(),bytes,cudaMemcpyHostToDevice));
    check(cudaMemcpy(db,b.data(),bytes,cudaMemcpyHostToDevice));
    if (only) {
        launch(only,da,db,dc,n);
        check(cudaDeviceSynchronize());
    } else if (n == 128) {
        std::vector<float> out(count);
        for (int v = 1; v <= 5; ++v) {
            launch(v,da,db,dc,n);
            check(cudaMemcpy(out.data(),dc,bytes,cudaMemcpyDeviceToHost));
            for (int r = 0; r < n; ++r)
                for (int c = 0; c < n; ++c) {
                    float ref = 0;
                    for (int k = 0; k < n; ++k) ref += a[r*n+k]*b[k*n+c];
                    if (out[r*n+c] != ref) {
                        std::fprintf(stderr,"V%d check failed at (%d,%d)\n",v,r,c);
                        std::exit(1);
                    }
                }
            std::printf("V%d correctness check passed\n",v);
        }
    } else {
        cudaEvent_t start, stop;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
        std::vector<float> times[5];
        for (int j = 0; j < 3; ++j)
            for (int v = 1; v <= 5; ++v) launch(v,da,db,dc,n);
        check(cudaDeviceSynchronize());
        for (int round = 0; round < 8; ++round)
            for (int slot = 0; slot < 5; ++slot) {
                int v = round%2 == 0 ? slot+1 : 5-slot;
                check(cudaEventRecord(start));
                launch(v,da,db,dc,n);
                check(cudaEventRecord(stop));
                check(cudaEventSynchronize(stop));
                float ms;
                check(cudaEventElapsedTime(&ms,start,stop));
                times[v-1].push_back(ms);
            }
        for (int v = 1; v <= 5; ++v) {
            auto& t = times[v-1];
            std::sort(t.begin(),t.end());
            float mid = (t[3]+t[4])/2;
            std::printf("%d^3 V%d | median %.3f ms | range %.3f-%.3f ms | %.3f TFLOP/s\n",
                n,v,mid,t.front(),t.back(),2.0*n*n*n/(mid*1e9));
        }
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(stop));
    }
    check(cudaFree(da));
    check(cudaFree(db));
    check(cudaFree(dc));
}

int main(int argc, char** argv) {
    int n = argc > 1 ? std::atoi(argv[1]) : 4096;
    int version = argc > 2 ? std::atoi(argv[2]) : 0;
    if (argc > 3 || n < 128 || n > 16384 || n%128 || version < 0 || version > 5 ||
        (argc > 2 && version == 0)) {
        std::fprintf(stderr,"Usage: gemm_bench [size: multiple of 128, 128..16384] [version 1..5 for single launch]\n");
        return 1;
    }
    if (!version) {
        run(128,0);
        if (n != 128) run(n,0);
    } else run(n,version);
    return 0;
}
