// One conversion of four lanes per word. The caller supplies FP32 values
// followed by the raw 32-bit draws and receives packed E2M1 then E4M3.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

__global__ void convert(const float4* x, const unsigned* draws, int count,
                        unsigned short* e2, unsigned* e4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float4 v = x[i];
    // PTX lists the most significant lane first. Pack x into the low bits.
    unsigned short nibbles;
    asm("{ .reg .b8 lo, hi;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 lo, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 hi, %4, %3;\n"
        "  mov.b16 %0, {lo, hi}; }"
        : "=h"(nibbles) : "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
    e2[i] = nibbles;
    unsigned bytes;
    asm("cvt.rs.satfinite.e4m3x4.f32 %0, {%4, %3, %2, %1}, %5;"
        : "=r"(bytes)
        : "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(draws[i]));
    e4[i] = bytes;
}

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

int main() {
    int count;
    if (std::fread(&count, sizeof(count), 1, stdin) != 1 || count <= 0) return 2;
    size_t n = count;
    float4* x;
    unsigned* draws;
    unsigned short* e2;
    unsigned* e4;
    check(cudaMallocManaged(&x, n * sizeof(*x)));
    check(cudaMallocManaged(&draws, n * sizeof(*draws)));
    check(cudaMallocManaged(&e2, n * sizeof(*e2)));
    check(cudaMallocManaged(&e4, n * sizeof(*e4)));
    if (std::fread(x, sizeof(*x), n, stdin) != n ||
        std::fread(draws, sizeof(*draws), n, stdin) != n) return 2;
    convert<<<(n + 255) / 256, 256>>>(x, draws, count, e2, e4);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    if (std::fwrite(e2, sizeof(*e2), n, stdout) != n ||
        std::fwrite(e4, sizeof(*e4), n, stdout) != n) return 2;
    check(cudaFree(x));
    check(cudaFree(draws));
    check(cudaFree(e2));
    check(cudaFree(e4));
}
