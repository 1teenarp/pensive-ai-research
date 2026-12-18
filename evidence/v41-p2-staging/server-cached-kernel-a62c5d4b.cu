
#include <deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm120_fp8_fp4_gemm_1d1d_impl<
        0, 2304, 5120,
        128, 32,
        384,
        128, 128, 128,
        128, 128,
        128,
        2,
        128, 256,
        110,
        GemmType::MGroupedContiguous, false,
        cutlass::bfloat16_t,
        epilogue::operators::Identity,
        false,
        true,
        false,
        true,
        false,
        128,
        1
    >);
};
