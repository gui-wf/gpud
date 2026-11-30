// store_f16.glsl: the f32 -> f16 conversion of the Exact kernels (gemm_fma, gemv_rows), done in
// integer arithmetic so it is round-to-nearest-even by construction.
//
// Why not float16_t(y): RADV's compiler (ACO) folds an `fadd` whose only use is the f16 conversion into
// one v_fma_mixlo_f16, a single rounding of the exact sum to f16, even when both are marked exact
// (MEASURED, Mesa RADV on the 860M, gemm_fma's bias add: RADV_DEBUG=shaders shows
// `v_fma_mixlo_f16 1.0, y, bias`). SPIR-V asks for two roundings (the f32 add, then the conversion), and
// the two differ exactly when the f32 sum lands on an f16 tie that the exact sum is not on: t0_emu
// caught 1 f16 ulp at such an element (f32 0x3fdbd000 = 1.7172852, the exact sum one half f32 ulp
// above it; RTE gives 0x3ede, the fused store 0x3edf). Reading the f32 bits as an integer leaves no
// float op for the compiler to fold the conversion into.
//
// The result is returned as an f16 value through unpackHalf2x16 (an exact widening) and float16_t()
// of an f16-representable value (exact in every rounding and denorm mode that keeps f16 subnormals).

uint f32_to_f16_bits_rte(float x) {
    uint u = floatBitsToUint(x);
    uint s = (u >> 16) & 0x8000u;
    uint a = u & 0x7fffffffu;
    if (a >= 0x7f800000u) return s | (a > 0x7f800000u ? 0x7e00u : 0x7c00u); // NaN (quiet), Inf
    if (a >= 0x477ff000u) return s | 0x7c00u;                               // >= 65520 rounds to Inf
    if (a >= 0x38800000u) {                                                 // normal f16 (>= 2^-14)
        uint r = a - 0x38000000u;                                           // rebias 127 -> 15
        return s | ((r + 0xfffu + ((r >> 13) & 1u)) >> 13);                  // RTE on the 13 dropped bits
    }
    // f16 subnormal or zero: the value is m * 2^(e - 150); in units of 2^-24 that is m >> (126 - e)
    uint e = a >> 23;
    if (e < 102u) return s;                                                 // below 2^-25: rounds to 0
    uint m = (a & 0x7fffffu) | 0x800000u;
    uint sh = 126u - e;                                                     // 14 ..= 24
    uint q = m >> sh;
    uint rem = m & ((1u << sh) - 1u);
    uint half_ = 1u << (sh - 1u);
    if (rem > half_ || (rem == half_ && (q & 1u) == 1u)) q += 1u;
    return s | q;
}

float16_t store_f16(float x) { return float16_t(unpackHalf2x16(f32_to_f16_bits_rte(x)).x); }
