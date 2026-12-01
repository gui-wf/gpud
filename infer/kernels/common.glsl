// common.glsl: shared by every kernel of spirivia-infer.
//
// Float controls (RTE rounding, denorm preserve, signed zero/inf/nan preserve, for f16 and f32) are not
// expressible in GLSL without spirv intrinsics that glslang cannot attach capabilities to, so build.rs
// injects the capabilities and execution modes into every SPIR-V module after compilation. Every
// kernel therefore runs with the same rounding no matter what the driver defaults to.
//
// Vulkan bounds division, sqrt, exp, log, sin, cos only loosely (2.5 ULP or worse) and the bound can
// move with Mesa, so the kernels never call those builtins on a value that reaches an output. They use
// the functions below, built from fma, add, mul, ldexp, frexp and roundEven, which are exact or
// correctly rounded on every conformant device.
//
// Rule in every kernel: the reduction order of a row depends only on spec constants and the row's own
// length, never on batch, slot, bucket or neighbours. No float atomics.

#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_control_flow_attributes : require

#define F_INF uintBitsToFloat(0x7f800000u)
#define F_NINF uintBitsToFloat(0xff800000u)
#define F_NAN uintBitsToFloat(0x7fc00000u)

// Activation codes, shared by every kernel with an epilogue.
const uint ACT_NONE = 0u;
const uint ACT_GELU_ERF = 1u;
const uint ACT_SILU = 2u;
const uint ACT_RELU = 3u;
const uint ACT_GELU_TANH = 4u;
const uint ACT_SIGMOID = 5u;

bool is_special(float x) { return isinf(x) || isnan(x); }

// Seeds for 1/m and 1/sqrt(m) from fma alone (no implementation-precision op): Vulkan leaves the
// rounding of 1.0 / b and inversesqrt open (2.5 ulp or worse, and Mesa can move it), and the final
// rounding of a Newton step depends on its starting point, so a hardware seed made these functions'
// bits the device's. The seeds below are exact functions of the input (frexp, ldexp and fma are exact
// or correctly rounded on every conformant device), so the results are reproducible bit for bit (emu).
// 1/m for m in [0.5, 1): 48/17 - 32/17 m (relative error <= 1/17), three Newton steps (1/17 -> 2^-31).
float rcp_mant(float m) {
    precise float r = fma(-1.8823529411764706, m, 2.8235294117647059);
    precise float e = fma(-m, r, 1.0); r = fma(r, e, r);
    e = fma(-m, r, 1.0); r = fma(r, e, r);
    e = fma(-m, r, 1.0); r = fma(r, e, r);
    return r;
}
// 1/b: the mantissa seed scaled back by 2^-e (exact for normal results), then one Newton step on b.
float rcp_acc(float b) {
    if (b == 0.0 || is_special(b)) return 1.0 / b;
    int ex;
    precise float m = frexp(abs(b), ex);
    precise float r = ldexp(rcp_mant(m), -ex);
    r = b < 0.0 ? -r : r;
    precise float e = fma(-b, r, 1.0);
    return fma(r, e, r);
}

// a/b with a remainder correction: correctly rounded except in denormal-quotient corner cases.
float div_acc(float a, float b) {
    if (b == 0.0 || is_special(b) || is_special(a)) return a / b;
    precise float r = rcp_acc(b);
    precise float q = a * r;
    precise float rem = fma(-b, q, a);
    return fma(rem, r, q);
}

// 1/sqrt(x) for positive normal or subnormal x, from frexp: x = m 2^e with e even, m in [0.25, 1);
// seed: a quadratic fitted to 1/sqrt(m) (relative error <= 0.025), three Newton steps (0.025 -> 2^-38),
// scaled by 2^(-e/2) (exact).
float rsqrt_seed(float x) {
    int ex;
    precise float m = frexp(x, ex);
    if ((ex & 1) != 0) { m = 0.5 * m; ex += 1; }
    precise float r = fma(fma(1.6384663581848145, m, -3.2851409912109375), m, 2.670743465423584);
    precise float hm = 0.5 * m;
    precise float e = fma(-hm * r, r, 0.5); r = fma(r, e, r);
    e = fma(-hm * r, r, 0.5); r = fma(r, e, r);
    e = fma(-hm * r, r, 0.5); r = fma(r, e, r);
    return ldexp(r, -(ex / 2));
}

float sqrt_acc(float x) {
    if (x <= 0.0 || is_special(x)) return x == 0.0 ? x : (x < 0.0 ? F_NAN : x);
    precise float r = rsqrt_seed(x);
    precise float h = 0.5 * r;
    precise float s = x * r;
    precise float e = fma(-s, s, x);
    return fma(e, h, s);
}

float rsqrt_acc(float x) {
    if (x <= 0.0 || is_special(x)) return x == 0.0 ? F_INF : (x < 0.0 ? F_NAN : 0.0);
    precise float r = rsqrt_seed(x);
    precise float hx = 0.5 * x;
    precise float e = fma(-hx * r, r, 0.5);
    r = fma(r, e, r);
    e = fma(-hx * r, r, 0.5);
    return fma(r, e, r);
}

// exp: Cody-Waite reduction by ln 2, Cephes expf polynomial, exact ldexp in two halves (subnormals).
float exp_acc(float x) {
    if (isnan(x)) return x;
    if (x > 88.72283935546875) return F_INF;
    if (x < -103.97283935546875) return 0.0;
    precise float n = roundEven(x * 1.44269504088896341);
    precise float r = fma(n, -0.693359375, x);
    r = fma(n, 2.12194440e-4, r);
    precise float p = 1.9875691500E-4;
    p = fma(p, r, 1.3981999507E-3);
    p = fma(p, r, 8.3334519073E-3);
    p = fma(p, r, 4.1665795894E-2);
    p = fma(p, r, 1.6666665459E-1);
    p = fma(p, r, 5.0000001201E-1);
    precise float rr = r * r;
    precise float y = fma(p, rr, r) + 1.0;
    int ni = int(n);
    int h = ni / 2;
    return ldexp(ldexp(y, h), ni - h);
}

// natural log: frexp, Cephes logf polynomial.
float log_acc(float x) {
    if (isnan(x) || x < 0.0) return F_NAN;
    if (x == 0.0) return F_NINF;
    if (isinf(x)) return x;
    int e;
    precise float m = frexp(x, e);
    if (m < 0.70710678118654752440) { e -= 1; m = m + m - 1.0; } else { m = m - 1.0; }
    precise float z = m * m;
    precise float y = 7.0376836292E-2;
    y = fma(y, m, -1.1514610310E-1);
    y = fma(y, m, 1.1676998740E-1);
    y = fma(y, m, -1.2420140846E-1);
    y = fma(y, m, 1.4249322787E-1);
    y = fma(y, m, -1.6668057665E-1);
    y = fma(y, m, 2.0000714765E-1);
    y = fma(y, m, -2.4999993993E-1);
    y = fma(y, m, 3.3333331174E-1);
    y = y * m * z;
    precise float fe = float(e);
    y = fma(fe, -2.12194440e-4, y);
    y = fma(-0.5, z, y);
    precise float r = m + y;
    return fma(fe, 0.693359375, r);
}

float tanh_acc(float x) {
    if (isnan(x)) return x;
    float z = abs(x);
    if (z > 0.625) {
        if (z > 9.1) return sign(x);
        precise float s = exp_acc(z + z);
        precise float r = 1.0 - div_acc(2.0, s + 1.0);
        return x < 0.0 ? -r : r;
    }
    if (z < 1e-30) return x;
    precise float s = x * x;
    precise float p = -5.70498872745E-3;
    p = fma(p, s, 2.06390887954E-2);
    p = fma(p, s, -5.37397155531E-2);
    p = fma(p, s, 1.33314422036E-1);
    p = fma(p, s, -3.33332819422E-1);
    return fma(p * s, x, x);
}

// erfc for x >= 1 (Cephes erfcf), exp(-x^2) evaluated as exp(-hi^2) * exp(-(x-hi)(x+hi)) for accuracy.
float erfc_big(float x) {
    if (x > 10.0) return 0.0;
    precise float hi = uintBitsToFloat(floatBitsToUint(x) & 0xfffff000u);
    precise float z = exp_acc(-hi * hi) * exp_acc(-(x - hi) * (x + hi));
    precise float q = rcp_acc(x);
    precise float y = q * q;
    precise float p;
    if (x < 2.0) {
        p = 2.326819970068386E-2;
        p = fma(p, y, -1.387039388740657E-1);
        p = fma(p, y, 3.687424674597105E-1);
        p = fma(p, y, -5.824733027278666E-1);
        p = fma(p, y, 6.210004621745983E-1);
        p = fma(p, y, -4.944515323274145E-1);
        p = fma(p, y, 3.404879937665872E-1);
        p = fma(p, y, -2.741127028184656E-1);
        p = fma(p, y, 5.638259427386472E-1);
    } else {
        p = -1.047766399936249E+1;
        p = fma(p, y, 1.297719955372516E+1);
        p = fma(p, y, -7.495518717768503E+0);
        p = fma(p, y, 2.921019019210786E+0);
        p = fma(p, y, -1.015265279202700E+0);
        p = fma(p, y, 4.218463358204948E-1);
        p = fma(p, y, -2.820767439740514E-1);
        p = fma(p, y, 5.641895067754075E-1);
    }
    return z * q * p;
}

float erf_acc(float x) {
    if (isnan(x)) return x;
    float a = abs(x);
    if (a > 1.0) {
        precise float r = 1.0 - erfc_big(a);
        return x < 0.0 ? -r : r;
    }
    precise float z = x * x;
    precise float p = 7.853861353153693E-5;
    p = fma(p, z, -8.010193625184903E-4);
    p = fma(p, z, 5.188327685732524E-3);
    p = fma(p, z, -2.685381193529856E-2);
    p = fma(p, z, 1.128358514861418E-1);
    p = fma(p, z, -3.761262582423300E-1);
    p = fma(p, z, 1.128379165726710E+0);
    return x * p;
}

// sin and cos: quadrant reduction by pi/2 in three parts (Cody-Waite), Cephes polynomials on |r| <= pi/4.
// Accurate for |x| <= 8192; callers stay well inside (phases of DFT bins and positions).
void sincos_reduce(float x, out float r, out int q) {
    precise float j = roundEven(x * 0.63661977236758134308);
    precise float t = fma(j, -1.5703125, x);
    t = fma(j, -4.837512969970703125e-4, t);
    t = fma(j, -7.54978995489188216e-8, t);
    r = t;
    q = int(j) & 3;
}
float sin_poly(float r) {
    precise float z = r * r;
    precise float p = -1.9515295891E-4;
    p = fma(p, z, 8.3321608736E-3);
    p = fma(p, z, -1.6666654611E-1);
    return fma(p * z, r, r);
}
float cos_poly(float r) {
    precise float z = r * r;
    precise float p = 2.443315711809948E-5;
    p = fma(p, z, -1.388731625493765E-3);
    p = fma(p, z, 4.166664568298827E-2);
    return fma(p * z, z, fma(-0.5, z, 1.0));
}
float sin_acc(float x) {
    if (is_special(x)) return F_NAN;
    if (x == 0.0) return x;   // keep the sign of zero (the reduction yields +0 for -0)
    float r; int q; sincos_reduce(x, r, q);
    float v = (q & 1) == 0 ? sin_poly(r) : cos_poly(r);
    return (q & 2) == 0 ? v : -v;
}
float cos_acc(float x) {
    if (is_special(x)) return F_NAN;
    float r; int q; sincos_reduce(x, r, q);
    float v = (q & 1) == 0 ? cos_poly(r) : sin_poly(r);
    return ((q + 1) & 2) == 0 ? v : -v;
}

float sigmoid_acc(float x) { return rcp_acc(1.0 + exp_acc(-x)); }

// SPIRIVIA_NOACT: the module build.rs compiles for pipelines whose ACT is 0 (ACT_NONE). ACT is a spec
// constant, so in the full module every activation (and the exp, erf, tanh and division seeds below them)
// is live SPIR-V that the driver compiles before specialization removes it; act_apply(0, x) is x in
// both modules, so the bits are the same.
#ifdef SPIRIVIA_NOACT
float act_apply(uint act, float x) { return x; }
#else
float act_apply(uint act, float x) {
    if (act == ACT_GELU_ERF) { precise float e = erf_acc(x * 0.70710678118654752440); return (0.5 * x) * (1.0 + e); }
    if (act == ACT_SILU) return div_acc(x, 1.0 + exp_acc(-x));
    if (act == ACT_RELU) return max(x, 0.0);
    if (act == ACT_GELU_TANH) {
        precise float inner = 0.79788456080286535588 * fma(0.044715 * x, x * x, x);
        return (0.5 * x) * (1.0 + tanh_acc(inner));
    }
    if (act == ACT_SIGMOID) return sigmoid_acc(x);
    return x;
}
#endif

// Epilogue shared by every GEMM-like kernel: y = act(acc*alpha + bias) + res, or act(acc*alpha + bias + res).
float epilogue(float acc, float alpha, bool has_bias, float bias, bool has_res, float res, uint act, bool res_first) {
    precise float y = acc * alpha;
    if (has_bias) y = y + bias;
    if (has_res && res_first) y = y + res;
    y = act_apply(act, y);
    if (has_res && !res_first) y = y + res;
    return y;
}

// Fixed-shape tree over a shared array of WG floats: element i gets i + s for s = WG/2 .. 1.
// The order is a function of WG only. Callers place their partials in [0, WG) and barrier before.
#define TREE_SUM(arr, tid, WG) \
    for (uint s_ = (WG) / 2u; s_ > 0u; s_ >>= 1u) { \
        if ((tid) < s_) { arr[(tid)] = arr[(tid)] + arr[(tid) + s_]; } \
        barrier(); \
    }
#define TREE_MAX(arr, tid, WG) \
    for (uint s_ = (WG) / 2u; s_ > 0u; s_ >>= 1u) { \
        if ((tid) < s_) { arr[(tid)] = max(arr[(tid)], arr[(tid) + s_]); } \
        barrier(); \
    }
