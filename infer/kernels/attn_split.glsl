// Shared by K5c and K5d: one workgroup per (row, head). Keys are cut into chunks of CH from index 0;
// thread t computes chunk t's (max, sum, out[D]) in key order, then thread d combines dimension d over
// chunks in order 0..n-1. Chunk boundaries depend only on the key index, so a row's bits depend on its
// own key count and nothing else. The including kernel defines KEY_BASE(j) and VAL_BASE(j), and the
// loads LDQ, LDK, LDV (f32 values of q, k and v elements).
shared float s_m[MAXCH];
shared float s_l[MAXCH];
shared float s_o[MAXCH * D];

void split_attend(uint qbase, uint nkeys, float scale, uint obase, bool out_f32) {
    const uint tid = gl_LocalInvocationID.x;
    const uint WG = gl_WorkGroupSize.x;
    const uint nch = (nkeys + CH - 1u) / CH;
    for (uint c = tid; c < nch; c += WG) {
        float qv[D];
        float ov[D];
        [[unroll]] for (uint d = 0u; d < D; ++d) { qv[d] = LDQ(qbase + d); ov[d] = 0.0; }
        float m = F_NINF;
        float l = 0.0;
        const uint j1 = min(nkeys, (c + 1u) * CH);
        for (uint j = c * CH; j < j1; ++j) {
            const uint kb = KEY_BASE(j);
            precise float s = 0.0;
            [[unroll]] for (uint d = 0u; d < D; ++d) s = fma(qv[d], LDK(kb + d), s);
            s = s * scale;
            const uint vb = VAL_BASE(j);
            if (s > m) {
                precise float corr = exp_acc(m - s);
                l = fma(l, corr, 1.0);
                [[unroll]] for (uint d = 0u; d < D; ++d) ov[d] = fma(ov[d], corr, LDV(vb + d));
                m = s;
            } else {
                precise float e = exp_acc(s - m);
                l = l + e;
                [[unroll]] for (uint d = 0u; d < D; ++d) ov[d] = fma(e, LDV(vb + d), ov[d]);
            }
        }
        s_m[c] = m;
        s_l[c] = l;
        [[unroll]] for (uint d = 0u; d < D; ++d) s_o[c * D + d] = ov[d];
    }
    barrier();
    float M = F_NINF;
    for (uint c = 0u; c < nch; ++c) M = max(M, s_m[c]);
    precise float L = 0.0;
    for (uint c = 0u; c < nch; ++c) L = fma(s_l[c], exp_acc(s_m[c] - M), L);
    for (uint d = tid; d < D; d += WG) {
        precise float o = 0.0;
        for (uint c = 0u; c < nch; ++c) o = fma(s_o[c * D + d], exp_acc(s_m[c] - M), o);
        float y = L > 0.0 ? div_acc(o, L) : 0.0;
        if (out_f32) o32[obase + d] = y; else o16[obase + d] = float16_t(y);
    }
}
