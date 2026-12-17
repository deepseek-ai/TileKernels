import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


def _soa_mask(token_block_size: int):
    return S.pset(32, 'PAT_ALL' if token_block_size == 64 else f'PAT_VL{token_block_size}')


@T.macro
def _load_aos16_to_soa(ub_buf, token_block_size: int):
    """Load ``(token_block_size, ...)`` 16-fp32-per-token AoS UB data into 16 SoA VRs.

    Uses ``vld``/``vld2(..., dist='DINTLV_B32')`` followed by a pruned 3-stage
    ``vdintlv`` butterfly so each returned vector register holds one matrix
    coordinate ``(r, c)`` across up to 64 tokens in contiguous lanes ``[0, tb)``.
    """
    flat_ub = T.Tensor((token_block_size * 16,), T.float32, data=ub_buf.data, scope='shared.dyn')
    if token_block_size == 4:
        a0 = S.vld(flat_ub[0])
        e0, o0 = S.vdintlv(a0, a0)
        s00, s10 = S.vdintlv(e0, e0)
        s01, s11 = S.vdintlv(o0, o0)
        q0, q4 = S.vdintlv(s00, s00)
        q2, q6 = S.vdintlv(s10, s10)
        q1, q5 = S.vdintlv(s01, s01)
        q3, q7 = S.vdintlv(s11, s11)
        q0_0, q0_1 = q0, q0
        q4_0, q4_1 = q4, q4
        q2_0, q2_1 = q2, q2
        q6_0, q6_1 = q6, q6
        q1_0, q1_1 = q1, q1
        q5_0, q5_1 = q5, q5
        q3_0, q3_1 = q3, q3
        q7_0, q7_1 = q7, q7
    elif token_block_size == 8:
        e0, o0 = S.vld2(flat_ub[0], dist='DINTLV_B32')
        s00, s10 = S.vdintlv(e0, e0)
        s01, s11 = S.vdintlv(o0, o0)
        q0, q4 = S.vdintlv(s00, s00)
        q2, q6 = S.vdintlv(s10, s10)
        q1, q5 = S.vdintlv(s01, s01)
        q3, q7 = S.vdintlv(s11, s11)
        q0_0, q0_1 = q0, q0
        q4_0, q4_1 = q4, q4
        q2_0, q2_1 = q2, q2
        q6_0, q6_1 = q6, q6
        q1_0, q1_1 = q1, q1
        q5_0, q5_1 = q5, q5
        q3_0, q3_1 = q3, q3
        q7_0, q7_1 = q7, q7
    elif token_block_size == 16:
        e0, o0 = S.vld2(flat_ub[0], dist='DINTLV_B32')
        e1, o1 = S.vld2(flat_ub[128], dist='DINTLV_B32')
        s00, s10 = S.vdintlv(e0, e1)
        s01, s11 = S.vdintlv(o0, o1)
        q0, q4 = S.vdintlv(s00, s00)
        q2, q6 = S.vdintlv(s10, s10)
        q1, q5 = S.vdintlv(s01, s01)
        q3, q7 = S.vdintlv(s11, s11)
        q0_0, q0_1 = q0, q0
        q4_0, q4_1 = q4, q4
        q2_0, q2_1 = q2, q2
        q6_0, q6_1 = q6, q6
        q1_0, q1_1 = q1, q1
        q5_0, q5_1 = q5, q5
        q3_0, q3_1 = q3, q3
        q7_0, q7_1 = q7, q7
    elif token_block_size == 32:
        e0, o0 = S.vld2(flat_ub[0], dist='DINTLV_B32')
        e1, o1 = S.vld2(flat_ub[128], dist='DINTLV_B32')
        e2, o2 = S.vld2(flat_ub[256], dist='DINTLV_B32')
        e3, o3 = S.vld2(flat_ub[384], dist='DINTLV_B32')
        s00_0, s10_0 = S.vdintlv(e0, e1)
        s00_1, s10_1 = S.vdintlv(e2, e3)
        s01_0, s11_0 = S.vdintlv(o0, o1)
        s01_1, s11_1 = S.vdintlv(o2, o3)
        q0, q4 = S.vdintlv(s00_0, s00_1)
        q2, q6 = S.vdintlv(s10_0, s10_1)
        q1, q5 = S.vdintlv(s01_0, s01_1)
        q3, q7 = S.vdintlv(s11_0, s11_1)
        q0_0, q0_1 = q0, q0
        q4_0, q4_1 = q4, q4
        q2_0, q2_1 = q2, q2
        q6_0, q6_1 = q6, q6
        q1_0, q1_1 = q1, q1
        q5_0, q5_1 = q5, q5
        q3_0, q3_1 = q3, q3
        q7_0, q7_1 = q7, q7
    else:
        e0, o0 = S.vld2(flat_ub[0], dist='DINTLV_B32')
        e1, o1 = S.vld2(flat_ub[128], dist='DINTLV_B32')
        e2, o2 = S.vld2(flat_ub[256], dist='DINTLV_B32')
        e3, o3 = S.vld2(flat_ub[384], dist='DINTLV_B32')
        e4, o4 = S.vld2(flat_ub[512], dist='DINTLV_B32')
        e5, o5 = S.vld2(flat_ub[640], dist='DINTLV_B32')
        e6, o6 = S.vld2(flat_ub[768], dist='DINTLV_B32')
        e7, o7 = S.vld2(flat_ub[896], dist='DINTLV_B32')
        s00_0, s10_0 = S.vdintlv(e0, e1)
        s00_1, s10_1 = S.vdintlv(e2, e3)
        s00_2, s10_2 = S.vdintlv(e4, e5)
        s00_3, s10_3 = S.vdintlv(e6, e7)
        s01_0, s11_0 = S.vdintlv(o0, o1)
        s01_1, s11_1 = S.vdintlv(o2, o3)
        s01_2, s11_2 = S.vdintlv(o4, o5)
        s01_3, s11_3 = S.vdintlv(o6, o7)
        q0_0, q4_0 = S.vdintlv(s00_0, s00_1)
        q0_1, q4_1 = S.vdintlv(s00_2, s00_3)
        q2_0, q6_0 = S.vdintlv(s10_0, s10_1)
        q2_1, q6_1 = S.vdintlv(s10_2, s10_3)
        q1_0, q5_0 = S.vdintlv(s01_0, s01_1)
        q1_1, q5_1 = S.vdintlv(s01_2, s01_3)
        q3_0, q7_0 = S.vdintlv(s11_0, s11_1)
        q3_1, q7_1 = S.vdintlv(s11_2, s11_3)

    c00, c20 = S.vdintlv(q0_0, q0_1)
    c10, c30 = S.vdintlv(q4_0, q4_1)
    c02, c22 = S.vdintlv(q2_0, q2_1)
    c12, c32 = S.vdintlv(q6_0, q6_1)
    c01, c21 = S.vdintlv(q1_0, q1_1)
    c11, c31 = S.vdintlv(q5_0, q5_1)
    c03, c23 = S.vdintlv(q3_0, q3_1)
    c13, c33 = S.vdintlv(q7_0, q7_1)
    return c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33


@T.macro
def _store_soa_to_aos16(
    ub_buf,
    token_block_size: int,
    x00,
    x01,
    x02,
    x03,
    x10,
    x11,
    x12,
    x13,
    x20,
    x21,
    x22,
    x23,
    x30,
    x31,
    x32,
    x33,
):
    """Store 16 SoA vector registers back into ``(token_block_size, ...)`` AoS UB data."""
    flat_ub = T.Tensor((token_block_size * 16,), T.float32, data=ub_buf.data, scope='shared.dyn')
    q0_0, q0_1 = S.vintlv(x00, x20)
    q4_0, q4_1 = S.vintlv(x10, x30)
    q2_0, q2_1 = S.vintlv(x02, x22)
    q6_0, q6_1 = S.vintlv(x12, x32)
    q1_0, q1_1 = S.vintlv(x01, x21)
    q5_0, q5_1 = S.vintlv(x11, x31)
    q3_0, q3_1 = S.vintlv(x03, x23)
    q7_0, q7_1 = S.vintlv(x13, x33)

    if token_block_size <= 32:
        s00_0, s00_1 = S.vintlv(q0_0, q4_0)
        s10_0, s10_1 = S.vintlv(q2_0, q6_0)
        s01_0, s01_1 = S.vintlv(q1_0, q5_0)
        s11_0, s11_1 = S.vintlv(q3_0, q7_0)
        e0, e1 = S.vintlv(s00_0, s10_0)
        o0, o1 = S.vintlv(s01_0, s11_0)
        if token_block_size == 4:
            out0, _ = S.vintlv(e0, o0)
            S.vsts(flat_ub[0], out0)
        elif token_block_size == 8:
            S.vst2(flat_ub[0], e0, o0)
        elif token_block_size == 16:
            S.vst2(flat_ub[0], e0, o0)
            S.vst2(flat_ub[128], e1, o1)
        else:
            e2, e3 = S.vintlv(s00_1, s10_1)
            o2, o3 = S.vintlv(s01_1, s11_1)
            S.vst2(flat_ub[0], e0, o0)
            S.vst2(flat_ub[128], e1, o1)
            S.vst2(flat_ub[256], e2, o2)
            S.vst2(flat_ub[384], e3, o3)
    else:
        s00_0, s00_1 = S.vintlv(q0_0, q4_0)
        s00_2, s00_3 = S.vintlv(q0_1, q4_1)
        s10_0, s10_1 = S.vintlv(q2_0, q6_0)
        s10_2, s10_3 = S.vintlv(q2_1, q6_1)
        s01_0, s01_1 = S.vintlv(q1_0, q5_0)
        s01_2, s01_3 = S.vintlv(q1_1, q5_1)
        s11_0, s11_1 = S.vintlv(q3_0, q7_0)
        s11_2, s11_3 = S.vintlv(q3_1, q7_1)
        e0, e1 = S.vintlv(s00_0, s10_0)
        o0, o1 = S.vintlv(s01_0, s11_0)
        e2, e3 = S.vintlv(s00_1, s10_1)
        o2, o3 = S.vintlv(s01_1, s11_1)
        e4, e5 = S.vintlv(s00_2, s10_2)
        o4, o5 = S.vintlv(s01_2, s11_2)
        e6, e7 = S.vintlv(s00_3, s10_3)
        o6, o7 = S.vintlv(s01_3, s11_3)
        S.vst2(flat_ub[0], e0, o0)
        S.vst2(flat_ub[128], e1, o1)
        S.vst2(flat_ub[256], e2, o2)
        S.vst2(flat_ub[384], e3, o3)
        S.vst2(flat_ub[512], e4, o4)
        S.vst2(flat_ub[640], e5, o5)
        S.vst2(flat_ub[768], e6, o6)
        S.vst2(flat_ub[896], e7, o7)


@tilelang.jit
def mhc_sinkhorn_fwd_asc(
    comb_res_mix,
    comb_res_mix_out,
    repeat: int,
    eps: float,
    token_block_size: int,
    num_vec_cores: int,
):
    """SimdVF forward 4x4 Sinkhorn with adaptive packed-AoS (tb=4) and register-resident SoA (tb>=8).

    - ``token_block_size == 4``: packs 4 tokens per 64-lane vector register in AoS
      layout for sub-wave launch-latency-bound shapes (``num_tokens <= 4 * num_vec_cores``).
    - ``token_block_size in {8, 16, 32, 64}``: transposes ``token_block_size`` tokens
      into 16 per-coordinate SoA vector registers via ``vld2`` + ``vdintlv``, runs all
      ``repeat`` row/column normalizations in registers using reciprocals (1 ``vdiv`` +
      4 ``vmul`` per row/column, zero cross-lane reductions or transposes), and writes
      back via ``vintlv`` + ``vst2``.
    """
    assert token_block_size in (4, 8, 16, 32, 64), f'Unsupported token_block_size: {token_block_size}'
    num_tokens = T.dynamic('num_tokens')
    hidden_size = T.const('hidden_size')

    comb_res_mix: T.Tensor[(num_tokens, hidden_size, hidden_size), T.float32]
    comb_res_mix_out: T.Tensor[(num_tokens, hidden_size, hidden_size), T.float32]

    num_stages = 4

    with T.Kernel(num_vec_cores) as core_id:
        comb_in_ub = T.alloc_shared((token_block_size, hidden_size, hidden_size), T.float32)
        comb_out_ub = T.alloc_shared((token_block_size, hidden_size, hidden_size), T.float32)
        T.annotate_buffer_versions({comb_in_ub: num_stages, comb_out_ub: num_stages})

        for pid_x in T.Persistent(
            [T.ceildiv(num_tokens, token_block_size)],
            num_vec_cores,
            core_id,
            num_stages=num_stages,
        ):
            token_offset = pid_x * token_block_size
            T.copy(comb_res_mix[token_offset, 0, 0], comb_in_ub)

            if token_block_size == 4:
                with T.SimdVF():
                    mask_full = S.pset(32)

                    idx = S.vci(T.int32(0), T.int32)
                    const_7 = S.vdup(T.int32(7), T.int32, mask_full)
                    mod8 = S.vand(idx, const_7, mask_full)
                    mask_lo = S.vcmps(mod8, T.int32(4), mask_full, 'lt')
                    mask_hi = S.vcmps(mod8, T.int32(4), mask_full, 'ge')

                    two = T.int32(2)
                    three = T.int32(3)
                    four = T.int32(4)
                    const_15 = S.vdup(T.int32(15), T.int32, mask_full)
                    token2 = S.vshls(S.vshrs(idx, four, mask_full), T.int32(1), mask_full)
                    local = S.vand(idx, const_15, mask_full)
                    local_div8 = S.vshrs(local, three, mask_full)
                    bcast_idx2 = S.vadd(token2, local_div8, mask_full)

                    token_base_tidx = S.vshls(S.vshrs(idx, four, mask_full), four, mask_full)
                    col = S.vand(idx, S.vdup(T.int32(3), T.int32, mask_full), mask_full)
                    col4 = S.vshls(col, two, mask_full)
                    t_idx = S.vadd(S.vadd(token_base_tidx, col4, mask_full), S.vshrs(local, two, mask_full), mask_full)

                    mat_0 = S.vld(comb_in_ub[0, 0, 0])

                    rmax_b_0 = S.vsel(
                        S.vselr(S.vcgmax(mat_0, mask_lo), bcast_idx2),
                        S.vselr(S.vcgmax(mat_0, mask_hi), bcast_idx2),
                        mask_lo,
                    )
                    mat_1 = S.vexpdif(mat_0, rmax_b_0, mask_full)
                    rsum_b_0 = S.vsel(
                        S.vselr(S.vcgadd(mat_1, mask_lo), bcast_idx2),
                        S.vselr(S.vcgadd(mat_1, mask_hi), bcast_idx2),
                        mask_lo,
                    )
                    mat_2 = S.vdiv(mat_1, rsum_b_0, mask_full)
                    mat_3 = S.vadds(mat_2, T.float32(eps), mask_full)

                    tr_0 = S.vselr(mat_3, t_idx)
                    csum_b_0 = S.vsel(
                        S.vselr(S.vcgadd(tr_0, mask_lo), bcast_idx2),
                        S.vselr(S.vcgadd(tr_0, mask_hi), bcast_idx2),
                        mask_lo,
                    )
                    tr_1 = S.vdiv(tr_0, S.vadds(csum_b_0, T.float32(eps), mask_full), mask_full)
                    mat_4 = S.vselr(tr_1, t_idx)

                    cur = S.alloc_var(T.float32)
                    cur = mat_4
                    for _step in range(repeat - 1):
                        rsum_b = S.vsel(
                            S.vselr(S.vcgadd(cur, mask_lo), bcast_idx2),
                            S.vselr(S.vcgadd(cur, mask_hi), bcast_idx2),
                            mask_lo,
                        )
                        cur = S.vdiv(cur, S.vadds(rsum_b, T.float32(eps), mask_full), mask_full)

                        tr = S.vselr(cur, t_idx)
                        csum_b = S.vsel(
                            S.vselr(S.vcgadd(tr, mask_lo), bcast_idx2),
                            S.vselr(S.vcgadd(tr, mask_hi), bcast_idx2),
                            mask_lo,
                        )
                        tr = S.vdiv(tr, S.vadds(csum_b, T.float32(eps), mask_full), mask_full)
                        cur = S.vselr(tr, t_idx)

                    S.vsts(comb_out_ub[0, 0, 0], cur, mask_full)
            else:
                with T.SimdVF():
                    mask = _soa_mask(token_block_size)
                    one = S.vdup(T.float32(1.0), T.float32, mask)

                    x00 = S.alloc_var(T.float32)
                    x01 = S.alloc_var(T.float32)
                    x02 = S.alloc_var(T.float32)
                    x03 = S.alloc_var(T.float32)
                    x10 = S.alloc_var(T.float32)
                    x11 = S.alloc_var(T.float32)
                    x12 = S.alloc_var(T.float32)
                    x13 = S.alloc_var(T.float32)
                    x20 = S.alloc_var(T.float32)
                    x21 = S.alloc_var(T.float32)
                    x22 = S.alloc_var(T.float32)
                    x23 = S.alloc_var(T.float32)
                    x30 = S.alloc_var(T.float32)
                    x31 = S.alloc_var(T.float32)
                    x32 = S.alloc_var(T.float32)
                    x33 = S.alloc_var(T.float32)

                    (
                        x00,
                        x01,
                        x02,
                        x03,
                        x10,
                        x11,
                        x12,
                        x13,
                        x20,
                        x21,
                        x22,
                        x23,
                        x30,
                        x31,
                        x32,
                        x33,
                    ) = _load_aos16_to_soa(comb_in_ub, token_block_size)

                    # Step 1: Row softmax + eps
                    m0 = S.vmax(S.vmax(x00, x01, mask), S.vmax(x02, x03, mask), mask)
                    m1 = S.vmax(S.vmax(x10, x11, mask), S.vmax(x12, x13, mask), mask)
                    m2 = S.vmax(S.vmax(x20, x21, mask), S.vmax(x22, x23, mask), mask)
                    m3 = S.vmax(S.vmax(x30, x31, mask), S.vmax(x32, x33, mask), mask)

                    x00 = S.vexpdif(x00, m0, mask)
                    x01 = S.vexpdif(x01, m0, mask)
                    x02 = S.vexpdif(x02, m0, mask)
                    x03 = S.vexpdif(x03, m0, mask)
                    x10 = S.vexpdif(x10, m1, mask)
                    x11 = S.vexpdif(x11, m1, mask)
                    x12 = S.vexpdif(x12, m1, mask)
                    x13 = S.vexpdif(x13, m1, mask)
                    x20 = S.vexpdif(x20, m2, mask)
                    x21 = S.vexpdif(x21, m2, mask)
                    x22 = S.vexpdif(x22, m2, mask)
                    x23 = S.vexpdif(x23, m2, mask)
                    x30 = S.vexpdif(x30, m3, mask)
                    x31 = S.vexpdif(x31, m3, mask)
                    x32 = S.vexpdif(x32, m3, mask)
                    x33 = S.vexpdif(x33, m3, mask)

                    ir0 = S.vdiv(one, S.vadd(S.vadd(x00, x01, mask), S.vadd(x02, x03, mask), mask), mask)
                    ir1 = S.vdiv(one, S.vadd(S.vadd(x10, x11, mask), S.vadd(x12, x13, mask), mask), mask)
                    ir2 = S.vdiv(one, S.vadd(S.vadd(x20, x21, mask), S.vadd(x22, x23, mask), mask), mask)
                    ir3 = S.vdiv(one, S.vadd(S.vadd(x30, x31, mask), S.vadd(x32, x33, mask), mask), mask)

                    x00 = S.vadds(S.vmul(x00, ir0, mask), T.float32(eps), mask)
                    x01 = S.vadds(S.vmul(x01, ir0, mask), T.float32(eps), mask)
                    x02 = S.vadds(S.vmul(x02, ir0, mask), T.float32(eps), mask)
                    x03 = S.vadds(S.vmul(x03, ir0, mask), T.float32(eps), mask)
                    x10 = S.vadds(S.vmul(x10, ir1, mask), T.float32(eps), mask)
                    x11 = S.vadds(S.vmul(x11, ir1, mask), T.float32(eps), mask)
                    x12 = S.vadds(S.vmul(x12, ir1, mask), T.float32(eps), mask)
                    x13 = S.vadds(S.vmul(x13, ir1, mask), T.float32(eps), mask)
                    x20 = S.vadds(S.vmul(x20, ir2, mask), T.float32(eps), mask)
                    x21 = S.vadds(S.vmul(x21, ir2, mask), T.float32(eps), mask)
                    x22 = S.vadds(S.vmul(x22, ir2, mask), T.float32(eps), mask)
                    x23 = S.vadds(S.vmul(x23, ir2, mask), T.float32(eps), mask)
                    x30 = S.vadds(S.vmul(x30, ir3, mask), T.float32(eps), mask)
                    x31 = S.vadds(S.vmul(x31, ir3, mask), T.float32(eps), mask)
                    x32 = S.vadds(S.vmul(x32, ir3, mask), T.float32(eps), mask)
                    x33 = S.vadds(S.vmul(x33, ir3, mask), T.float32(eps), mask)

                    # Step 2: First column normalize
                    ic0 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x00, x10, mask), S.vadd(x20, x30, mask), mask), T.float32(eps), mask), mask)
                    ic1 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x01, x11, mask), S.vadd(x21, x31, mask), mask), T.float32(eps), mask), mask)
                    ic2 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x02, x12, mask), S.vadd(x22, x32, mask), mask), T.float32(eps), mask), mask)
                    ic3 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x03, x13, mask), S.vadd(x23, x33, mask), mask), T.float32(eps), mask), mask)

                    x00 = S.vmul(x00, ic0, mask)
                    x10 = S.vmul(x10, ic0, mask)
                    x20 = S.vmul(x20, ic0, mask)
                    x30 = S.vmul(x30, ic0, mask)
                    x01 = S.vmul(x01, ic1, mask)
                    x11 = S.vmul(x11, ic1, mask)
                    x21 = S.vmul(x21, ic1, mask)
                    x31 = S.vmul(x31, ic1, mask)
                    x02 = S.vmul(x02, ic2, mask)
                    x12 = S.vmul(x12, ic2, mask)
                    x22 = S.vmul(x22, ic2, mask)
                    x32 = S.vmul(x32, ic2, mask)
                    x03 = S.vmul(x03, ic3, mask)
                    x13 = S.vmul(x13, ic3, mask)
                    x23 = S.vmul(x23, ic3, mask)
                    x33 = S.vmul(x33, ic3, mask)

                    # Step 3: repeat - 1 row + col normalize rounds (compile-time unrolled)
                    for _step in range(repeat - 1):
                        ir0 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x00, x01, mask), S.vadd(x02, x03, mask), mask), T.float32(eps), mask), mask)
                        ir1 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x10, x11, mask), S.vadd(x12, x13, mask), mask), T.float32(eps), mask), mask)
                        ir2 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x20, x21, mask), S.vadd(x22, x23, mask), mask), T.float32(eps), mask), mask)
                        ir3 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x30, x31, mask), S.vadd(x32, x33, mask), mask), T.float32(eps), mask), mask)

                        x00 = S.vmul(x00, ir0, mask)
                        x01 = S.vmul(x01, ir0, mask)
                        x02 = S.vmul(x02, ir0, mask)
                        x03 = S.vmul(x03, ir0, mask)
                        x10 = S.vmul(x10, ir1, mask)
                        x11 = S.vmul(x11, ir1, mask)
                        x12 = S.vmul(x12, ir1, mask)
                        x13 = S.vmul(x13, ir1, mask)
                        x20 = S.vmul(x20, ir2, mask)
                        x21 = S.vmul(x21, ir2, mask)
                        x22 = S.vmul(x22, ir2, mask)
                        x23 = S.vmul(x23, ir2, mask)
                        x30 = S.vmul(x30, ir3, mask)
                        x31 = S.vmul(x31, ir3, mask)
                        x32 = S.vmul(x32, ir3, mask)
                        x33 = S.vmul(x33, ir3, mask)

                        ic0 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x00, x10, mask), S.vadd(x20, x30, mask), mask), T.float32(eps), mask), mask)
                        ic1 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x01, x11, mask), S.vadd(x21, x31, mask), mask), T.float32(eps), mask), mask)
                        ic2 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x02, x12, mask), S.vadd(x22, x32, mask), mask), T.float32(eps), mask), mask)
                        ic3 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x03, x13, mask), S.vadd(x23, x33, mask), mask), T.float32(eps), mask), mask)

                        x00 = S.vmul(x00, ic0, mask)
                        x10 = S.vmul(x10, ic0, mask)
                        x20 = S.vmul(x20, ic0, mask)
                        x30 = S.vmul(x30, ic0, mask)
                        x01 = S.vmul(x01, ic1, mask)
                        x11 = S.vmul(x11, ic1, mask)
                        x21 = S.vmul(x21, ic1, mask)
                        x31 = S.vmul(x31, ic1, mask)
                        x02 = S.vmul(x02, ic2, mask)
                        x12 = S.vmul(x12, ic2, mask)
                        x22 = S.vmul(x22, ic2, mask)
                        x32 = S.vmul(x32, ic2, mask)
                        x03 = S.vmul(x03, ic3, mask)
                        x13 = S.vmul(x13, ic3, mask)
                        x23 = S.vmul(x23, ic3, mask)
                        x33 = S.vmul(x33, ic3, mask)

                    _store_soa_to_aos16(
                        comb_out_ub,
                        token_block_size,
                        x00,
                        x01,
                        x02,
                        x03,
                        x10,
                        x11,
                        x12,
                        x13,
                        x20,
                        x21,
                        x22,
                        x23,
                        x30,
                        x31,
                        x32,
                        x33,
                    )

            T.copy(comb_out_ub, comb_res_mix_out[token_offset, 0, 0])


@tilelang.jit
def mhc_sinkhorn_bwd_asc(
    grad_output,
    x,
    grad_input,
    repeat: int,
    eps: float,
    token_block_size: int,
    num_vec_cores: int,
):
    """SimdVF backward 4x4 Sinkhorn in register-resident SoA layout.

    Up to 64 tokens per block are transposed from AoS UB into 16 scalar
    ``S.alloc_var`` vector registers (``x00..x33``, reused for running gradients
    in Phase 2 so Bisheng allocates zero stack-spilled vector arrays).
    Intermediate iterates ``xs_ub`` and reciprocal normalizers ``inv_sums_ub``
    are saved in SoA layout ``(2 * repeat, 16/4, 64)`` so Phase 2 executes zero
    ``vdiv`` ops, zero transposes, and fused ``vmula`` dot products.
    """
    assert token_block_size in (4, 8, 16, 32, 64), f'Unsupported token_block_size: {token_block_size}'
    num_tokens = T.dynamic('num_tokens')
    hidden_size = T.const('hidden_size')

    grad_output: T.Tensor[(num_tokens, hidden_size, hidden_size), T.float32]
    x: T.Tensor[(num_tokens, hidden_size, hidden_size), T.float32]
    grad_input: T.Tensor[(num_tokens, hidden_size, hidden_size), T.float32]

    num_stages = 3

    with T.Kernel(num_vec_cores) as core_id:
        grad_ub = T.alloc_shared((token_block_size, hidden_size, hidden_size), T.float32)
        x_ub = T.alloc_shared((token_block_size, hidden_size, hidden_size), T.float32)
        out_ub = T.alloc_shared((token_block_size, hidden_size, hidden_size), T.float32)
        xs_ub = T.alloc_shared((repeat * 2, 16, 64), T.float32)
        inv_sums_ub = T.alloc_shared((repeat * 2, 4, 64), T.float32)
        T.annotate_buffer_versions({grad_ub: num_stages, x_ub: num_stages, out_ub: num_stages})

        for pid_x in T.Persistent(
            [T.ceildiv(num_tokens, token_block_size)],
            num_vec_cores,
            core_id,
            num_stages=num_stages,
        ):
            token_offset = pid_x * token_block_size
            T.copy(grad_output[token_offset, 0, 0], grad_ub)
            T.copy(x[token_offset, 0, 0], x_ub)

            with T.SimdVF():
                mask = _soa_mask(token_block_size)
                one = S.vdup(T.float32(1.0), T.float32, mask)

                x00 = S.alloc_var(T.float32)
                x01 = S.alloc_var(T.float32)
                x02 = S.alloc_var(T.float32)
                x03 = S.alloc_var(T.float32)
                x10 = S.alloc_var(T.float32)
                x11 = S.alloc_var(T.float32)
                x12 = S.alloc_var(T.float32)
                x13 = S.alloc_var(T.float32)
                x20 = S.alloc_var(T.float32)
                x21 = S.alloc_var(T.float32)
                x22 = S.alloc_var(T.float32)
                x23 = S.alloc_var(T.float32)
                x30 = S.alloc_var(T.float32)
                x31 = S.alloc_var(T.float32)
                x32 = S.alloc_var(T.float32)
                x33 = S.alloc_var(T.float32)

                # ==================== Phase 1: Forward recompute ====================
                (
                    x00,
                    x01,
                    x02,
                    x03,
                    x10,
                    x11,
                    x12,
                    x13,
                    x20,
                    x21,
                    x22,
                    x23,
                    x30,
                    x31,
                    x32,
                    x33,
                ) = _load_aos16_to_soa(x_ub, token_block_size)

                m0 = S.vmax(S.vmax(x00, x01, mask), S.vmax(x02, x03, mask), mask)
                m1 = S.vmax(S.vmax(x10, x11, mask), S.vmax(x12, x13, mask), mask)
                m2 = S.vmax(S.vmax(x20, x21, mask), S.vmax(x22, x23, mask), mask)
                m3 = S.vmax(S.vmax(x30, x31, mask), S.vmax(x32, x33, mask), mask)

                x00 = S.vexpdif(x00, m0, mask)
                x01 = S.vexpdif(x01, m0, mask)
                x02 = S.vexpdif(x02, m0, mask)
                x03 = S.vexpdif(x03, m0, mask)
                x10 = S.vexpdif(x10, m1, mask)
                x11 = S.vexpdif(x11, m1, mask)
                x12 = S.vexpdif(x12, m1, mask)
                x13 = S.vexpdif(x13, m1, mask)
                x20 = S.vexpdif(x20, m2, mask)
                x21 = S.vexpdif(x21, m2, mask)
                x22 = S.vexpdif(x22, m2, mask)
                x23 = S.vexpdif(x23, m2, mask)
                x30 = S.vexpdif(x30, m3, mask)
                x31 = S.vexpdif(x31, m3, mask)
                x32 = S.vexpdif(x32, m3, mask)
                x33 = S.vexpdif(x33, m3, mask)

                ir0 = S.vdiv(one, S.vadd(S.vadd(x00, x01, mask), S.vadd(x02, x03, mask), mask), mask)
                ir1 = S.vdiv(one, S.vadd(S.vadd(x10, x11, mask), S.vadd(x12, x13, mask), mask), mask)
                ir2 = S.vdiv(one, S.vadd(S.vadd(x20, x21, mask), S.vadd(x22, x23, mask), mask), mask)
                ir3 = S.vdiv(one, S.vadd(S.vadd(x30, x31, mask), S.vadd(x32, x33, mask), mask), mask)

                x00 = S.vmul(x00, ir0, mask)
                x01 = S.vmul(x01, ir0, mask)
                x02 = S.vmul(x02, ir0, mask)
                x03 = S.vmul(x03, ir0, mask)
                x10 = S.vmul(x10, ir1, mask)
                x11 = S.vmul(x11, ir1, mask)
                x12 = S.vmul(x12, ir1, mask)
                x13 = S.vmul(x13, ir1, mask)
                x20 = S.vmul(x20, ir2, mask)
                x21 = S.vmul(x21, ir2, mask)
                x22 = S.vmul(x22, ir2, mask)
                x23 = S.vmul(x23, ir2, mask)
                x30 = S.vmul(x30, ir3, mask)
                x31 = S.vmul(x31, ir3, mask)
                x32 = S.vmul(x32, ir3, mask)
                x33 = S.vmul(x33, ir3, mask)

                # Save xs[0] = softmax(x) (before +eps) and xs[1] = softmax(x) + eps
                for idx_i, reg in enumerate([x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33]):
                    S.vsts(xs_ub[0, idx_i, 0], reg, mask)

                x00 = S.vadds(x00, T.float32(eps), mask)
                x01 = S.vadds(x01, T.float32(eps), mask)
                x02 = S.vadds(x02, T.float32(eps), mask)
                x03 = S.vadds(x03, T.float32(eps), mask)
                x10 = S.vadds(x10, T.float32(eps), mask)
                x11 = S.vadds(x11, T.float32(eps), mask)
                x12 = S.vadds(x12, T.float32(eps), mask)
                x13 = S.vadds(x13, T.float32(eps), mask)
                x20 = S.vadds(x20, T.float32(eps), mask)
                x21 = S.vadds(x21, T.float32(eps), mask)
                x22 = S.vadds(x22, T.float32(eps), mask)
                x23 = S.vadds(x23, T.float32(eps), mask)
                x30 = S.vadds(x30, T.float32(eps), mask)
                x31 = S.vadds(x31, T.float32(eps), mask)
                x32 = S.vadds(x32, T.float32(eps), mask)
                x33 = S.vadds(x33, T.float32(eps), mask)

                for idx_i, reg in enumerate([x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33]):
                    S.vsts(xs_ub[1, idx_i, 0], reg, mask)

                # First column normalize
                ic0 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x00, x10, mask), S.vadd(x20, x30, mask), mask), T.float32(eps), mask), mask)
                ic1 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x01, x11, mask), S.vadd(x21, x31, mask), mask), T.float32(eps), mask), mask)
                ic2 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x02, x12, mask), S.vadd(x22, x32, mask), mask), T.float32(eps), mask), mask)
                ic3 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x03, x13, mask), S.vadd(x23, x33, mask), mask), T.float32(eps), mask), mask)
                S.vsts(inv_sums_ub[1, 0, 0], ic0, mask)
                S.vsts(inv_sums_ub[1, 1, 0], ic1, mask)
                S.vsts(inv_sums_ub[1, 2, 0], ic2, mask)
                S.vsts(inv_sums_ub[1, 3, 0], ic3, mask)

                x00 = S.vmul(x00, ic0, mask)
                x10 = S.vmul(x10, ic0, mask)
                x20 = S.vmul(x20, ic0, mask)
                x30 = S.vmul(x30, ic0, mask)
                x01 = S.vmul(x01, ic1, mask)
                x11 = S.vmul(x11, ic1, mask)
                x21 = S.vmul(x21, ic1, mask)
                x31 = S.vmul(x31, ic1, mask)
                x02 = S.vmul(x02, ic2, mask)
                x12 = S.vmul(x12, ic2, mask)
                x22 = S.vmul(x22, ic2, mask)
                x32 = S.vmul(x32, ic2, mask)
                x03 = S.vmul(x03, ic3, mask)
                x13 = S.vmul(x13, ic3, mask)
                x23 = S.vmul(x23, ic3, mask)
                x33 = S.vmul(x33, ic3, mask)

                # repeat - 1 rounds of row + col normalize
                for step in range(repeat - 1):
                    s_row = (step + 1) * 2
                    s_col = (step + 1) * 2 + 1

                    for idx_i, reg in enumerate([x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33]):
                        S.vsts(xs_ub[s_row, idx_i, 0], reg, mask)
                    ir0 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x00, x01, mask), S.vadd(x02, x03, mask), mask), T.float32(eps), mask), mask)
                    ir1 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x10, x11, mask), S.vadd(x12, x13, mask), mask), T.float32(eps), mask), mask)
                    ir2 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x20, x21, mask), S.vadd(x22, x23, mask), mask), T.float32(eps), mask), mask)
                    ir3 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x30, x31, mask), S.vadd(x32, x33, mask), mask), T.float32(eps), mask), mask)
                    S.vsts(inv_sums_ub[s_row, 0, 0], ir0, mask)
                    S.vsts(inv_sums_ub[s_row, 1, 0], ir1, mask)
                    S.vsts(inv_sums_ub[s_row, 2, 0], ir2, mask)
                    S.vsts(inv_sums_ub[s_row, 3, 0], ir3, mask)

                    x00 = S.vmul(x00, ir0, mask)
                    x01 = S.vmul(x01, ir0, mask)
                    x02 = S.vmul(x02, ir0, mask)
                    x03 = S.vmul(x03, ir0, mask)
                    x10 = S.vmul(x10, ir1, mask)
                    x11 = S.vmul(x11, ir1, mask)
                    x12 = S.vmul(x12, ir1, mask)
                    x13 = S.vmul(x13, ir1, mask)
                    x20 = S.vmul(x20, ir2, mask)
                    x21 = S.vmul(x21, ir2, mask)
                    x22 = S.vmul(x22, ir2, mask)
                    x23 = S.vmul(x23, ir2, mask)
                    x30 = S.vmul(x30, ir3, mask)
                    x31 = S.vmul(x31, ir3, mask)
                    x32 = S.vmul(x32, ir3, mask)
                    x33 = S.vmul(x33, ir3, mask)

                    for idx_i, reg in enumerate([x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33]):
                        S.vsts(xs_ub[s_col, idx_i, 0], reg, mask)
                    ic0 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x00, x10, mask), S.vadd(x20, x30, mask), mask), T.float32(eps), mask), mask)
                    ic1 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x01, x11, mask), S.vadd(x21, x31, mask), mask), T.float32(eps), mask), mask)
                    ic2 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x02, x12, mask), S.vadd(x22, x32, mask), mask), T.float32(eps), mask), mask)
                    ic3 = S.vdiv(one, S.vadds(S.vadd(S.vadd(x03, x13, mask), S.vadd(x23, x33, mask), mask), T.float32(eps), mask), mask)
                    S.vsts(inv_sums_ub[s_col, 0, 0], ic0, mask)
                    S.vsts(inv_sums_ub[s_col, 1, 0], ic1, mask)
                    S.vsts(inv_sums_ub[s_col, 2, 0], ic2, mask)
                    S.vsts(inv_sums_ub[s_col, 3, 0], ic3, mask)

                    x00 = S.vmul(x00, ic0, mask)
                    x10 = S.vmul(x10, ic0, mask)
                    x20 = S.vmul(x20, ic0, mask)
                    x30 = S.vmul(x30, ic0, mask)
                    x01 = S.vmul(x01, ic1, mask)
                    x11 = S.vmul(x11, ic1, mask)
                    x21 = S.vmul(x21, ic1, mask)
                    x31 = S.vmul(x31, ic1, mask)
                    x02 = S.vmul(x02, ic2, mask)
                    x12 = S.vmul(x12, ic2, mask)
                    x22 = S.vmul(x22, ic2, mask)
                    x32 = S.vmul(x32, ic2, mask)
                    x03 = S.vmul(x03, ic3, mask)
                    x13 = S.vmul(x13, ic3, mask)
                    x23 = S.vmul(x23, ic3, mask)
                    x33 = S.vmul(x33, ic3, mask)

                # ==================== Phase 2: Backward iteration ====================
                S.mem_bar('VST_VLD')

                (
                    x00,
                    x01,
                    x02,
                    x03,
                    x10,
                    x11,
                    x12,
                    x13,
                    x20,
                    x21,
                    x22,
                    x23,
                    x30,
                    x31,
                    x32,
                    x33,
                ) = _load_aos16_to_soa(grad_ub, token_block_size)

                d0 = S.alloc_var(T.float32)
                d1 = S.alloc_var(T.float32)

                for pair in range(repeat - 1):
                    # Column-normalize backward
                    s_c = 2 * repeat - 1 - 2 * pair
                    inv0 = S.vld(inv_sums_ub[s_c, 0, 0])
                    d0 = S.vmul(x00, S.vld(xs_ub[s_c, 0, 0]), mask)
                    S.vmula(d0, x10, S.vld(xs_ub[s_c, 4, 0]), mask)
                    d1 = S.vmul(x20, S.vld(xs_ub[s_c, 8, 0]), mask)
                    S.vmula(d1, x30, S.vld(xs_ub[s_c, 12, 0]), mask)
                    rc0 = S.vmul(S.vadd(d0, d1, mask), inv0, mask)
                    x00 = S.vmul(S.vsub(x00, rc0, mask), inv0, mask)
                    x10 = S.vmul(S.vsub(x10, rc0, mask), inv0, mask)
                    x20 = S.vmul(S.vsub(x20, rc0, mask), inv0, mask)
                    x30 = S.vmul(S.vsub(x30, rc0, mask), inv0, mask)

                    inv1 = S.vld(inv_sums_ub[s_c, 1, 0])
                    d0 = S.vmul(x01, S.vld(xs_ub[s_c, 1, 0]), mask)
                    S.vmula(d0, x11, S.vld(xs_ub[s_c, 5, 0]), mask)
                    d1 = S.vmul(x21, S.vld(xs_ub[s_c, 9, 0]), mask)
                    S.vmula(d1, x31, S.vld(xs_ub[s_c, 13, 0]), mask)
                    rc1 = S.vmul(S.vadd(d0, d1, mask), inv1, mask)
                    x01 = S.vmul(S.vsub(x01, rc1, mask), inv1, mask)
                    x11 = S.vmul(S.vsub(x11, rc1, mask), inv1, mask)
                    x21 = S.vmul(S.vsub(x21, rc1, mask), inv1, mask)
                    x31 = S.vmul(S.vsub(x31, rc1, mask), inv1, mask)

                    inv2 = S.vld(inv_sums_ub[s_c, 2, 0])
                    d0 = S.vmul(x02, S.vld(xs_ub[s_c, 2, 0]), mask)
                    S.vmula(d0, x12, S.vld(xs_ub[s_c, 6, 0]), mask)
                    d1 = S.vmul(x22, S.vld(xs_ub[s_c, 10, 0]), mask)
                    S.vmula(d1, x32, S.vld(xs_ub[s_c, 14, 0]), mask)
                    rc2 = S.vmul(S.vadd(d0, d1, mask), inv2, mask)
                    x02 = S.vmul(S.vsub(x02, rc2, mask), inv2, mask)
                    x12 = S.vmul(S.vsub(x12, rc2, mask), inv2, mask)
                    x22 = S.vmul(S.vsub(x22, rc2, mask), inv2, mask)
                    x32 = S.vmul(S.vsub(x32, rc2, mask), inv2, mask)

                    inv3 = S.vld(inv_sums_ub[s_c, 3, 0])
                    d0 = S.vmul(x03, S.vld(xs_ub[s_c, 3, 0]), mask)
                    S.vmula(d0, x13, S.vld(xs_ub[s_c, 7, 0]), mask)
                    d1 = S.vmul(x23, S.vld(xs_ub[s_c, 11, 0]), mask)
                    S.vmula(d1, x33, S.vld(xs_ub[s_c, 15, 0]), mask)
                    rc3 = S.vmul(S.vadd(d0, d1, mask), inv3, mask)
                    x03 = S.vmul(S.vsub(x03, rc3, mask), inv3, mask)
                    x13 = S.vmul(S.vsub(x13, rc3, mask), inv3, mask)
                    x23 = S.vmul(S.vsub(x23, rc3, mask), inv3, mask)
                    x33 = S.vmul(S.vsub(x33, rc3, mask), inv3, mask)

                    # Row-normalize backward
                    s_r = 2 * repeat - 2 - 2 * pair
                    inv0 = S.vld(inv_sums_ub[s_r, 0, 0])
                    d0 = S.vmul(x00, S.vld(xs_ub[s_r, 0, 0]), mask)
                    S.vmula(d0, x01, S.vld(xs_ub[s_r, 1, 0]), mask)
                    d1 = S.vmul(x02, S.vld(xs_ub[s_r, 2, 0]), mask)
                    S.vmula(d1, x03, S.vld(xs_ub[s_r, 3, 0]), mask)
                    rr0 = S.vmul(S.vadd(d0, d1, mask), inv0, mask)
                    x00 = S.vmul(S.vsub(x00, rr0, mask), inv0, mask)
                    x01 = S.vmul(S.vsub(x01, rr0, mask), inv0, mask)
                    x02 = S.vmul(S.vsub(x02, rr0, mask), inv0, mask)
                    x03 = S.vmul(S.vsub(x03, rr0, mask), inv0, mask)

                    inv1 = S.vld(inv_sums_ub[s_r, 1, 0])
                    d0 = S.vmul(x10, S.vld(xs_ub[s_r, 4, 0]), mask)
                    S.vmula(d0, x11, S.vld(xs_ub[s_r, 5, 0]), mask)
                    d1 = S.vmul(x12, S.vld(xs_ub[s_r, 6, 0]), mask)
                    S.vmula(d1, x13, S.vld(xs_ub[s_r, 7, 0]), mask)
                    rr1 = S.vmul(S.vadd(d0, d1, mask), inv1, mask)
                    x10 = S.vmul(S.vsub(x10, rr1, mask), inv1, mask)
                    x11 = S.vmul(S.vsub(x11, rr1, mask), inv1, mask)
                    x12 = S.vmul(S.vsub(x12, rr1, mask), inv1, mask)
                    x13 = S.vmul(S.vsub(x13, rr1, mask), inv1, mask)

                    inv2 = S.vld(inv_sums_ub[s_r, 2, 0])
                    d0 = S.vmul(x20, S.vld(xs_ub[s_r, 8, 0]), mask)
                    S.vmula(d0, x21, S.vld(xs_ub[s_r, 9, 0]), mask)
                    d1 = S.vmul(x22, S.vld(xs_ub[s_r, 10, 0]), mask)
                    S.vmula(d1, x23, S.vld(xs_ub[s_r, 11, 0]), mask)
                    rr2 = S.vmul(S.vadd(d0, d1, mask), inv2, mask)
                    x20 = S.vmul(S.vsub(x20, rr2, mask), inv2, mask)
                    x21 = S.vmul(S.vsub(x21, rr2, mask), inv2, mask)
                    x22 = S.vmul(S.vsub(x22, rr2, mask), inv2, mask)
                    x23 = S.vmul(S.vsub(x23, rr2, mask), inv2, mask)

                    inv3 = S.vld(inv_sums_ub[s_r, 3, 0])
                    d0 = S.vmul(x30, S.vld(xs_ub[s_r, 12, 0]), mask)
                    S.vmula(d0, x31, S.vld(xs_ub[s_r, 13, 0]), mask)
                    d1 = S.vmul(x32, S.vld(xs_ub[s_r, 14, 0]), mask)
                    S.vmula(d1, x33, S.vld(xs_ub[s_r, 15, 0]), mask)
                    rr3 = S.vmul(S.vadd(d0, d1, mask), inv3, mask)
                    x30 = S.vmul(S.vsub(x30, rr3, mask), inv3, mask)
                    x31 = S.vmul(S.vsub(x31, rr3, mask), inv3, mask)
                    x32 = S.vmul(S.vsub(x32, rr3, mask), inv3, mask)
                    x33 = S.vmul(S.vsub(x33, rr3, mask), inv3, mask)

                # Final column-normalize backward (s_c = 1)
                inv0 = S.vld(inv_sums_ub[1, 0, 0])
                d0 = S.vmul(x00, S.vld(xs_ub[1, 0, 0]), mask)
                S.vmula(d0, x10, S.vld(xs_ub[1, 4, 0]), mask)
                d1 = S.vmul(x20, S.vld(xs_ub[1, 8, 0]), mask)
                S.vmula(d1, x30, S.vld(xs_ub[1, 12, 0]), mask)
                rc0 = S.vmul(S.vadd(d0, d1, mask), inv0, mask)
                x00 = S.vmul(S.vsub(x00, rc0, mask), inv0, mask)
                x10 = S.vmul(S.vsub(x10, rc0, mask), inv0, mask)
                x20 = S.vmul(S.vsub(x20, rc0, mask), inv0, mask)
                x30 = S.vmul(S.vsub(x30, rc0, mask), inv0, mask)

                inv1 = S.vld(inv_sums_ub[1, 1, 0])
                d0 = S.vmul(x01, S.vld(xs_ub[1, 1, 0]), mask)
                S.vmula(d0, x11, S.vld(xs_ub[1, 5, 0]), mask)
                d1 = S.vmul(x21, S.vld(xs_ub[1, 9, 0]), mask)
                S.vmula(d1, x31, S.vld(xs_ub[1, 13, 0]), mask)
                rc1 = S.vmul(S.vadd(d0, d1, mask), inv1, mask)
                x01 = S.vmul(S.vsub(x01, rc1, mask), inv1, mask)
                x11 = S.vmul(S.vsub(x11, rc1, mask), inv1, mask)
                x21 = S.vmul(S.vsub(x21, rc1, mask), inv1, mask)
                x31 = S.vmul(S.vsub(x31, rc1, mask), inv1, mask)

                inv2 = S.vld(inv_sums_ub[1, 2, 0])
                d0 = S.vmul(x02, S.vld(xs_ub[1, 2, 0]), mask)
                S.vmula(d0, x12, S.vld(xs_ub[1, 6, 0]), mask)
                d1 = S.vmul(x22, S.vld(xs_ub[1, 10, 0]), mask)
                S.vmula(d1, x32, S.vld(xs_ub[1, 14, 0]), mask)
                rc2 = S.vmul(S.vadd(d0, d1, mask), inv2, mask)
                x02 = S.vmul(S.vsub(x02, rc2, mask), inv2, mask)
                x12 = S.vmul(S.vsub(x12, rc2, mask), inv2, mask)
                x22 = S.vmul(S.vsub(x22, rc2, mask), inv2, mask)
                x32 = S.vmul(S.vsub(x32, rc2, mask), inv2, mask)

                inv3 = S.vld(inv_sums_ub[1, 3, 0])
                d0 = S.vmul(x03, S.vld(xs_ub[1, 3, 0]), mask)
                S.vmula(d0, x13, S.vld(xs_ub[1, 7, 0]), mask)
                d1 = S.vmul(x23, S.vld(xs_ub[1, 11, 0]), mask)
                S.vmula(d1, x33, S.vld(xs_ub[1, 15, 0]), mask)
                rc3 = S.vmul(S.vadd(d0, d1, mask), inv3, mask)
                x03 = S.vmul(S.vsub(x03, rc3, mask), inv3, mask)
                x13 = S.vmul(S.vsub(x13, rc3, mask), inv3, mask)
                x23 = S.vmul(S.vsub(x23, rc3, mask), inv3, mask)
                x33 = S.vmul(S.vsub(x33, rc3, mask), inv3, mask)

                # Final softmax backward: grad = (grad - row_sum(grad * xs[0])) * xs[0]
                s00 = S.vld(xs_ub[0, 0, 0])
                s01 = S.vld(xs_ub[0, 1, 0])
                s02 = S.vld(xs_ub[0, 2, 0])
                s03 = S.vld(xs_ub[0, 3, 0])
                d0 = S.vmul(x00, s00, mask)
                S.vmula(d0, x01, s01, mask)
                d1 = S.vmul(x02, s02, mask)
                S.vmula(d1, x03, s03, mask)
                rr0 = S.vadd(d0, d1, mask)
                x00 = S.vmul(S.vsub(x00, rr0, mask), s00, mask)
                x01 = S.vmul(S.vsub(x01, rr0, mask), s01, mask)
                x02 = S.vmul(S.vsub(x02, rr0, mask), s02, mask)
                x03 = S.vmul(S.vsub(x03, rr0, mask), s03, mask)

                s10 = S.vld(xs_ub[0, 4, 0])
                s11 = S.vld(xs_ub[0, 5, 0])
                s12 = S.vld(xs_ub[0, 6, 0])
                s13 = S.vld(xs_ub[0, 7, 0])
                d0 = S.vmul(x10, s10, mask)
                S.vmula(d0, x11, s11, mask)
                d1 = S.vmul(x12, s12, mask)
                S.vmula(d1, x13, s13, mask)
                rr1 = S.vadd(d0, d1, mask)
                x10 = S.vmul(S.vsub(x10, rr1, mask), s10, mask)
                x11 = S.vmul(S.vsub(x11, rr1, mask), s11, mask)
                x12 = S.vmul(S.vsub(x12, rr1, mask), s12, mask)
                x13 = S.vmul(S.vsub(x13, rr1, mask), s13, mask)

                s20 = S.vld(xs_ub[0, 8, 0])
                s21 = S.vld(xs_ub[0, 9, 0])
                s22 = S.vld(xs_ub[0, 10, 0])
                s23 = S.vld(xs_ub[0, 11, 0])
                d0 = S.vmul(x20, s20, mask)
                S.vmula(d0, x21, s21, mask)
                d1 = S.vmul(x22, s22, mask)
                S.vmula(d1, x23, s23, mask)
                rr2 = S.vadd(d0, d1, mask)
                x20 = S.vmul(S.vsub(x20, rr2, mask), s20, mask)
                x21 = S.vmul(S.vsub(x21, rr2, mask), s21, mask)
                x22 = S.vmul(S.vsub(x22, rr2, mask), s22, mask)
                x23 = S.vmul(S.vsub(x23, rr2, mask), s23, mask)

                s30 = S.vld(xs_ub[0, 12, 0])
                s31 = S.vld(xs_ub[0, 13, 0])
                s32 = S.vld(xs_ub[0, 14, 0])
                s33 = S.vld(xs_ub[0, 15, 0])
                d0 = S.vmul(x30, s30, mask)
                S.vmula(d0, x31, s31, mask)
                d1 = S.vmul(x32, s32, mask)
                S.vmula(d1, x33, s33, mask)
                rr3 = S.vadd(d0, d1, mask)
                x30 = S.vmul(S.vsub(x30, rr3, mask), s30, mask)
                x31 = S.vmul(S.vsub(x31, rr3, mask), s31, mask)
                x32 = S.vmul(S.vsub(x32, rr3, mask), s32, mask)
                x33 = S.vmul(S.vsub(x33, rr3, mask), s33, mask)

                _store_soa_to_aos16(
                    out_ub,
                    token_block_size,
                    x00,
                    x01,
                    x02,
                    x03,
                    x10,
                    x11,
                    x12,
                    x13,
                    x20,
                    x21,
                    x22,
                    x23,
                    x30,
                    x31,
                    x32,
                    x33,
                )

            T.copy(out_ub, grad_input[token_offset, 0, 0])
