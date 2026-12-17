import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from tile_kernels.config import get_max_ub_per_vector_core
from tile_kernels.mhc.common_asc import _VEC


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
    if token_block_size <= 16:
        if token_block_size == 4:
            a0 = S.vld(flat_ub[0])
            e0, o0 = S.vdintlv(a0, a0)
            s00, s10 = S.vdintlv(e0, e0)
            s01, s11 = S.vdintlv(o0, o0)
        elif token_block_size == 8:
            e0, o0 = S.vld2(flat_ub[0], dist='DINTLV_B32')
            s00, s10 = S.vdintlv(e0, e0)
            s01, s11 = S.vdintlv(o0, o0)
        else:
            e0, o0 = S.vld2(flat_ub[0], dist='DINTLV_B32')
            e1, o1 = S.vld2(flat_ub[128], dist='DINTLV_B32')
            s00, s10 = S.vdintlv(e0, e1)
            s01, s11 = S.vdintlv(o0, o1)
        q0_0, q4_0 = S.vdintlv(s00, s00)
        q2_0, q6_0 = S.vdintlv(s10, s10)
        q1_0, q5_0 = S.vdintlv(s01, s01)
        q3_0, q7_0 = S.vdintlv(s11, s11)
        q0_1, q4_1, q2_1, q6_1, q1_1, q5_1, q3_1, q7_1 = q0_0, q4_0, q2_0, q6_0, q1_0, q5_0, q3_0, q7_0
    elif token_block_size == 32:
        e0, o0 = S.vld2(flat_ub[0], dist='DINTLV_B32')
        e1, o1 = S.vld2(flat_ub[128], dist='DINTLV_B32')
        e2, o2 = S.vld2(flat_ub[256], dist='DINTLV_B32')
        e3, o3 = S.vld2(flat_ub[384], dist='DINTLV_B32')
        s00_0, s10_0 = S.vdintlv(e0, e1)
        s00_1, s10_1 = S.vdintlv(e2, e3)
        s01_0, s11_0 = S.vdintlv(o0, o1)
        s01_1, s11_1 = S.vdintlv(o2, o3)
        q0_0, q4_0 = S.vdintlv(s00_0, s00_1)
        q2_0, q6_0 = S.vdintlv(s10_0, s10_1)
        q1_0, q5_0 = S.vdintlv(s01_0, s01_1)
        q3_0, q7_0 = S.vdintlv(s11_0, s11_1)
        q0_1, q4_1, q2_1, q6_1, q1_1, q5_1, q3_1, q7_1 = q0_0, q4_0, q2_0, q6_0, q1_0, q5_0, q3_0, q7_0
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
    elif token_block_size == 32:
        e2, e3 = S.vintlv(s00_1, s10_1)
        o2, o3 = S.vintlv(s01_1, s11_1)
        S.vst2(flat_ub[0], e0, o0)
        S.vst2(flat_ub[128], e1, o1)
        S.vst2(flat_ub[256], e2, o2)
        S.vst2(flat_ub[384], e3, o3)
    else:
        s00_2, s00_3 = S.vintlv(q0_1, q4_1)
        s10_2, s10_3 = S.vintlv(q2_1, q6_1)
        s01_2, s01_3 = S.vintlv(q1_1, q5_1)
        s11_2, s11_3 = S.vintlv(q3_1, q7_1)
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


@T.macro
def _softmax_4_soa(v0: T.Ref, v1: T.Ref, v2: T.Ref, v3: T.Ref, one, mask):
    rm = S.vmax(S.vmax(v0, v1, mask), S.vmax(v2, v3, mask), mask)
    v0 = S.vexpdif(v0, rm, mask)
    v1 = S.vexpdif(v1, rm, mask)
    v2 = S.vexpdif(v2, rm, mask)
    v3 = S.vexpdif(v3, rm, mask)
    inv = S.vdiv(one, S.vadd(S.vadd(v0, v1, mask), S.vadd(v2, v3, mask), mask), mask)
    v0 = S.vmul(v0, inv, mask)
    v1 = S.vmul(v1, inv, mask)
    v2 = S.vmul(v2, inv, mask)
    v3 = S.vmul(v3, inv, mask)


@T.macro
def _softmax_eps_4_soa(v0: T.Ref, v1: T.Ref, v2: T.Ref, v3: T.Ref, eps: float, one, mask):
    rm = S.vmax(S.vmax(v0, v1, mask), S.vmax(v2, v3, mask), mask)
    v0 = S.vexpdif(v0, rm, mask)
    v1 = S.vexpdif(v1, rm, mask)
    v2 = S.vexpdif(v2, rm, mask)
    v3 = S.vexpdif(v3, rm, mask)
    inv = S.vdiv(one, S.vadd(S.vadd(v0, v1, mask), S.vadd(v2, v3, mask), mask), mask)
    v0 = S.vadds(S.vmul(v0, inv, mask), T.float32(eps), mask)
    v1 = S.vadds(S.vmul(v1, inv, mask), T.float32(eps), mask)
    v2 = S.vadds(S.vmul(v2, inv, mask), T.float32(eps), mask)
    v3 = S.vadds(S.vmul(v3, inv, mask), T.float32(eps), mask)


@T.macro
def _norm_4_with_inv_soa(v0: T.Ref, v1: T.Ref, v2: T.Ref, v3: T.Ref, eps: float, one, mask):
    denom = S.vadds(S.vadd(S.vadd(v0, v1, mask), S.vadd(v2, v3, mask), mask), T.float32(eps), mask)
    inv = S.vdiv(one, denom, mask)
    v0 = S.vmul(v0, inv, mask)
    v1 = S.vmul(v1, inv, mask)
    v2 = S.vmul(v2, inv, mask)
    v3 = S.vmul(v3, inv, mask)
    return inv


@T.macro
def _norm_4_soa(v0: T.Ref, v1: T.Ref, v2: T.Ref, v3: T.Ref, eps: float, one, mask):
    _norm_4_with_inv_soa(v0, v1, v2, v3, eps, one, mask)


@T.macro
def _dot4_vmula_soa(g0, x0, g1, x1, g2, x2, g3, x3, d0: T.Ref, d1: T.Ref, mask):
    d0 = S.vmul(g0, x0, mask)
    S.vmula(d0, g1, x1, mask)
    d1 = S.vmul(g2, x2, mask)
    S.vmula(d1, g3, x3, mask)
    return S.vadd(d0, d1, mask)


@T.macro
def _norm_bwd_4_soa(g0: T.Ref, g1: T.Ref, g2: T.Ref, g3: T.Ref, x0, x1, x2, x3, inv, d0: T.Ref, d1: T.Ref, mask):
    proj = S.vmul(_dot4_vmula_soa(g0, x0, g1, x1, g2, x2, g3, x3, d0, d1, mask), inv, mask)
    g0 = S.vmul(S.vsub(g0, proj, mask), inv, mask)
    g1 = S.vmul(S.vsub(g1, proj, mask), inv, mask)
    g2 = S.vmul(S.vsub(g2, proj, mask), inv, mask)
    g3 = S.vmul(S.vsub(g3, proj, mask), inv, mask)


@T.macro
def _softmax_bwd_4_soa(g0: T.Ref, g1: T.Ref, g2: T.Ref, g3: T.Ref, s0, s1, s2, s3, d0: T.Ref, d1: T.Ref, mask):
    proj = _dot4_vmula_soa(g0, s0, g1, s1, g2, s2, g3, s3, d0, d1, mask)
    g0 = S.vmul(S.vsub(g0, proj, mask), s0, mask)
    g1 = S.vmul(S.vsub(g1, proj, mask), s1, mask)
    g2 = S.vmul(S.vsub(g2, proj, mask), s2, mask)
    g3 = S.vmul(S.vsub(g3, proj, mask), s3, mask)


@T.macro
def _vld_soa(ub_buf, step_idx: int, slot_idx: int, tb_stride: int):
    return S.vld(T.access_ptr(ub_buf[step_idx, slot_idx, 0], 'r', extent=tb_stride))


@T.macro
def _save_16_soa(xs_ub, step_idx: int, mask, tb_stride: int, x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33):
    for idx_i, reg in enumerate([x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33]):
        S.vsts(xs_ub[step_idx, idx_i, 0], reg, mask, extent=tb_stride)


@T.macro
def sinkhorn_fwd_tile_soa(in_ub, out_ub, repeat: int, eps: float, token_block_size: int):
    """Run one ``token_block_size`` 4x4 Sinkhorn forward tile in register-resident SoA layout.

    Shared between ``mhc_sinkhorn_fwd_asc`` and ``mhc_pre_big_fuse_fwd_asc`` so the
    fused forward path stays bitwise identical to the standalone forward kernel.
    """
    assert token_block_size in (4, 8, 16, 32, 64), f'Unsupported token_block_size: {token_block_size}'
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

    x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33 = _load_aos16_to_soa(in_ub, token_block_size)

    # Step 1: Row softmax + eps, then first column normalize
    _softmax_eps_4_soa(x00, x01, x02, x03, eps, one, mask)
    _softmax_eps_4_soa(x10, x11, x12, x13, eps, one, mask)
    _softmax_eps_4_soa(x20, x21, x22, x23, eps, one, mask)
    _softmax_eps_4_soa(x30, x31, x32, x33, eps, one, mask)

    _norm_4_soa(x00, x10, x20, x30, eps, one, mask)
    _norm_4_soa(x01, x11, x21, x31, eps, one, mask)
    _norm_4_soa(x02, x12, x22, x32, eps, one, mask)
    _norm_4_soa(x03, x13, x23, x33, eps, one, mask)

    # Step 2: repeat - 1 row + column normalize rounds
    for _step in range(repeat - 1):
        _norm_4_soa(x00, x01, x02, x03, eps, one, mask)
        _norm_4_soa(x10, x11, x12, x13, eps, one, mask)
        _norm_4_soa(x20, x21, x22, x23, eps, one, mask)
        _norm_4_soa(x30, x31, x32, x33, eps, one, mask)

        _norm_4_soa(x00, x10, x20, x30, eps, one, mask)
        _norm_4_soa(x01, x11, x21, x31, eps, one, mask)
        _norm_4_soa(x02, x12, x22, x32, eps, one, mask)
        _norm_4_soa(x03, x13, x23, x33, eps, one, mask)

    _store_soa_to_aos16(out_ub, token_block_size, x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33)


@tilelang.jit
def mhc_sinkhorn_fwd_asc(
    comb_res_mix,
    comb_res_mix_out,
    repeat: int,
    eps: float,
    token_block_size: int,
    num_vec_cores: int,
):
    """SimdVF forward 4x4 Sinkhorn in register-resident SoA layout."""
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

            with T.SimdVF():
                sinkhorn_fwd_tile_soa(comb_in_ub, comb_out_ub, repeat, eps, token_block_size)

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
    are saved in compact 32B-aligned SoA layout ``(2 * repeat, 16/4, tb_stride)``
    with a single trailing ``_VEC`` tail guard for the last 256B ``vld``, so UB
    footprint scales linearly with ``token_block_size`` instead of fixed 64-lane
    rows while Phase 2 executes zero ``vdiv`` ops and fused ``vmula`` dot products.
    """
    assert token_block_size in (4, 8, 16, 32, 64), f'Unsupported token_block_size: {token_block_size}'
    num_tokens = T.dynamic('num_tokens')
    hidden_size = T.const('hidden_size')

    grad_output: T.Tensor[(num_tokens, hidden_size, hidden_size), T.float32]
    x: T.Tensor[(num_tokens, hidden_size, hidden_size), T.float32]
    grad_input: T.Tensor[(num_tokens, hidden_size, hidden_size), T.float32]

    num_stages = 3
    tb_stride = max(token_block_size, 8)
    tail_pad = _VEC - tb_stride
    io_ub_bytes = 3 * token_block_size * 16 * T.float32.bytes * num_stages
    scratch_ub_bytes = ((repeat * 2) * (16 + 4) * tb_stride + 2 * tail_pad) * T.float32.bytes
    ub_budget = get_max_ub_per_vector_core(use_simt=False)
    assert io_ub_bytes + scratch_ub_bytes <= ub_budget, (
        f'mhc_sinkhorn_bwd_asc UB usage ({io_ub_bytes + scratch_ub_bytes} B) exceeds AIV UB budget '
        f'({ub_budget} B) for repeat={repeat}, token_block_size={token_block_size}'
    )

    with T.Kernel(num_vec_cores) as core_id:
        grad_ub = T.alloc_shared((token_block_size, hidden_size, hidden_size), T.float32)
        x_ub = T.alloc_shared((token_block_size, hidden_size, hidden_size), T.float32)
        out_ub = T.alloc_shared((token_block_size, hidden_size, hidden_size), T.float32)
        xs_raw_ub = T.alloc_shared((repeat * 2 * 16 * tb_stride + tail_pad,), T.float32)
        inv_raw_ub = T.alloc_shared((repeat * 2 * 4 * tb_stride + tail_pad,), T.float32)
        T.annotate_buffer_versions(
            {
                grad_ub: num_stages,
                x_ub: num_stages,
                out_ub: num_stages,
            }
        )
        xs_ub = T.Tensor((repeat * 2, 16, tb_stride), T.float32, data=xs_raw_ub.data, scope='shared.dyn')
        inv_sums_ub = T.Tensor((repeat * 2, 4, tb_stride), T.float32, data=inv_raw_ub.data, scope='shared.dyn')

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
                x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33 = _load_aos16_to_soa(x_ub, token_block_size)

                _softmax_4_soa(x00, x01, x02, x03, one, mask)
                _softmax_4_soa(x10, x11, x12, x13, one, mask)
                _softmax_4_soa(x20, x21, x22, x23, one, mask)
                _softmax_4_soa(x30, x31, x32, x33, one, mask)
                _save_16_soa(xs_ub, 0, mask, tb_stride, x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33)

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
                _save_16_soa(xs_ub, 1, mask, tb_stride, x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33)

                ic0 = _norm_4_with_inv_soa(x00, x10, x20, x30, eps, one, mask)
                ic1 = _norm_4_with_inv_soa(x01, x11, x21, x31, eps, one, mask)
                ic2 = _norm_4_with_inv_soa(x02, x12, x22, x32, eps, one, mask)
                ic3 = _norm_4_with_inv_soa(x03, x13, x23, x33, eps, one, mask)
                for c, ic in enumerate([ic0, ic1, ic2, ic3]):
                    S.vsts(inv_sums_ub[1, c, 0], ic, mask, extent=tb_stride)

                for step in range(repeat - 1):
                    s_row = (step + 1) * 2
                    s_col = s_row + 1

                    _save_16_soa(xs_ub, s_row, mask, tb_stride, x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33)
                    ir0 = _norm_4_with_inv_soa(x00, x01, x02, x03, eps, one, mask)
                    ir1 = _norm_4_with_inv_soa(x10, x11, x12, x13, eps, one, mask)
                    ir2 = _norm_4_with_inv_soa(x20, x21, x22, x23, eps, one, mask)
                    ir3 = _norm_4_with_inv_soa(x30, x31, x32, x33, eps, one, mask)
                    for r, ir in enumerate([ir0, ir1, ir2, ir3]):
                        S.vsts(inv_sums_ub[s_row, r, 0], ir, mask, extent=tb_stride)

                    _save_16_soa(xs_ub, s_col, mask, tb_stride, x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33)
                    ic0 = _norm_4_with_inv_soa(x00, x10, x20, x30, eps, one, mask)
                    ic1 = _norm_4_with_inv_soa(x01, x11, x21, x31, eps, one, mask)
                    ic2 = _norm_4_with_inv_soa(x02, x12, x22, x32, eps, one, mask)
                    ic3 = _norm_4_with_inv_soa(x03, x13, x23, x33, eps, one, mask)
                    for c, ic in enumerate([ic0, ic1, ic2, ic3]):
                        S.vsts(inv_sums_ub[s_col, c, 0], ic, mask, extent=tb_stride)

                # ==================== Phase 2: Backward iteration ====================
                S.mem_bar('VST_VLD')

                x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33 = _load_aos16_to_soa(grad_ub, token_block_size)
                d0 = S.alloc_var(T.float32)
                d1 = S.alloc_var(T.float32)

                for pair in range(repeat - 1):
                    s_c = 2 * repeat - 1 - 2 * pair
                    _norm_bwd_4_soa(
                        x00,
                        x10,
                        x20,
                        x30,
                        _vld_soa(xs_ub, s_c, 0, tb_stride),
                        _vld_soa(xs_ub, s_c, 4, tb_stride),
                        _vld_soa(xs_ub, s_c, 8, tb_stride),
                        _vld_soa(xs_ub, s_c, 12, tb_stride),
                        _vld_soa(inv_sums_ub, s_c, 0, tb_stride),
                        d0,
                        d1,
                        mask,
                    )
                    _norm_bwd_4_soa(
                        x01,
                        x11,
                        x21,
                        x31,
                        _vld_soa(xs_ub, s_c, 1, tb_stride),
                        _vld_soa(xs_ub, s_c, 5, tb_stride),
                        _vld_soa(xs_ub, s_c, 9, tb_stride),
                        _vld_soa(xs_ub, s_c, 13, tb_stride),
                        _vld_soa(inv_sums_ub, s_c, 1, tb_stride),
                        d0,
                        d1,
                        mask,
                    )
                    _norm_bwd_4_soa(
                        x02,
                        x12,
                        x22,
                        x32,
                        _vld_soa(xs_ub, s_c, 2, tb_stride),
                        _vld_soa(xs_ub, s_c, 6, tb_stride),
                        _vld_soa(xs_ub, s_c, 10, tb_stride),
                        _vld_soa(xs_ub, s_c, 14, tb_stride),
                        _vld_soa(inv_sums_ub, s_c, 2, tb_stride),
                        d0,
                        d1,
                        mask,
                    )
                    _norm_bwd_4_soa(
                        x03,
                        x13,
                        x23,
                        x33,
                        _vld_soa(xs_ub, s_c, 3, tb_stride),
                        _vld_soa(xs_ub, s_c, 7, tb_stride),
                        _vld_soa(xs_ub, s_c, 11, tb_stride),
                        _vld_soa(xs_ub, s_c, 15, tb_stride),
                        _vld_soa(inv_sums_ub, s_c, 3, tb_stride),
                        d0,
                        d1,
                        mask,
                    )

                    s_r = s_c - 1
                    _norm_bwd_4_soa(
                        x00,
                        x01,
                        x02,
                        x03,
                        _vld_soa(xs_ub, s_r, 0, tb_stride),
                        _vld_soa(xs_ub, s_r, 1, tb_stride),
                        _vld_soa(xs_ub, s_r, 2, tb_stride),
                        _vld_soa(xs_ub, s_r, 3, tb_stride),
                        _vld_soa(inv_sums_ub, s_r, 0, tb_stride),
                        d0,
                        d1,
                        mask,
                    )
                    _norm_bwd_4_soa(
                        x10,
                        x11,
                        x12,
                        x13,
                        _vld_soa(xs_ub, s_r, 4, tb_stride),
                        _vld_soa(xs_ub, s_r, 5, tb_stride),
                        _vld_soa(xs_ub, s_r, 6, tb_stride),
                        _vld_soa(xs_ub, s_r, 7, tb_stride),
                        _vld_soa(inv_sums_ub, s_r, 1, tb_stride),
                        d0,
                        d1,
                        mask,
                    )
                    _norm_bwd_4_soa(
                        x20,
                        x21,
                        x22,
                        x23,
                        _vld_soa(xs_ub, s_r, 8, tb_stride),
                        _vld_soa(xs_ub, s_r, 9, tb_stride),
                        _vld_soa(xs_ub, s_r, 10, tb_stride),
                        _vld_soa(xs_ub, s_r, 11, tb_stride),
                        _vld_soa(inv_sums_ub, s_r, 2, tb_stride),
                        d0,
                        d1,
                        mask,
                    )
                    _norm_bwd_4_soa(
                        x30,
                        x31,
                        x32,
                        x33,
                        _vld_soa(xs_ub, s_r, 12, tb_stride),
                        _vld_soa(xs_ub, s_r, 13, tb_stride),
                        _vld_soa(xs_ub, s_r, 14, tb_stride),
                        _vld_soa(xs_ub, s_r, 15, tb_stride),
                        _vld_soa(inv_sums_ub, s_r, 3, tb_stride),
                        d0,
                        d1,
                        mask,
                    )

                _norm_bwd_4_soa(
                    x00,
                    x10,
                    x20,
                    x30,
                    _vld_soa(xs_ub, 1, 0, tb_stride),
                    _vld_soa(xs_ub, 1, 4, tb_stride),
                    _vld_soa(xs_ub, 1, 8, tb_stride),
                    _vld_soa(xs_ub, 1, 12, tb_stride),
                    _vld_soa(inv_sums_ub, 1, 0, tb_stride),
                    d0,
                    d1,
                    mask,
                )
                _norm_bwd_4_soa(
                    x01,
                    x11,
                    x21,
                    x31,
                    _vld_soa(xs_ub, 1, 1, tb_stride),
                    _vld_soa(xs_ub, 1, 5, tb_stride),
                    _vld_soa(xs_ub, 1, 9, tb_stride),
                    _vld_soa(xs_ub, 1, 13, tb_stride),
                    _vld_soa(inv_sums_ub, 1, 1, tb_stride),
                    d0,
                    d1,
                    mask,
                )
                _norm_bwd_4_soa(
                    x02,
                    x12,
                    x22,
                    x32,
                    _vld_soa(xs_ub, 1, 2, tb_stride),
                    _vld_soa(xs_ub, 1, 6, tb_stride),
                    _vld_soa(xs_ub, 1, 10, tb_stride),
                    _vld_soa(xs_ub, 1, 14, tb_stride),
                    _vld_soa(inv_sums_ub, 1, 2, tb_stride),
                    d0,
                    d1,
                    mask,
                )
                _norm_bwd_4_soa(
                    x03,
                    x13,
                    x23,
                    x33,
                    _vld_soa(xs_ub, 1, 3, tb_stride),
                    _vld_soa(xs_ub, 1, 7, tb_stride),
                    _vld_soa(xs_ub, 1, 11, tb_stride),
                    _vld_soa(xs_ub, 1, 15, tb_stride),
                    _vld_soa(inv_sums_ub, 1, 3, tb_stride),
                    d0,
                    d1,
                    mask,
                )

                _softmax_bwd_4_soa(
                    x00,
                    x01,
                    x02,
                    x03,
                    _vld_soa(xs_ub, 0, 0, tb_stride),
                    _vld_soa(xs_ub, 0, 1, tb_stride),
                    _vld_soa(xs_ub, 0, 2, tb_stride),
                    _vld_soa(xs_ub, 0, 3, tb_stride),
                    d0,
                    d1,
                    mask,
                )
                _softmax_bwd_4_soa(
                    x10,
                    x11,
                    x12,
                    x13,
                    _vld_soa(xs_ub, 0, 4, tb_stride),
                    _vld_soa(xs_ub, 0, 5, tb_stride),
                    _vld_soa(xs_ub, 0, 6, tb_stride),
                    _vld_soa(xs_ub, 0, 7, tb_stride),
                    d0,
                    d1,
                    mask,
                )
                _softmax_bwd_4_soa(
                    x20,
                    x21,
                    x22,
                    x23,
                    _vld_soa(xs_ub, 0, 8, tb_stride),
                    _vld_soa(xs_ub, 0, 9, tb_stride),
                    _vld_soa(xs_ub, 0, 10, tb_stride),
                    _vld_soa(xs_ub, 0, 11, tb_stride),
                    d0,
                    d1,
                    mask,
                )
                _softmax_bwd_4_soa(
                    x30,
                    x31,
                    x32,
                    x33,
                    _vld_soa(xs_ub, 0, 12, tb_stride),
                    _vld_soa(xs_ub, 0, 13, tb_stride),
                    _vld_soa(xs_ub, 0, 14, tb_stride),
                    _vld_soa(xs_ub, 0, 15, tb_stride),
                    d0,
                    d1,
                    mask,
                )

                _store_soa_to_aos16(out_ub, token_block_size, x00, x01, x02, x03, x10, x11, x12, x13, x20, x21, x22, x23, x30, x31, x32, x33)

            T.copy(out_ub, grad_input[token_offset, 0, 0])
