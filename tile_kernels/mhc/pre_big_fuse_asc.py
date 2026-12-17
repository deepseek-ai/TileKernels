import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


from tile_kernels.config import get_max_ub_per_vector_core
from tile_kernels.mhc.common_asc import _VEC, _load_f32, _store_f32
from tile_kernels.mhc.sinkhorn_asc import _load_aos16_to_soa, _soa_mask, _store_soa_to_aos16

_PARTIAL_VERSIONS = 2


def _partial_chunk(
    n_splits: int,
    tb: int,
    h_blk: int,
    num_stages: int,
    x_dtype: T.dtype = T.bfloat16,
    mhc: int = 4,
) -> int:
    """Largest power-of-two divisor of n_splits that fits in the remaining UB budget."""
    mhc2 = mhc * mhc
    mhc3 = mhc * 2 + mhc2
    fixed_ub = (
        (3 + mhc3) * 8 * 4
        + tb * (mhc * 2 + mhc2) * 4 * num_stages
        + tb * (mhc + 1) * h_blk * x_dtype.bytes * num_stages
        + (tb * mhc3 + 64) * 4
    )  # fmt: skip
    bytes_per_split = (tb * mhc3 + 64) * 4 * _PARTIAL_VERSIONS
    max_chunk = (get_max_ub_per_vector_core(use_simt=True) - fixed_ub) // bytes_per_split
    for chunk in (16, 8, 4, 2, 1):
        if chunk <= max_chunk and n_splits % chunk == 0:
            return chunk
    raise AssertionError(f'pre_big_fuse tile exceeds UB budget ({fixed_ub=} B)')


def _u32_index(index_i32):
    return T.reinterpret(index_i32, 'uint32x64')


@tilelang.jit
def mhc_pre_big_fuse_fwd_asc(
    gemm_out_mul,
    gemm_out_sqrsum,
    mhc_scale,
    mhc_base,
    residual,
    post_mix,
    comb_mix,
    layer_input,
    rms_eps: float,
    mhc_pre_eps: float,
    mhc_sinkhorn_eps: float,
    mhc_post_mult_value: float,
    sinkhorn_repeat: int,
    h_blk: int,
    n_splits: int,
    token_block: int,
    num_stages: int,
    num_vec_cores: int,
    x_dtype: T.dtype = T.bfloat16,
):
    """Ascend fused forward: reduce partials + RMSNorm, split mixes, Sinkhorn, pre-apply.

    Mirrors the arithmetic of the individual Ascend reference kernels
    (mhc_reduce_partials_and_rmsnorm_fwd_asc, mhc_pre_split_mixes_fwd_simd_mhc4_asc,
    mhc_sinkhorn_fwd_asc, mhc_pre_apply_mix_fwd_asc) op-for-op so the fused result
    is bitwise identical to the composed path.
    """
    num_tokens = T.dynamic('num_tokens')
    hidden = T.const('hidden')
    mhc = 4
    mhc2 = mhc * mhc
    mhc3 = mhc * 2 + mhc2
    assert mhc3 == 24
    assert x_dtype in (T.bfloat16, T.float32)
    assert h_blk % _VEC == 0 and hidden % h_blk == 0

    gemm_out_mul: T.Tensor[(n_splits, num_tokens, mhc3), T.float32]
    gemm_out_sqrsum: T.Tensor[(n_splits, num_tokens), T.float32]
    mhc_scale: T.Tensor[(3,), T.float32]
    mhc_base: T.Tensor[(mhc3,), T.float32]
    residual: T.Tensor[(num_tokens, mhc, hidden), x_dtype]
    post_mix: T.Tensor[(num_tokens, mhc), T.float32]
    comb_mix: T.Tensor[(num_tokens, mhc2), T.float32]
    layer_input: T.Tensor[(num_tokens, hidden), x_dtype]

    tb = token_block
    num_hidden_tiles = hidden // h_blk
    num_chunks = h_blk // _VEC
    # Same compile-time fp32 constant as the reference reduce kernel.
    inv_rms_group_size = T.float32(1.0 / (mhc * hidden))

    compact_vregs = tb * mhc3 // _VEC
    assert tb * mhc3 % _VEC == 0, 'Ascend big fuse expects token_block * mhc3 divisible by 64'
    partial_chunk = _partial_chunk(n_splits, tb, h_blk, num_stages, x_dtype, mhc)
    n_partial_chunks = n_splits // partial_chunk

    with T.Kernel(num_vec_cores) as core_id:
        scale_ub = T.alloc_shared((3, 8), T.float32)
        base_ub = T.alloc_shared((mhc3, 8), T.float32)
        gmul_ub = T.alloc_shared((partial_chunk, tb, mhc3), T.float32)
        gsq_ub = T.alloc_shared((partial_chunk, 64), T.float32)
        acc_ub = T.alloc_shared((tb * mhc3,), T.float32)
        sq_acc_ub = T.alloc_shared((64,), T.float32)
        pre_ub = T.alloc_shared((tb, mhc), T.float32)
        post_ub = T.alloc_shared((tb, mhc), T.float32)
        comb_in_ub = T.alloc_shared((tb, mhc2), T.float32)
        x_ub = T.alloc_shared((tb, mhc, h_blk), x_dtype)
        layer_input_ub = T.alloc_shared((tb, h_blk), x_dtype)
        T.annotate_buffer_versions(
            {
                gmul_ub: _PARTIAL_VERSIONS,
                gsq_ub: _PARTIAL_VERSIONS,
                acc_ub: 1,
                sq_acc_ub: 1,
                pre_ub: num_stages,
                post_ub: num_stages,
                comb_in_ub: num_stages,
                x_ub: num_stages,
                layer_input_ub: num_stages,
            }
        )

        with T.SimtVF(threads=32):
            for i in T.Parallel(3):
                scale_ub[i, 0] = mhc_scale[i]
            for i in T.Parallel(mhc3):
                base_ub[i, 0] = mhc_base[i]

        for pid in T.Persistent(
            [T.ceildiv(num_tokens, tb)],
            num_vec_cores,
            core_id,
            group_size=1,
            num_stages=num_stages,
        ):
            token_base = pid * tb
            with T.SimdVF():
                mask_r = S.pset(32)
                zero_r = S.vdup(T.float32(0.0), T.float32, mask_r)
                for v in T.unroll(compact_vregs, explicit=True):
                    S.vsts(acc_ub[v * _VEC], zero_r, mask_r, 'NORM_B32')
                S.vsts(sq_acc_ub[0], zero_r, mask_r, 'NORM_B32')
                S.mem_bar('VST_VLD')

            for chunk_idx in T.serial(n_partial_chunks):
                split_base = chunk_idx * partial_chunk
                T.copy(
                    gemm_out_mul[split_base : split_base + partial_chunk, token_base : token_base + tb, 0:mhc3],
                    gmul_ub,
                )
                T.copy(
                    gemm_out_sqrsum[split_base : split_base + partial_chunk, token_base : token_base + tb],
                    gsq_ub[:, :tb],
                )

                with T.SimdVF():
                    mask_r = S.pset(32)
                    lane_r = S.vci(T.int32(0), T.int32)
                    mask_tok = S.vcmps(lane_r, T.int32(tb), mask_r, 'lt')
                    acc = S.alloc_local((compact_vregs,), T.float32)
                    acc_sq = S.alloc_var(T.float32)
                    for vec_idx in T.unroll(compact_vregs, explicit=True):
                        acc[vec_idx] = S.vld(acc_ub[vec_idx * _VEC])
                    acc_sq = S.vld(sq_acc_ub[0])

                    for local_split in range(partial_chunk):
                        for vec_idx in T.unroll(compact_vregs, explicit=True):
                            acc[vec_idx] = S.vadd(
                                acc[vec_idx],
                                S.vld(gmul_ub[local_split, (vec_idx * _VEC) // mhc3, (vec_idx * _VEC) % mhc3]),
                                mask_r,
                            )
                        acc_sq = S.vadd(acc_sq, S.vld(gsq_ub[local_split, 0]), mask_tok)

                    for vec_idx in T.unroll(compact_vregs, explicit=True):
                        S.vsts(acc_ub[vec_idx * _VEC], acc[vec_idx], mask_r, 'NORM_B32')
                    if chunk_idx == n_partial_chunks - 1:
                        ones_r = S.vdup(T.float32(1), T.float32, mask_r)
                        inv_group_r = S.vdup(inv_rms_group_size, T.float32, mask_r)
                        acc_sq = S.vdiv(
                            ones_r,
                            S.vsqrt(S.vadds(S.vmul(acc_sq, inv_group_r, mask_r), T.float32(rms_eps), mask_r), mask_r),
                            mask_r,
                        )
                    S.vsts(sq_acc_ub[0], acc_sq, mask_r, 'NORM_B32')
                    S.mem_bar('VST_VLD')

            ##################################################################
            # _mhc_pre_split_mixes_fwd + _mhc_sinkhorn_fwd
            with T.SimdVF():
                mask = S.pset(32)
                ones = S.vdup(T.float32(1), T.float32, mask)
                zeros = S.vdup(T.float32(0), T.float32, mask)
                rms_values = S.vld(sq_acc_ub[0])

                ##################################################################
                # Split mixes into pre/post/comb (copied from
                # pre_split_mixes_fwd_simd_mhc4_asc, adjusted for tb tokens).
                idx = S.vci(T.int32(0), T.int32)
                col3 = S.vand(idx, S.vdup(T.int32(3), T.int32, mask), mask)
                col15 = S.vand(idx, S.vdup(T.int32(15), T.int32, mask), mask)
                scale0 = S.vld(scale_ub[0, 0], dist='BRC_B32')
                scale1 = S.vld(scale_ub[1, 0], dist='BRC_B32')
                scale2 = S.vld(scale_ub[2, 0], dist='BRC_B32')
                pre_base_vec = S.alloc_var(T.float32)
                post_base_vec = S.alloc_var(T.float32)
                comb_base_vec = S.alloc_var(T.float32)
                pre_base_vec = zeros
                post_base_vec = zeros
                comb_base_vec = zeros
                for base_id in range(mhc):
                    base_mask = S.vcmps(col3, T.int32(base_id), mask, 'eq')
                    pre_base_vec = S.vsel(S.vld(base_ub[base_id, 0], dist='BRC_B32'), pre_base_vec, base_mask)
                    post_base_vec = S.vsel(S.vld(base_ub[base_id + mhc, 0], dist='BRC_B32'), post_base_vec, base_mask)
                for base_id in range(mhc2):
                    base_mask = S.vcmps(col15, T.int32(base_id), mask, 'eq')
                    comb_base_vec = S.vsel(
                        S.vld(base_ub[base_id + mhc * 2, 0], dist='BRC_B32'),
                        comb_base_vec,
                        base_mask,
                    )

                # pre/post: 16 tokens per VR (4 lanes each)
                for vec_id in range(tb // 16):
                    token = S.vadd(S.vshrs(idx, T.int32(2), mask), S.vdup(T.int32(vec_id * 16), T.int32, mask), mask)
                    rms_val = S.vselr(rms_values, token)
                    token_offset = S.vadd(S.vshls(token, T.int32(4), mask), S.vshls(token, T.int32(3), mask), mask)
                    pre_index = S.vadd(token_offset, col3, mask)
                    post_index = S.vadds(pre_index, T.int32(4), mask)

                    pre_val = S.vadd(
                        S.vmul(S.vmul(S.vgather2(acc_ub[0], _u32_index(pre_index), mask), rms_val, mask), scale0, mask),
                        pre_base_vec,
                        mask,
                    )
                    pre_sig = S.vdiv(ones, S.vadds(S.vexpdif(zeros, pre_val, mask), T.float32(1), mask), mask)
                    S.vsts(pre_ub[vec_id * 16, 0], S.vadds(pre_sig, T.float32(mhc_pre_eps), mask), mask, 'NORM_B32')

                    post_val = S.vadd(
                        S.vmul(S.vmul(S.vgather2(acc_ub[0], _u32_index(post_index), mask), rms_val, mask), scale1, mask),
                        post_base_vec,
                        mask,
                    )
                    post_sig = S.vdiv(ones, S.vadds(S.vexpdif(zeros, post_val, mask), T.float32(1), mask), mask)
                    S.vsts(
                        post_ub[vec_id * 16, 0],
                        S.vmuls(post_sig, T.float32(mhc_post_mult_value), mask),
                        mask,
                        'NORM_B32',
                    )

                # comb: 4 tokens per VR (16 lanes each)
                for vec_id in range(tb // 4):
                    token = S.vadd(S.vshrs(idx, T.int32(4), mask), S.vdup(T.int32(vec_id * 4), T.int32, mask), mask)
                    rms_val = S.vselr(rms_values, token)
                    token_offset = S.vadd(S.vshls(token, T.int32(4), mask), S.vshls(token, T.int32(3), mask), mask)
                    comb_index = S.vadd(S.vadds(token_offset, T.int32(8), mask), col15, mask)
                    comb_val = S.vadd(
                        S.vmul(S.vmul(S.vgather2(acc_ub[0], _u32_index(comb_index), mask), rms_val, mask), scale2, mask),
                        comb_base_vec,
                        mask,
                    )
                    S.vsts(comb_in_ub[vec_id * 4, 0], comb_val, mask, 'NORM_B32')

                S.mem_bar('VST_VLD')

                ##################################################################
                # _mhc_sinkhorn_fwd (register-resident SoA layout, matching sinkhorn_asc)
                assert tb in (4, 8, 16, 32, 64), f'Unsupported token_block for SoA Sinkhorn: {tb}'
                mask_sink = _soa_mask(tb)
                one_sink = S.vdup(T.float32(1.0), T.float32, mask_sink)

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
                ) = _load_aos16_to_soa(comb_in_ub, tb)

                m0 = S.vmax(S.vmax(x00, x01, mask_sink), S.vmax(x02, x03, mask_sink), mask_sink)
                m1 = S.vmax(S.vmax(x10, x11, mask_sink), S.vmax(x12, x13, mask_sink), mask_sink)
                m2 = S.vmax(S.vmax(x20, x21, mask_sink), S.vmax(x22, x23, mask_sink), mask_sink)
                m3 = S.vmax(S.vmax(x30, x31, mask_sink), S.vmax(x32, x33, mask_sink), mask_sink)

                x00 = S.vexpdif(x00, m0, mask_sink)
                x01 = S.vexpdif(x01, m0, mask_sink)
                x02 = S.vexpdif(x02, m0, mask_sink)
                x03 = S.vexpdif(x03, m0, mask_sink)
                x10 = S.vexpdif(x10, m1, mask_sink)
                x11 = S.vexpdif(x11, m1, mask_sink)
                x12 = S.vexpdif(x12, m1, mask_sink)
                x13 = S.vexpdif(x13, m1, mask_sink)
                x20 = S.vexpdif(x20, m2, mask_sink)
                x21 = S.vexpdif(x21, m2, mask_sink)
                x22 = S.vexpdif(x22, m2, mask_sink)
                x23 = S.vexpdif(x23, m2, mask_sink)
                x30 = S.vexpdif(x30, m3, mask_sink)
                x31 = S.vexpdif(x31, m3, mask_sink)
                x32 = S.vexpdif(x32, m3, mask_sink)
                x33 = S.vexpdif(x33, m3, mask_sink)

                ir0 = S.vdiv(one_sink, S.vadd(S.vadd(x00, x01, mask_sink), S.vadd(x02, x03, mask_sink), mask_sink), mask_sink)
                ir1 = S.vdiv(one_sink, S.vadd(S.vadd(x10, x11, mask_sink), S.vadd(x12, x13, mask_sink), mask_sink), mask_sink)
                ir2 = S.vdiv(one_sink, S.vadd(S.vadd(x20, x21, mask_sink), S.vadd(x22, x23, mask_sink), mask_sink), mask_sink)
                ir3 = S.vdiv(one_sink, S.vadd(S.vadd(x30, x31, mask_sink), S.vadd(x32, x33, mask_sink), mask_sink), mask_sink)

                x00 = S.vadds(S.vmul(x00, ir0, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)
                x01 = S.vadds(S.vmul(x01, ir0, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)
                x02 = S.vadds(S.vmul(x02, ir0, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)
                x03 = S.vadds(S.vmul(x03, ir0, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)
                x10 = S.vadds(S.vmul(x10, ir1, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)
                x11 = S.vadds(S.vmul(x11, ir1, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)
                x12 = S.vadds(S.vmul(x12, ir1, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)
                x13 = S.vadds(S.vmul(x13, ir1, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)
                x20 = S.vadds(S.vmul(x20, ir2, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)
                x21 = S.vadds(S.vmul(x21, ir2, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)
                x22 = S.vadds(S.vmul(x22, ir2, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)
                x23 = S.vadds(S.vmul(x23, ir2, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)
                x30 = S.vadds(S.vmul(x30, ir3, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)
                x31 = S.vadds(S.vmul(x31, ir3, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)
                x32 = S.vadds(S.vmul(x32, ir3, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)
                x33 = S.vadds(S.vmul(x33, ir3, mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink)

                ic0 = S.vdiv(
                    one_sink,
                    S.vadds(S.vadd(S.vadd(x00, x10, mask_sink), S.vadd(x20, x30, mask_sink), mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink),
                    mask_sink,
                )
                ic1 = S.vdiv(
                    one_sink,
                    S.vadds(S.vadd(S.vadd(x01, x11, mask_sink), S.vadd(x21, x31, mask_sink), mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink),
                    mask_sink,
                )
                ic2 = S.vdiv(
                    one_sink,
                    S.vadds(S.vadd(S.vadd(x02, x12, mask_sink), S.vadd(x22, x32, mask_sink), mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink),
                    mask_sink,
                )
                ic3 = S.vdiv(
                    one_sink,
                    S.vadds(S.vadd(S.vadd(x03, x13, mask_sink), S.vadd(x23, x33, mask_sink), mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink),
                    mask_sink,
                )

                x00 = S.vmul(x00, ic0, mask_sink)
                x10 = S.vmul(x10, ic0, mask_sink)
                x20 = S.vmul(x20, ic0, mask_sink)
                x30 = S.vmul(x30, ic0, mask_sink)
                x01 = S.vmul(x01, ic1, mask_sink)
                x11 = S.vmul(x11, ic1, mask_sink)
                x21 = S.vmul(x21, ic1, mask_sink)
                x31 = S.vmul(x31, ic1, mask_sink)
                x02 = S.vmul(x02, ic2, mask_sink)
                x12 = S.vmul(x12, ic2, mask_sink)
                x22 = S.vmul(x22, ic2, mask_sink)
                x32 = S.vmul(x32, ic2, mask_sink)
                x03 = S.vmul(x03, ic3, mask_sink)
                x13 = S.vmul(x13, ic3, mask_sink)
                x23 = S.vmul(x23, ic3, mask_sink)
                x33 = S.vmul(x33, ic3, mask_sink)

                for _step in range(sinkhorn_repeat - 1):
                    ir0 = S.vdiv(
                        one_sink,
                        S.vadds(S.vadd(S.vadd(x00, x01, mask_sink), S.vadd(x02, x03, mask_sink), mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink),
                        mask_sink,
                    )
                    ir1 = S.vdiv(
                        one_sink,
                        S.vadds(S.vadd(S.vadd(x10, x11, mask_sink), S.vadd(x12, x13, mask_sink), mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink),
                        mask_sink,
                    )
                    ir2 = S.vdiv(
                        one_sink,
                        S.vadds(S.vadd(S.vadd(x20, x21, mask_sink), S.vadd(x22, x23, mask_sink), mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink),
                        mask_sink,
                    )
                    ir3 = S.vdiv(
                        one_sink,
                        S.vadds(S.vadd(S.vadd(x30, x31, mask_sink), S.vadd(x32, x33, mask_sink), mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink),
                        mask_sink,
                    )

                    x00 = S.vmul(x00, ir0, mask_sink)
                    x01 = S.vmul(x01, ir0, mask_sink)
                    x02 = S.vmul(x02, ir0, mask_sink)
                    x03 = S.vmul(x03, ir0, mask_sink)
                    x10 = S.vmul(x10, ir1, mask_sink)
                    x11 = S.vmul(x11, ir1, mask_sink)
                    x12 = S.vmul(x12, ir1, mask_sink)
                    x13 = S.vmul(x13, ir1, mask_sink)
                    x20 = S.vmul(x20, ir2, mask_sink)
                    x21 = S.vmul(x21, ir2, mask_sink)
                    x22 = S.vmul(x22, ir2, mask_sink)
                    x23 = S.vmul(x23, ir2, mask_sink)
                    x30 = S.vmul(x30, ir3, mask_sink)
                    x31 = S.vmul(x31, ir3, mask_sink)
                    x32 = S.vmul(x32, ir3, mask_sink)
                    x33 = S.vmul(x33, ir3, mask_sink)

                    ic0 = S.vdiv(
                        one_sink,
                        S.vadds(S.vadd(S.vadd(x00, x10, mask_sink), S.vadd(x20, x30, mask_sink), mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink),
                        mask_sink,
                    )
                    ic1 = S.vdiv(
                        one_sink,
                        S.vadds(S.vadd(S.vadd(x01, x11, mask_sink), S.vadd(x21, x31, mask_sink), mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink),
                        mask_sink,
                    )
                    ic2 = S.vdiv(
                        one_sink,
                        S.vadds(S.vadd(S.vadd(x02, x12, mask_sink), S.vadd(x22, x32, mask_sink), mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink),
                        mask_sink,
                    )
                    ic3 = S.vdiv(
                        one_sink,
                        S.vadds(S.vadd(S.vadd(x03, x13, mask_sink), S.vadd(x23, x33, mask_sink), mask_sink), T.float32(mhc_sinkhorn_eps), mask_sink),
                        mask_sink,
                    )

                    x00 = S.vmul(x00, ic0, mask_sink)
                    x10 = S.vmul(x10, ic0, mask_sink)
                    x20 = S.vmul(x20, ic0, mask_sink)
                    x30 = S.vmul(x30, ic0, mask_sink)
                    x01 = S.vmul(x01, ic1, mask_sink)
                    x11 = S.vmul(x11, ic1, mask_sink)
                    x21 = S.vmul(x21, ic1, mask_sink)
                    x31 = S.vmul(x31, ic1, mask_sink)
                    x02 = S.vmul(x02, ic2, mask_sink)
                    x12 = S.vmul(x12, ic2, mask_sink)
                    x22 = S.vmul(x22, ic2, mask_sink)
                    x32 = S.vmul(x32, ic2, mask_sink)
                    x03 = S.vmul(x03, ic3, mask_sink)
                    x13 = S.vmul(x13, ic3, mask_sink)
                    x23 = S.vmul(x23, ic3, mask_sink)
                    x33 = S.vmul(x33, ic3, mask_sink)

                _store_soa_to_aos16(
                    comb_in_ub,
                    tb,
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

            T.copy(post_ub[:, 0:mhc], post_mix[token_base : token_base + tb, 0:mhc])
            T.copy(comb_in_ub, comb_mix[token_base : token_base + tb, 0:mhc2])

            ##################################################################
            # _mhc_pre_apply_mix_fwd
            for i0_h in T.Pipelined(num_hidden_tiles, num_stages=2):
                T.copy(
                    residual[
                        token_base : token_base + tb,
                        0:mhc,
                        i0_h * h_blk : (i0_h + 1) * h_blk,
                    ],
                    x_ub,
                )
                with T.SimdVF():
                    mix_reg = S.alloc_local((mhc,), T.float32)
                    xs = S.alloc_local((mhc,), T.float32)
                    acc = S.alloc_var(T.float32)
                    for t in T.serial(tb):
                        for m in T.unroll(mhc, explicit=True):
                            mix_reg[m] = S.vld(pre_ub[t, m], dist='BRC_B32')
                        for c in T.serial(num_chunks):
                            col = c * _VEC
                            for m in T.unroll(mhc, explicit=True):
                                xs[m] = _load_f32(x_ub[t, m, col])
                            acc = S.vmul(xs[0], mix_reg[0])
                            for m in T.unroll(mhc - 1, explicit=True):
                                S.vmula(acc, xs[m + 1], mix_reg[m + 1])
                            _store_f32(layer_input_ub[t, col], acc)

                T.copy(
                    layer_input_ub,
                    layer_input[
                        token_base : token_base + tb,
                        i0_h * h_blk : (i0_h + 1) * h_blk,
                    ],
                )
