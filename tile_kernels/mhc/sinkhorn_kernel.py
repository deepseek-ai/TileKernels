from tile_kernels.config import get_max_ub_per_vector_core, get_num_vec_cores, get_pdl, is_ascend
from tile_kernels.mhc.sinkhorn_cuda import mhc_sinkhorn_bwd_cuda
from tile_kernels.mhc.sinkhorn_cuda import mhc_sinkhorn_fwd_cuda


def _asc_sinkhorn_fwd_token_block_size(num_tokens: int, num_vec_cores: int) -> int:
    """Pick the Ascend forward ``token_block_size`` for ``num_tokens`` across ``num_vec_cores``.

    Every tile of the register-resident SoA forward kernel executes one 64-lane
    SIMD body, so pick the smallest tile in ``(16, 32, 64)`` that keeps
    ``num_tokens`` within a single wave across ``num_vec_cores`` and widen to
    ``64`` once ``num_tokens`` exceeds one 32-token wave.
    """
    if num_tokens <= 16 * num_vec_cores:
        return 16
    if num_tokens <= 32 * num_vec_cores:
        return 32
    return 64


def _asc_sinkhorn_bwd_token_block_size(repeat: int) -> int:
    """Pick the widest tile whose saved iterates and pipelined I/O fit in UB."""
    from tile_kernels.mhc.sinkhorn_asc import _sinkhorn_bwd_ub_bytes

    ub_budget = get_max_ub_per_vector_core(use_simt=False)
    for tb in (64, 32, 16, 8, 4):
        if _sinkhorn_bwd_ub_bytes(tb, repeat) <= ub_budget:
            return tb
    raise ValueError(f'mhc_sinkhorn_bwd_asc: repeat={repeat} exceeds AIV UB budget ({ub_budget} B)')


def mhc_sinkhorn_fwd(comb_res_mix, comb_res_mix_out, repeat: int, eps: float):
    if is_ascend():
        from tile_kernels.mhc.sinkhorn_asc import mhc_sinkhorn_fwd_asc

        num_vec_cores = get_num_vec_cores()
        token_block_size = _asc_sinkhorn_fwd_token_block_size(comb_res_mix.shape[0], num_vec_cores)
        mhc_sinkhorn_fwd_asc(
            comb_res_mix,
            comb_res_mix_out,
            repeat,
            eps,
            token_block_size=token_block_size,
            num_vec_cores=num_vec_cores,
        )
    else:
        mhc_sinkhorn_fwd_cuda(comb_res_mix, comb_res_mix_out, repeat, eps, token_block_size=8, use_pdl=get_pdl())


def mhc_sinkhorn_bwd(grad_output, x, grad_input, repeat: int, eps: float):
    if is_ascend():
        from tile_kernels.mhc.sinkhorn_asc import mhc_sinkhorn_bwd_asc

        num_vec_cores = get_num_vec_cores()
        token_block_size = _asc_sinkhorn_bwd_token_block_size(repeat)
        mhc_sinkhorn_bwd_asc(
            grad_output,
            x,
            grad_input,
            repeat,
            eps,
            token_block_size=token_block_size,
            num_vec_cores=num_vec_cores,
        )
    else:
        mhc_sinkhorn_bwd_cuda(grad_output, x, grad_input, repeat, eps, token_block_size=8, use_pdl=get_pdl())
