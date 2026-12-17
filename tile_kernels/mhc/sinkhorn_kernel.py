from tile_kernels.config import get_num_vec_cores, get_pdl, is_ascend
from tile_kernels.mhc.sinkhorn_cuda import mhc_sinkhorn_bwd_cuda
from tile_kernels.mhc.sinkhorn_cuda import mhc_sinkhorn_fwd_cuda


def _asc_sinkhorn_fwd_token_block_size(num_tokens: int, num_vec_cores: int) -> int:
    """Pick the Ascend forward ``token_block_size`` for ``num_tokens`` across ``num_vec_cores``.

    When ``num_tokens <= 4 * num_vec_cores``, a single wave of 4-token packed
    AoS blocks covers every token without paying the AoS<->SoA permutation cost.
    Above one 4-token wave, switch to the register-resident SoA path and widen
    ``token_block_size`` up to 64 lanes while keeping every vector core busy.
    """
    if num_tokens <= 4 * num_vec_cores:
        return 4
    if num_tokens <= 16 * num_vec_cores:
        return 16
    if num_tokens <= 32 * num_vec_cores:
        return 32
    return 64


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

        mhc_sinkhorn_bwd_asc(
            grad_output,
            x,
            grad_input,
            repeat,
            eps,
            token_block_size=64,
            num_vec_cores=get_num_vec_cores(),
        )
    else:
        mhc_sinkhorn_bwd_cuda(grad_output, x, grad_input, repeat, eps, token_block_size=8, use_pdl=get_pdl())
