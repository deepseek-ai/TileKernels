import pytest
import torch

from tile_kernels.torch.swiglu import swiglu_backward


def test_swiglu_backward_reference_masks_padding_without_weights():
    x = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
    grad_out = torch.tensor([[1.0], [1.0]])
    psum = torch.tensor([1], dtype=torch.int32)

    x_grad, _ = swiglu_backward(x, grad_out, psum, None, alignment=2)

    assert x_grad[1].tolist() == [0.0, 0.0]
    assert x_grad[0].tolist() == pytest.approx([1.855341, 0.731059], rel=1e-5)
