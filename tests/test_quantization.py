import pytest
import torch
from pluto_torch.quantization import quantize_rows_u8, fake_quantize_rows_u8


def test_odd_zero_point_rounds_before_shift():
    x = torch.tensor([-1., 254., .5, 1.5, 2.5, -.5])
    q = quantize_rows_u8(x)
    assert q.scale.item() == 1
    assert q.zero_point.item() == 1
    assert q.values.tolist() == [0, 255, 1, 3, 3, 1]
    assert q.dequantize().tolist() == [-1, 254, 0, 2, 2, 0]


def test_zero_and_constant_rows_include_zero():
    x = torch.tensor([[0., 0.], [2., 2.], [-2., -2.]])
    q = quantize_rows_u8(x)
    assert q.zero_point.flatten().tolist() == [0, 0, 255]
    assert q.values.tolist() == [[0, 0], [255, 255], [0, 0]]
    assert q.scale[0].item() == 1
    torch.testing.assert_close(q.dequantize(), x, rtol=0, atol=0)


def test_rows_are_independent_with_arbitrary_leading_dims():
    x = torch.tensor([[[0., 255.], [-255., 0.]], [[0., 510.], [-510., 0.]]])
    q = quantize_rows_u8(x)
    assert q.scale.shape == (2, 2, 1)
    assert q.scale.flatten().tolist() == [1, 1, 2, 2]
    assert q.zero_point.flatten().tolist() == [0, 255, 0, 255]
    torch.testing.assert_close(q.dequantize(), x, rtol=0, atol=0)


def test_noncontiguous_rows_and_explicit_float32_division():
    x = torch.tensor([[.123, .456, -.78], [-2.3, 4.5, .67]]).T
    assert not x.is_contiguous()
    q = quantize_rows_u8(x)
    lo = x.amin(-1, keepdim=True).clamp_max(0)
    hi = x.amax(-1, keepdim=True).clamp_min(0)
    assert torch.equal(q.scale, (hi - lo) / 255.)
    assert torch.equal(q.values, quantize_rows_u8(x.contiguous()).values)


def test_ste_preserves_forward_and_identity_gradient():
    x = torch.tensor([[-1., 254., .5, 1.5]], requires_grad=True)
    y = fake_quantize_rows_u8(x, ste=True)
    assert torch.equal(y.detach(), quantize_rows_u8(x).dequantize())
    gradient = torch.tensor([[1., -2., 3., 4.]])
    (y * gradient).sum().backward()
    assert torch.equal(x.grad, gradient)
    assert not fake_quantize_rows_u8(x).requires_grad


@pytest.mark.parametrize('x', [torch.tensor([float('nan')]),
    torch.tensor([float('inf')]), torch.ones(2, dtype=torch.float64),
    torch.empty(0), torch.tensor(1.),
    torch.tensor([-torch.finfo(torch.float32).max, torch.finfo(torch.float32).max]),
    torch.tensor([0., 1e-45])])
def test_invalid_or_pathological_inputs_rejected(x):
    with pytest.raises(ValueError):
        quantize_rows_u8(x)
