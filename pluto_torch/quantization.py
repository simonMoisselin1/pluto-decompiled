"""Pluto v2 dynamic uint8 activation reference and optional training STE.

Recovered from FUN_14008bdf0; see reports/V2_STATIC_FINDINGS.md. Assumes
normal nearest-even host rounding. This is not an int8 GEMM implementation,
activation placement policy, or a claim of native-kernel bitwise parity.
"""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class QuantizedRows:
    values: torch.Tensor       # uint8, same shape as input
    scale: torch.Tensor        # float32, [..., 1]
    zero_point: torch.Tensor   # int32, [..., 1]

    def dequantize(self):
        return (self.values.float() - self.zero_point.float()) * self.scale


def quantize_rows_u8(x: torch.Tensor) -> QuantizedRows:
    """Quantize independently across the last axis, always including zero.

    Requires finite float32 input with a nonempty last dimension. For pathological
    overflow/underflow in scale computation, raises rather than claiming to
    reproduce native nonfinite integer conversion. Statistics are detached.
    """
    if x.dtype != torch.float32 or x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError('expected float32 tensor with nonempty last dimension')
    with torch.no_grad():
        if not bool(torch.isfinite(x).all()):
            raise ValueError('quantization requires finite activations')
        minimum = x.amin(dim=-1, keepdim=True).clamp_max(0)
        maximum = x.amax(dim=-1, keepdim=True).clamp_min(0)
        span = maximum - minimum
        scale = torch.where(span > 0, span / 255.0, torch.ones_like(span))
        if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
            raise ValueError('activation quantization scale overflow/underflow')
        zero = torch.round(-minimum / scale).clamp(0, 255)
        # Round BEFORE shifting: nearest-even ties are not translation invariant.
        values = (torch.round(x / scale) + zero).clamp(0, 255).to(torch.uint8)
        return QuantizedRows(values, scale, zero.to(torch.int32))


class _IdentityGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, original, quantized):
        # Avoid x + (quantized-x).detach(): cancellation can alter forward bits.
        return quantized

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


def fake_quantize_rows_u8(x: torch.Tensor, *, ste: bool = False) -> torch.Tensor:
    """Return dequantized activations; optionally use identity input gradients.

    ste=False is detached inference. ste=True is an intentionally approximate
    straight-through gradient, not the derivative of rounding/min/max. No
    observer/running statistics or learned quantization parameters are used.
    """
    dequantized = quantize_rows_u8(x).dequantize()
    return _IdentityGradient.apply(x, dequantized) if ste else dequantized
