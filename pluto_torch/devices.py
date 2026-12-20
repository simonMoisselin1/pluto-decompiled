"""Explicit device boundaries for Apple Metal, which has no float64 tensors.

The reconstructed policy intentionally normalizes categorical logits in float64.
On MPS only these small vectors and PPO scalar losses move to CPU; differentiable
copies retain gradients back to the float32 Metal network. No operator fallback
environment variable is required or enabled here.
"""
import torch


def float64_tensor(value, *, device=None, detach=False):
    """Convert after moving off MPS, never request float64 on Metal itself."""
    tensor=torch.as_tensor(value)
    if detach:tensor=tensor.detach()
    destination=tensor.device if device is None else torch.device(device)
    if destination.type=='mps':destination=torch.device('cpu')
    return tensor.to(device=destination).to(dtype=torch.float64)


def synchronize(device):
    device=torch.device(device)
    if device.type=='mps':torch.mps.synchronize()
    elif device.type=='cuda':torch.cuda.synchronize(device)
