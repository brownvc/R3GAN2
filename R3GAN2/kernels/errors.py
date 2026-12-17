# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The one exception type of the kernel package's public boundary.

``UnsupportedOperation`` is raised by every public entry for a request outside the training contract
BEFORE any operand is prepared or any kernel is launched.  The package never substitutes
another algorithm for an unsupported request.  Build / load / launch failures propagate as their own exceptions
(``KernelBuildFailure`` from ``build/``, ``RuntimeError`` from the native bindings).
"""


class UnsupportedOperation(RuntimeError):
    """The requested operation is outside the supported training contract (cell, device, dtype, layout, gain,
    slope, cache compatibility or configuration): nothing was launched and the caller must not expect a result."""


def guard_parameter_derivative(value, *dependencies):
    """Keep a first derivative's value, but explicitly refuse differentiating it.

    R1 constructs the input derivative graph. Autograd can also ask a Function for
    unused parameter derivatives during that traversal. Those values remain valid
    first derivatives; treating their native calculations as differentiable would
    silently lose terms. Attach an error boundary instead.
    """
    import torch
    if value is None or not torch.is_grad_enabled():
        return value

    class _UnsupportedParameterDerivative(torch.autograd.Function):
        @staticmethod
        def forward(ctx, result, *inputs):
            return result

        @staticmethod
        def backward(ctx, grad):
            raise UnsupportedOperation("higher derivatives of ordinary parameter gradients are unsupported; "
                                       "the supported second derivative is the input-VJP backward used by R1")

    return _UnsupportedParameterDerivative.apply(value, *dependencies)


def first_order_only(what: str) -> None:
    """Reject graph construction through a native backward before preparing any cotangent."""
    import torch
    if torch.is_grad_enabled():
        raise UnsupportedOperation(f"{what}: differentiating the native backward again (create_graph=True) is "
                                   "unsupported; the supported R1 path uses the explicit VJP and its first-order backward")
