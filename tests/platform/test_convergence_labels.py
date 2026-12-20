from __future__ import annotations

from types import SimpleNamespace

import pytest

from neuralls.platform.reporting.convergence_plots import _build_convergence_label


@pytest.mark.parametrize(
    ("method_name", "meta", "expected"),
    [
        pytest.param(
            "neural_method",
            {"preconditioner_type": "neural", "limit_iters": 10},
            "neural_method (limit=10)",
            id="neural-shows-limit",
        ),
        pytest.param(
            "jacobi",
            {"preconditioner_type": "jacobi", "limit_iters": 10},
            "jacobi",
            id="non-neural-omits-limit",
        ),
        pytest.param(
            "neural_trace",
            {
                "residual_iters": 5,
                "applied_iters": 7,
                "preconditioner_type": "neural",
                "limit_iters": 3,
            },
            "neural_trace (tr=5, ap=7, limit=3)",
            id="trace-fields-then-limit",
        ),
        pytest.param(
            "neural_obj",
            SimpleNamespace(
                residual_iters=4,
                applied_iters=None,
                preconditioner_type="neural",
                limit_iters=2,
            ),
            "neural_obj (tr=4, ap=4, limit=2)",
            id="object-metadata",
        ),
    ],
)
def test_build_convergence_label(method_name: str, meta: object, expected: str) -> None:
    """Neural methods append their limit; trace fields come first; object metadata reads alike."""
    assert _build_convergence_label(method_name=method_name, meta=meta) == expected
