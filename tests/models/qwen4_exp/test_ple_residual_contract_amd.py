# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""The amd PLE layer and its call site must agree on who adds the residual.

``e2414ec1db`` (#60021) changed the ROCm PLE layer and its call site together:
the rewritten layer folds ``hidden_states`` into its result and the decoder
stopped adding it. This fork keeps the pre-#60021 amd layer, so a merge that
resolves the two files on their own -- as happened -- keeps a caller that does
not add and a callee that does not either, replacing the residual stream with
the PLE contribution at the PLE layer. Every Qwen4Exp checkpoint then emits
confident garbage, so pin the pair here.

The check is deliberately direction-agnostic: either resolution is fine, only
an inconsistent pair fails.
"""

import ast
from pathlib import Path

AMD_DIR = Path(__file__).resolve().parents[3] / "vllm" / "models" / "qwen4_exp" / "amd"
PLE_LAYER_SOURCE = AMD_DIR / "ple_layer.py"
MODEL_SOURCE = AMD_DIR / "model.py"

PLE_LAYER_CLASS = "Qwen4ExpPLELayer"


def _is_self_ple_call(node: ast.expr) -> bool:
    """Whether ``node`` is a call of the form ``self.ple(...)``."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "ple"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
    )


def _names_in(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _callee_folds_the_residual() -> bool:
    """Whether ``Qwen4ExpPLELayer.forward`` returns ``hidden_states`` itself."""
    module = ast.parse(PLE_LAYER_SOURCE.read_text())
    layer = next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == PLE_LAYER_CLASS
    )
    forward = next(
        node
        for node in layer.body
        if isinstance(node, ast.FunctionDef) and node.name == "forward"
    )
    returns = [
        node.value
        for node in ast.walk(forward)
        if isinstance(node, ast.Return) and node.value is not None
    ]
    assert returns, f"{PLE_LAYER_CLASS}.forward has no return statement"
    return any("hidden_states" in _names_in(value) for value in returns)


def _caller_adds_the_residual() -> bool:
    """Whether the decoder assigns ``hidden_states + self.ple(...)``."""
    module = ast.parse(MODEL_SOURCE.read_text())
    assignments = [
        node
        for node in ast.walk(module)
        if isinstance(node, ast.Assign)
        and any(_is_self_ple_call(child) for child in ast.walk(node.value))
    ]
    assert len(assignments) == 1, (
        f"expected exactly one PLE call site in {MODEL_SOURCE.name}, "
        f"found {len(assignments)}"
    )
    value = assignments[0].value
    return isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add)


def test_ple_residual_contract_is_consistent() -> None:
    """Exactly one of the layer and its caller supplies the residual."""
    callee_folds = _callee_folds_the_residual()
    caller_adds = _caller_adds_the_residual()
    assert callee_folds != caller_adds, (
        f"PLE residual contract is inconsistent: "
        f"{PLE_LAYER_CLASS}.forward folds the residual = {callee_folds}, "
        f"the decoder call site adds it = {caller_adds}. "
        "With both false the residual stream is replaced by the PLE "
        "contribution; with both true it is added twice."
    )
