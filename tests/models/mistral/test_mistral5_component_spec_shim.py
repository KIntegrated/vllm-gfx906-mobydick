# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
"""The gfx906 shim for upstream's component-sharded Mamba state.

`create_conv_temporal_state_spec` exists upstream to name a conv state's parts
(Q/K/V) as separate components so each can be sharded across TP. That layout
needs `ComponentSpec`/`MultiComponentSpec`/`ConvComponentSpec` from trunk's
`v1/kv_cache_interface.py`, which this fork's 0.35 base does not have. The shim
is valid exactly when there is one rank to lay the state out on, and must refuse
anything else rather than silently producing a wrong layout.
"""

from unittest.mock import patch

import pytest

from vllm.model_executor.layers.mamba import mamba_utils


class _Spec:
    """Stand-in: the shim only returns it or refuses."""

    def __init__(self):
        self.shapes = ((16, 8), (16, 4))
        self.dtypes = (None, None)


def _call(spec, tp_size):
    with patch.object(mamba_utils, "get_tensor_model_parallel_world_size", lambda: tp_size):
        return mamba_utils.create_conv_temporal_state_spec(spec, {"q": 8, "k": 8})


def test_tp1_returns_the_spec_unchanged():
    spec = _Spec()
    # One rank has nothing to shard, so the unsharded spec is the same state.
    assert _call(spec, 1) is spec


def test_multi_rank_refuses_instead_of_laying_out_wrongly():
    with pytest.raises(NotImplementedError, match="not ported to this fork"):
        _call(_Spec(), 2)
    with pytest.raises(NotImplementedError):
        _call(_Spec(), 4)
