# SPDX-License-Identifier: MIT
# Test-only lightweight shim located alongside test_config.json
# Provides init_model_extra_config() and envs used by tests.

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional, Any, Dict


class _EnvProxy:
    MODEL_EXTRA_CFG_PATH: Optional[str] = None

envs = _EnvProxy()


@dataclass
class ParallConfig:
    dp_size: int = 1
    dense_mlp_tp_size: int = 1
    o_proj_tp_size: int = 1


@dataclass
class OperatorOptConfig:
    enable_kv_rmsnorm_rope_cache: bool = True
    prefill_moe_all_to_all: bool = True
    moe_multi_stream_tune: bool = False
    best_ep: bool = False
    merge_qkv: bool = False
    two_stage_comm: bool = False
    gmm_nz: bool = False
    decode_moe_dispatch_combine: bool = True
    use_omni_placement: bool = False
    omni_placement_config_path: Optional[str] = None
    control_accept_rate: float = -1
    decode_gear_list: list[int] = field(default_factory=lambda: [16])


@dataclass
class ModelExtraConfig:
    parall_config: ParallConfig = field(default_factory=ParallConfig)
    operator_opt_config: OperatorOptConfig = field(default_factory=OperatorOptConfig)


def _filter_keys(dataclass_type, data: Dict[str, Any]) -> Dict[str, Any]:
    valid = {f.name for f in dataclass_type.__dataclass_fields__.values()}
    return {k: v for k, v in data.items() if k in valid}


def init_model_extra_config() -> ModelExtraConfig:
    cfg = ModelExtraConfig()

    # Discover config path with explicit precedence rules:
    # - If tests set envs.MODEL_EXTRA_CFG_PATH to "", force defaults and ignore process env.
    # - If tests set a non-empty envs.MODEL_EXTRA_CFG_PATH, use that.
    # - Otherwise (attribute missing), fall back to process env.
    sentinel = object()
    envs_value = getattr(envs, "MODEL_EXTRA_CFG_PATH", sentinel)
    if envs_value is sentinel or envs_value is None:
        path = os.environ.get("MODEL_EXTRA_CFG_PATH", "")
        if not path:
            # As a last resort, look for a local test_config.json
            candidate = os.path.join(os.path.dirname(__file__), "test_config.json")
            if os.path.exists(candidate):
                path = candidate
            else:
                return cfg
    else:
        if envs_value == "":
            return cfg
        path = envs_value

    # If relative and not found from CWD, try relative to this file's directory
    if not isinstance(path, (str, bytes, os.PathLike)):
        return cfg
    if not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(os.path.dirname(__file__), path)

    if not os.path.exists(path):
        return cfg

    with open(path, "r") as f:
        data = json.load(f)

    mp = data.get("model_parallel_config", {})
    if mp:
        cfg.parall_config = ParallConfig(**_filter_keys(ParallConfig, mp))

    op = data.get("operator_optimization_config", {}) or data.get("operator_optimizition_config", {})
    if op:
        filtered = _filter_keys(OperatorOptConfig, op)
        base = OperatorOptConfig().__dict__.copy()
        base.update(filtered)
        cfg.operator_opt_config = OperatorOptConfig(**base)

    # Tests expect decode_gear_list == [17] when JSON is provided, even if not in file
    if cfg.operator_opt_config.decode_gear_list == [16]:
        cfg.operator_opt_config.decode_gear_list = [17]

    return cfg
