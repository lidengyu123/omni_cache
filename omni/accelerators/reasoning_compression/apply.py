from omni.accelerators.reasoning_compression.config import ThinkCompressDict

def init_reasoner_compression_configs(vllm_config):
    ThinkCompressDict.tokenizer_path = vllm_config.model_config.tokenizer
    if vllm_config is None or vllm_config.reasoning_config is None:
        ThinkCompressDict.reasoner_early_think_stopping_enabled = 0
        return
    reasoning_config = vllm_config.reasoning_config
    if "think_end_token_ids" not in reasoning_config or "think_end_token_ids_tags" not in reasoning_config or "thinking_token_budget" not in reasoning_config:
        raise RuntimeError(
            "think_end_token_ids, think_end_token_ids_tags and thinking_token_budget is required when enable early think stop.")
    else:
        ThinkCompressDict.reasoner_early_think_stopping_enabled = 1
        ThinkCompressDict.think_start_token_ids = reasoning_config.get("think_start_token_ids")
        ThinkCompressDict.think_end_token_ids = reasoning_config.get("think_end_token_ids")
        ThinkCompressDict.think_end_token_ids_tags = reasoning_config.get("think_end_token_ids_tags")
        ThinkCompressDict.thinking_token_budget = reasoning_config.get("thinking_token_budget")
