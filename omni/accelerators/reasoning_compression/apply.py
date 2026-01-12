import os

from omni.accelerators.reasoning_compression.config import ThinkCompressDict

def init_reasoner_compression_configs(vllm_config):
    ThinkCompressDict.reasoner_early_think_stopping_enabled = 0
    if vllm_config is None or vllm_config.reasoning_config is None:
        return
    reasoning_config = vllm_config.reasoning_config
    ThinkCompressDict.thinking_token_budget = reasoning_config.thinking_token_budget
    ThinkCompressDict.think_start_token_ids = reasoning_config.think_start_token_ids
    ThinkCompressDict.think_end_token_ids = reasoning_config.think_end_token_ids
    ThinkCompressDict.think_start_str = reasoning_config.think_start_str
    ThinkCompressDict.think_end_str = reasoning_config.think_end_str

    tokenizer_path = vllm_config.model_config.tokenizer
    if tokenizer_path is None or not os.path.exists(tokenizer_path):
        return

    tokenizer = get_tokenizer(tokenizer_path)
    if tokenizer is None:
        return

    # tokenize str to token ids
    if not ThinkCompressDict.think_start_str is None and ThinkCompressDict.think_start_str != "":
        ThinkCompressDict.think_start_token_ids = tuple(tokenize_without_special_tokens(tokenizer, ThinkCompressDict.think_start_str))
    elif not ThinkCompressDict.think_start_token_ids is None:
        ThinkCompressDict.think_start_token_ids = tuple(ThinkCompressDict.think_start_token_ids)

    if not ThinkCompressDict.think_end_str is None and ThinkCompressDict.think_end_str != "":
        ThinkCompressDict.think_end_token_ids = tokenize_without_special_tokens(tokenizer, ThinkCompressDict.think_end_str)
    elif not ThinkCompressDict.think_end_token_ids is None:
        ThinkCompressDict.think_end_token_ids = eval(ThinkCompressDict.think_end_token_ids)

    if ThinkCompressDict.thinking_token_budget is None:
        raise RuntimeError("thinking_token_budget is required.")

    if ThinkCompressDict.think_end_token_ids is None or len(ThinkCompressDict.think_end_token_ids) == 0:
        raise RuntimeError("think_end_token_ids is required. please add think_end_str or think_end_token_ids config.")

    ThinkCompressDict.reasoner_early_think_stopping_enabled = 1

def get_tokenizer(tokenizer_path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

def tokenize_without_special_tokens(tokenizer, text):
    """Use tokenizer to get tokenized ids (without special tokens)"""
    return tokenizer(text, add_special_tokens=False).input_ids
