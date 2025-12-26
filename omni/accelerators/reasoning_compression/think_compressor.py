import os
from vllm.logger import init_logger
from vllm.v1.request import Request

logger = init_logger(__name__)

class ThinkCompressor:
    def __init__(self, vllm_config):
        self.enable_early_stop = False
        self.enforce_early_stopping = None
        self.think_start_token_ids = None
        self.think_stop_tag_ids = None
        self.think_end_token_ids = None
        self.tokenizer = None
        self.reasoner_early_think_stopping_tags = None
        self.reasoner_early_think_stopping_string = None
        self.reasoner_early_think_stopping_step = None
        self.reasoner_early_think_stopping_think_start_string = None
        self.tokenizer_path = None
        self.init_parameters(vllm_config)

    def init_parameters(self, vllm_config) -> None:
        if vllm_config is None or vllm_config.additional_config is None:
            return

        additional_config = vllm_config.additional_config
        self.enable_early_stop = additional_config.get("reasoner_early_think_stopping_enabled", False)
        if self.enable_early_stop is False:
            return

        # Rollback and disable all think compression features due to invalid tokenizer
        self.tokenizer_path = vllm_config.model_config.tokenizer
        if self.tokenizer_path is None or not os.path.exists(self.tokenizer_path):
            logger.warning("Tokenizer path is empty, skip think compression")
            self.enable_early_stop = False
            return

        think_stop_config = additional_config.get("reasoner_early_think_stopping_config", {})
        if think_stop_config is None or len(think_stop_config) == 0:
            raise RuntimeError(
                "reasoner_early_think_stopping_config is required when enable early think stop.")
        if ("reasoner_early_think_stopping_string" not in think_stop_config
                or "reasoner_early_think_stopping_tags" not in think_stop_config
                or "reasoner_early_think_stopping_step" not in think_stop_config):
            raise RuntimeError(
                "reasoner_early_think_stopping_string, "
                "reasoner_early_think_stopping_tags "
                "and reasoner_early_think_stopping_step is required when enable early think stop.")

        logger.info(f"think compression config: {think_stop_config}")
        self.enable_early_stop = True
        self.reasoner_early_think_stopping_think_start_string = think_stop_config.get("reasoner_early_think_stopping_think_start_string", "")
        self.reasoner_early_think_stopping_step = think_stop_config.get("reasoner_early_think_stopping_step")
        self.reasoner_early_think_stopping_string = think_stop_config.get("reasoner_early_think_stopping_string")
        self.reasoner_early_think_stopping_tags = think_stop_config.get("reasoner_early_think_stopping_tags")
        self.tokenizer = self.get_tokenizer(self.tokenizer_path)
        self.think_end_token_ids = eval(self.reasoner_early_think_stopping_string)
        self.think_stop_tag_ids = tuple(eval(self.reasoner_early_think_stopping_tags))
        if self.reasoner_early_think_stopping_think_start_string == "":
            # When this is not set, we always do early stopping
            # This is for backward compatibility
            self.enforce_early_stopping = True
        else:
            self.think_start_token_ids = tuple(
                self.tokenize_without_special_tokens(self.tokenizer, self.reasoner_early_think_stopping_think_start_string)
            )
            self.enforce_early_stopping = False


    def update_request_sampled_token_ids(self, token_ids: list[int], request: Request):
        """
        For the already sampled token ids, directly update the sampling token ids based on guided decoding info
        """
        think_stop_step = self.get_request_think_stop_step(request)
        if think_stop_step is None or think_stop_step <= 0:
            return
        num_tokens = len(token_ids)
        sampled_output_token_length = len(request.output_token_ids)
        max_cur_sampled_output_token_length = sampled_output_token_length + num_tokens
        # len(token_ids) > 1 means mtp produce multiple tokens
        has_valid_guided_tokens = False
        for offset in range(len(token_ids)):
            target_token_id = self._get_request_guided_decoding_token_id(request, offset, think_stop_step)
            if target_token_id is not None:
                token_ids[offset] = target_token_id
                has_valid_guided_tokens = True

            if target_token_id is None:
                # if force ends
                if has_valid_guided_tokens:
                    token_ids[offset] = -1
                # no ends, but the current generate tokens
                elif sampled_output_token_length > think_stop_step or \
                        max_cur_sampled_output_token_length < think_stop_step:
                    # if guided decoding is not enabled for all possible tokens, exit now to reduce overhead
                    # if guided decoding is not enabled for all possible tokens, exit now to reduce overhead
                    break

    def _get_request_guided_decoding_token_id(self, request: Request, offset=0, think_stop_step=None):
        if request.is_think_finished:
            return
        output_token_ids = request.output_token_ids
        if len(output_token_ids) <= 0:
            return None

        think_end_token_ids_in_use = self.think_end_token_ids

        if not request.is_think_started:
            if self.enforce_early_stopping:
                # For backward compatibility, some old scripts do not have think start tokens
                request.is_think_started = True
            else:
                if output_token_ids[-len(self.think_start_token_ids) :] == self.think_start_token_ids:
                    # When think start token is detected
                    request.is_think_started = True
                    request.is_think_finished = False

        if not request.is_think_started:
            # When think is not started, skip
            return None

        if output_token_ids[-len(self.think_stop_tag_ids) :] == self.think_stop_tag_ids:
            request.is_think_finished = True
            return None

        current_len = len(output_token_ids) + offset

        # Get think stop step
        if think_stop_step is None:
            think_stop_step = self.get_request_think_stop_step(request)

        if current_len < think_stop_step:
            # Reduce resource use
            return None

        # Catch over-length requests
        if current_len >= think_stop_step and current_len - think_stop_step < len(think_end_token_ids_in_use):
            tag_index = current_len - think_stop_step
            tag_idx = think_end_token_ids_in_use[tag_index]
            return tag_idx
        else:
            return None

    # need rewrite
    def get_request_think_stop_step(self, request: Request):
        # control thinking budget for each request
        if hasattr(request, "thinking_budget") and request.thinking_budget is not None:
            default_think_stop_step = request.thinking_budget
        else:
            default_think_stop_step = self.reasoner_early_think_stopping_step
        return default_think_stop_step

    def get_tokenizer(self, tokenizer_path):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

    def tokenize_without_special_tokens(self, tokenizer, text):
        """Use tokenizer to get tokenized ids (without special tokens)"""
        return tokenizer(text, add_special_tokens=False).input_ids
