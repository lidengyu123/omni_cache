import os
import torch
import torch.nn as nn
from typing import Optional, Union, List, Dict, Tuple, Set, Iterable
from vllm.sequence import SequenceData
from vllm.v1.sample.metadata import SamplingMetadata

from omni.accelerators.reasoning_compression.config import ENV
from omni.accelerators.reasoning_compression.sequence import (
    ExtendedSequenceData,
)
from omni.accelerators.reasoning_compression.utils import (
    tokenize_without_special_tokens,
)
from omni.accelerators.reasoning_compression.generation_monitor import (
    create_monitor,
    get_tokenizer,
)

import queue
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class ThinkCompressor(nn.Module):
    def __init__(self):
        super().__init__()

        self.init_parameters()
        # Only repetition detection and verifier based think compression rely on the additional monitor
        if ENV.REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION or ENV.REASONER_EARLY_THINK_STOPPING_ENABLE_COMPRESSION:
            self.init_monitor()

        if ENV.REASONER_EARLY_THINK_STOPPING_ENABLED:
            self.init_stopping_token_ids()

    def init_parameters(self) -> None:

        self.enable_early_stop = ENV.REASONER_EARLY_THINK_STOPPING_ENABLED == 1
        self.tokenizer_path = os.environ.get("PRECHECKPOINT_PATH", None)

        # Rollback and disable all think compression features due to invalid tokenizer
        if self.tokenizer_path is None or not os.path.exists(self.tokenizer_path):
            ENV.REASONER_EARLY_THINK_STOPPING_ENABLED = False
            ENV.REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION = False
            ENV.REASONER_EARLY_THINK_STOPPING_ENABLE_COMPRESSION = False
            ENV.REASONER_EARLY_THINK_STOPPING_COMPRESSION_OVERTHINKING = False
            ENV.REASONER_EARLY_THINK_STOPPING_COMPRESSION_UNDERTHINKING = False
            self.enable_early_stop = False

        self.REASONER_EARLY_THINK_STOPPING_STEP = ENV.REASONER_EARLY_THINK_STOPPING_STEP
        self.REASONER_EARLY_THINK_STOPPING_STRING = ENV.REASONER_EARLY_THINK_STOPPING_STRING
        self.REASONER_EARLY_THINK_STOPPING_TAGS = ENV.REASONER_EARLY_THINK_STOPPING_TAGS

        print(
            "self.REASONER_EARLY_THINK_STOPPING_STEP=",
            self.REASONER_EARLY_THINK_STOPPING_STEP,
            flush=True,
        )
        print(
            "self.REASONER_EARLY_THINK_STOPPING_STRING=",
            self.REASONER_EARLY_THINK_STOPPING_STRING,
            flush=True,
        )
        print(
            "self.REASONER_EARLY_THINK_STOPPING_TAGS=",
            self.REASONER_EARLY_THINK_STOPPING_TAGS,
            flush=True,
        )
        print(
            "ENV.REASONER_EARLY_THINK_STOPPING_THINK_START_STRING",
            ENV.REASONER_EARLY_THINK_STOPPING_THINK_START_STRING,
            flush=True,
        )

        if ENV.REASONER_EARLY_THINK_STOPPING_THINK_START_STRING == "":
            # When this is not set, we always do early stopping
            # This is for backward compatibility
            self.enforce_early_stopping = True
        else:
            # convert to tuple so that it can be directly compared
            self.think_start_token_ids = tuple(
                tokenize_without_special_tokens(self.tokenizer, ENV.REASONER_EARLY_THINK_STOPPING_THINK_START_STRING)
            )
            self.enforce_early_stopping = False

        self.think_end_token_ids = eval(self.REASONER_EARLY_THINK_STOPPING_STRING)
        print("self.think_end_token_ids", self.think_end_token_ids, flush=True)

        # convert to tuple so that it can be directly compared
        self.think_stop_tag_ids = tuple(eval(self.REASONER_EARLY_THINK_STOPPING_TAGS))
        print("self.think_stop_tag_ids", self.think_stop_tag_ids, flush=True)

        self.initialized = True

    def init_monitor(self) -> None:
        """Initialize the monitor"""
        self.add_interval = 50
        self.last_accessed = 0
        (
            self.reasoner_monitor,
            self.input_queue,
            self.update_msg_queue,
            self.shared_queue_size,
        ) = create_monitor(
            check_interval=0.1,
            M=2,
            tokenizer_path=self.tokenizer_path,
        )

    def init_stopping_token_ids(self) -> None:
        """Set end token ids"""
        self.tokenizer = get_tokenizer(self.tokenizer_path)
        self.think_end_token_ids_for_repeated_conclusion = tokenize_without_special_tokens(
            self.tokenizer,
            ENV.REASONER_EARLY_THINK_STOPPING_STRING_FOR_REPEATED_CONCLUSION,
        )
        self.think_end_token_ids_for_repeated_output = tokenize_without_special_tokens(
            self.tokenizer, ENV.REASONER_EARLY_THINK_STOPPING_STRING_FOR_REPEATED_OUTPUT
        )

        self.think_end_token_ids_for_repeated_output_in_summary = [self.tokenizer.eos_token_id]
        print(
            ">>>>>>  REASONER_EARLY_THINK_STOPPING_STRING_FOR_REPEATED_CONCLUSION",
            ENV.REASONER_EARLY_THINK_STOPPING_STRING_FOR_REPEATED_CONCLUSION,
            flush=True,
        )
        print(
            ">>>>>>  think_end_token_ids_for_repeated_conclusion",
            self.think_end_token_ids_for_repeated_conclusion,
            flush=True,
        )
        print(
            ">>>>>>  REASONER_EARLY_THINK_STOPPING_STRING_FOR_REPEATED_OUTPUT",
            ENV.REASONER_EARLY_THINK_STOPPING_STRING_FOR_REPEATED_OUTPUT,
            flush=True,
        )
        print(
            ">>>>>>  think_end_token_ids_for_repeated_output",
            self.think_end_token_ids_for_repeated_output,
            flush=True,
        )
        print(
            ">>>>>>  think_end_token_ids_for_repeated_output_in_summary",
            self.think_end_token_ids_for_repeated_output_in_summary,
            flush=True,
        )

    def get_thinking_status(self, sampling_metadata: SamplingMetadata):
        """Put data into the input queue and get message from the monitor"""
        all_seq_data = []
        ref_table = {}

        # recoding the status for the whole batch
        flag_need_checking = False
        for _seq_data in sampling_metadata.seq_data:
            seq_id = _seq_data.seq_id
            ref_table[seq_id] = _seq_data
            all_seq_data.append(_seq_data)

            # request level monitoring for thinking and repetition generation
            if _seq_data.cur_seq_length - _seq_data.prev_think_checking_pos >= self.add_interval:
                _seq_data.prev_think_checking_pos = _seq_data.cur_seq_length
                flag_need_checking = True

        """
        as long as one request triggers checking,
        check the whole batch to avoid late checking when speculative decoding is enabled
        especially for ngram and SAM like many token drafting methods
        """

        if flag_need_checking:
            self.input_queue.put(all_seq_data)

        try:
            # Get message from the message queue
            while True:
                msg = self.update_msg_queue.get(block=False)
                self._process_message(ref_table, msg)
        except queue.Empty:
            pass

    def get_think_stop_step(self, seq_data: SequenceData):
        # control thinking budget for each request
        if hasattr(seq_data, "thinking_budget") and seq_data.thinking_budget is not None:
            default_think_stop_step = seq_data.thinking_budget
        else:
            default_think_stop_step = self.REASONER_EARLY_THINK_STOPPING_STEP

        if seq_data.stop_length is not None:
            if seq_data.stop_type == "repeated_output_in_summary":
                # 对summary中的终止需要特殊处理
                # 无论REASONER_EARLY_THINK_STOPPING_STEP是什么，都应该用seq_data.stop_length
                think_stop_step = seq_data.stop_length
            else:
                # 如果stop length被设置得比REASONER_EARLY_THINK_STOPPING_STEP更大，
                # 那么它之前就已经开始了硬终止，此处应当保持最小的那个
                think_stop_step = min(default_think_stop_step, seq_data.stop_length)
        else:
            think_stop_step = default_think_stop_step
        return think_stop_step

    def update_guided_decoding_info(self, seq_data, tags_to_fix) -> None:
        tags_to_fix.append(self._get_guided_decoding_token_id(seq_data))

    def update_sampled_token_ids(self, token_ids: torch.Tensor, seq_datas) -> torch.Tensor:
        """
        For the already sampled token ids, directly update the sampling token ids based on guided decoding info
        """
        num_tokens = token_ids.shape[-1]
        if token_ids.ndim == 1:
            for req_idx, _seq_data in enumerate(seq_datas):
                target_token_id = self._get_guided_decoding_token_id(_seq_data, 0)
                if target_token_id is not None:
                    token_ids[req_idx] = target_token_id
        else:
            for req_idx, _seq_data in enumerate(seq_datas):
                # handle end of guided_decoding_token_ids for speculative decoding
                has_valid_guided_tokens = False
                # record the thinking stop position and the current possible token positions to
                # reduce overhead for speculative decoding, as multiple tokens need to be checked
                think_stop_step = self.get_think_stop_step(_seq_data)
                sampled_output_token_length = len(_seq_data.output_token_ids)
                max_cur_sampled_output_token_length = sampled_output_token_length + num_tokens
                for offset in range(num_tokens):
                    target_token_id = self._get_guided_decoding_token_id(
                        _seq_data, offset, think_stop_step=think_stop_step)

                    if target_token_id is not None:
                        token_ids[req_idx, offset] = target_token_id
                        # label that guided decoding for SD is enabled
                        has_valid_guided_tokens = True
                    
                    """
                    for requests with both SD and guided decoding enabled,
                    if over-length tokens over the defined guided_decoding_token_ids, 
                    set them as invalid tokens to avoid chaos in output semantics
                    """
                    if target_token_id is None:
                        if has_valid_guided_tokens:
                            token_ids[req_idx, offset] = -1
                        elif sampled_output_token_length > think_stop_step or \
                            max_cur_sampled_output_token_length < think_stop_step:
                            # if guided decoding is not enabled for all possible tokens, exit now to reduce overhead
                            break

        return token_ids

    def _get_guided_decoding_token_id(self, seq_data, offset=0, think_stop_step=None):
        """ """
        seq_id = seq_data.seq_id

        if seq_data.is_think_finished and seq_data.stop_type != "repeated_output_in_summary":
            return None

        if seq_data.stop_type == "repeated_output" or seq_data.stop_type == "exceed_limit":
            think_end_token_ids_in_use = self.think_end_token_ids_for_repeated_output
        elif seq_data.stop_type == "repeated_output_in_summary":
            think_end_token_ids_in_use = self.think_end_token_ids_for_repeated_output_in_summary
        elif seq_data.stop_type == "repeated_output_in_no_think_mode":
            think_end_token_ids_in_use = self.think_end_token_ids_for_repeated_output_in_no_think_mode
        elif seq_data.stop_type == "repeated_conclusion":
            think_end_token_ids_in_use = self.think_end_token_ids_for_repeated_conclusion
        else:
            think_end_token_ids_in_use = self.think_end_token_ids

        prompt_token_ids = seq_data.prompt_token_ids
        output_token_ids = seq_data.output_token_ids

        if not seq_data.is_think_started:
            if self.enforce_early_stopping:
                # For backward compatibility, some old scripts do not have think start tokens
                seq_data.is_think_started = True
            else:
                if output_token_ids[-len(self.think_start_token_ids) :] == self.think_start_token_ids:
                    # When think start token is detected
                    seq_data.is_think_started = True
                    seq_data.is_think_finished = False

        if not seq_data.is_think_started:
            # When think is not started, skip
            return None

        if output_token_ids[-len(self.think_stop_tag_ids) :] == self.think_stop_tag_ids:
            seq_data.is_think_finished = True
            return None

        current_len = len(output_token_ids) + offset

        # Get think stop step
        if think_stop_step is None:
            think_stop_step = self.get_think_stop_step(seq_data)

        if current_len < think_stop_step:
            # Reduce resource use
            return None

        # Catch over-length requests
        if current_len >= think_stop_step and current_len - think_stop_step < len(think_end_token_ids_in_use):

            tag_index = current_len - think_stop_step
            tag_idx = think_end_token_ids_in_use[tag_index]
            print(
                f"PID: {os.getpid()}, seq_id {seq_id}, reason {seq_data.stop_type} current_len: {current_len}, "
                f"think_stop_step: {think_stop_step}, Appending {tag_idx} "
                f"from think_end_token_ids_in_use {think_end_token_ids_in_use}",
                flush=True,
            )
            return tag_idx
        else:
            return None

    def _process_message(self, ref_table: Dict, msg: Dict):
        """process messages from the monitor"""
        seq_id = msg["seq_id"]
        stop_length = msg["stop_length"]
        stop_type = msg.get("stop_type", "exceed_limit")

        if seq_id in ref_table:
            seq = ref_table[seq_id]
            update = False
            if seq.stop_length is None:
                update = True
            else:
                if stop_type == "repeated_output" and seq.stop_type != "repeated_output":
                    update = True
                if stop_type == "repeated_output_in_summary" and seq.stop_type != "repeated_output_in_summary":
                    update = True

            if update:
                if len(seq.output_token_ids) > stop_length:
                    stop_length = len(seq.output_token_ids)
                ref_table[seq_id].stop_length = stop_length
                ref_table[seq_id].stop_type = stop_type
                print(
                    f"Main Process: seq {seq_id} stop_length is set to {stop_length}," f" type is {stop_type}",
                    flush=True,
                )
