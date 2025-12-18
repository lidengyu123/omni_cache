import os
import sys
import threading
import time
import re
from concurrent.futures import ThreadPoolExecutor
import requests
import json
import multiprocessing
import numpy as np
import random
from typing import Optional, Union, List, Dict, Tuple, Set, Iterable
from vllm.sequence import SequenceData

from omni.accelerators.reasoning_compression.utils import (
    extract_last_sentences_str_from_thought,
)
from omni.accelerators.reasoning_compression.config import ENV
from omni.accelerators.reasoning_compression.repetition_detector import (
    TokenRepeatDetector,
    get_env_params,
)


FLAG_VERIFIER_IS_REASONER = True


def get_tokenizer(tokenizer_path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)


def call_verifier(prompt: str, request_url: str):
    if FLAG_VERIFIER_IS_REASONER:
        prompt = "[unused9]系统：[unused10][unused9]用户：{} /no_think"\
            "[unused10][unused9]助手：[unused16]\n\n[unused17]\n".format(
                prompt
            )
    # 耗时计算（例如调用远程接口）
    data = {
        "model": "pangu_auto",
        "prompt": prompt,
        "max_tokens": 1,
        "logprobs": 4,
    }
    payload = json.dumps(data)

    headers = {
        "Content-Type": "application/json",
        "X-Apig-AppCode": "c30f69e6162b47e08d40a213f9a3d005646d20a833bd4259a390b6ce816920a0",
    }

    response = requests.request(
        "POST",
        url=request_url,
        headers=headers,
        data=payload,
        verify=False,
        stream=False,
    )

    json_data = response.json()
    return json_data


def verify_answer_exist(
    question: str,
    seq: SequenceData,
    prompt_template: str,
    prompt_prefix: str,
    prompt_suffix: str,
    request_url: str,
):
    """
    An asynchronous function that checks whether an answer has already been reached in this chain of thought.
    """

    reward_type = "threshold"

    cur_last_sentence = seq

    prompt = prompt_template

    if prompt_prefix is not None:
        prompt = prompt_prefix + prompt

    prompt = prompt.replace("[QUESTION_PLACEHOLDER]", question).replace("[CONTENT_PLACEHOLDER]", cur_last_sentence)

    prompt = prompt.replace("</think>", "")

    if prompt_suffix is not None:
        prompt = prompt + prompt_suffix

    json_data = call_verifier(prompt, request_url)

    all_logprobs = json_data["choices"][0]["logprobs"]["top_logprobs"][0]

    if reward_type == "threshold":
        yes_prob = np.exp(all_logprobs["Yes"])
        res = yes_prob >= 0.1
        return res
    elif reward_type == "compare":
        yes_prob = np.exp(all_logprobs["Yes"])
        no_prob = np.exp(all_logprobs["No"])
        res = yes_prob >= no_prob
        return res
    else:
        return False


def get_reward_score(
    question: str,
    seq1: str,
    seq2: str,
    prompt_template: str,
    prompt_prefix: str,
    prompt_suffix: str,
    request_url: str,
):
    """
    An asynchronous function that computes scores for adjacent subsequence
    pairs by sending an API request and returning the result.
    """

    reward_type = "compare"

    prev_last_sentence = extract_last_sentences_str_from_thought(seq1, num_last_several_sentences=3)

    cur_last_sentence = extract_last_sentences_str_from_thought(seq2, num_last_several_sentences=3)

    prompt = prompt_template

    if prompt_prefix is not None:
        prompt = prompt_prefix + prompt

    prompt = (
        prompt.replace("[QUESTION_PLACEHOLDER]", question)
        .replace(
            "[ANSWER1_PLACEHOLDER]",
            (prev_last_sentence if prev_last_sentence.endswith((",", ".", "?", "!")) else prev_last_sentence + "."),
        )
        .replace(
            "[ANSWER2_PLACEHOLDER]",
            (cur_last_sentence if cur_last_sentence.endswith((",", ".", "?", "!")) else cur_last_sentence + "."),
        )
    )

    prompt = prompt.replace("</think>", "")

    if prompt_suffix is not None:
        prompt = prompt + prompt_suffix

    json_data = call_verifier(prompt, request_url)

    all_logprobs = json_data["choices"][0]["logprobs"]["top_logprobs"][0]
    if reward_type == "threshold":
        yes_prob = np.exp(all_logprobs["Yes"])
        res = yes_prob >= 0.1
        return res
    elif reward_type == "compare":
        yes_prob = np.exp(all_logprobs["Yes"]) + np.exp(all_logprobs["yes"])
        no_prob = np.exp(all_logprobs["No"]) + np.exp(all_logprobs["no"])
        res = yes_prob >= no_prob
        return res
    else:
        return False


def extract_last_user_message(chat_text: str) -> str:
    """
    Extract the most recent user input from a multi-turn conversation string wrapped by chat_template.

    Args:
        chat_text: The complete conversation text generated according to
            the template (including system/assistant/tool/method/user tags).
    Returns:
        The content of the most recent user input.

    If no user input is found, returns an empty string.
    """
    pattern = os.environ.get(
        "REASONER_EARLY_THINK_STOPPING_USER_PATTERN",
        r"\[unused9\]用户：(.*?)\[unused10\]",
    )

    matches = re.findall(pattern, chat_text, flags=re.DOTALL)
    if not matches:
        return chat_text
    return matches[-1].strip()


class GenerationMonitorProcess(multiprocessing.Process):
    def __init__(
        self,
        input_queue_inner: multiprocessing.JoinableQueue,
        update_msg_queue_inner: multiprocessing.Queue,
        shared_queue_size_inner: multiprocessing.Value,
        stop_event_inner: multiprocessing.Event,
        check_interval: int,
        M: int,
        tokenizer_path: str,
        verify_exist_answers: Optional[bool] = True,
    ):
        """
        Args:
            input_queue (asyncio.Queue[list[SequenceData]]): Queue to receive
                SequenceData updates (lists of SequenceData objects) from the main process.
            update_msg_queue (asyncio.Queue[Any]): Queue to send update messages back to the main process.
            shared_queue_size (Mutable[int]): Shared counter for synchronizing the current number of RM requests.
            stop_event (asyncio.Event): Event flag used to terminate the task.
            check_interval (float): Interval in seconds for periodic checks.
            M (int): Number of consecutive True rewards required to set the stop_length.
            verify_exist_answers (bool): Whether to enable answer verification.

        Returns:
            None
        """
        print("Monitor process launched.", os.getpid(), flush=True)
        super(GenerationMonitorProcess, self).__init__()

        self.input_queue = input_queue_inner
        self.update_msg_queue = update_msg_queue_inner
        self.shared_queue_size = shared_queue_size_inner
        self.stop_event = stop_event_inner

        self.check_interval = check_interval
        self.M = M
        self.verify_exist_answers = verify_exist_answers

        self.n_start_round = 0

        self.tokenizer = get_tokenizer(tokenizer_path)

        self.prompt_prefix = os.environ.get("REASONER_EARLY_THINK_STOPPING_COMPRESSION_PROMPT_PREFIX", "")
        self.prompt_suffix = os.environ.get("REASONER_EARLY_THINK_STOPPING_COMPRESSION_PROMPT_SUFFIX", "")
        print(
            f"Think compression verifier prompt prefix: {self.prompt_prefix}",
            flush=True,
        )
        print(
            f"Think compression verifier prompt subfix: {self.prompt_suffix}",
            flush=True,
        )

        self.prompt_template_for_answer_check = os.environ.get(
            "REASONER_EARLY_THINK_STOPPING_COMPRESSION_ANSWER_CHECK_PROMPT_TEMPLATE", ""
        )
        self.prompt_template_for_answer_equivalence = os.environ.get(
            "REASONER_EARLY_THINK_STOPPING_COMPRESSION_ANSWER_EQUIVALENCE_PROMPT_TEMPLATE",
            "",
        )
        print(
            f"Think compression verifier prompt answer_check: {self.prompt_template_for_answer_check}",
            flush=True,
        )
        print(
            f"Think compression verifier prompt answer_equivalence:" f"{self.prompt_template_for_answer_equivalence}",
            flush=True,
        )

        self._init_rank_table()

    def _init_rank_table(self) -> None:
        self.server_urls = []

        server_url = os.environ.get(
            "REASONER_EARLY_THINK_STOPPING_COMPRESSION_SERVER_URL",
            "http://0.0.0.0:9000/v1/completions",
        )
        self.server_urls.append(server_url)

        print(f"Monitor server list initialized: {self.server_urls}", flush=True)

    def _get_request_url(self) -> str:
        """
        Return a random url
        """
        return random.choice(self.server_urls)

    def _verify_reasoning_chain(self, seq: SequenceData, i: int) -> None:
        """
        Verify if a reasoning chain has reached a conclusion
        """
        question = seq.prompt
        seq_content = seq.subsequences[i]
        result = verify_answer_exist(
            question,
            seq_content,
            self.prompt_template_for_answer_check,
            self.prompt_prefix,
            self.prompt_suffix,
            request_url=self._get_request_url(),
        )
        with self.lock:
            seq.valid_reasoning_chains[i] = result
            seq.valid_reasoning_in_progress[i] = False
        self.check_if_submit_reward(seq, debug=False)

    def _process_reward(self, seq: SequenceData, i: int, j: int) -> None:
        """
        Calculate the reward of two adjacent chains
        """
        with self.counter_lock:
            self.shared_queue_size.value += 1

        question = seq.prompt
        seq1 = seq.subsequences[i]
        seq2 = seq.subsequences[j]

        result = get_reward_score(
            question,
            seq1,
            seq2,
            self.prompt_template_for_answer_equivalence,
            self.prompt_prefix,
            self.prompt_suffix,
            request_url=self._get_request_url(),
        )

        with self.lock:
            seq.reward_scores[(i, j)] = result
            seq.reward_in_progress[(i, j)] = False

        with self.counter_lock:
            self.shared_queue_size.value -= 1

    def check_content_repeat(self, seq: SequenceData, model_pred: str) -> None:
        """
        用于检查已生成内容中是否存在重复，如果存在重复，通知主进程进行终止
        """
        detector = self.sequences_repeat_detector.get(seq.seq_id, None)
        if detector is None:
            detector = TokenRepeatDetector(**self.repeat_detector_env_params)
            self.sequences_repeat_detector[seq.seq_id] = detector

        if seq.prompt is None:
            seq.prompt = self.tokenizer.decode(seq.prompt_token_ids)
            seq.prompt = extract_last_user_message(seq.prompt)

        st = time.time()
        result = detector.detect(model_pred)
        et = time.time()
        if result[0] is not None:
            start_index, repeated_str, count, positions, detection_type = result
            print("===============================================", flush=True)
            print("Found repeated generation", flush=True)
            print(f"Seq: {seq.seq_id}", flush=True)
            print(f"Start: {start_index}", flush=True)
            print(f"Repeated content {repeated_str}", flush=True)
            print(f"Repeat time: {count}", flush=True)
            print(f"Repeat type: {detection_type}", flush=True)
            print(f"Repeat positions: {positions}", flush=True)
            print(f"seq.stop_length {seq.stop_length} seq.stop_type {seq.stop_type}")
            print(f"seq.is_think_finished: {seq.is_think_finished}", flush=True)
            print(f">>>> Check content repeat time: {et - st}", flush=True)
            print("===============================================", flush=True)
            if seq.is_think_finished:
                with self.lock:
                    seq.stop_length = len(seq.output_token_ids)
                    seq.stop_type = "repeated_output_in_summary"
                self.update_msg_queue.put(
                    {
                        "seq_id": seq.seq_id,
                        "stop_length": seq.stop_length,
                        "stop_type": "repeated_output_in_summary",
                    }
                )
                print(
                    f"setting stop length of seq {seq.seq_id} to "
                    f"{len(seq.output_token_ids)} type: repeated_output_in_summary",
                    flush=True,
                )
                return

            if seq.stop_length is None or (seq.stop_length is not None and seq.stop_type != "repeated_output"):
                with self.lock:
                    seq.stop_length = len(seq.output_token_ids)
                    seq.stop_type = "repeated_output"
                self.update_msg_queue.put(
                    {
                        "seq_id": seq.seq_id,
                        "stop_length": seq.stop_length,
                        "stop_type": "repeated_output",
                    }
                )
                print(
                    f"setting stop length of seq {seq.seq_id} to "
                    f" {len(seq.output_token_ids)} type: repeated_output",
                    flush=True,
                )

    def reward_check_thread(self) -> None:
        """
        Check if any of the sequence has been flagged as repeated conclusion
        """
        print("Calling reward_check_thread", flush=True)
        while self.running:
            with self.lock:
                self.reward_check()
            time.sleep(self.check_interval)

    def reward_check(self) -> None:
        for seq in self.sequences.values():
            if seq.stop_length is None:
                # if overthinking has been found, skip this step
                if self.enable_underthinking_truncation:
                    if (
                        len(seq.subsequences) >= self.num_underthinking_stop_rounds
                        and len(seq.output_token_ids) >= self.num_underthinking_stop_tokens
                    ):
                        seq.stop_length = len(seq.output_token_ids)
                        self.update_msg_queue.put(
                            {
                                "seq_id": seq.seq_id,
                                "stop_length": seq.stop_length,
                                "stop_type": "exceed_limit",
                            }
                        )
                        seq.stop_type = "exceed_limit"
                        print(
                            f"setting stop length of seq {seq.seq_id} to "
                            f"{len(seq.output_token_ids)} type: exceed_limit",
                            flush=True,
                        )
                        continue
                self.check_overthinking(seq)

    def check_overthinking_with_verify_reasoning_chains(self, seq: SequenceData) -> None:
        """
        Run overthinking detection
        """
        consecutive = 0
        next_i = None
        for i in range(len(seq.subsequences) - 2):
            if next_i is not None:
                if i < next_i:
                    continue
            i_is_valid = seq.valid_reasoning_chains.get(i, False)

            if not i_is_valid:
                # This step is not valid, or has no conclusion
                consecutive = 0
                continue

            should_break_consecutive = False
            found = False
            for j in range(i + 1, len(seq.subsequences) - 1):
                # find j that pairs with i
                j_is_valid = seq.valid_reasoning_chains.get(j, None)

                if j_is_valid is None:
                    # non consecutive
                    should_break_consecutive = True
                    break
                if j_is_valid == True:
                    # found adjacent j
                    found = True
                    break
            if should_break_consecutive:
                # move into the next i
                consecutive = 0
                continue
            if not found:
                # did not find j that satisfies
                consecutive = 0
                continue

            # i, j both have conclusion and they are found to have repeated conclusions
            key = (i, j)

            next_i = j
            if seq.reward_scores.get(key, None) == True:
                consecutive += 1
                if consecutive >= self.M:
                    seq.stop_length = len(seq.output_token_ids)
                    seq.stop_type = "repeated_conclusion"
                    if self.enable_overthinking_truncation:
                        # if overthinking truncation is not enabled, the main process will not be notified.
                        # This message will be saved in monitor only
                        print(
                            f"setting stop length of seq {seq.seq_id} to "
                            f"{len(seq.output_token_ids)} type: repeated_conclusion",
                            flush=True,
                        )
                        self.update_msg_queue.put(
                            {
                                "seq_id": seq.seq_id,
                                "stop_length": seq.stop_length,
                                "stop_type": "repeated_conclusion",
                            }
                        )
                    else:
                        print(
                            f"Detected (but no action) seq {seq.seq_id} length "
                            f"{len(seq.output_token_ids)} type: repeated_conclusion",
                            flush=True,
                        )
                    break
            else:
                consecutive = 0

    def check_overthinking(self, seq: SequenceData) -> None:
        if self.enable_verify_reasoning_chains:
            # Do checking with different ways
            self.check_overthinking_with_verify_reasoning_chains(seq)
        else:
            consecutive = 0
            for i in range(len(seq.subsequences) - 1):
                key = (i, i + 1)
                if seq.reward_scores.get(key, None) == True:
                    consecutive += 1
                    if consecutive >= self.M:
                        seq.stop_length = len(seq.output_token_ids)
                        seq.stop_type = "repeated_conclusion"
                        if self.enable_overthinking_truncation:
                            # if overthinking truncation is not enabled, the main process will not be notified.
                            # This message will be saved in monitor only
                            print(
                                f"setting stop length of seq {seq.seq_id} to "
                                f"{len(seq.output_token_ids)} type: repeated_conclusion",
                                flush=True,
                            )
                            self.update_msg_queue.put(
                                {
                                    "seq_id": seq.seq_id,
                                    "stop_length": seq.stop_length,
                                    "stop_type": "repeated_conclusion",
                                }
                            )
                        break
                else:
                    consecutive = 0

    def signal_check_thread(self) -> None:
        """
        Check stop event regularly to close the monitor
        """
        while not self.stop_event.is_set():
            time.sleep(1)
        self.running = False
        os._exit(0)

    def process_sequence(self, seq: SequenceData) -> None:
        """
        Process a single sequence: read the data and detokenize.
        If self.enable_repeat_check is enabled, invoke the repeat-detection module.
        If self.enable_reward_check is enabled, invoke the thinking-compression module.
        """
        # Read new data
        computed_len = seq.output_cursor
        max_len = len(seq.output_token_ids)

        if computed_len < max_len:
            self._process_new_data(seq, computed_len, max_len)
        else:
            return

        if self.enable_repeat_check:
            self._submit_repeat_check(seq, seq.output_token_ids[computed_len:max_len])

        if seq.is_think_finished:
            return

        if self.enable_reward_check:
            self._process_reward_check(seq)

    def _process_new_data(self, seq: SequenceData, computed_len: int, max_len: int) -> None:
        new_text = ""
        new_ids = []
        if self.enable_reward_check:
            new_text = self.tokenizer.decode(seq.output_token_ids[computed_len:max_len])
            seq.output_text += new_text
        if self.enable_repeat_check:
            new_ids = seq.output_token_ids[computed_len:max_len]
        seq.output_cursor = max_len

    def _submit_repeat_check(self, seq: SequenceData, new_ids: List[int]) -> None:
        self.repeat_check_executor.submit(self.check_content_repeat, seq, new_ids)

    def _process_reward_check(self, seq: SequenceData) -> None:
        if seq.prompt is None:
            seq.prompt = self.tokenizer.decode(seq.prompt_token_ids)
            seq.prompt = extract_last_user_message(seq.prompt)

        if len(seq.subsequences) != 0:
            text = seq.subsequences[-1] + seq.output_text
        else:
            text = seq.output_text

        # If there is a  "Content" tag, only process content before it
        match = re.search(r"^(.*?)Content", text, re.DOTALL)
        text = match.group(1) if match else text

        # Split text by predefined delimiters (capturing delimiters)
        delimiters = [
            "\n\nBut",
            "\n\nWait",
            "\n\nHowever",
            "\n\nLet me verify this",
            "\n\nAlternatively",
            "\n\n不过",
            "\n\n等等",
            "\n\n或者",
            "\n\n让我再仔细检查一下",
            "\n\n另一种方法",
            "\n\n另一种可能",
            "\n\n",
        ]
        # Build regex pattern using grouped delimiters
        regex = r"(" + "|".join(map(re.escape, delimiters)) + ")"
        splits = re.split(regex, text)

        # Merge each delimiter into the following chunk
        result_list = [splits[0]]
        for i in range(1, len(splits), 2):
            if i + 1 < len(splits):
                result_list.append(splits[i] + splits[i + 1])
            else:
                result_list.append(splits[i])

        # Remove empty strings and strip whitespace
        splits = [s.strip() for s in result_list]

        if len(splits) > 1:
            front_splits = splits[:-1]
            rear_splits = splits[-1:]
            # Only remove earlier splits, since the last chunk may be incomplete
            front_splits = [s for s in front_splits if len(s) > 30]
            splits = front_splits + rear_splits

        # Insert the newly split chunks into seq.subsequences
        if len(seq.subsequences) != 0:
            seq.subsequences[-1] = splits[0]
            seq.subsequences.extend(splits[1:])
        else:
            seq.subsequences.extend(splits)

        splits = seq.subsequences

        # Asynchronously compute rewards: if enough subsequences, compute rewards on adjacent pairs
        if self.enable_verify_reasoning_chains:
            if len(splits) >= self.n_start_round:
                for i in range(self.n_start_round, len(splits) - 1):
                    # Launch the reasoning-chain verification process
                    if i in seq.valid_reasoning_chains or seq.valid_reasoning_in_progress.get(i, False):
                        continue
                    seq.valid_reasoning_in_progress[i] = True
                    self.executor.submit(self._verify_reasoning_chain, seq, i)

        # Check whether to submit reward tasks
        self.check_if_submit_reward(seq)

    def check_if_submit_reward(self, seq, debug=False):
        """
        Determine whether to submit reward tasks based on subsequence validation states.
        Asynchronously compute reward: if there are enough subsequences, schedule adjacent-pair reward processing.
        """
        splits = seq.subsequences

        # If there are at least n_start_round + 3 subsequences, consider reward checks
        if len(splits) >= (self.n_start_round + 3):
            max_round_to_check = self.n_start_round + 1000
            # Iterate through subsequence indices eligible for reward
            for i in range(self.n_start_round, len(splits) - 2):
                if self.enable_verify_reasoning_chains:
                    if debug:
                        print(seq.valid_reasoning_chains, flush=True)
                    # Check if the i-th reasoning chain is validated
                    i_is_valid = seq.valid_reasoning_chains.get(i, None)
                    if not i_is_valid:
                        if debug:
                            print(f"Index {i} not valid or not completed.", flush=True)
                        # This subsequence pair has not been verified yet
                        continue

                    # Find a valid j > i where reasoning is also validated
                    found_valid_j = False
                    for j in range(i + 1, len(splits) - 1):
                        j_is_done = seq.valid_reasoning_chains.get(j, None)
                        if j_is_done is None:
                            break

                        j_is_valid = seq.valid_reasoning_chains.get(j, False)
                        if j_is_valid:
                            # Found a j with validated reasoning
                            found_valid_j = True
                            break

                    if not found_valid_j:
                        # No matching validated subsequence found after i
                        continue

                    key = (i, j)
                    if debug:
                        print(f"Key {key} is valid, proceeding.", flush=True)
                else:
                    # Without reasoning chain verification, default to adjacent pairs
                    key = (i, i + 1)

                # Skip rounds beyond the maximum check limit
                if i > max_round_to_check:
                    continue

                # If this reward pair is not already processed or in progress, submit it
                if key in seq.reward_scores or seq.reward_in_progress.get(key, False):
                    continue
                seq.reward_in_progress[key] = True

                self.executor.submit(self._process_reward, seq, key[0], key[1])

    def run(self):
        """
        Main process. Initialize data and start the busy loop.
        """

        self.sequences = {}
        self.sequences_repeat_detector = {}

        self.executor = ThreadPoolExecutor(max_workers=256)
        self.repeat_check_executor = ThreadPoolExecutor(max_workers=256)

        self.lock = threading.Lock()
        self.counter_lock = threading.Lock()

        self.running = True

        self.enable_reward_check = int(os.environ.get("REASONER_EARLY_THINK_STOPPING_ENABLE_COMPRESSION", "0"))
        self.enable_repeat_check = int(os.environ.get("REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION", "0"))

        self.enable_verify_reasoning_chains = True

        if int(os.environ.get("REASONER_EARLY_THINK_STOPPING_COMPRESSION_UNDERTHINKING", "0")) == 1:
            self.num_underthinking_stop_tokens = int(
                os.environ.get(
                    "REASONER_EARLY_THINK_STOPPING_COMPRESSION_UNDERTHINKING_STOP_TOKENS",
                    "15000",
                )
            )
            self.num_underthinking_stop_rounds = int(
                os.environ.get(
                    "REASONER_EARLY_THINK_STOPPING_COMPRESSION_UNDERTHINKING_STOP_ROUNDS",
                    "20",
                )
            )
            self.num_underthinking_max_tokens = int(
                os.environ.get(
                    "REASONER_EARLY_THINK_STOPPING_COMPRESSION_UNDERTHINKING_MAX_TOKENS",
                    "3000",
                )
            )
            self.enable_underthinking_truncation = True
        else:
            self.enable_underthinking_truncation = False

        if int(os.environ.get("REASONER_EARLY_THINK_STOPPING_COMPRESSION_OVERTHINKING", "0")) == 1:
            self.num_overthinking_max_tokens = int(
                os.environ.get(
                    "REASONER_EARLY_THINK_STOPPING_COMPRESSION_OVERTHINKING_MAX_TOKENS",
                    "3000",
                )
            )
            self.enable_overthinking_truncation = True
        else:
            self.enable_overthinking_truncation = False

        if self.enable_repeat_check:
            self.repeat_detector_env_params = get_env_params()
            print(
                "Loaded repeat detector parameters: ",
                self.repeat_detector_env_params,
                flush=True,
            )

        # launch the thread that detects stop signal
        signal_check_thread = threading.Thread(target=self.signal_check_thread)
        signal_check_thread.daemon = True
        signal_check_thread.start()

        if self.enable_reward_check:
            # start reward check thread
            reward_check_thread = threading.Thread(target=self.reward_check_thread)
            reward_check_thread.daemon = True
            reward_check_thread.start()

            if self.prompt_template_for_answer_check == "":
                print("WARNING: prompt_template_for_answer_check is empty", flush=True)
            if self.prompt_template_for_answer_equivalence == "":
                print(
                    "WARNING: prompt_template_for_answer_equivalence is empty",
                    flush=True,
                )

        while self.running:
            # Get updates from the input queue and block until new data comes
            seq_data_list = self.input_queue.get(block=True)

            # drop data in the last round
            while not self.input_queue.empty():
                seq_data_list = self.input_queue.get(block=False)

            # remove SequenceData that doesn't exist in this batch
            new_ids = {seq.seq_id for seq in seq_data_list}
            with self.lock:
                self.do_sequences(new_ids)
                # update or add data
                self.update_sequences(seq_data_list)

            self.input_queue.task_done()

            try:
                # launch processing threads
                with ThreadPoolExecutor(max_workers=128) as executor:
                    all_seqs = [seq for seq in self.sequences.values()]
                    results = list(executor.map(self.process_sequence, all_seqs))

            except Exception as e:
                print("ERROR:", str(e), flush=True)

    def update_sequences(self, seq_data_list: List[SequenceData]) -> None:
        for seq in seq_data_list:
            temp_seq = self.sequences.get(seq.seq_id, None)
            if temp_seq is not None:
                # copy necessary content to the passed in seq
                seq.prompt = temp_seq.prompt
                seq.output_text = temp_seq.output_text
                seq.output_cursor = temp_seq.output_cursor
                seq.stop_length = temp_seq.stop_length
                seq.subsequences = temp_seq.subsequences
                seq.reward_scores = temp_seq.reward_scores
                seq.reward_in_progress = temp_seq.reward_in_progress
                seq.valid_reasoning_chains = temp_seq.valid_reasoning_chains
                seq.valid_reasoning_in_progress = temp_seq.valid_reasoning_in_progress
            self.sequences[seq.seq_id] = seq

    def do_sequences(self, new_ids: List[int]) -> None:
        for seq_id in list(self.sequences.keys()):
            if seq_id not in new_ids:
                seq = self.sequences.pop(seq_id, None)
                if seq is not None:
                    del seq
                detector = self.sequences_repeat_detector.pop(seq_id, None)
                if detector is not None:
                    del detector


monitor_instance = None
input_queue = None
update_msg_queue = None
shared_queue_size = None
stop_event = None


def create_monitor(*args, **kwargs):
    """Create and return monitor"""
    print("Initializing GenerationMonitorProcess", flush=True)

    global monitor_instance, input_queue, update_msg_queue, shared_queue_size, stop_event
    if monitor_instance is None:
        input_queue = multiprocessing.JoinableQueue()
        update_msg_queue = multiprocessing.Queue()
        shared_queue_size = multiprocessing.Value("i", 0)
        stop_event = multiprocessing.Event()
        monitor_instance = GenerationMonitorProcess(
            input_queue,
            update_msg_queue,
            shared_queue_size,
            stop_event,
            *args,
            **kwargs,
        )
        monitor_instance.start()
    return monitor_instance, input_queue, update_msg_queue, shared_queue_size


def get_monitor():
    """Get monitor"""
    return monitor_instance, input_queue, update_msg_queue, shared_queue_size


def stop_monitor():
    """Stop the monitor process"""

    print("Set monitor process stop event.")
    stop_event.set()
