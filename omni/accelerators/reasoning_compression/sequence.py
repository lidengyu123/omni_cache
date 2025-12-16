from vllm.sequence import SequenceData


class ExtendedSequenceData(SequenceData):
    is_think_finished: bool = False
    is_think_started: bool = False
    thinking_budget: int = None
    stop_length: int = None
    stop_type: str = None
    seq_id: int = None
    prompt: str = None
    output_text: str = ""
    output_cursor: int = 0
    prev_think_checking_pos: int = 0 # record each request checking status
    cur_seq_length: int = 0 # record each request generation length
    subsequences: list = []
    reward_scores: dict = {}
    reward_in_progress: dict = {}
    valid_reasoning_chains: dict = {}
    valid_reasoning_in_progress: dict = {}
