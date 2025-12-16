import os

def init_think_compressor_env():
    from omni.accelerators.reasoning_compression.config import ENV

    # disable all think compression and overthinking truncation features by default
    REASONER_EARLY_THINK_STOPPING_ENABLED = int(os.environ.get("REASONER_EARLY_THINK_STOPPING_ENABLED", "0"))

    ENV.REASONER_EARLY_THINK_STOPPING_ENABLED = REASONER_EARLY_THINK_STOPPING_ENABLED

    REASONER_EARLY_THINK_STOPPING_STEP = int(os.environ.get("REASONER_EARLY_THINK_STOPPING_STEP", "9999999"))

    """
    default content:
    </think>
    [524, 27963, 1363]
    extended content:
    \n\nI think I already thought for a long time, and I should be able to deduce 
    the final answer from the content above.</think>\n\n
    [271, 40, 1781, 358, 2736, 3463, 369, 264, 1317, 892, 11, 323, 358, 1288, 387, 
    3025, 311, 151923, 279, 1620, 4320, 505, 279, 2262, 3485, 4005, 27963, 1363]
    """
    REASONER_EARLY_THINK_STOPPING_STRING = os.environ.get("REASONER_EARLY_THINK_STOPPING_STRING", "[524, 27963, 1363]")
    REASONER_EARLY_THINK_STOPPING_TAGS = os.environ.get("REASONER_EARLY_THINK_STOPPING_TAGS", "[27963, 1363]")
    REASONER_EARLY_THINK_STOPPING_THINK_START_STRING = os.environ.get(
        "REASONER_EARLY_THINK_STOPPING_THINK_START_STRING", ""
    )
    ENV.REASONER_EARLY_THINK_STOPPING_STEP = REASONER_EARLY_THINK_STOPPING_STEP
    ENV.REASONER_EARLY_THINK_STOPPING_STRING = REASONER_EARLY_THINK_STOPPING_STRING
    ENV.REASONER_EARLY_THINK_STOPPING_TAGS = REASONER_EARLY_THINK_STOPPING_TAGS
    ENV.REASONER_EARLY_THINK_STOPPING_THINK_START_STRING = REASONER_EARLY_THINK_STOPPING_THINK_START_STRING

    # This enables repeat detection, which stops thinking when repeated content is detected
    REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION = int(
        os.environ.get("REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION", "0")
    )
    ENV.REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION = REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION
    REASONER_EARLY_THINK_STOPPING_STRING_FOR_REPEATED_OUTPUT = os.environ.get(
        "REASONER_EARLY_THINK_STOPPING_STRING_FOR_REPEATED_OUTPUT", "\n\n</think>\n\n"
    )
    ENV.REASONER_EARLY_THINK_STOPPING_STRING_FOR_REPEATED_OUTPUT = (
        REASONER_EARLY_THINK_STOPPING_STRING_FOR_REPEATED_OUTPUT
    )

    # This enables thinking compression algorithm, which leverages an additional model to compress thinking
    REASONER_EARLY_THINK_STOPPING_ENABLE_COMPRESSION = int(
        os.environ.get("REASONER_EARLY_THINK_STOPPING_ENABLE_COMPRESSION", "0")
    )
    ENV.REASONER_EARLY_THINK_STOPPING_ENABLE_COMPRESSION = REASONER_EARLY_THINK_STOPPING_ENABLE_COMPRESSION
    REASONER_EARLY_THINK_STOPPING_STRING_FOR_REPEATED_CONCLUSION = os.environ.get(
        "REASONER_EARLY_THINK_STOPPING_STRING_FOR_REPEATED_CONCLUSION",
        REASONER_EARLY_THINK_STOPPING_STRING,
    )
    ENV.REASONER_EARLY_THINK_STOPPING_STRING_FOR_REPEATED_CONCLUSION = (
        REASONER_EARLY_THINK_STOPPING_STRING_FOR_REPEATED_CONCLUSION
    )

    # if REASONER_EARLY_THINK_STOPPING_ENABLED:
    #     from omni.accelerators.reasoning_compression.sequence import (
    #         ExtendedSequenceData,
    #     )
    #     from vllm import sequence

    #     sequence.SequenceData = ExtendedSequenceData

    if REASONER_EARLY_THINK_STOPPING_REPEAT_DETECTION == 1 or REASONER_EARLY_THINK_STOPPING_ENABLE_COMPRESSION == 1:
        # Change launch type to non daemon
        from omni.accelerators.reasoning_compression.multiproc_executor import (
            make_worker_process,
        )
        from vllm.v1.executor.multiproc_executor import WorkerProc

        WorkerProc.make_worker_process = make_worker_process


# init_think_compressor_env()
