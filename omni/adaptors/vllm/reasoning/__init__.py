from vllm import reasoning
from .pangu_reasoning_parser import PanguReasoningParser
from .kimi2_thinking_reasoning_parser import Kimi2ThinkingReasoningParser
from .glm4_moe_reasoning_parser import Glm4MoeModelReasoningParser
from .gptoss_reasoning_parser import GptOssReasoningParser


def register_reasoning():
    reasoning.__all__.append("PanguReasoningParser")
    reasoning.__all__.append("Kimi2ThinkingReasoningParser")
    reasoning.__all__.append("Glm4MoeModelReasoningParser")
    reasoning.__all__.append("GptOssReasoningParser")
