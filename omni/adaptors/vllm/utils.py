#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
# Adapted from vllm-project/vllm/vllm/worker/worker.py
#
import json
import gc
import os
import math
import shutil
from typing import TYPE_CHECKING
import importlib
import sys
from typing import Optional, Tuple, Type, Any

import torch
from packaging.version import InvalidVersion, Version
from vllm.logger import logger

import omni.adaptors.vllm.envs as envs
if TYPE_CHECKING:
    from vllm.config import VllmConfig
else:
    VllmConfig = None

# NOTE: Currently, we can only capture 1920 graphs at most,
# due to the limitation of ACL graph. This number is bounded by
# the number of streams, which is 2048, we save 128 streams
# as a buffer.
# Maximum number of graphs that can be captured by ACL Graph
MAX_CAPTURE_SIZE = 1920

ASCEND_COMPRESSED_TENSORS = "ascend_compressed_tensors"
NPU_W8A8_DYNAMIC = 'npu_w8a8_dynamic'
NPU_W8A8_STATIC = 'npu_w8a8_static'
SUPPORTED_QUANTIZATION_METHODS = [ASCEND_COMPRESSED_TENSORS, NPU_W8A8_DYNAMIC, NPU_W8A8_STATIC]

BLOCK_NUM_CACHE_PATH_NAME = ".block_nums"
BLOCK_NUM_CACHE_FILE_NAME = "block_num"

def try_register_lib(lib_name: str, lib_info: str = ""):
    import importlib
    import importlib.util
    try:
        module_spec = importlib.util.find_spec(lib_name)
        if module_spec is not None:
            importlib.import_module(lib_name)
            if lib_info:
                logger.info(lib_info)
    except Exception:
        pass

def _read_ids_from_request_model(request):
    ids = getattr(request, "prompt_token_ids", None)
    enc = getattr(request, "encoder_input_ids", None)
    if ids is not None:
        return ids, enc
    # v2: model_extra
    extra = getattr(request, "model_extra", None)
    if isinstance(extra, dict):
        return extra.get("prompt_token_ids"), extra.get("encoder_input_ids")
    d = getattr(request, "__dict__", None)
    if isinstance(d, dict):
        return d.get("prompt_token_ids"), d.get("encoder_input_ids")
    return None, None

def enable_input_tokenid_patch() -> None:
    from omni.tools.profiler.utils import safe_print, ip_str, trace_output_directory
    from omni.tools.profiler.apply_profiler_patches import patch_chatcompletionrequest

    import os, time
    # Lazy import serving_chat to avoid early circular import
    try:
        mod = sys.modules.get("vllm.entrypoints.openai.serving_chat")
        if mod is None:
            mod = importlib.import_module("vllm.entrypoints.openai.serving_chat")
        OpenAIServingChat = getattr(mod, "OpenAIServingChat")
    except Exception as e:
        logger.info(f"[monkey_patch_chat_ids_min] Unable to import OpenAIServingChat yet: {e}")
        return

    orig_create = OpenAIServingChat.create_chat_completion

    async def patched_create_chat_completion(
        self, request, raw_request: Optional[Any] = None
    ):
        # Keep initial checks identical
        error_check_ret = await self._check_model(request)
        if error_check_ret is not None:
            # NOTE: vLLM logs error in caller; keep behavior consistent
            return error_check_ret
        if self.engine_client.errored:
            raise self.engine_client.dead_error
        profiling_namelist = os.getenv("PROFILING_NAMELIST", None)
        if profiling_namelist is not None and os.path.isfile(profiling_namelist):
            patch_chatcompletionrequest()
            raw_request_id = "chatcmpl-" + raw_request.headers.get('X-Request-Id')
            request.raw_request_id = raw_request_id
            if os.getenv('ROLE') == "prefill":
                safe_print(trace_output_directory, f"<<<Action: PD api server get request; Timestamp:{time.time()}; RequestID:{raw_request_id}; Role:{os.getenv('ROLE')}_{ip_str}")
            else:
                safe_print(trace_output_directory, f"<<<Action: Enter decode to generate; Timestamp:{time.time()}; RequestID:{raw_request_id}; Role:{os.getenv('ROLE')}_{ip_str}")
        # Try to read ids early, but do not fail if not present
        prompt_ids: Optional[list[int]] = None
        enc_ids: Optional[list[int]] = None
        try:
            prompt_ids, enc_ids = _read_ids_from_request_model(request)
        except Exception:
            prompt_ids, enc_ids = None, None

        try:
            # Adapters and model/tokenizer
            lora_request, prompt_adapter_request = self._maybe_get_adapters(request)
            model_name = self._get_model_name(request.model, lora_request)
            tokenizer = await self.engine_client.get_tokenizer(lora_request)

            # Mistral-specific tool field (re)serialization & param validation
            # Avoid importing MistralTokenizer directly; detect by class name to prevent cycles.
            if getattr(tokenizer, "__class__", None) and tokenizer.__class__.__name__ == "MistralTokenizer":
                try:
                    tok_utils = importlib.import_module("vllm.transformers_utils.tokenizers")
                    # These functions exist in vLLM; if not, ignore gracefully
                    if hasattr(tok_utils, "maybe_serialize_tool_calls"):
                        tok_utils.maybe_serialize_tool_calls(request)
                    if hasattr(tok_utils, "truncate_tool_call_ids"):
                        tok_utils.truncate_tool_call_ids(request)
                    if hasattr(tok_utils, "validate_request_params"):
                        tok_utils.validate_request_params(request)
                except Exception:
                    # If tokenizers utils not importable, proceed without failing
                    pass

            # "auto" tool choice guard (same semantics)
            if (request.tool_choice == "auto"
                and not (self.enable_auto_tools and self.tool_parser is not None)
                and not (getattr(tokenizer, "__class__", None) and tokenizer.__class__.__name__ == "MistralTokenizer")):
                return self.create_error_response(
                    "\"auto\" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set"
                )

            # Prepare tool dicts (used by _preprocess_chat)
            tool_dicts = None if request.tools is None else [tool.model_dump() for tool in request.tools]

            # Branch A: input_ids provided => bypass _preprocess_chat
            if prompt_ids and isinstance(prompt_ids, list):
                conversation = request.messages  # used by downstream role/echo
                logger.debug(f"conversation is {conversation}")
                request_prompts = [""]           # only for logging/echo
                engine_prompts = [{"prompt_token_ids": prompt_ids}]
                if enc_ids and isinstance(enc_ids, list):
                    engine_prompts[0]["encoder_prompt_token_ids"] = enc_ids
            else:
                # Branch B: original preprocess path
                conversation, request_prompts, engine_prompts = await self._preprocess_chat(
                    request,
                    tokenizer,
                    request.messages,
                    chat_template=request.chat_template or self.chat_template,
                    chat_template_content_format=self.chat_template_content_format,
                    add_generation_prompt=request.add_generation_prompt,
                    continue_final_message=request.continue_final_message,
                    tool_dicts=tool_dicts,
                    documents=request.documents,
                    chat_template_kwargs=request.chat_template_kwargs,
                    tool_parser=self.tool_parser,
                    truncate_prompt_tokens=request.truncate_prompt_tokens,
                    add_special_tokens=request.add_special_tokens,
                )
        except Exception as e:
            # Align with original "preprocess" error path
            import traceback
            traceback.print_exc()
            return self.create_error_response(f"{e} {getattr(e, '__cause__', None)}")

        # IMPORTANT: request_id and metadata before scheduling (to match original)
        request_id = "chatcmpl-" f"{self._base_request_id(raw_request, request.request_id)}"
        RequestResponseMetadata = getattr(mod, "RequestResponseMetadata", None)
        if RequestResponseMetadata is not None:
            request_metadata = RequestResponseMetadata(request_id=request_id)
            if raw_request is not None:
                try:
                    raw_request.state.request_metadata = request_metadata
                except Exception:
                    pass
        else:
            request_metadata = None

        # Schedule the request(s) and acquire the generator
        generators = []
        try:
            for i, engine_prompt in enumerate(engine_prompts):
                # Compute default_max_tokens as in original
                default_max_tokens = self.max_model_len - len(engine_prompt.get("prompt_token_ids", []) or [])
                if request.use_beam_search:
                    sampling_params = request.to_beam_search_params(default_max_tokens, self.default_sampling_params)
                else:
                    sampling_params = request.to_sampling_params(
                        default_max_tokens,
                        self.model_config.logits_processor_pattern,
                        self.default_sampling_params
                    )

                # Log inputs (request_prompts used for echo/logging only)
                self._log_inputs(
                    request_id,
                    request_prompts[i] if i < len(request_prompts) else "",
                    params=sampling_params,
                    lora_request=lora_request,
                    prompt_adapter_request=prompt_adapter_request
                )

                trace_headers = (None if raw_request is None
                                 else await self._get_trace_headers(raw_request.headers))

                if getattr(request, "use_beam_search", False) and isinstance(sampling_params, getattr(importlib.import_module("vllm.sampling_params"), "BeamSearchParams")):
                    generator = self.engine_client.beam_search(
                        prompt=engine_prompt,
                        request_id=request_id,
                        params=sampling_params,
                    )
                else:
                    generator = self.engine_client.generate(
                        engine_prompt,
                        sampling_params,
                        request_id,
                        lora_request=lora_request,
                        trace_headers=trace_headers,
                        prompt_adapter_request=prompt_adapter_request,
                        priority=request.priority,
                    )
                generators.append(generator)
        except ValueError as e:
            return self.create_error_response(str(e))

        # vLLM today expects exactly one engine_prompt in chat path
        assert len(generators) == 1
        (result_generator,) = generators

        # Streaming path identical
        if request.stream:
            return self.chat_completion_stream_generator(
                request, result_generator, request_id, model_name,
                conversation, tokenizer, request_metadata
            )

        # Non-streaming path identical
        try:
            return await self.chat_completion_full_generator(
                request, result_generator, request_id, model_name,
                conversation, tokenizer, request_metadata
            )
        except ValueError as e:
            return self.create_error_response(str(e))

    # Prevent double patch
    if getattr(OpenAIServingChat.create_chat_completion, "_accept_ids_patched", False):
        return
    OpenAIServingChat.create_chat_completion = patched_create_chat_completion
    OpenAIServingChat.create_chat_completion._accept_ids_patched = True
    logger.info("[monkey_patch_chat_ids_min] Patched OpenAIServingChat.create_chat_completion for input_ids.")

def find_hccl_library() -> str:
    """
    We either use the library file specified by the `HCCL_SO_PATH`
    environment variable, or we find the library file brought by PyTorch.
    After importing `torch`, `libhccl.so` can be
    found by `ctypes` automatically.
    """
    so_file = envs.HCCL_SO_PATH

    # manually load the hccl library
    if so_file:
        logger.info("Found hccl from environment variable HCCL_SO_PATH=%s",
                    so_file)
    else:
        if torch.version.cann is not None:
            so_file = "libhccl.so"
        else:
            raise ValueError("HCCL only supports Ascend NPU backends.")
        logger.info("Found hccl from library %s", so_file)
    return so_file


_current_stream = None


def current_stream() -> torch.npu.Stream:
    """
    replace `torch.npu.current_stream()` with `vllm.utils.current_stream()`.
    it turns out that `torch.npu.current_stream()` is quite expensive,
    as it will construct a new stream object at each call.
    here we patch `torch.npu.set_stream` to keep track of the current stream
    directly, so that we can avoid calling `torch.npu.current_stream()`.

    """
    global _current_stream
    if _current_stream is None:
        # when this function is called before any stream is set,
        # we return the default stream.
        _current_stream = torch.npu.current_stream()
    return _current_stream


def vllm_version_is(target_vllm_version: str):
    if envs.VLLM_VERSION is not None:
        vllm_version = envs.VLLM_VERSION
    else:
        import vllm
        vllm_version = vllm.__version__
    try:
        return Version(vllm_version) == Version(target_vllm_version)
    except InvalidVersion:
        raise ValueError(
            f"Invalid vllm version {vllm_version} found. A dev version of vllm "
            "is installed probably. Set the environment variable VLLM_VERSION "
            "to control it by hand. And please make sure the value follows the "
            "format of x.y.z.")


def update_aclgraph_sizes(vllm_config: VllmConfig) -> None:
    """Update ACL graph capture sizes based on hardware limitations"""
    # Store original configuration and temporarily clear it
    compilation_config = vllm_config.compilation_config
    original_sizes, compilation_config.cudagraph_capture_sizes = \
        compilation_config.cudagraph_capture_sizes, None

    num_hidden_layers = vllm_config.model_config.hf_config.num_hidden_layers
    parallel_config = vllm_config.parallel_config
    parallel_factor = 1 + sum(size > 1 for size in [
        parallel_config.data_parallel_size,
        parallel_config.tensor_parallel_size
    ])

    # Calculate maximum supported batch sizes considering model architecture
    max_num_batch_sizes = math.floor(MAX_CAPTURE_SIZE /
                                     (num_hidden_layers + 1) / parallel_factor)
    logger.info("Calculated maximum supported batch sizes for ACL graph: %s",
                max_num_batch_sizes)

    # If original sizes exceed maximum, sample a representative subset
    if max_num_batch_sizes < len(original_sizes):
        # Sample uniformly from original sizes
        step = (len(original_sizes) - 1) / (max_num_batch_sizes - 1)
        indices = [round(i * step) for i in range(max_num_batch_sizes)]

        # Ensure first and last elements are preserved
        indices[0], indices[-1] = 0, len(original_sizes) - 1

        sampled_sizes = [original_sizes[i] for i in indices]
        compilation_config.init_with_cudagraph_sizes(sampled_sizes)

        logger.info(
            "Adjusted ACL graph batch sizes for %s model (layers: %d): %d → %d sizes",
            vllm_config.model_config.architectures[0],
            num_hidden_layers,
            len(original_sizes),
            len(compilation_config.
                cudagraph_capture_sizes  # type: ignore[arg-type]
                ))
    else:
        # No adjustment needed
        compilation_config.cudagraph_capture_sizes = original_sizes
        logger.info(
            "No adjustment needed for ACL graph batch sizes: %s model (layers: %d) with %d sizes",
            vllm_config.model_config.architectures[0], num_hidden_layers,
            len(original_sizes))

def get_current_work_dir(file_name=None):
    if file_name is None:
        return envs.TORCHAIR_CACHE_HOME
    return os.path.join(envs.TORCHAIR_CACHE_HOME, file_name)   

def check_torchair_cache_exists():
    res = False
    torch_air_abs_path = get_current_work_dir()
    try:
        if os.path.exists(torch_air_abs_path):
           file_list = os.listdir(torch_air_abs_path)
           if len(file_list) != 0:
               res = True
    except PermissionError:
        logger.debug("No permission to read the torchair graph cache file")
    return res   

def check_block_num_cache_exist():
    res = False
    block_num_cache_abs_path = get_current_work_dir(BLOCK_NUM_CACHE_PATH_NAME)
    try:
        if os.path.exists(block_num_cache_abs_path):
           file_list = os.listdir(block_num_cache_abs_path)
           if len(file_list) != 0:
               res = True
    except PermissionError:
        logger.debug("No permission to read the block num cache file")
    return res 

def read_block_num_from_file(rank):
    block_bytes = -1
    block_num_cache_abs_path = get_current_work_dir(BLOCK_NUM_CACHE_PATH_NAME)
    try:
        block_num_file = os.path.join(block_num_cache_abs_path, f"{rank}_{BLOCK_NUM_CACHE_FILE_NAME}")
        with open(block_num_file, "r", encoding="utf-8") as f:
             block_bytes = int(f.readline())
    except Exception:
        logger.debug("Failed to read the %d block num cache file", rank)
    return block_bytes

def write_block_num_to_file(rank, block_bytes):
    block_num_cache_abs_path = get_current_work_dir(BLOCK_NUM_CACHE_PATH_NAME)
    if not os.path.exists(block_num_cache_abs_path):
        try:
           os.makedirs(block_num_cache_abs_path)
        except Exception:
           logger.debug("Path %s has created", block_num_cache_abs_path)     
    try:
        block_num_file = os.path.join(block_num_cache_abs_path, f"{rank}_{BLOCK_NUM_CACHE_FILE_NAME}")
        with open(block_num_file, "w", encoding="utf-8") as f:
            f.write(f"{block_bytes}")    
    except Exception:
        logger.debug("Failed to write block num into file:%s", block_num_file)
        
def delete_torchair_cache_file():
    torch_air_abs_path = get_current_work_dir()
    if os.path.exists(torch_air_abs_path):
        try:
           shutil.rmtree(torch_air_abs_path)
        except Exception:
            logger.debug("Failed to remove the file:%s", torch_air_abs_path)
 
def clear_var(*need_clear_tensors):
    for t in need_clear_tensors:
        del t
    gc.collect()
    torch.npu.empty_cache()

def get_attr_by_names(src_config, attrs, default_value):
        for attr in attrs:
            value = getattr(src_config, attr, 0)
            if value is None:
                continue
            if value > 0:
                return value
        return default_value