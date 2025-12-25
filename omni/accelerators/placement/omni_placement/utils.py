# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import torch
import torch_npu
import time
import yaml
import os
from functools import wraps
import ctypes
from . import omni_placement
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional, Dict, Any

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_YAML_PATH = BASE_DIR / "config.yaml"
DEFAULT_YAML_PATH = str(DEFAULT_YAML_PATH)

def get_expert_ids(local_rank_pattern):
    """
    Temporarily provided.
    Converts a tensor pattern into a list of expert IDs for each layer.

    Args:
        local_rank_pattern (torch.Tensor): The pattern tensor, dtype: bool, shape: [num_layers, num_experts].
    Returns:
        list: A nested list where the index corresponds to the layer index, and the value is a list of local expert indices.
              Structure: [[...], [...]]
    """
    if not isinstance(local_rank_pattern, torch.Tensor):
        raise TypeError("placement_pattern_current_rank must be a torch.Tensor")
    if local_rank_pattern.dtype != torch.bool:
        raise ValueError("placement_pattern_current_rank must have dtype torch.bool")
    if local_rank_pattern.dim() != 2:
        raise ValueError("placement_pattern_current_rank must be a 2D tensor")

    layer_expert_ids_list = []
    for layer_id, experts in enumerate(local_rank_pattern):
        global_expert_idxs = torch.where(experts)[0].sort()[0].tolist()
        layer_expert_ids_list.append(global_expert_idxs)
    return layer_expert_ids_list


def filter_dict_keys(param_dict, filter_func, filter_param={}):
    """
    Filters the keys of a dictionary based on a filter function.

    Args:
        param_dict (dict): The input dictionary.
        filter_func (callable): A filter function that accepts a key and additional parameters, returning a boolean.
        filter_param (dict): Additional parameters to pass to the filter_func. Defaults to {}.

    Returns:
        dict: A new dictionary with the filtered keys.
    """
    if not isinstance(param_dict, dict):
        raise TypeError("param_dict must be a dictionary")
    if not callable(filter_func):
        raise TypeError("filter_func must be callable")

    return {k: v for k, v in param_dict.items() if filter_func(k, **filter_param)}

def convert_param_dict_to_list(param_dict,layer_func, layer_func_param={}):
    """
    Converts a dictionary to a list, where the list index is determined by a function that extracts the layer index.

    Args:
        param_dict (dict): The input dictionary with string keys.
        layer_func (callable): A function that extracts the layer index from a key, returning an integer.
        layer_func_param (dict): Additional parameters to pass to the layer_func. Defaults to {}.

    Returns:
        list: The converted list, with a nested structure. The first dimension's index corresponds to the layer index.
              Structure: [list[list[list]]]

    Raises:
        TypeError: If param_dict is not a dictionary or layer_func is not callable.
        ValueError/IndexError: Exceptions raised by layer_func.
    """

    def combine_tensors_to_nested_list(tensor_list):
        """
        Combines a list of tensors with shape [N, M] element-wise into a nested list structure.

        Args:
            tensor_list (list): A list containing multiple torch.Tensors, each with shape [N, M].

        Returns:
            list: A nested list with the structure: [[tensor1_0, tensor2_0, ...], [tensor1_1, tensor2_1, ...], ...]

        Raises:
            ValueError: If tensor_list is empty or if tensor shapes do not match.
            TypeError: If tensor_list is not a list or contains non-tensor elements.
        """
        if not isinstance(tensor_list, list):
            raise TypeError("tensor_list must be a list")
        if not tensor_list:
            raise ValueError("tensor_list cannot be empty")

        for t in tensor_list:
            if not isinstance(t, torch.Tensor):
                raise TypeError("All elements in tensor_list must be torch.Tensor")

        unbound_tensors = [torch.unbind(t, dim=0) for t in tensor_list]
        return [list(group) for group in zip(*unbound_tensors)]


    if not isinstance(param_dict, dict):
        raise TypeError("param_dict must be a dictionary")
    if not callable(layer_func):
        raise TypeError("layer_func must be callable")

    max_idx = -1
    for key in param_dict.keys():
        layer_idx = layer_func(key,**layer_func_param)
        max_idx = max(max_idx, layer_idx)

    result_list = [[] for _ in range(max_idx + 1)]

    for key, value in param_dict.items():
        layer_idx = layer_func(key,**layer_func_param)
        result_list[layer_idx].append(value)

    for layer_idx,tensor_list in enumerate(result_list):
        if len(tensor_list)==0: continue
        result_list[layer_idx] = combine_tensors_to_nested_list(tensor_list)
    return result_list

def convert_param_to_ctype(param_list):
    """
    Gets the address of tensors in a list and converts them to omni_placement.Tensor objects.

    Args:
        param_list (list): A nested list.
                           Dim 0: layer_idx.
                           Dim 1: local_expert_idx.
                           Dim 2: number of params for an expert (Bias, Weight, ...).
                           Element: torch.Tensor.

    Returns:
        list: A nested list with the same structure, but elements are omni_placement.Tensor objects.
    """
    if not isinstance(param_list, list):
        raise TypeError("param_list must be a list")

    def tensor_to_omni_tensor(tensor, tensor_name):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("All elements must be torch.Tensor")
        length = tensor.numel()
        element_size = tensor.element_size()
        address = tensor.data_ptr()
        dtype = str(tensor.dtype)[len('torch.'):]
        weight = omni_placement.Tensor(
            data_ptr=address,
            length=length,
            element_size=element_size,
            dtype = dtype,
            name=tensor_name
        )
        return weight

    return [
        [
            [tensor_to_omni_tensor(tensor,f"layer.{layer_idx}.expert.{expert_idx}.weight.{tensor_idx}") for tensor_idx,tensor in enumerate(expert_params)]
            for expert_idx,expert_params in enumerate(local_expert_params)
        ]
        for layer_idx,local_expert_params in enumerate(param_list)
    ]

def calculate_time(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        prefix = kwargs.pop('prefix', "")
        start_time =  time.perf_counter()
        result = func(*args, **kwargs)
        torch.npu.synchronize()
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        try:
            rank = torch.distributed.get_rank()
        except:
            rank = 0
        if rank ==0:
            print(f"rank: {rank}:, {prefix}Function '{func.__name__}' took {elapsed_time:.6f} seconds to execute",flush=True)
        return result 
    return wrapper

def _merge_configs_with_conflict_check(*configs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merges multiple dictionaries. Raises ValueError if a key has conflicting values.
    """
    merged_dict = {}
    for config in configs:
        if not isinstance(config, dict):
            raise TypeError(f"All config items must be dictionaries, but received type: {type(config)}")
        
        for key, value in config.items():
            if key in merged_dict and merged_dict[key] != value:
                raise ValueError(
                    f"Conflict found for key '{key}'. "
                    f"Existing value: '{merged_dict[key]}', New value: '{value}'."
                )
            merged_dict[key] = value
    return merged_dict

def _default_omni_placement_process_func(input_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    A default processing function to convert specific input keys to Omni-Placement configuration keys.

    This function checks for specific keys in the input dictionary and generates new configuration items
    based on their values. For example, it converts the 'is_prefill' key to 'enable_rank_round_robin'.
    You can add more conversion rules to this function.

    Args:
        input_dict (Dict[str, Any]): The configuration dictionary merged from `*other_configs`.

    Returns:
        Dict[str, Any]: A new dictionary containing the converted key-value pairs.
    """
    if not isinstance(input_dict, dict):
        print(f"Warning: process_func expected a dictionary but received {type(input_dict)}")
        return {}

    output_dict = {}

    if 'is_pd_prefill' in input_dict:
        output_dict['enable_rank_round_robin'] = not input_dict['is_pd_prefill']
        print(f"Processing function detected 'is_pd_prefill': {input_dict['is_pd_prefill']}, "
              f"converted to 'enable_rank_round_robin': {output_dict['enable_rank_round_robin']}")

    output_dict['enable_zero_expert'] = (input_dict.get('model_name') == 'longcat-flash')
        
    return output_dict

def apply_omni_placement_attributes(
    additional_config: dict,
    *other_configs: Dict[str, Any],
    yaml_file_path: str = DEFAULT_YAML_PATH,
    process_func: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = _default_omni_placement_process_func
):
    """
    Merges configurations based on priority and writes them to a YAML file.

    Merge Logic:
    1. First, all `*other_configs` are merged. A conflict in key-value pairs among them will raise an error.
    2. If a `process_func` is provided (defaults to `_default_omni_placement_process_func`), it will be
       applied to the merged result of `other_configs` to generate specific configurations.
    3. Finally, the content of `additional_config['omni_placement_config']` is merged.
       If there are common keys, values from `additional_config` will overwrite those from `other_configs`
       and the `process_func` output.

    Args:
        additional_config (dict): The main configuration dictionary, which must contain the 'enable_omni_placement' key.
                                  Values in its 'omni_placement_config' sub-dictionary have the highest priority.
        *other_configs (Dict[str, Any]): Any number of other configuration dictionaries to be merged and processed.
        yaml_file_path (str): The path to the target YAML file.
        process_func (Callable, optional): 
            An optional callback function to process the merged result of `other_configs` before merging
            with the main config. It should accept a dictionary and return a processed dictionary.
            Defaults to `_default_omni_placement_process_func`.
    """
    try:
        # Try to read the existing YAML file
        try:
            print(f"Attempting to read YAML file: {yaml_file_path}")
            # Ensure the directory exists
            dir_path = os.path.dirname(yaml_file_path)
            if dir_path:
                os.makedirs(dir_path, exist_ok=True)
            with open(yaml_file_path, 'r', encoding='utf-8') as file:
                existing_data = yaml.safe_load(file) or {}
            print("Current YAML file content (before update):")
            print(yaml.dump(existing_data, allow_unicode=True, sort_keys=False))
        except FileNotFoundError:
            existing_data = {}
            print(f"YAML file '{yaml_file_path}' not found, a new file will be created.")

        # Check if omni_placement is enabled
        if not additional_config or not additional_config.get("enable_omni_placement"):
            print("'enable_omni_placement' is not set or is False, no action will be taken.")
            return
               
        # 1. Separate the primary config from other configs
        print("Separating primary config and other configs...")
        primary_config = additional_config.get("omni_placement_config", {})
        
        # 2. Merge all `other_configs` and check for internal conflicts
        merged_other_configs = {}
        if other_configs:
            print("Starting to merge 'other_configs'...")
            merged_other_configs = _merge_configs_with_conflict_check(*other_configs)
            print(f"Successfully merged 'other_configs'. Result:\n{merged_other_configs}")
        else:
            print("No 'other_configs' were provided for merging.")
        
        # 3. If it exists, apply `process_func` to the merged `other_configs`
        processed_other_configs = {}
        if process_func:
            print("Processing function (process_func) detected, starting custom processing on the merged 'other_configs'...")
            processed_other_configs = process_func(merged_other_configs)
            print(f"Custom processing complete. Processed 'other_configs':\n{processed_other_configs}")
        else:
            print("No processing function provided.")
            
        # 4. Merge the primary config with the processed other configs, with the primary config taking precedence
        print("Starting final merge. Values from the primary config will override others.")
        # Using dictionary unpacking, keys from the latter will overwrite keys from the former.
        # Precedence order: processed_other_configs < primary_config
        final_config_to_apply = {**processed_other_configs, **primary_config}
        print(f"Final configuration to apply (before special handling):\n{final_config_to_apply}")

        if "pattern_path" in final_config_to_apply:
            pattern_path = final_config_to_apply["pattern_path"]
            if pattern_path is None or (isinstance(pattern_path, str) and pattern_path.strip().lower() == "null") or pattern_path == "":
                print("Detected 'pattern_path' is empty or 'null', setting its value to None.")
                final_config_to_apply["pattern_path"] = None

        # Update existing_data with the final configuration
        for key, value in final_config_to_apply.items():
            existing_data[key] = value

        # Write the updated data back to the YAML file
        with open(yaml_file_path, 'w', encoding='utf-8') as file:
            yaml.safe_dump(existing_data, file, allow_unicode=True, sort_keys=False)
            print(f"Successfully updated YAML file: {yaml_file_path}")
            print("Updated YAML file content:")
            print(yaml.dump(existing_data, allow_unicode=True, sort_keys=False))
            
    except (ValueError, TypeError) as e:
        print(f"Configuration merge failed: {str(e)}")
    except Exception as e:
        print(f"An unknown error occurred while updating the YAML file: {str(e)}")