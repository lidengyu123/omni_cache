# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import json
import os
import sys
import pickle
import queue
import socket
import struct
import subprocess
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Tuple, List, Dict, Union
from dataclasses import dataclass, field

import torch
import zmq
import uuid
import msgpack
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole)
from vllm.distributed.parallel_state import (
    get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size,
    get_tp_group)
from vllm.envs import VLLM_RPC_TIMEOUT
from vllm.logger import init_logger
from vllm.utils import get_open_port

from omni.accelerators.pd.utils import get_config_from_dict_or_env
# from omni.accelerators.pd.llmdatadist_manager import LLMDataDistManager, LLMDataDistConfig

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig
    from vllm.attention.backends.abstract import AttentionMetadata
    from vllm.forward_context import ForwardContext
    from vllm.v1.request import Request
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.model_executor.models.utils import extract_layer_index

from omni.models.config_loader.loader import model_extra_config

GET_META_MSG = b"get_meta_msg"
logger = init_logger(__name__)

from .omni_cache_connector_v1 import (
    LLMDataDistConnector as LLMDataDistConnector_V1,
    PrefillConnectorWorker, DecodeConnectorWorker,
    DatadistConnectorMetadata, DatadistConnectorMetadataPrefill,
    ReqMeta, ReqMetaPrefill, DTypeUtils, RouterDealerClient, _SendItem, PendingReq, _ZMQSendProxy,
    handle_exception,
    stop_logged_process,
    _wait_ports,
    stdout_reader,
    stdout_printer,
    decode_h2d_trigger,
    get_local_ip,
    PrefillConnectorScheduler as PrefillConnectorScheduler_V1,
    DecodeConnectorScheduler as DecodeConnectorScheduler_V1,
)

# seconds, used to free blocks after a delay once the request is finished
BLOCK_RELEASE_DELAY = 3000
PER_REQUEST_CONNECTION = 8

BASE_DIR = os.path.dirname(__file__)
OX_PATH = os.environ.get("OX_PATH", os.path.join(BASE_DIR, "ox/ox"))
OX_LOG_PATH = os.environ.get("OX_LOG_PATH", os.path.join("/data/ox_log"))

# Cluster/P-node configuration
P_NODE_LIST = os.environ.get("P_NODE_LIST", "7.150.13.67,7.150.14.143")

CLUSTER_LIST = [part.strip() for part in P_NODE_LIST.split(';') if part.strip()]
CLUSTER_SIZE = [len(part.split(',')) for part in CLUSTER_LIST][0]

NODE_IP_SPECS = [ip.strip()
              for segment in P_NODE_LIST.split(';')
              for ip in segment.split(',')
              if ip.strip()]

BASE_PORT = int(os.environ.get("BASE_PORT", "15077"))
ZMQ_BASE_PORT = int(os.environ.get("ZMQ_BASE_PORT", "17555"))

P_NODE_PORT_LIST = ';'.join(
    ','.join(f"{h.strip()}:{BASE_PORT}" for h in grp.split(',') if h.strip())
    for grp in P_NODE_LIST.split(';') if grp.strip()
)

ZMQ_DECODE_PUSH_REQUEST_TO_PREFILL_PORT = int(
    os.environ.get("ZMQ_DECODE_PUSH_REQUEST_TO_PREFILL_PORT", "17556")
)
ZMQ_PREFILL_PUSH_INFORMATION_TO_DECODE_BASE_PORT = int(
    os.environ.get("ZMQ_PREFILL_PUSH_INFORMATION_TO_DECODE_BASE_PORT", "17557")
)

# seconds, used to free blocks after a delay once the request is finished
BLOCK_RELEASE_DELAY = 3000

LLMDataDistConnector = LLMDataDistConnector_V1

class PrefillConnectorScheduler(PrefillConnectorScheduler_V1):

    def __init__(
        self,
        vllm_config: VllmConfig,
        cluster_id_start: str,
        host_ip: str,
        host_port: str,
    ):
        super().__init__(vllm_config, cluster_id_start, host_ip, host_port)

        # req_id -> {"ip": decode_ip, "rank": decode_dp_rank}
        self.decode_requests_dict: Dict[str, Dict[str, Union[str, int]]] = {}
        self._decode_requests_lock = threading.Lock()

        self.ctx = zmq.Context()
        self.input_socket = self.ctx.socket(zmq.PULL)
        self.input_socket.bind(
            f"tcp://{self.host_ip}:{ZMQ_DECODE_PUSH_REQUEST_TO_PREFILL_PORT}"
        )
        logger.info(
            "PrefillConnectorScheduler (d2p) bind tcp://%s:%d",
            self.host_ip,
            ZMQ_DECODE_PUSH_REQUEST_TO_PREFILL_PORT,
        )

        self.decode_zmq_socket_map: Dict[str, zmq.Socket] = {}

        t = threading.Thread(
            target=self._receive_and_record_decode_requests,
            daemon=True,
            name="prefill_receives_decode_requests_d2p",
        )
        t.start()

        self._prefill_pending: Dict[str, dict] = {}
        self._prefill_lock = threading.Lock()
        self._prefill_cv = threading.Condition(self._prefill_lock)
        self._prefill_sender_stop = threading.Event()
        self._prefill_sender_thread = threading.Thread(
            target=self._prefill_sender_loop,
            daemon=True,
            name="prefill_sender_loop_d2p",
        )
        self._prefill_sender_thread.start()

    def _receive_and_record_decode_requests(self) -> None:
        logger.info("Prefill (d2p) begins to receive decode requests")
        while True:
            try:
                if self.input_socket.poll(timeout=100) > 0:
                    msg = self.input_socket.recv_string()
                    decode_req = json.loads(msg)
                    logger.debug("[d2p] Prefill received decode request: %s", decode_req)
                    with self._decode_requests_lock:
                        self.decode_requests_dict.update(decode_req)
            except Exception as e:
                logger.error(
                    "[d2p] Prefill failed to receive the decode request message: %s",
                    e,
                )

    def _prefill_sender_loop(self) -> None:
        poll_interval = 1.0
        while not self._prefill_sender_stop.is_set():
            with self._prefill_cv:
                if not self._prefill_pending:
                    self._prefill_cv.wait(timeout=poll_interval)
                pending_ids = list(self._prefill_pending.keys())

            if not pending_ids:
                continue

            for req_id in pending_ids:
                if self._prefill_sender_stop.is_set():
                    break

                with self._decode_requests_lock:
                    decode_req = self.decode_requests_dict.pop(req_id, None)
                if not decode_req:
                    continue

                decode_ip = decode_req.get("ip")
                decode_rank = decode_req.get("rank")
                if decode_ip is None or decode_rank is None:
                    logger.warning(
                        "[d2p] Bad decode_request for %s: %s", req_id, decode_req
                    )
                    continue

                path = (
                    f"tcp://{decode_ip}:"
                    f"{ZMQ_PREFILL_PUSH_INFORMATION_TO_DECODE_BASE_PORT + int(decode_rank)}"
                )

                try:
                    socket_ = self.decode_zmq_socket_map.get(path)
                    if socket_ is None:
                        socket_ = self.ctx.socket(zmq.PUSH)
                        socket_.connect(path)
                        self.decode_zmq_socket_map[path] = socket_
                        logger.info("[d2p] Prefill create new socket path:%s", path)

                    with self._prefill_cv:
                        payload = self._prefill_pending.get(req_id)
                        if payload is None:
                            continue

                    data_to_be_sent = {req_id: payload}
                    json_data = json.dumps(data_to_be_sent)
                    socket_.send_string(json_data)
                    logger.info(
                        "[d2p] Prefill send required data for request %s to path:%s",
                        req_id,
                        path,
                    )

                    try:
                        if getattr(self, "metadata", None) is not None:
                            self.metadata.add_new_req(
                                request_id=req_id,
                                local_block_ids=payload.get("remote_block_ids"),
                                kv_transfer_params=payload,
                            )
                    except Exception:
                        logger.exception(
                            "[d2p] metadata.add_new_req failed for %s", req_id
                        )

                    with self._prefill_cv:
                        self._prefill_pending.pop(req_id, None)

                except Exception as e:
                    logger.error(
                        "[d2p] Failed to send required data for request %s to %s: %s",
                        req_id,
                        path,
                        e,
                    )

    def request_finished(
        self,
        request: "Request",
        block_ids: List[int],
        spec_token_ids: Optional[List[int]] = None,
    ) -> Tuple[bool, Optional[dict]]:

        spec_token_ids = spec_token_ids or []
        if request.status != RequestStatus.FINISHED_LENGTH_CAPPED:
            return False, None

        delay_free_blocks = bool(block_ids)
        if delay_free_blocks:
            self.requests_finish_time[request.request_id] = time.monotonic()

        payload = dict(
            remote_block_ids=block_ids,
            remote_cluster_id=self.cluster_id_start,
            remote_host_ip=f"tcp://{self.host_ip}:{self.host_port}",
            spec_token_ids=spec_token_ids,
            remote_dp_rank=self.vllm_config.parallel_config.data_parallel_rank,
            remote_request_id=request.request_id,
        )

        if delay_free_blocks:
            with self._prefill_cv:
                self._prefill_pending[request.request_id] = payload
                self._prefill_cv.notify()

        return delay_free_blocks, payload

class DecodeConnectorScheduler(DecodeConnectorScheduler_V1):
    def __init__(self, vllm_config: VllmConfig):
        super().__init__(vllm_config)

        infoType = Union[None, str, List[int]]
        remoteInfoType = Dict[str, infoType]
        self.prefill_info_dict: Dict[str, remoteInfoType] = {}
        self._prefill_info_dict_lock = threading.Lock()

        self.ctx = zmq.Context()
        self.local_ip = get_local_ip()
        self.dp_rank = vllm_config.parallel_config.data_parallel_rank_local

        self.input_socket = self.ctx.socket(zmq.PULL)
        self.input_socket.bind(
            f"tcp://{self.local_ip}:"
            f"{ZMQ_PREFILL_PUSH_INFORMATION_TO_DECODE_BASE_PORT + self.dp_rank}"
        )
        logger.info(
            "DecodeConnectorScheduler (d2p) bind tcp://%s:%d",
            self.local_ip,
            ZMQ_PREFILL_PUSH_INFORMATION_TO_DECODE_BASE_PORT + self.dp_rank,
        )

        self.prefill_zmq_socket_map: Dict[str, zmq.Socket] = {}

        t = threading.Thread(
            target=self.receive_and_record_prefill_information,
            daemon=True,
            name="decode_receives_prefill_information_d2p",
        )
        t.start()

    def receive_and_record_prefill_information(self):
        logger.info("Decode (d2p) begins to receive prefill information")
        while True:
            try:
                if self.input_socket.poll(timeout=100) > 0:
                    msg = self.input_socket.recv_string()
                    prefill_info = json.loads(msg)
                    logger.debug("[d2p] Decode received prefill information: %s", prefill_info)
                    with self._prefill_info_dict_lock:
                        self.prefill_info_dict.update(prefill_info)
            except Exception as e:
                logger.error("[d2p] Failed to receive the prefill information:%s", e)


    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> Tuple[int, bool]:
        if request.request_id in self.processed_request:
            return 0, False

        params = request.kv_transfer_params
        if params is None:
            return 0, False

        prefill_ip = params["remote_cluster_id"]
        remote_req_id = params["remote_request_id"]

        path = f"tcp://{prefill_ip}:{ZMQ_DECODE_PUSH_REQUEST_TO_PREFILL_PORT}"
        socket_ = self.prefill_zmq_socket_map.get(path)
        if socket_ is None:
            socket_ = self.ctx.socket(zmq.PUSH)
            socket_.connect(path)
            self.prefill_zmq_socket_map[path] = socket_
            logger.info("[d2p] Decode create new socket path:%s", path)

        try:
            decode_inf = {remote_req_id: {"ip": self.local_ip, "rank": self.dp_rank}}
            socket_.send_string(json.dumps(decode_inf))
            with self._prefill_info_dict_lock:
                self.prefill_info_dict.setdefault(remote_req_id, {})
            logger.info("[d2p] Decode send request to prefill %s", path)
        except Exception as e:
            logger.error("[d2p] Failed to send request to prefill %s:%s", path, e)
            
        logger.debug(
            "DatadistConnector (d2p) get_num_new_matched_tokens: "
            "num_computed_tokens=%s, kv_transfer_params=%s",
            num_computed_tokens,
            params,
        )

        if num_computed_tokens % self.block_size != 0:
            raise RuntimeError(
                "num_computed_tokens must be divisible by self.block_size"
            )
        rounded_num_prompt_tokens = self._round_up(
            len(request.prompt_token_ids), self.block_size
        )
        count = max(rounded_num_prompt_tokens - num_computed_tokens, 0)
        return count, count > 0

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ):
        logger.debug(
            "Request id %s: blocks length is %d",
            request.request_id,
            len(blocks.blocks),
        )
        params = request.kv_transfer_params
        logger.debug(
            "DatadistConnector (d2p) update_state_after_alloc: "
            "num_external_tokens=%s, kv_transfer_params=%s",
            num_external_tokens,
            params,
        )

        if params is not None:
            self._reqs_need_recv[request.request_id] = (request, blocks)

    def build_connector_metadata(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        metadata = DatadistConnectorMetadata()

        for req_id, (req, blocks) in list(self._reqs_need_recv.items()):
            if req.kv_transfer_params is None:
                logger.warning(
                    "[d2p] For request %s: kv_transfer_params now is None", req_id
                )
                continue

            with self._prefill_info_dict_lock:
                prefill_information = self.prefill_info_dict.pop(req_id, None)

            if not prefill_information:
                continue

            req.kv_transfer_params = prefill_information
            params = req.kv_transfer_params
            block_ids = None
            if params.get("remote_block_ids"):
                if all(p in params for p in ("remote_cluster_id", "remote_host_ip")):
                    block_ids = blocks.get_unhashed_block_ids()
                else:
                    logger.warning(
                        "[d2p] Got invalid KVTransferParams: %s.", params
                    )

            self.processed_request.add(req_id)
            metadata.add_new_req(
                request_id=req_id,
                local_block_ids=block_ids,
                kv_transfer_params=req.kv_transfer_params,
            )
            req.kv_transfer_params = None
            self._reqs_need_recv.pop(req_id, None)

        if self.async_pull_kv and scheduler_output is None and metadata.requests:
            serialized_data = pickle.dumps(metadata)
            self.pub.send(serialized_data)

        return metadata
    
def get_local_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    finally:
        s.close()
    return ip