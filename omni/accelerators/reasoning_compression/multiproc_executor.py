from vllm.config import VllmConfig
from vllm.v1.executor.multiproc_executor import UnreadyWorkerProcHandle
from vllm.v1.executor.multiproc_executor import WorkerProc
from vllm.utils import get_mp_context


@staticmethod
def make_worker_process(
    vllm_config: VllmConfig,
    local_rank: int,
    rank: int,
    distributed_init_method: str,
    input_shm_handle,  # Receive SchedulerOutput
) -> UnreadyWorkerProcHandle:
    context = get_mp_context()
    reader, writer = context.Pipe(duplex=False)

    process_kwargs = {
        "vllm_config": vllm_config,
        "local_rank": local_rank,
        "rank": rank,
        "distributed_init_method": distributed_init_method,
        "input_shm_handle": input_shm_handle,
        "ready_pipe": (reader, writer),
    }
    # Run EngineCore busy loop in background process.
    proc = context.Process(
        target=WorkerProc.worker_main,
        kwargs=process_kwargs,
        name=f"VllmWorker-{rank}",
        daemon=False,
    )

    proc.start()
    writer.close()
    return UnreadyWorkerProcHandle(proc, rank, reader)
