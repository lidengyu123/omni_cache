How it connects

- `NPUWorker` owns lifecycle and distributed setup, then delegates per-step execution to `NPUModelRunner`

- `CacheEngine` is a small utility used by the runner/worker for KV cache block transfers between CPU and NPU memory.
- Compilation and graph caching modes are controlled by `vllm_config.npu_compilation_config` (parsed in `compile_config.py`) and used throughout the runner and worker.