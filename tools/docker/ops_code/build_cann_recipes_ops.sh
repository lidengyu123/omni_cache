#!/bin/bash

set -e

DEFAULT_OPS_CODE_PATH="/workspace/ops_code/cann-recipes-infer"


if [[ $# -eq 1 ]]; then
    OPS_CODE_PATH="$1"
elif [[ -n "${OPS_CODE_PATH}" ]]; then

    OPS_CODE_PATH="${OPS_CODE_PATH}"
else
    OPS_CODE_PATH="${DEFAULT_OPS_CODE_PATH}"
fi

if [[ ! -d "$OPS_CODE_PATH" ]]; then
    echo "Error: OPS code path does not exist: $OPS_CODE_PATH" >&2
    exit 1
fi

OPS_CODE_PATH=$(realpath "$OPS_CODE_PATH")
echo "CANN recipes code path: $OPS_CODE_PATH"


source /usr/local/Ascend/ascend-toolkit/set_env.sh


cd "$OPS_CODE_PATH/ops/ascendc"
bash build.sh --disable-check-compatible


cd "$OPS_CODE_PATH/ops/ascendc/output"
RUN_FILE=$(find . -maxdepth 1 -name "CANN-custom_ops-*.run" | head -n1)

if [[ -z "$RUN_FILE" ]]; then
    echo "Error: No CANN-custom_ops-*.run package found in output directory!" >&2
    exit 1
fi

chmod +x "$RUN_FILE"
"./$RUN_FILE" --quiet --install-path=/usr/local/Ascend/ascend-toolkit/latest/opp


source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash

echo "Starting ops build_and_install..."
cd "$OPS_CODE_PATH/ops/ascendc/torch_ops_extension"
bash build_and_install.sh

echo "Success: Custom ops installed successfully."