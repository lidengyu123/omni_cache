#!/bin/bash

set -e

DEFAULT_OMNI_OPS_PATH="/workspace/ops_code/omni-ops"


if [[ $# -eq 1 ]]; then
    OMNI_OPS_PATH="$1"
elif [[ -n "${OMNI_OPS_PATH}" ]]; then

    OMNI_OPS_PATH="${OMNI_OPS_PATH}"
else
    OMNI_OPS_PATH="${DEFAULT_OMNI_OPS_PATH}"
fi

if [[ ! -d "$OMNI_OPS_PATH" ]]; then
    echo "Error: OPS code path does not exist: $OMNI_OPS_PATH" >&2
    exit 1
fi

OMNI_OPS_PATH=$(realpath "$OMNI_OPS_PATH")
echo "omni code path: $OMNI_OPS_PATH"


source /usr/local/Ascend/ascend-toolkit/set_env.sh


cd "$OMNI_OPS_PATH/inference/ascendc"
bash build.sh


cd "$OMNI_OPS_PATH/inference/ascendc/output"
RUN_FILE=$(find . -maxdepth 1 -name "*.run" | head -n1)

if [[ -z "$RUN_FILE" ]]; then
    echo "Error: No *.run package found in output directory!" >&2
    exit 1
fi

chmod +x "$RUN_FILE"
"./$RUN_FILE" --quiet --install-path=/usr/local/Ascend/ascend-toolkit/latest/opp

source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash

echo "Starting ops build_and_install..."
cd "$OMNI_OPS_PATH/inference/ascendc/torch_ops_extension"
bash build_and_install.sh

echo "Success: Custom ops installed successfully."