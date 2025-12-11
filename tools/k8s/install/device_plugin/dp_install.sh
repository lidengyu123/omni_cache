#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

############################################
# 1. 准备 Device Plugin 包和工作目录
############################################
echo "Step 1: Preparing Device Plugin package and working directory..."

# 对NPU节点增加标注的标签
echo "Adding label to NPU node..."
kubectl label nodes $(hostname) accelerator/huawei-npu="" --overwrite

# 解压 Helm chart
echo "Extracting Device Plugin Helm chart..."
TAR_FILE=modelarts-device-plugin-*.tgz

if ! ls $TAR_FILE >/dev/null 2>&1; then
  echo "[FATAL] ERROR: No tar file found in current directory: $TAR_FILE"
  exit 1
fi

tar -zxf $TAR_FILE


# 确保已经进入到正确的目录
cd modelarts-device-plugin || { echo "Failed to navigate to modelarts-device-plugin directory."; exit 1; }

echo "Helm chart extracted successfully."

############################################
# 2. 修改 values.yaml：指定镜像 & 社区版 K8s
############################################

echo "Step 2: Modifying values.yaml to specify image and community K8s..."

# 检查 values.yaml 是否已经包含修改的镜像和 isCommunityK8s 配置
if ! grep -q "image: registry-cbu.huawei.com/modelarts-rse/modelarts-device-plugin:7.3.0-20250926111134.aarch64" values.yaml; then
    # 修改镜像
    sed -i '/image:/c\  image: registry-cbu.huawei.com/modelarts-rse/modelarts-device-plugin:7.3.0-20250926111134.aarch64' values.yaml
    echo "Image updated successfully."
else
    echo "Image is already set to the required value."
fi

# 修改 isCommunityK8s 为 true
if ! grep -q "isCommunityK8s: true" values.yaml; then
    # 更新 isCommunityK8s 配置
    sed -i '/isCommunityK8s:/c\  isCommunityK8s: true' values.yaml
    echo "isCommunityK8s set to true."
else
    echo "isCommunityK8s is already set to true."
fi

echo "values.yaml updated successfully."

############################################
# 3. 调整 containerd：关闭 registry-cbu TLS 校验
############################################

echo "Step 3: Adjusting containerd to skip TLS verification for registry-cbu..."

# 检查并修改 /etc/containerd/config.toml 配置文件
echo ">>> Ensuring unique TLS skip verify for registry-cbu (idempotent)..."

CONFIG_FILE="/etc/containerd/config.toml"

# 1. 先删除所有旧的 registry-cbu tls 配置块（防止历史重复）
sed -i '/registry-cbu\.huawei\.com"\.tls\]/,+3d' "$CONFIG_FILE"

# 2. 追加唯一正确的一份
cat <<'EOF' >> "$CONFIG_FILE"

[plugins."io.containerd.grpc.v1.cri".registry.configs."registry-cbu.huawei.com".tls]
  insecure_skip_verify = true
EOF

# 3. 重启 containerd 并做存活校验
systemctl daemon-reload
systemctl restart containerd
sleep 2

if ! systemctl is-active --quiet containerd; then
  echo "[FATAL] containerd failed to start after updating TLS skip verify!"
  journalctl -u containerd -n 50 --no-pager
  exit 1
else
  echo "[OK] TLS skip verify for registry-cbu applied successfully (unique)"
fi

############################################
# 4. 安装 Device Plugin Helm Chart
############################################

echo "Step 4: Installing Device Plugin Helm chart..."

# 如果已安装过，则先卸载
helm uninstall madp -n kube-system 2>/dev/null || true

# 执行 Helm 安装
helm install madp "$SCRIPT_DIR/modelarts-device-plugin" \
  -f "$SCRIPT_DIR/modelarts-device-plugin/values.yaml" \
  -n kube-system

echo "Device Plugin Helm chart installed successfully."

############################################
# 5. 检查 Pod 状态
############################################

echo "Step 5: Verifying Pod status..."

# 等待几秒钟，确保 Pod 启动
sleep 6

# 检查 Device Plugin Pod 状态
kubectl get pods -n kube-system | grep -i device-plugin

echo "Deployment complete! Device Plugin Pod should be running."
