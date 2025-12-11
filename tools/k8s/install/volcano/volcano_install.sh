#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

############################################
# 1. 准备目录 & 命名空间 & 安装 YAML
############################################

echo "Step 1: Preparing directory & namespace & installing YAML..."

# 创建 Volcano 命名空间
kubectl get namespace volcano-system &>/dev/null || kubectl create namespace volcano-system

# 下载适配 k8s v1.31 + arm64 的 v1.12 安装 YAML
curl -kLO https://raw.githubusercontent.com/volcano-sh/volcano/release-1.12/installer/volcano-development.yaml

# 部署 Volcano（CRD + controller + scheduler + admission 等）
sed -i 's/imagePullPolicy: Always/imagePullPolicy: IfNotPresent/g' volcano-development.yaml
kubectl apply -f volcano-development.yaml

echo "Volcano installation applied successfully."

############################################
# 2. 修 containerd：给 docker.io 配 TLS 跳过校验
############################################

echo "Step 2: Ensuring unique TLS skip verify for docker.io in containerd..."

CONFIG_FILE="/etc/containerd/config.toml"

# 1. 删除所有旧的 docker.io TLS 配置块（防止历史重复）
sed -i '/registry\.configs\."docker\.io"\.tls\]/,+3d' "$CONFIG_FILE"

# 2. 追加唯一正确的一份
cat <<'EOF' >> "$CONFIG_FILE"

[plugins."io.containerd.grpc.v1.cri".registry.configs."docker.io".tls]
  insecure_skip_verify = true
EOF

# 3. 重启 containerd 并做存活校验
systemctl daemon-reload
systemctl restart containerd
sleep 2

if ! systemctl is-active --quiet containerd; then
  echo "[FATAL] containerd failed to start after applying docker.io TLS skip verify!"
  journalctl -u containerd -n 50 --no-pager
  exit 1
else
  echo "[OK] docker.io TLS skip verify applied successfully (unique)"
fi

# 4. 强制唯一性校验（保险丝）
CNT=$(grep -c 'registry.configs."docker.io".tls' "$CONFIG_FILE")
if [ "$CNT" -ne 1 ]; then
  echo "[FATAL] docker.io TLS block count is $CNT (expected: 1)"
  exit 1
fi

############################################
# 3 使用本地 Volcano 镜像（假设镜像已下载至本地路径） 
############################################

echo "Step 3: Importing local Volcano images..."

# admission / init Job 用的 webhook 镜像
ctr -n=k8s.io images import "$SCRIPT_DIR/vc-webhook-manager-v1.12.2.tar"

# scheduler 镜像
ctr -n=k8s.io images import "$SCRIPT_DIR/vc-scheduler-v1.12.2.tar"

# controller-manager 镜像
ctr -n=k8s.io images import "$SCRIPT_DIR/vc-controller-manager-v1.12.2.tar"

echo "Local Volcano images imported successfully."

############################################
# 3.1 直接拉取 Volcano 相关镜像
############################################
# admission / init Job 用的 webhook 镜像
#ctr -n=k8s.io images pull docker.io/volcanosh/vc-webhook-manager:v1.12.2

# scheduler 镜像
#ctr -n=k8s.io images pull docker.io/volcanosh/vc-scheduler:v1.12.2

# controller-manager 镜像
#ctr -n=k8s.io images pull docker.io/volcanosh/vc-controller-manager:v1.12.2


############################################
# 4. 手工创建 admission 所需的 TLS Secret
############################################

echo "Step 4: Creating TLS secret for admission..."

# 生成自签私钥 & 证书（10 年）
openssl genrsa -out volcano-tls.key 2048
openssl req -x509 -new -nodes \
  -key volcano-tls.key \
  -sha256 -days 3650 \
  -out volcano-tls.crt \
  -subj "/CN=volcano-admission-service.volcano-system.svc"

# 使用 dry-run + apply 方式：不存在就创建，存在就覆盖 ✅
kubectl create secret generic volcano-admission-secret \
  --from-file=tls.crt=volcano-tls.crt \
  --from-file=tls.key=volcano-tls.key \
  --from-file=ca.crt=volcano-tls.crt \
  -n volcano-system \
  --dry-run=client -o yaml | kubectl apply -f -

# 确认 Secret 状态
kubectl get secret volcano-admission-secret -n volcano-system

echo "[OK] TLS secret for admission created or updated successfully."

############################################
# 5. 清理 init Job & 强制重建 Volcano 核心 Pod
############################################

echo "Step 5: Cleaning up init Job & forcing restart of Volcano core Pods..."

# 删掉 admission 的 init Job（已经不再需要自动生成 secret）
kubectl delete job volcano-admission-init -n volcano-system

# 确保 init Job 相关 Pod 全部清掉
kubectl delete pod -n volcano-system -l job-name=volcano-admission-init --force --grace-period=0

# 重建 admission / scheduler / controllers 的 Pod，让它们用本地镜像 + 新 secret

# admission
kubectl delete pod -n volcano-system -l app=volcano-admission --force --grace-period=0

# controllers
kubectl delete pod -n volcano-system -l app=volcano-controllers --force --grace-period=0

# scheduler
kubectl delete pod -n volcano-system -l app=volcano-scheduler --force --grace-period=0

echo "Volcano core Pods restarted successfully."

############################################
# 6. 最终验证
############################################

echo "Step 6: Verifying Pods status..."

# 等待 Pod 重启
sleep 15

kubectl get pods -n volcano-system
# 目标状态类似：
# volcano-admission-xxxxxx       1/1   Running
# volcano-controllers-xxxxxx     1/1   Running
# volcano-scheduler-xxxxxx       1/1   Running

echo "Deployment complete! Volcano core components should be running."