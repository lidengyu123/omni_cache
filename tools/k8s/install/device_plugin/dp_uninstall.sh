#!/bin/bash
set -e

echo "=============================================="
echo " Device Plugin Cleanup (FINAL IDEMPOTENT)     "
echo " Local Directory WILL NOT be deleted          "
echo "=============================================="

############################################
# 0 基础安全检查
############################################

if [[ $EUID -ne 0 ]]; then
  echo "[FATAL] 请使用 root 账号执行该脚本"
  exit 1
fi

if ! command -v kubectl &>/dev/null; then
  echo "[FATAL] kubectl 不存在，无法清理 Device Plugin"
  exit 1
fi

if ! command -v helm &>/dev/null; then
  echo "[FATAL] helm 不存在，无法清理 Device Plugin"
  exit 1
fi

if ! kubectl get ns &>/dev/null; then
  echo "[FATAL] 当前 kubeconfig 不可用，无法访问集群"
  exit 1
fi

echo "[OK] kubectl & helm & kubeconfig 正常"

############################################
# 1 卸载 Helm Release（最优先）
############################################

echo ">>> Step 1: Uninstalling Helm release madp..."

helm uninstall madp -n kube-system 2>/dev/null || true
sleep 3

############################################
# 2 强制删除 Device Plugin 相关 Pod
############################################

echo ">>> Step 2: Force deleting Device Plugin Pods..."

kubectl delete pod -n kube-system -l app=modelarts-device-plugin \
  --force --grace-period=0 2>/dev/null || true

kubectl get pods -n kube-system 2>/dev/null | grep -i device-plugin \
  | awk '{print $1}' \
  | xargs -r kubectl delete pod -n kube-system --force --grace-period=0 || true

sleep 3

############################################
# 3 删除 Device Plugin 相关工作负载
############################################

echo ">>> Step 3: Deleting Device Plugin workloads..."

kubectl delete daemonset  -n kube-system -l app=modelarts-device-plugin 2>/dev/null || true
kubectl delete deployment -n kube-system -l app=modelarts-device-plugin 2>/dev/null || true

############################################
# 4 删除 Service / ConfigMap / Secret（含强制兜底）
############################################

echo ">>> Step 4: Deleting Device Plugin Services / ConfigMaps / Secrets (force)..."

kubectl delete svc -n kube-system -l app=modelarts-device-plugin 2>/dev/null || true
kubectl delete cm  -n kube-system -l app=modelarts-device-plugin 2>/dev/null || true
kubectl delete secret -n kube-system -l app=modelarts-device-plugin 2>/dev/null || true

# 强制兜底删除 Secret（防止 finalizer 幽灵残留）
kubectl get secret -n kube-system -l app=modelarts-device-plugin -o name 2>/dev/null \
  | xargs -r kubectl delete -n kube-system --force --grace-period=0 || true

############################################
# 4.1 清理 Device Plugin 可能注册的 Webhook
############################################

echo ">>> Step 4.1: Removing Device Plugin Webhooks (if any)..."

kubectl get mutatingwebhookconfigurations 2>/dev/null | grep device-plugin | awk '{print $1}' \
  | xargs -r kubectl delete mutatingwebhookconfiguration || true

kubectl get validatingwebhookconfigurations 2>/dev/null | grep device-plugin | awk '{print $1}' \
  | xargs -r kubectl delete validatingwebhookconfiguration || true

############################################
# 5 清理 Node Label（自动识别）
############################################

echo ">>> Step 5: Removing NPU node label (auto-detect)..."

NPU_NODES=$(kubectl get nodes --show-labels \
  | grep accelerator/huawei-npu \
  | awk '{print $1}')

if [[ -z "$NPU_NODES" ]]; then
  echo "[OK] No nodes with accelerator/huawei-npu label found"
else
  for node in $NPU_NODES; do
    echo ">>> Removing label from node: $node"
    kubectl label nodes "$node" accelerator/huawei-npu- || true
  done
fi

############################################
# 6 本地 Device Plugin 工作目录（明确不删除）
############################################

echo ">>> Step 6: Keeping local Device Plugin directory SAFE"

############################################
# 7（可选）删除 containerd 中的 Device Plugin 镜像（带运行时防御）
############################################

echo ">>> Step 7: Removing Device Plugin images from containerd (if running)..."

if ! systemctl is-active --quiet containerd; then
  echo "[WARN] containerd is not running, skipping image cleanup"
else
  ctr -n=k8s.io images ls 2>/dev/null | grep modelarts-device-plugin \
    | awk '{print $1}' \
    | xargs -r ctr -n=k8s.io images rm || true
fi

############################################
# 8 最终验证（防幽灵残留）
############################################

echo ">>> Final verification..."

helm ls -n kube-system | grep madp \
  && echo "[WARN] Helm release madp still exists" \
  || echo "[OK] Helm release madp removed"

kubectl get pods -n kube-system | grep -i device-plugin \
  && echo "[WARN] Device Plugin Pod still exists" \
  || echo "[OK] Device Plugin Pods removed"

kubectl get secret -n kube-system | grep modelarts-device-plugin \
  && echo "[WARN] Device Plugin Secret still exists" \
  || echo "[OK] Device Plugin Secret removed"

kubectl get validatingwebhookconfigurations | grep device-plugin \
  && echo "[WARN] Device Plugin validating webhook still exists" \
  || echo "[OK] Device Plugin validating webhook removed"

kubectl get mutatingwebhookconfigurations | grep device-plugin \
  && echo "[WARN] Device Plugin mutating webhook still exists" \
  || echo "[OK] Device Plugin mutating webhook removed"

kubectl get nodes --show-labels | grep accelerator/huawei-npu \
  && echo "[WARN] Node label accelerator/huawei-npu still exists" \
  || echo "[OK] Node label accelerator/huawei-npu removed"

echo "=============================================="
echo " Device Plugin Cleanup COMPLETED (SAFE) "
echo " Local directory was NOT touched       "
echo "=============================================="
