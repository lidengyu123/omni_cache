#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=========================================="
echo " Volcano Cleanup v2.0 (Final Safe Edition)"
echo "=========================================="

############################################
# 0 基础安全检查
############################################

if [[ $EUID -ne 0 ]]; then
  echo "[FATAL] 请使用 root 账号执行该脚本"
  exit 1
fi

if ! command -v kubectl &>/dev/null; then
  echo "[FATAL] kubectl 不存在，无法清理 Volcano"
  exit 1
fi

if ! kubectl get ns &>/dev/null; then
  echo "[FATAL] 当前 kubeconfig 不可用，无法访问集群"
  exit 1
fi

echo "[OK] kubectl & kubeconfig 正常"

############################################
# 1 强制删除 Volcano 相关运行态 Pod（最先停一切）
############################################

echo ">>> Step 1: Force deleting Volcano Pods..."

kubectl delete pod -n volcano-system -l app=volcano-admission --force --grace-period=0 2>/dev/null || true
kubectl delete pod -n volcano-system -l app=volcano-controllers --force --grace-period=0 2>/dev/null || true
kubectl delete pod -n volcano-system -l app=volcano-scheduler --force --grace-period=0 2>/dev/null || true
kubectl delete pod -n volcano-system --all --force --grace-period=0 2>/dev/null || true

sleep 5

############################################
# 2 删除 init Job（防止 Job 反复拉 Pod）
############################################

echo ">>> Step 2: Deleting Volcano init Job..."

kubectl delete job volcano-admission-init -n volcano-system 2>/dev/null || true
kubectl delete pod -n volcano-system -l job-name=volcano-admission-init --force --grace-period=0 2>/dev/null || true

############################################
# 3 删除 TLS Secret（必须在 Pod 停止后）
############################################
echo ">>> Step 3: Forcibly deleting Volcano TLS secret..."

kubectl delete secret volcano-admission-secret -n volcano-system 2>/dev/null || true
kubectl get secret volcano-admission-secret -n volcano-system &>/dev/null && \
kubectl delete secret volcano-admission-secret -n volcano-system --force --grace-period=0 || true


############################################
# 4 删除 Volcano 工作负载资源（Deployment / Service 等）
############################################

echo ">>> Step 4: Deleting Volcano workloads..."

kubectl delete deployment -n volcano-system --all 2>/dev/null || true
kubectl delete daemonset -n volcano-system --all 2>/dev/null || true
kubectl delete statefulset -n volcano-system --all 2>/dev/null || true
kubectl delete service -n volcano-system --all 2>/dev/null || true

############################################
# 5 强制卸载 Webhook 残留（只匹配 volcano）
############################################

echo ">>> Step 5: Force removing Volcano Webhook configurations..."

kubectl get validatingwebhookconfigurations 2>/dev/null | grep volcano | awk '{print $1}' \
  | xargs -r kubectl delete validatingwebhookconfiguration || true

kubectl get mutatingwebhookconfigurations 2>/dev/null | grep volcano | awk '{print $1}' \
  | xargs -r kubectl delete mutatingwebhookconfiguration || true

############################################
# 6 删除 Volcano CRD（必须在控制器之后）
############################################

echo ">>> Step 6: Deleting Volcano CRDs..."

kubectl get crd 2>/dev/null | grep volcano | awk '{print $1}' \
  | xargs -r kubectl delete crd || true

############################################
# 7 删除 Volcano Namespace（正常路径）
############################################

echo ">>> Step 7: Deleting Volcano namespace..."

kubectl delete namespace volcano-system 2>/dev/null || true
sleep 5

############################################
# 8 自动解除 namespace finalizer（防止 Terminating 卡死）
############################################

if kubectl get namespace volcano-system &>/dev/null; then
  STATUS=$(kubectl get ns volcano-system -o jsonpath='{.status.phase}')

  if [[ "$STATUS" == "Terminating" ]]; then
    echo ">>> Step 8: Force removing namespace finalizer for volcano-system..."

    kubectl patch namespace volcano-system \
      -p '{"spec":{"finalizers":[]}}' \
      --type=merge 2>/dev/null || true
  fi
fi

############################################
# 9 删除本地 TLS 证书文件
############################################

echo ">>> Step 9: Removing local TLS cert files..."

rm -f "$SCRIPT_DIR/volcano-tls.key" "$SCRIPT_DIR/volcano-tls.crt" 2>/dev/null || true

############################################
# 10 删除本地 Volcano 安装目录
############################################

echo ">>> Step 10: Skipping local Volcano directory removal (keeping offline files)"

##rm -rf "$SCRIPT_DIR" 2>/dev/null || true

############################################
# 11 删除本地 containerd 中的 Volcano 镜像
############################################

echo ">>> Step 11: Removing local Volcano images from containerd..."

ctr -n=k8s.io images ls 2>/dev/null | grep volcano | awk '{print $1}' \
  | xargs -r ctr -n=k8s.io images rm || true

############################################
# 最终验证
############################################

echo ">>> Final verification..."

kubectl get ns | grep -w volcano-system \
  && echo "[WARN] volcano namespace still exists" \
  || echo "[OK] volcano namespace removed"

kubectl get crd | grep volcano \
  && echo "[WARN] volcano CRD still exists" \
  || echo "[OK] volcano CRDs removed"

kubectl get validatingwebhookconfigurations | grep volcano \
  && echo "[WARN] volcano validating webhook still exists" \
  || echo "[OK] volcano validating webhook removed"

kubectl get mutatingwebhookconfigurations | grep volcano \
  && echo "[WARN] volcano mutating webhook still exists" \
  || echo "[OK] volcano mutating webhook removed"

kubectl get secret -A | grep volcano-admission-secret \
  && echo "[WARN] volcano-admission-secret still exists" \
  || echo "[OK] volcano-admission-secret removed"

echo "=========================================="
echo " Volcano Cleanup COMPLETED SAFELY "
echo "=========================================="
