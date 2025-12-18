# 部署配置与操作步骤
## 一、环境配置
### 1. 配置网络代理
```bash
# 插入相应代理地址
export http_proxy=""
export https_proxy=""
export HTTP_PROXY="http_proxy"
export HTTPS_PROXY="https_proxy"
export no_proxy=""
export NO_PROXY="$no_proxy"
```

### 2. 配置DNS
编辑DNS配置文件：
```bash
vi /etc/resolv.conf
```
在文件中添加/修改以下内容：
```
search openstacklocal
nameserver 8.8.8.8
nameserver 8.8.4.4
......
```

## 二、部署k8s v1.31版本集群（主节点单节点）
执行以下步骤完成完整部署：
1. 一键部署k8s基础环境：
   ```bash
   bash K8s_Oneclick_Setup
   ```
2. 部署kuberinfer组件：
   ```bash
   cd kuberinfer ; bash kuberinfer_install
   ```
3. 部署Volcano组件：
   ```bash
   cd Volcano ; bash volcano_install
   ```
4. 部署Device_Plugin组件：
   ```bash
   cd Device_Plugin ; bash dp_install
   ```

## 三、部署组件所需依赖包
### 1. kuberinfer组件依赖
```
modelarts-infers-operator-*-aarch64-*.tar
modelarts-infers-operator-*-*.tgz
```

### 2. Volcano组件依赖
```
vc-webhook-manager-v1.12.2.tar
vc-scheduler-v1.12.2.tar
vc-controller-manager-v1.12.2.tar
```

### 3. Device_Plugin组件依赖
```
modelarts-device-plugin-*.tgz
```

## 四、后续操作说明
### 1. 清除安装文件
若需要清除相应的安装文件，**从安装步骤的倒序依次运行各组件的uninstall脚本**。

### 2. 添加工作节点
若后续要添加工作节点到主节点集群，需先在工作节点上完成上述所有部署步骤，再参考文档`<control_plane_to_worker_node.txt>`中的步骤依次操作。