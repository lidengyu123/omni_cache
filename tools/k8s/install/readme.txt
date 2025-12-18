插入相应代理
export http_proxy=""
export https_proxy=""
export HTTP_PROXY="httpproxy"exportHTTPSPROXY="
https_proxy"
export no_proxy=""
export NO_PROXY="$no_proxy"

配置合适的DNS
vi /etc/resolv.conf
search openstacklocal
nameserver 8.8.8.8
nameserver 8.8.4.4
......

部署完整的k8s v1.31版本

1：bash K8s_Oneclick_Setup
2：cd kuberinfer ; bash kuberinfer_install
3：cd Volcano ; bash volcano_install
4：cd Device_Plugin ; bash dp_install

其中部署以下组件的时候需要以下相关包
kuberinfer:
modelarts-infers-operator-*-aarch64-*.tar
modelarts-infers-operator-*-*.tgz

Volcano: 
vc-webhook-manager-v1.12.2.tar
vc-scheduler-v1.12.2.tar
vc-controller-manager-v1.12.2.tar

Device_Plugin:


完成了部署主节点单节点集群，如果需要清除相应的安装文件，从安装步骤的倒序依次运行uninstall脚本

如果后续要添加工作节点进入主节点集群，也是同样的先在工作节点上按照以上步骤全部装好后，后续参考文档<control_plane_to_worker_node.txt>里的步骤依次完成即可