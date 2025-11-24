// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include "moe_weights.h"
#include <acl/acl.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <fstream> // 用于文件操作
#include <iomanip>
#include <iostream>
#include <numeric>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>
#include <sys/file.h>
#include <sys/mman.h> // For shared memory (POSIX-like)
#include <thread>
#include <tuple>
#include <unistd.h>
#include <unordered_set>
#include <utility>
#include <vector>

// #include <torch/extension.h>
#include "hccl/hccl.h"
#include "hccl/hccl_types.h"

namespace py = pybind11;

void ExpertWeights::enqueueSwapInformation(Distribution *dist_ptr,
                                           size_t t_rank,
                                           bool need_enqueue_recv_buff) {
    std::vector<size_t> lengths;
    std::vector<std::string> dtypes;
    std::vector<void *> address;
    std::vector<size_t> sizes;
    std::vector<void *> recv_buffs;
    std::vector<size_t> t_ranks;
    for (auto &weight : weights_) {
        lengths.push_back(weight.get_length());
        dtypes.push_back(weight.get_dtype());
        address.push_back(weight.get_data_ptr());
        sizes.push_back(weight.get_total_size());
        recv_buffs.emplace_back(dist_ptr->get_recv_buff_address(
            need_enqueue_recv_buff, weight.get_total_size()));
        t_ranks.push_back(t_rank);
    }
    TransDesc expert_trans_desc;
    expert_trans_desc.address = address;
    expert_trans_desc.lengths = lengths;
    expert_trans_desc.dtypes = dtypes;
    expert_trans_desc.sizes = sizes;
    expert_trans_desc.recv_buffs = recv_buffs;
    expert_trans_desc.t_rank = t_ranks;

    dist_ptr->prepare_batch(need_enqueue_recv_buff, expert_trans_desc);
}

size_t MoEWeights::get_expert_itemnum() {
    ExpertWeights expert = getExpert(0, 0);
    return expert.get_weights().size();
}

void MoEWeights::replacement(Distribution *dist_ptr, size_t layer_idx,
                             size_t source_rank, size_t source_global_position,
                             size_t target_rank, size_t target_global_position,
                             bool need_enqueue_recv_buff) {
    size_t localExpPos =
        source_rank == rank_ ? source_global_position : target_global_position;
    localExpPos = localExpPos % getNumDeployExpertsPerRank();
    ExpertWeights expert = getExpert(layer_idx, localExpPos);
    size_t t_rank = (source_rank == rank_) ? target_rank : source_rank;
    expert.enqueueSwapInformation(dist_ptr, t_rank, need_enqueue_recv_buff);
}

MoEWeights::MoEWeights(size_t num_experts) : num_experts_(num_experts) {
    shm_ptr_ = nullptr;
    count_ptr_ = nullptr;
    world_size_ = 1;
    num_deploy_experts_per_rank_ = num_experts_ / world_size_;
    shm_unlink(shm_name_.c_str());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
}

MoEWeights::MoEWeights(size_t num_experts, size_t world_size)
    : world_size_(world_size), num_experts_(num_experts) {
    shm_ptr_ = nullptr;
    count_ptr_ = nullptr;
    num_deploy_experts_per_rank_ = num_experts_ / world_size_;
    shm_unlink(shm_name_.c_str());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
}

MoEWeights::MoEWeights(size_t num_experts, size_t rank, size_t world_size)
    : rank_(rank), world_size_(world_size), num_experts_(num_experts) {
    shm_ptr_ = nullptr;
    count_ptr_ = nullptr;
    num_deploy_experts_per_rank_ = num_experts_ / world_size_;
    shm_unlink(shm_name_.c_str());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
}

MoEWeights::MoEWeights(size_t num_experts, size_t num_deploy_experts,
                       size_t rank, size_t world_size)
    : rank_(rank), world_size_(world_size), num_experts_(num_experts),
      num_deploy_experts_(num_deploy_experts) {
    shm_ptr_ = nullptr;
    count_ptr_ = nullptr;
    num_deploy_experts_per_rank_ = num_deploy_experts_ / world_size_;
    shm_unlink(shm_name_.c_str());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
}

MoEWeights::MoEWeights(size_t num_experts, size_t rank, size_t world_size,
                       const char *rankTableFile)
    : rank_(rank), world_size_(world_size), num_experts_(num_experts) {
    dist_ptr_ =
        new Distribution(num_experts / world_size, rank_, world_size_,
                         rankTableFile, HcclCommInitType::RankTableFile);
    dist_ptr_->printCommInfo();
    shm_ptr_ = nullptr;
    count_ptr_ = nullptr;
    num_deploy_experts_per_rank_ = num_experts_ / world_size_;
    shm_unlink(shm_name_.c_str());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
}

MoEWeights::MoEWeights(size_t num_experts, size_t rank, size_t world_size,
                       Distribution *dist_ptr)
    : rank_(rank), world_size_(world_size), num_experts_(num_experts),
      dist_ptr_(dist_ptr) {
    dist_ptr_->printCommInfo();
    shm_ptr_ = nullptr;
    count_ptr_ = nullptr;
    shm_unlink(shm_name_.c_str());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
}

MoEWeights::~MoEWeights() {
    delete dist_ptr_;
    // 清理控制共享内存
    if (shm_ptr_) {
        munmap(shm_ptr_, shm_size_);
        munmap(count_ptr_, sizeof(CountData));
        shm_unlink(shm_name_.c_str());
    }
}

void MoEWeights::init_weights(
    const std::vector<std::vector<std::vector<Tensor>>> &npu_weights,
    bool init_shm) {

    if (npu_weights.size() == 0) {
        throw std::runtime_error(
            "npu_weights.size() is 0, which is the layer dimension");
    }

    if (npu_weights[0].size() == 0) {
        throw std::runtime_error(
            "npu_weights[0].size() is 0, which is the experts dimension");
    }

    if (npu_weights[0].size() != num_deploy_experts_per_rank_) {
        throw std::runtime_error("npu_weights[0].size() is: " +
                                 std::to_string(npu_weights[0].size()) +
                                 " while num_deploy_experts_per_rank_ is:" +
                                 std::to_string(num_deploy_experts_per_rank_));
    }

    npu_weights_.resize(npu_weights.size()); // 预分配层数
    for (size_t layer_idx = 0; layer_idx < npu_weights.size(); ++layer_idx) {
        std::vector<ExpertWeights> layer_experts;
        layer_experts.resize(npu_weights[layer_idx].size()); // 预分配专家数
        for (size_t expert_idx = 0; expert_idx < npu_weights[layer_idx].size();
             ++expert_idx) {
            // 为每个专家创建 ExpertWeights 对象
            layer_experts.at(expert_idx) =
                ExpertWeights(npu_weights[layer_idx][expert_idx]);
        }
        npu_weights_.at(layer_idx) = std::move(layer_experts);
    }

    if (npu_weights_.size() == 0 || npu_weights_[0].size() == 0) {
        throw std::runtime_error("Invalid nums of layer or expert of "
                                 "npu_weights_: size cannot be 0");
    }

    npu_weights_[0][0].info();

    num_layers_ = npu_weights_.size();
    size_t expert_size =
        npu_weights_[0][0].get_total_size(); // FIXEME: 每个专家的大小均一致
    if (expert_size == 0) {
        throw std::runtime_error("Invalid size: size cannot be 0");
    }

    std::cout << "The Bytes of one Experts is: " << expert_size << std::endl;

    // TODO: 根据Queue Size 先分配一块显存
    is_initilized_ = true;
    if (!init_shm) {
        std::unique_lock<std::mutex> lock = acquire_lock();
        lock.unlock();
        return;
    }
}

size_t MoEWeights::get_expert_size() {
    ExpertWeights expert = getExpert(0, 0);
    return expert.get_total_size();
}

bool MoEWeights::isHbmInitialized() const {
    std::unique_lock<std::mutex> lock = acquire_lock();
    bool result = is_initilized_;
    lock.unlock();
    return result;
}

bool MoEWeights::isShmInitialized() const {
    if (count_ptr_ == nullptr) {
        // 还没有在共享内存完成初始化
        return false;
    } else {
        CountData *count_ptr = static_cast<CountData *>(count_ptr_);
        size_t count = count_ptr->completed_processes.load();
        return count == rank_per_host_;
    }
}

// 创建或附加共享内存
void *MoEWeights::create_or_attach_shmem(const std::string &name, size_t size) {
    size_t alignment = 64;
    size_t extra = alignment - 1;
    size += extra;
    int fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0666);
    bool is_creator;
    if (fd >= 0) {
        is_creator = true;
        if (ftruncate(fd, size) == -1) {
            close(fd);
            shm_unlink(name.c_str());
            throw std::runtime_error("ftruncate failed");
        }
    } else if (errno == EEXIST) {
        fd = shm_open(name.c_str(), O_RDWR, 0666);
        if (fd == -1) {
            throw std::runtime_error("Failed to open existing shared memory");
        }
        is_creator = false;
    } else {
        throw std::runtime_error("shm_open failed");
    }

    void *ptr = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED)
        throw std::runtime_error("mmap failed");

    uintptr_t addr = (uintptr_t)ptr;
    uintptr_t aligned_addr = (addr + alignment - 1) & ~(alignment - 1);

    count_ptr_ = (void *)aligned_addr;
    ptr = (void *)(aligned_addr + alignment);
    CountData *count_ptr = static_cast<CountData *>(count_ptr_);
    if (is_creator) {
        count_ptr->completed_processes.store(0);
        count_ptr->init_flag.store(999);
    } else {
        size_t check_shm_unrelease = 0;
        while (true) {
            if (count_ptr->init_flag.load() == 999) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::seconds(1));
            ++check_shm_unrelease;
            if (check_shm_unrelease > 20) {
                std::cout << "Noticed: A Long SHM Init time cost: "
                          << check_shm_unrelease
                          << "s , SHM seems unreleased, Pls Check /dev/shm"
                          << std::endl;
            }
        }
    }
    return ptr;
}

// Initialize shared memory
void MoEWeights::init_shared_memory(int exp_num, int rank_per_host) {
    rank_per_host_ = rank_per_host;
    expert_size_ = get_expert_size();
    assert(sizeof(CountData) <= 64 && "sizeof(CountData) is larger than 64");
    backup_expert_num_ = exp_num;
    shm_size_ = exp_num * expert_size_;
    shm_ptr_ =
        static_cast<void *>(create_or_attach_shmem(shm_name_, shm_size_ + 64));
}

bool MoEWeights::is_within_bounds(char *shm_ptr, size_t shm_size,
                                  char *shm_ptr_current, size_t cp_size) {
    // 检查指针有效性
    if (shm_ptr == nullptr || shm_ptr_current == nullptr) {
        return false;
    }

    // 计算当前偏移量
    ptrdiff_t offset = shm_ptr_current - shm_ptr;

    // 检查是否在起始地址之前
    if (offset < 0) {
        return false; // 当前指针在 shm_ptr 之前，无效
    }

    // 转换为无符号类型，避免负数问题
    size_t unsigned_offset = static_cast<size_t>(offset);

    // 检查是否超出总大小
    if (unsigned_offset + cp_size > shm_size) {
        return false; // 超出范围
    }

    // 检查溢出（可选，size_tmp 过大时）
    if (unsigned_offset + cp_size < unsigned_offset) {
        return false; // cp_size 太大导致溢出
    }

    return true; // 在范围内
}

void MoEWeights::replicate_to_shared_memory(int rank_per_host) {
    // 确保共享内存指针已初始化
    assert(shm_ptr_ != nullptr && "Shared memory pointer is not initialized");
    char *shm_ptr = static_cast<char *>(shm_ptr_);
    char *shm_ptr_current = nullptr;
    int layer_id = -1;
    int expert_id = -1;

    int rank_offset = (rank_ % rank_per_host) * num_deploy_experts_per_rank_;
    for (const auto &layer : npu_weights_) {
        layer_id++;
        int layer_offset =
            layer_id * num_deploy_experts_per_rank_ * rank_per_host;
        assert(layer.size() > 0);
        int local_pos = -1;
        for (const auto &expert_weights : layer) {
            local_pos++;
            int ep_offset = layer_offset + rank_offset + local_pos;
            shm_ptr_current = eRep_get_dram(ep_offset);
            aclError ret = expert_weights.to_host(shm_ptr_current);
            if (ret != ACL_SUCCESS) {
                throw std::runtime_error("aclrtMemcpy failed, error code: " +
                                         std::to_string(ret));
            }
        }
    }
}

char *MoEWeights::eRep_get_dram(int backup_pos) {
    char *shm_ptr = static_cast<char *>(shm_ptr_);
    char *expert_ptr = shm_ptr + backup_pos * get_expert_size();
    if (!is_within_bounds(shm_ptr, shm_size_, expert_ptr, expert_size_)) {
        throw std::runtime_error("in eRep_recv_expert Target memory "
                                 "(shm_ptr_current) is unvalided! backup_pos:" +
                                 std::to_string(backup_pos));
    }
    return expert_ptr;
}

void MoEWeights::eRep_load_expert(int layer, int backup_pos, int idle_pos) {
    ExpertWeights expert = getExpert(layer, idle_pos);
    char *expert_ptr = eRep_get_dram(backup_pos);
    expert.to_device(expert_ptr);
    return;
}

bool MoEWeights::eRep_send_expert(Distribution *dist_ptr, int backup_pos,
                                  int t_rank) {
    char *expert_ptr = eRep_get_dram(backup_pos);
    return dist_ptr->send_expert(expert_ptr, get_expert_size(), t_rank);
}

bool MoEWeights::eRep_recv_expert(Distribution *dist_ptr, int backup_pos,
                                  int t_rank) {
    char *expert_ptr = eRep_get_dram(backup_pos);
    memset(expert_ptr, 0, get_expert_size());
    bool ret = dist_ptr->recv_expert(expert_ptr, get_expert_size(), t_rank);
    return ret;
}

bool MoEWeights::eRep_recv_expert_hbm(Distribution *dist_ptr, int npu_ep_pos,
                                      int t_rank, int layer) {
    bool ret = eRep_recv_expert(dist_ptr, backup_expert_num_ - 1, t_rank);
    eRep_load_expert(layer, backup_expert_num_ - 1, npu_ep_pos);

    return ret;
}