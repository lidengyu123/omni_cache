// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include "fast_recover.h"

#include <string.h>

FastRecover::FastRecover(MoEWeights *moe_weight, PlacementMapping *mapping,
                         Distribution *dist_ptr, int rank, int world_size,
                         int num_layers, int num_experts,
                         int num_deploy_experts,
                         int num_deploy_experts_per_rank, int rank_per_host)
    : moe_weight_(moe_weight), mapping_(mapping), dist_ptr_(dist_ptr),
      rank_(rank), world_size_(world_size), num_layers_(num_layers),
      num_experts_(num_experts), num_deploy_experts_(num_deploy_experts),
      num_deploy_experts_per_rank_(num_deploy_experts_per_rank),
      rank_per_host_(rank_per_host) {
    eRep_map_.resize(num_layers_);
    for (auto &layer : eRep_map_) {
        layer.resize(num_experts_);
        for (auto &info : layer) {
            info.resize(ERepPosInfo::len);
        }
    }
    assert(world_size_ % rank_per_host_ == 0 && "rank_per_host_ not fit");
    num_experts_per_rank_ = num_experts_ / world_size_;
}

FastRecover::~FastRecover() { dist_ptr_->eRep_release_buffs(); }

void FastRecover::init() {
    const int ep_size = moe_weight_->get_expert_size();
    const int ep_cnt =
        num_deploy_experts_per_rank_ * rank_per_host_ * num_layers_ * 2 + 1;

    int total_ep_size_mb = 1.0 * ep_size * ep_cnt / 1024.0 / 1024.0;
    enable_fastrecover_ = total_ep_size_mb > dram_thredhold_ ? false : true;
    if (!enable_fastrecover_) {
        std::cout << "[FastRecover] FastRecover disabled - backup memory ("
                  << total_ep_size_mb << " MB) exceeds threshold ("
                  << dram_thredhold_ << " MB)" << std::endl;
        return;
    }
    dist_ptr_->eRep_allocate_buffs(ep_size);
    moe_weight_->init_shared_memory(ep_cnt, rank_per_host_);
    do_backup_local();
    mapping_->eRep_map_init(eRep_map_, rank_per_host_);
    do_backup_remote();
    update_eRep_map();
    print_eRep_map();
}

void FastRecover::do_backup_local() {
    moe_weight_->replicate_to_shared_memory(rank_per_host_);
    dist_ptr_->stream_sync();
    std::cout << "[fast_recover] done backup local. "
              << std::endl;
}

void FastRecover::do_backup_remote() {
    const int host_num = world_size_ / rank_per_host_;
    const int cur_host = rank_ / rank_per_host_;
    const bool send_first = (cur_host % 2 == 0);

    const int t_rank_send = (rank_ + rank_per_host_) % world_size_;
    const int t_rank_recv =
        (rank_ - rank_per_host_ + world_size_) % world_size_;

    const int layer_experts_cnt = rank_per_host_ * num_deploy_experts_per_rank_;
    const int local_experts_cnt = layer_experts_cnt * num_layers_;
    const int rank_offset =
        (rank_ % rank_per_host_) * num_deploy_experts_per_rank_;

    auto execute_backup_phase = [&](bool send_cond, bool recv_cond) {
        for (int layer = 0; layer < num_layers_; ++layer) {
            const int layer_offset = layer_experts_cnt * layer;
            for (int pos = 0; pos < num_deploy_experts_per_rank_; ++pos) {
                const int send_pos = layer_offset + rank_offset + pos;
                const int recv_pos = local_experts_cnt + send_pos;

                if (send_cond && !moe_weight_->eRep_send_expert(
                                     dist_ptr_, send_pos, t_rank_send)) {
                    return false;
                }
                if (recv_cond && !moe_weight_->eRep_recv_expert(
                                     dist_ptr_, recv_pos, t_rank_recv)) {
                    return false;
                }
            }
        }
        dist_ptr_->stream_sync();
        return true;
    };

    bool success = false;

    if (host_num % 2 == 0) {
        success = execute_backup_phase(send_first, !send_first) &&
                  execute_backup_phase(!send_first, send_first);
    } else {
        success =
            execute_backup_phase(send_first && (cur_host != host_num - 1),
                                 !send_first) &&
            execute_backup_phase(!send_first, send_first && (cur_host != 0)) &&
            execute_backup_phase(cur_host == host_num - 1, cur_host == 0);
    }

    if (!success) {
        std::cout << "[fast_recover] failed do_backup_remote.\n";
        enable_fastrecover_ = false;
        return;
    }

    std::cout << "[fast_recover] done backup remote.\n";
}

void FastRecover::update_eRep_map() {
    const int host_num = world_size_ / rank_per_host_;
    const int backup_host = (rank_ / rank_per_host_ + 1) % host_num;
    const int local_experts_cnt =
        num_deploy_experts_per_rank_ * rank_per_host_ * num_layers_;
    for (auto &layer : eRep_map_) {
        for (auto &info : layer) {
            info[ERepPosInfo::bak_host] =
                (info[ERepPosInfo::host] + 1) % host_num;
            info[ERepPosInfo::bak_pos] =
                info[ERepPosInfo::pos] + local_experts_cnt;
        }
    }
}

void FastRecover::event_host_down(int host_id) {
    set_fastrecover_event();
    if (!enable_fastrecover_)
        return;
    int start_rank = host_id * rank_per_host_;
    int end_rank = (host_id + 1) * rank_per_host_;
    for (int rank = start_rank; rank < end_rank; rank++) {
        down_ranks_.emplace_back(rank);
    }

    for (int rank = start_rank; rank < end_rank; rank++) {
        event_rank_down(rank);
    }
}

void FastRecover::set_fastrecover_event() {
    bool expected = false;
    bool desired = true;
    bool rst = has_fa_event.compare_exchange_strong(expected, desired);
    if (!rst) {
        return;
    }
    dist_ptr_->task_callback();
}

void FastRecover::event_rank_down(int rank_id) {
    if (!enable_fastrecover_)
        return;
    if (!is_rank_down(rank_id))
        down_ranks_.emplace_back(rank_id);
    for (int layer = 0; layer < num_layers_; layer++) {
        int layer_start_pos = rank_id * num_deploy_experts_per_rank_;
        int layer_end_pos = layer_start_pos + num_deploy_experts_per_rank_;
        for (int pos = layer_start_pos; pos < layer_end_pos; pos++) {
            int expert = mapping_->get_expert_id(layer, pos);
            if (expert < 0)
                continue;

            int global_offset = mapping_->getGlobalPositionOffset(layer, pos);
            bool ret = mapping_->update_pos_to_ep(layer, global_offset, -1);

            if (!ret) {
                recover_expert(layer, expert);
            }
        }
    }
    mapping_->update_selector(false);
}

void FastRecover::recover_expert(int layer, int expert) {
    if (expert < 0 || expert >= num_experts_)
        return;

    if (try_recover_local(layer, expert)) {
        return;
    }

    if (try_recover_remote(layer, expert)) {
        return;
    }

    throw std::runtime_error(
        "unable to recover expert during rank down at layer " +
        std::to_string(layer) + ", expert " + std::to_string(expert));
}

bool FastRecover::find_and_recover_in_host(int layer, int expert, int host,
                                           int backup_pos) {
    int rank_start = host * rank_per_host_;
    int rank_end = (host + 1) * rank_per_host_;

    int searched_ranks = 0;
    int available_ranks = 0;
    for (int rank = rank_start; rank < rank_end; ++rank) {
        searched_ranks++;
        int npu_ep_pos = -1;

        if (is_rank_down(rank)) {
            continue;
        }

        available_ranks++;
        if (mapping_->has_idle_pos(layer, rank, npu_ep_pos)) {
            if (rank_ == rank) {
                moe_weight_->eRep_load_expert(layer, backup_pos, npu_ep_pos);
            }
            update_expert_mapping(layer, expert, rank, npu_ep_pos);
            return true;
        }
    }
    return false;
}

bool FastRecover::try_recover_local(int layer, int expert) {
    const std::vector<int> pos_info = eRep_map_[layer][expert];
    int host = pos_info[ERepPosInfo::host];
    int pos = pos_info[ERepPosInfo::pos];
    int bak_host = pos_info[ERepPosInfo::bak_host];
    int bak_pos = pos_info[ERepPosInfo::bak_pos];

    return find_and_recover_in_host(layer, expert, host, pos) ||
           find_and_recover_in_host(layer, expert, bak_host, bak_pos);
}

bool FastRecover::try_recover_remote(int layer, int expert) {
    const std::vector<int> pos_info = eRep_map_[layer][expert];
    int host = pos_info[ERepPosInfo::host];
    int backup_pos = pos_info[ERepPosInfo::pos];

    int rank_src = find_available_rank_in_host(host);
    if (rank_src == -1) {
        host = pos_info[ERepPosInfo::bak_host];
        backup_pos = pos_info[ERepPosInfo::bak_pos];
        rank_src = find_available_rank_in_host(host);
    }

    if (rank_src == -1) {
        return false;
    }

    auto [rank_tgt, npu_ep_pos] = find_target_rank_with_idle_pos(layer, host);
    if (rank_tgt == -1) {
        return false;
    }

    remote_recover_impl(layer, expert, rank_src, rank_tgt, backup_pos,
                        npu_ep_pos);
    return true;
}

int FastRecover::find_available_rank_in_host(int host) {
    int local_rank_start = host * rank_per_host_;
    int local_rank_end = (host + 1) * rank_per_host_;
    for (int rank = local_rank_start; rank < local_rank_end; ++rank) {
        bool is_down = is_rank_down(rank);
        if (!is_down) {
            return rank;
        }
    }
    return -1;
}

std::pair<int, int>
FastRecover::find_target_rank_with_idle_pos(int layer, int exclude_host) {
    int exclude_rank_start = exclude_host * rank_per_host_;
    int exclude_rank_end = (exclude_host + 1) * rank_per_host_;
    int idle_pos;

    for (int r = 0; r < world_size_; r++) {
        if ((r >= exclude_rank_start && r < exclude_rank_end) ||
            is_rank_down(r)) {
            continue;
        }
        if (mapping_->has_idle_pos(layer, r, idle_pos)) {
            return std::make_pair(r, idle_pos);
        }
    }
    return std::make_pair(-1, -1);
}

void FastRecover::remote_recover_impl(int layer, int expert, int rank_src,
                                      int rank_tgt, int backup_pos,
                                      int npu_ep_pos) {
    if (rank_ == rank_src) {
        moe_weight_->eRep_send_expert(dist_ptr_, backup_pos, rank_tgt);
    }
    if (rank_ == rank_tgt) {
        moe_weight_->eRep_recv_expert_hbm(dist_ptr_, npu_ep_pos, rank_src,
                                          layer);
    }
    update_expert_mapping(layer, expert, rank_tgt, npu_ep_pos);
}

void FastRecover::update_expert_mapping(int layer, int expert, int rank,
                                        int npu_ep_pos) {
    size_t global_pos = mapping_->getGlobalPositionOffset(
        layer, npu_ep_pos + rank * num_deploy_experts_per_rank_);
    mapping_->update_pos_to_ep(layer, global_pos, expert);
}
