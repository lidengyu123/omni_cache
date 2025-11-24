// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#pragma once

#ifndef FastRecover_H
#define FastRecover_H

#include "distribution.h"
#include "moe_weights.h"
#include "placement_mapping.h"

class FastRecover {
  private:
    MoEWeights *moe_weight_;
    PlacementMapping *mapping_;
    Distribution *dist_ptr_;
    int rank_;
    int world_size_;
    int rank_per_host_;
    int num_layers_;
    int num_experts_;
    int num_deploy_experts_;
    int num_deploy_experts_per_rank_;
    int num_experts_per_rank_;
    bool enable_fastrecover_;
    int dram_thredhold_ = 809600; // 409600; // MB, 400GB
    std::atomic<bool> has_fa_event{false};

    std::vector<std::vector<std::vector<int>>> eRep_map_;
    std::vector<int> down_ranks_;

    void update_expert_mapping(int layer, int expert, int rank, int npu_ep_pos);
    bool find_and_recover_in_host(int layer, int expert, int host,
                                  int backup_pos);
    int find_available_rank_in_host(int host);
    std::pair<int, int> find_target_rank_with_idle_pos(int layer,
                                                       int exclude_host);
    void remote_recover_impl(int layer, int expert, int rank_src, int rank_tgt,
                             int backup_pos, int npu_ep_pos);
    bool try_recover_local(int layer, int expert);
    bool try_recover_remote(int layer, int expert);
    void do_backup_local();
    void do_backup_remote();
    void update_eRep_map();
    void recover_expert(int layer, int expert);
    bool is_rank_down(size_t rank) const {
        return std::find(down_ranks_.begin(), down_ranks_.end(), rank) !=
               down_ranks_.end();
    }
    void set_fastrecover_event();

  public:
    FastRecover(MoEWeights *moe_weight, PlacementMapping *mapping,
                Distribution *dist_ptr, int rank, int world_size,
                int num_layers, int num_experts, int num_deploy_experts,
                int num_deploy_experts_per_rank, int rank_per_host = 16);
    ~FastRecover();

    void init();
    void event_host_down(int host_id);
    void event_rank_down(int rank_id);
    bool has_fastrecover_event() { return has_fa_event.load(); };
    bool is_enable_fastrecover() { return enable_fastrecover_; };
    void print_eRep_map() {
        std::cout << "[fast_recover] start print eRep map. " << std::endl;
        for (size_t layer = 0; layer < eRep_map_.size(); ++layer) {
            std::cout << "Layer " << layer << ":\n";
            for (size_t expert = 0; expert < eRep_map_[layer].size();
                 ++expert) {
                std::cout << "  Expert " << expert << ": ";
                auto info = eRep_map_[layer][expert];
                if (info.size() >= 4) {
                    std::cout << "eRep_map_[" << layer << "][" << expert
                              << "]: "
                              << "host = " << info[ERepPosInfo::host]
                              << ", pos = " << info[ERepPosInfo::pos]
                              << ", bak_host = " << info[ERepPosInfo::bak_host]
                              << ", bak_pos = " << info[ERepPosInfo::bak_pos]
                              << std::endl;
                } else {
                    std::cout << "(invalid data)";
                }
            }
        }
    }
};

#endif
