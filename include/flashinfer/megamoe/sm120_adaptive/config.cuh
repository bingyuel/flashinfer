// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace flashinfer::megamoe::sm120_adaptive {
// All schedules share the same exchange window and persistent counter header.
constexpr int kPeers = FLASHINFER_MOE_WORLD;
static_assert(kPeers == 4 || kPeers == 8);
static_assert(kPeers * FLASHINFER_MOE_LOCAL == 16 || kPeers * FLASHINFER_MOE_LOCAL == 384);
// Pad each rank to whole warps for the dispatch prefix scans.
constexpr int kExpertStride = ((384 / kPeers + 31) / 32) * 32;
constexpr int kCtrErrSticky = 12, kChoice = 13;
}  // namespace flashinfer::megamoe::sm120_adaptive
