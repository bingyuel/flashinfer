// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <nccl.h>
#include <nccl_device.h>

#include <cstdint>

#include "tvm_ffi_utils.h"

namespace flashinfer::megamoe::sm120_adaptive {
namespace {
int gin_type(int64_t comm_ptr, int world) {
  TVM_FFI_ICHECK(comm_ptr != 0) << "null NCCL communicator";
  ncclCommProperties_t props = NCCL_COMM_PROPERTIES_INITIALIZER;
  auto rc = ncclCommQueryProperties(reinterpret_cast<ncclComm_t>(comm_ptr), &props);
  TVM_FFI_ICHECK(rc == ncclSuccess) << ncclGetErrorString(rc);
  TVM_FFI_ICHECK(props.nRanks == world) << "expected a communicator of size " << world;
  TVM_FFI_ICHECK(props.deviceApiSupport) << "NCCL Device API required";
  return static_cast<int>(props.ginType);
}

}  // namespace
}  // namespace flashinfer::megamoe::sm120_adaptive

TVM_FFI_DLL_EXPORT_TYPED_FUNC(gin_type, flashinfer::megamoe::sm120_adaptive::gin_type);
