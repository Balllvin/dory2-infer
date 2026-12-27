// SM89 (NVIDIA L4) 3 Bucketed CUDA Graph Families (G_I, G_R, G_C)
// Shared cudaMemPool_t + Fixed-Address HostStepMeta Async DMA Patching
// (ZERO cudaGraphExecUpdate and ZERO graph re-capture across decode/verify steps!).

#include "dory_l4_abi.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

namespace dory_l4 {

struct GraphBucketEntry {
  int32_t        bucket_batch = 0;
  cudaGraph_t    graph        = nullptr;
  cudaGraphExec_t exec        = nullptr;
  bool           captured     = false;
};

class BucketGraphManager {
 public:
  static constexpr int kNumFamilies = 3;  // G_I (0), G_R (1), G_C (2)
  static constexpr int kNumBuckets  = 5;  // {16, 32, 64, 128, 256}
  static constexpr int32_t kBucketSizes[kNumBuckets] = {16, 32, 64, 128, 256};

  cudaError_t init(int32_t device_id) {
    device_id_ = device_id;

    // 1. Configure shared default CUDA MemPool with high release threshold for zero allocator churn.
    cudaError_t err = cudaDeviceGetDefaultMemPool(&mem_pool_, device_id_);
    if (err == cudaSuccess && mem_pool_) {
      uint64_t threshold = UINT64_MAX;
      cudaMemPoolSetAttribute(mem_pool_, cudaMemPoolAttrReleaseThreshold, &threshold);
    }

    // 2. Allocate fixed-address device HostStepMeta + double-buffered pinned host staging structs.
    err = cudaMalloc(&d_step_meta_, sizeof(HostStepMeta));
    if (err != cudaSuccess) return err;
    err = cudaMemset(d_step_meta_, 0, sizeof(HostStepMeta));
    if (err != cudaSuccess) return err;

    for (int i = 0; i < 2; ++i) {
      err = cudaMallocHost(&h_pinned_meta_[i], sizeof(HostStepMeta));
      if (err != cudaSuccess) return err;
      memset(h_pinned_meta_[i], 0, sizeof(HostStepMeta));
    }

    for (int f = 0; f < kNumFamilies; ++f) {
      for (int b = 0; b < kNumBuckets; ++b) {
        entries_[f][b].bucket_batch = kBucketSizes[b];
        entries_[f][b].graph        = nullptr;
        entries_[f][b].exec         = nullptr;
        entries_[f][b].captured     = false;
      }
    }
    return cudaSuccess;
  }

  void destroy() {
    for (int f = 0; f < kNumFamilies; ++f) {
      for (int b = 0; b < kNumBuckets; ++b) {
        if (entries_[f][b].exec) {
          cudaGraphExecDestroy(entries_[f][b].exec);
          entries_[f][b].exec = nullptr;
        }
        if (entries_[f][b].graph) {
          cudaGraphDestroy(entries_[f][b].graph);
          entries_[f][b].graph = nullptr;
        }
        entries_[f][b].captured = false;
      }
    }
    for (int i = 0; i < 2; ++i) {
      if (h_pinned_meta_[i]) {
        cudaFreeHost(h_pinned_meta_[i]);
        h_pinned_meta_[i] = nullptr;
      }
    }
    if (d_step_meta_) {
      cudaFree(d_step_meta_);
      d_step_meta_ = nullptr;
    }
  }

  static int bucket_index_for(int32_t bucket_batch) noexcept {
    for (int i = 0; i < kNumBuckets; ++i) {
      if (bucket_batch <= kBucketSizes[i]) return i;
    }
    return kNumBuckets - 1;
  }

  // Captures a graph for (family, bucket_batch) reading ONLY fixed-address d_step_meta_.
  template <typename CaptureBodyFn>
  cudaError_t capture_bucket(
      Dory2GraphFamily family,
      int32_t bucket_batch,
      cudaStream_t stream,
      CaptureBodyFn&& body) {
    const int f = static_cast<int>(family);
    const int b = bucket_index_for(bucket_batch);
    if (f < 0 || f >= kNumFamilies) return cudaErrorInvalidValue;

    GraphBucketEntry& e = entries_[f][b];
    if (e.exec) {
      cudaGraphExecDestroy(e.exec);
      e.exec = nullptr;
    }
    if (e.graph) {
      cudaGraphDestroy(e.graph);
      e.graph = nullptr;
    }
    e.captured = false;

    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) return err;

    body(d_step_meta_, kBucketSizes[b], stream);

    err = cudaStreamEndCapture(stream, &e.graph);
    if (err != cudaSuccess) return err;

    err = cudaGraphInstantiate(&e.exec, e.graph, 0);
    if (err != cudaSuccess) return err;

    e.captured = true;
    return cudaSuccess;
  }

  // Zero-recapture replay: async-DMA patches fixed-address d_step_meta_ from double-buffered
  // pinned host struct and immediately launches the pre-captured graph executable.
  cudaError_t launch_patched(
      Dory2GraphFamily family,
      const HostStepMeta& next_meta,
      cudaStream_t stream) {
    const int f = static_cast<int>(family);
    const int b = bucket_index_for(next_meta.bucket_batch);
    if (f < 0 || f >= kNumFamilies) return cudaErrorInvalidValue;
    GraphBucketEntry& e = entries_[f][b];
    if (!e.captured || !e.exec) return cudaErrorInvalidValue;

    ping_pong_ ^= 1;
    HostStepMeta* staged = h_pinned_meta_[ping_pong_];
    *staged = next_meta;

    cudaError_t err = cudaMemcpyAsync(
        d_step_meta_, staged, sizeof(HostStepMeta), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) return err;
    return cudaGraphLaunch(e.exec, stream);
  }

  HostStepMeta* device_step_meta() const noexcept { return d_step_meta_; }
  cudaMemPool_t mem_pool() const noexcept { return mem_pool_; }
  bool is_captured(Dory2GraphFamily family, int32_t bucket_batch) const noexcept {
    const int f = static_cast<int>(family);
    if (f < 0 || f >= kNumFamilies) return false;
    return entries_[f][bucket_index_for(bucket_batch)].captured;
  }

 private:
  int32_t          device_id_ = 0;
  cudaMemPool_t    mem_pool_ = nullptr;
  HostStepMeta*    d_step_meta_ = nullptr;
  HostStepMeta*    h_pinned_meta_[2] = {nullptr, nullptr};
  int32_t          ping_pong_ = 0;
  GraphBucketEntry entries_[kNumFamilies][kNumBuckets]{};
};

}  // namespace dory_l4
