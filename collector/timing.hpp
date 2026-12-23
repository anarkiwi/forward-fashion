// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "capture.hpp"
#include <cupti.h>
#include <mutex>

namespace cga {
// Exclusive CUPTI session for one host-launched replay.
class Replay {
  struct Sample {
    uint32_t graph, launch;
    uint64_t node, start, end;
  };

  inline static std::mutex lock_;
  struct Trace;
  inline static Trace *active_ = nullptr;
  struct Trace {
    std::vector<Sample> samples;
    std::unordered_map<uint64_t, uint64_t> originals;
    bool failed = false;
    Trace() {
      std::lock_guard<std::mutex> guard(lock_);
      if (active_)
        throw std::logic_error("concurrent CUPTI exports");
      active_ = this;
    }
    Trace(const Trace &) = delete;
    Trace &operator=(const Trace &) = delete;
    void detach() {
      std::lock_guard<std::mutex> guard(lock_);
      if (active_ == this)
        active_ = nullptr;
    }
    ~Trace() { detach(); }
  };
  CUpti_SubscriberHandle subscriber_ = nullptr;
  static constexpr CUpti_ActivityKind kinds_[] = {
      CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY,
      CUPTI_ACTIVITY_KIND_MEMSET};
  size_t enabled_ = 0;

  static void check(CUptiResult result) {
    if (result != CUPTI_SUCCESS) {
      const char *message = nullptr;
      cuptiGetResultString(result, &message);
      throw std::runtime_error(message ? message : "CUPTI error");
    }
  }

  static void CUPTIAPI cloned(void *, CUpti_CallbackDomain, CUpti_CallbackId,
                              const void *raw) {
    const auto *data = static_cast<const CUpti_GraphData *>(
        static_cast<const CUpti_ResourceData *>(raw)->resourceDescriptor);
    std::lock_guard<std::mutex> guard(lock_);
    if (!active_)
      return;
    try {
      uint64_t original, clone;
      check(cuptiGetGraphNodeId(data->originalNode, &original));
      check(cuptiGetGraphNodeId(data->node, &clone));
      auto &originals = active_->originals;
      const auto it = originals.find(original);
      originals[clone] = it == originals.end() ? original : it->second;
    } catch (...) {
      active_->failed = true;
    }
  }

  static void CUPTIAPI request(uint8_t **buffer, size_t *size,
                               size_t *records) {
    *size = 1 << 20;
    *buffer = static_cast<uint8_t *>(std::malloc(*size));
    *records = 0;
  }

  template <class Record> static void add(CUpti_Activity *activity) {
    const auto &r = *reinterpret_cast<Record *>(activity);
    if (r.graphId)
      active_->samples.push_back(
          {r.graphId, r.correlationId, r.graphNodeId, r.start, r.end});
  }

  static void CUPTIAPI completed(CUcontext ctx, uint32_t stream,
                                 uint8_t *buffer, size_t, size_t valid) {
    std::lock_guard<std::mutex> guard(lock_);
    if (!active_) {
      std::free(buffer);
      return;
    }
    try {
      CUpti_Activity *record = nullptr;
      CUptiResult status;
      while ((status = cuptiActivityGetNextRecord(buffer, valid, &record)) ==
             CUPTI_SUCCESS) {
        switch (record->kind) {
        case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
          add<CUpti_ActivityKernel11>(record);
          break;
        case CUPTI_ACTIVITY_KIND_MEMCPY:
          add<CUpti_ActivityMemcpy6>(record);
          break;
        case CUPTI_ACTIVITY_KIND_MEMSET:
          add<CUpti_ActivityMemset4>(record);
          break;
        default:
          break;
        }
      }
      size_t dropped;
      check(cuptiActivityGetNumDroppedRecords(ctx, stream, &dropped));
      active_->failed |= dropped || status != CUPTI_ERROR_MAX_LIMIT_REACHED;
    } catch (...) {
      active_->failed = true;
    }
    std::free(buffer);
  }

  static void attach(Capture &capture, cudaGraphExec_t exec,
                     const Trace &trace) {
    uint32_t graph, executable;
    check(cuptiGetGraphId(capture.graph_, &graph));
    check(cuptiGetGraphExecId(exec, &executable));
    if (trace.failed)
      throw std::runtime_error("incomplete CUPTI trace");
    std::unordered_map<uint64_t, Sample> by_node;
    uint32_t launch = 0;
    for (auto sample : trace.samples) {
      if (sample.graph != executable)
        continue;
      if (!by_node.empty() && launch != sample.launch)
        throw std::runtime_error("multiple launches");
      launch = sample.launch;
      const auto it = trace.originals.find(sample.node);
      if (it != trace.originals.end())
        sample.node = it->second;
      if (!sample.start || sample.end < sample.start ||
          !by_node.emplace(sample.node, sample).second)
        throw std::runtime_error("ambiguous node timing");
    }
    for (const auto &[node, group] : capture.group_) {
      uint64_t id;
      check(cuptiGetGraphNodeId(node, &id));
      const auto it = by_node.find(id);
      if (it == by_node.end())
        throw std::runtime_error("missing CUPTI node activity");
      const auto &sample = it->second;
      auto &site = capture.data_["nodes"][group];
      site["start_ns"] = sample.start;
      site["duration_ns"] = sample.end - sample.start;
      by_node.erase(it);
    }
    if (!by_node.empty())
      throw std::runtime_error("unmatched CUPTI activity");
    capture.data_["profile"] = {{"graph_id", graph},
                                {"exec_id", executable},
                                {"correlation_id", launch}};
  }

public:
  Replay() = default;
  void begin() {
    if (subscriber_)
      throw std::logic_error("CUPTI session already started");
    check(cuptiSubscribe(&subscriber_, cloned, nullptr));
    check(cuptiEnableCallback(1, subscriber_, CUPTI_CB_DOMAIN_RESOURCE,
                              CUPTI_CBID_RESOURCE_GRAPHNODE_CLONED));
    check(cuptiActivityRegisterCallbacks(request, completed));
    for (const auto kind : kinds_) {
      check(cuptiActivityEnable(kind));
      ++enabled_;
    }
  }
  Replay(const Replay &) = delete;
  Replay &operator=(const Replay &) = delete;
  ~Replay() {
    while (enabled_)
      cuptiActivityDisable(kinds_[--enabled_]);
    if (subscriber_)
      cuptiUnsubscribe(subscriber_);
  }

  void save(Capture &capture, cudaGraph_t graph, cudaStream_t stream) {
    if (!capture.enabled())
      return;
    if (!subscriber_)
      throw std::logic_error("call begin before CUDA initialization");
    capture.prepare(graph);
    if (capture.group_.size() != capture.data_["nodes"].size())
      throw std::invalid_argument("profile requires one node per site");
    Trace trace;
    cudaGraphExec_t exec;
    Capture::check(cudaGraphInstantiate(&exec, graph, 0));
    try {
      Capture::check(cudaGraphLaunch(exec, stream));
      Capture::check(cudaStreamSynchronize(stream));
      check(cuptiActivityFlushAll(0));
      trace.detach();
      attach(capture, exec, trace);
    } catch (...) {
      cudaGraphExecDestroy(exec);
      throw;
    }
    Capture::check(cudaGraphExecDestroy(exec));
    capture.write();
  }
};
} // namespace cga
