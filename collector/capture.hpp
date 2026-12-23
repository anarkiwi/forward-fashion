// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cga {
using Json = nlohmann::basic_json<std::map, std::vector, std::string, bool,
                                  std::int64_t, std::uint64_t, float>;

struct Range {
  std::string name;
  std::size_t start, end;
};
inline void to_json(Json &j, const Range &r) {
  j = Json::array({r.name, r.start, r.end});
}

// One append-only capture, with exclusive access to its graph on this thread.
class Capture {
  using Node = cudaGraphNode_t;
  using Ranges = std::vector<Range>;

public:
  explicit Capture(const char *path = std::getenv("CUDAGRAPH_AUDIT_OUT"))
      : path_(path ? path : "") {
    if (enabled())
      data_ = {{"schema", 1},
               {"variant", "default"},
               {"buffers", Json::object()},
               {"outputs", Json::array()},
               {"nodes", Json::array()}};
  }

  bool enabled() const { return !path_.empty(); }
  void variant(const std::string &name) { data_["variant"] = name; }
  void buffer(const std::string &name, std::size_t bytes) {
    if (data_["buffers"].contains(name))
      throw std::invalid_argument("duplicate buffer " + name);
    data_["buffers"][name] = bytes;
  }
  void output(const Range &r) { data_["outputs"].push_back(r); }

  // Account for every new node in the capture, across participating streams.
  void mark(cudaStream_t stream, const std::string &site, const std::string &op,
            const Ranges &reads, const Ranges &writes,
            const Json &params = nullptr, const Ranges &may_write = {}) {
    if (enabled())
      append(active(stream), {{"id", site},
                              {"op", op},
                              {"pure", true},
                              {"params", params},
                              {"reads", reads},
                              {"writes", writes},
                              {"may_write", may_write}});
  }
  void opaque(cudaStream_t stream, const std::string &site) {
    if (enabled())
      append(active(stream), unknown(site));
  }

  void save(cudaGraph_t graph) {
    if (!enabled())
      return;
    append(graph, unknown("unmarked"));
    dependencies();
    const std::string text = data_.dump() + "\n";
    auto *f = std::fopen(path_.c_str(), "wx");
    if (!f)
      throw std::system_error(errno, std::generic_category(), path_);
    const auto written = std::fwrite(text.data(), 1, text.size(), f);
    if (std::fclose(f) || written != text.size())
      throw std::runtime_error("incomplete graph export to " + path_);
  }

private:
  std::string path_;
  cudaGraph_t graph_ = nullptr;
  std::unordered_map<Node, std::size_t> group_;
  Json data_;

  static Json unknown(const std::string &site) {
    return {{"id", site}, {"op", "opaque"}, {"pure", false}};
  }

  static void check(cudaError_t e) {
    if (e != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(e));
  }

  static cudaGraph_t active(cudaStream_t stream) {
    cudaGraph_t graph = nullptr;
    cudaStreamCaptureStatus status;
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph));
    if (status != cudaStreamCaptureStatusActive)
      throw std::logic_error("mark outside stream capture");
    return graph;
  }

  static const char *kind(Node node) {
    cudaGraphNodeType type;
    check(cudaGraphNodeGetType(node, &type));
    switch (type) {
    case cudaGraphNodeTypeKernel:
      return "kernel";
    case cudaGraphNodeTypeMemcpy:
      return "copy";
    case cudaGraphNodeTypeMemset:
      return "set";
    default:
      throw std::invalid_argument("unsupported CUDA node in pure group");
    }
  }

  void append(cudaGraph_t graph, Json record) {
    if (graph_ && graph_ != graph)
      throw std::logic_error("mixed captures");
    graph_ = graph;
    std::size_t n = 0;
    check(cudaGraphGetNodes(graph, nullptr, &n));
    std::vector<Node> nodes(n);
    check(cudaGraphGetNodes(graph, nodes.data(), &n));
    auto &groups = data_["nodes"];
    const auto before = group_.size();
    const char *type = "group";
    for (const auto node : nodes)
      if (group_.emplace(node, groups.size()).second &&
          record["pure"].get<bool>())
        type = kind(node);
    if (group_.size() != n)
      throw std::logic_error("capture removed nodes");
    if (n == before)
      return;
    record["count"] = n - before;
    record["kind"] = n - before == 1 ? type : "group";
    record["deps"] = Json::array();
    groups.push_back(std::move(record));
  }

  // A group edge promises that every producer finishes before any consumer.
  // Require direct edges from each internal sink to each downstream root.
  void dependencies() {
    std::size_t n = 0;
    check(cudaGraphGetEdges(graph_, nullptr, nullptr, nullptr, &n));
    std::vector<Node> from(n), to(n);
    // A null edge-data array makes CUDA reject non-default dependencies.
    check(cudaGraphGetEdges(graph_, from.data(), to.data(), nullptr, &n));
    std::unordered_set<Node> internal_in, internal_out;
    for (std::size_t i = 0; i < n; ++i) {
      if (group_.at(from[i]) == group_.at(to[i])) {
        internal_out.insert(from[i]);
        internal_in.insert(to[i]);
      }
    }
    auto &groups = data_["nodes"];
    std::vector<std::size_t> roots(groups.size()), sinks(groups.size());
    for (const auto &[node, g] : group_) {
      roots[g] += !internal_in.count(node);
      sinks[g] += !internal_out.count(node);
    }
    std::map<std::pair<std::size_t, std::size_t>, std::size_t> links;
    for (std::size_t i = 0; i < n; ++i) {
      const auto a = group_.at(from[i]), b = group_.at(to[i]);
      if (a != b)
        links[{a, b}] +=
            !internal_out.count(from[i]) && !internal_in.count(to[i]);
    }
    for (const auto &[edge, count] : links) {
      const auto [a, b] = edge;
      if (a >= b || count != sinks[a] * roots[b])
        throw std::logic_error(
            "partial group dependency, split the capture marks");
      groups[b]["deps"].push_back(groups[a]["id"]);
    }
  }
};
} // namespace cga
