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
  friend class Replay;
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
            const Json &params = nullptr, const Ranges &may_write = {},
            const Json &source = nullptr) {
    if (enabled())
      append(stream,
             {{"id", site},
              {"op", op},
              {"pure", true},
              {"params", params},
              {"reads", reads},
              {"writes", writes},
              {"may_write", may_write}},
             source);
  }
  void opaque(cudaStream_t stream, const std::string &site) {
    if (enabled())
      append(stream, unknown(site));
  }

  void copy(cudaStream_t stream, const std::string &site, const Range &src,
            const Range &dst) {
    if (src.end <= src.start || dst.end <= dst.start ||
        src.end - src.start != dst.end - dst.start)
      throw std::invalid_argument("invalid copy ranges");
    mark(stream, site, "memcpy", {src}, {dst});
  }

  void fill(cudaStream_t stream, const std::string &site, const Range &dst,
            unsigned char value) {
    mark(stream, site, "memset", {}, {dst}, value);
  }

  void structural(cudaGraph_t graph) {
    if (!enabled())
      return;
    if (graph_ || !graph)
      throw std::logic_error("need a fresh structural capture");
    graph_ = graph;
    data_["mode"] = "structural";
    for (const auto node : enumerate(graph)) {
      unsigned id;
      check(cudaGraphNodeGetLocalId(node, &id));
      auto &groups = data_["nodes"];
      group_.emplace(node, groups.size());
      groups.push_back({{"id", "node-" + std::to_string(id)},
                        {"kind", kind(node, false)},
                        {"deps", Json::array()}});
      if (groups.back()["kind"] == "wait")
        groups.back().update({{"pure", true},
                              {"reads", Json::array()},
                              {"writes", Json::array()},
                              {"params", nullptr}});
    }
  }

  void save(cudaGraph_t graph) {
    if (!enabled())
      return;
    prepare(graph);
    write();
  }

private:
  std::string path_;
  cudaGraph_t graph_ = nullptr;
  std::unordered_map<Node, std::size_t> group_;
  Json data_;

  void prepare(cudaGraph_t graph) {
    if (!graph || (graph_ && graph_ != graph))
      throw std::logic_error("mixed captures");
    graph_ = graph;
    auto nodes = enumerate(graph);
    if (!data_.contains("mode"))
      claim(nodes, unknown("unmarked"));
    if (nodes.size() != group_.size())
      throw std::logic_error("capture changed");
    for (auto node : nodes)
      if (!group_.count(node))
        throw std::logic_error("unknown node");
    dependencies();
  }

  void write() const {
    const std::string text = data_.dump() + "\n";
    auto *f = std::fopen(path_.c_str(), "wx");
    if (!f)
      throw std::system_error(errno, std::generic_category(), path_);
    const auto written = std::fwrite(text.data(), 1, text.size(), f);
    if (std::fclose(f) || written != text.size())
      throw std::runtime_error("incomplete graph export to " + path_);
  }

  static Json unknown(const std::string &site) {
    return {{"id", site}, {"op", "opaque"}, {"pure", false}};
  }

  static void check(cudaError_t e) {
    if (e != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(e));
  }

  static std::vector<Node> enumerate(cudaGraph_t graph) {
    std::size_t n = 0;
    check(cudaGraphGetNodes(graph, nullptr, &n));
    std::vector<Node> nodes(n);
    check(cudaGraphGetNodes(graph, nodes.data(), &n));
    return nodes;
  }

  static const char *kind(Node node, bool strict = true) {
    cudaGraphNodeType type;
    check(cudaGraphNodeGetType(node, &type));
    switch (type) {
    case cudaGraphNodeTypeKernel:
      return "kernel";
    case cudaGraphNodeTypeMemcpy:
      return "copy";
    case cudaGraphNodeTypeMemset:
      return "set";
    case cudaGraphNodeTypeEmpty:
      return "wait";
    default:
      if (!strict)
        return "group";
      throw std::invalid_argument("unsupported CUDA node in pure group");
    }
  }

  void append(cudaStream_t stream, Json record, const Json &source = nullptr) {
    cudaGraph_t graph = nullptr;
    cudaStreamCaptureStatus status;
    const Node *frontier = nullptr;
    std::size_t count = 0;
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &frontier,
                                   nullptr, &count));
    if (status != cudaStreamCaptureStatusActive)
      throw std::logic_error("mark outside stream capture");
    if ((graph_ && graph_ != graph) || data_.contains("mode"))
      throw std::logic_error("mixed captures");
    graph_ = graph;
    if (!source.is_null())
      record["source"] = source;
    const auto last = count == 1 ? frontier[0] : nullptr;
    std::size_t total = 0;
    check(cudaGraphGetNodes(graph, nullptr, &total));
    if (total == group_.size() + 1 && last && !group_.count(last))
      claim({last}, std::move(record));
    else if (total != group_.size())
      claim(enumerate(graph), std::move(record));
  }

  void claim(const std::vector<Node> &nodes, Json record) {
    auto &groups = data_["nodes"];
    const auto before = group_.size();
    const char *type = "group";
    for (const auto node : nodes)
      if (group_.emplace(node, groups.size()).second &&
          record["pure"].get<bool>())
        type = kind(node);
    const auto n = group_.size();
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
      if ((!data_.contains("mode") && a >= b) || count != sinks[a] * roots[b])
        throw std::logic_error(
            "partial group dependency, split the capture marks");
      groups[b]["deps"].push_back(groups[a]["id"]);
    }
  }
};
} // namespace cga
