// SPDX-License-Identifier: Apache-2.0
// A captured fork and join, with repeated arithmetic and a dead write.
#include "capture.hpp"
#ifdef CGA_PROFILE
#include "timing.hpp"
#endif
#include <algorithm>
#include <fstream>
#include <iostream>

namespace {
constexpr unsigned width = 64;
constexpr auto bytes = width * sizeof(int);

__global__ void add(const int *a, const int *b, int *out) {
  const auto i = threadIdx.x;
  out[i] = a[i] + b[i];
}

void check(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}

void require(bool ok, const char *what) {
  if (!ok)
    throw std::runtime_error(what);
}

template <typename Error, typename F> void reject(F test, const char *what) {
  try {
    test();
  } catch (const Error &) {
    return;
  }
  throw std::runtime_error(what);
}
} // namespace

int main() try {
#ifdef CGA_PROFILE
  cga::Replay replay;
  replay.begin();
  reject<std::logic_error>([&] { replay.begin(); },
                           "accepted duplicate CUPTI session");
#endif
  cga::Capture audit, partial, grouped, disabled(nullptr);
  require(audit.enabled(), "set CUDAGRAPH_AUDIT_OUT to a new file");
  audit.variant("vector");
  for (const auto *name : {"x", "left", "right", "unused", "sum"})
    audit.buffer(name, bytes);
  const cga::Range input{"x", 0, bytes}, left{"left", 0, bytes},
      right{"right", 0, bytes}, sum{"sum", 0, bytes};
  audit.output(sum);

  cudaStream_t s, side;
  cudaEvent_t fork, join;
  cudaGraph_t graph;
  int *x;
  check(cudaStreamCreate(&s));
  check(cudaStreamCreate(&side));
  check(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
  check(cudaEventCreateWithFlags(&join, cudaEventDisableTiming));
  check(cudaMalloc(&x, 5 * bytes));
  auto *a = x + width, *b = a + width, *out = b + width, *unused = out + width;

  std::cout << "1/3 Capturing vector operations\n";
  disabled.opaque(s, "disabled");
  disabled.save(nullptr);
  reject<std::logic_error>([&] { audit.opaque(s, "outside"); },
                           "accepted mark outside capture");
  check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  check(cudaMemsetAsync(x, 1, bytes, s));
  audit.fill(s, "fill", input, 1);
  check(cudaEventRecord(fork, s));
  check(cudaStreamWaitEvent(side, fork));
  add<<<1, width, 0, s>>>(x, x, a);
  audit.mark(s, "left", "add", {input, input}, {left}, width);
  partial.opaque(s, "fill-and-left");
  add<<<1, width, 0, side>>>(x, x, b);
  audit.mark(side, "right", "add", {input, input}, {right}, width);
  grouped.opaque(s, "fill-and-both-branches");
  check(cudaEventRecord(join, side));
  check(cudaStreamWaitEvent(s, join));
  add<<<1, width, 0, s>>>(a, b, out);
  audit.mark(s, "sum", "add", {left, right}, {sum}, width, {},
             {{"file", __FILE__}, {"line", __LINE__}});
  check(cudaMemcpyAsync(unused, x, bytes, cudaMemcpyDeviceToDevice, s));
  audit.copy(s, "scratch", input, {"unused", 0, bytes});
  check(cudaStreamEndCapture(s, &graph));
#ifdef CGA_PROFILE
  replay.save(audit, graph, s);
#else
  audit.save(graph);
#endif

  cga::Capture topology(std::getenv("CGA_STRUCTURAL_OUT"));
  if (topology.enabled()) {
    topology.structural(graph);
#ifdef CGA_PROFILE
    replay.save(topology, graph, s);
#else
    topology.save(graph);
#endif
  }

  std::cout << "2/3 Checking captured edges and effects\n";
  reject<std::logic_error>([&] { partial.save(graph); },
                           "collapsed a partially ordered group");
  reject<std::system_error>([&] { grouped.save(graph); },
                            "overwrote an existing capture");
  std::ifstream file(std::getenv("CUDAGRAPH_AUDIT_OUT"));
  auto doc = cga::Json::parse(file);
  auto &nodes = doc.at("nodes");
#ifdef CGA_PROFILE
  if (topology.enabled()) {
    std::ifstream second(std::getenv("CGA_STRUCTURAL_OUT"));
    const auto physical = cga::Json::parse(second);
    const auto &first = doc.at("profile"), &next = physical.at("profile");
    require(first.at("graph_id") == next.at("graph_id") &&
                first.at("exec_id") != next.at("exec_id") &&
                first.at("correlation_id") != next.at("correlation_id"),
            "replay attribution");
    require(physical.at("nodes").size() == nodes.size(), "profile coverage");
    for (const auto &node : physical.at("nodes"))
      require(node.at("start_ns") > 0 && node.contains("duration_ns"),
              "missing activity");
  }
#endif
  require(nodes.size() == 5 && nodes[0].at("kind") == "set" &&
              nodes[4].at("kind") == "copy",
          "node kinds");
  for (int i : {1, 2})
    require(nodes[i].at("deps") == cga::Json::array({"fill"}), "fork");
  require(nodes[3].at("deps") == cga::Json::array({"left", "right"}), "join");
  require(doc.at("outputs") == cga::Json::array({sum}), "live result");

  std::cout << "3/3 Replaying the graph\n";
  cudaGraphExec_t exec;
  check(cudaGraphInstantiate(&exec, graph, 0));
  check(cudaGraphLaunch(exec, s));
  check(cudaStreamSynchronize(s));
  int result[width];
  check(cudaMemcpy(result, out, bytes, cudaMemcpyDeviceToHost));
  for (int value : result)
    require(value == 0x04040404, "unexpected vector sum");
  check(cudaGraphExecDestroy(exec));
  std::size_t count = 0;
  check(cudaGraphGetNodes(graph, nullptr, &count));
  std::vector<cudaGraphNode_t> physical(count);
  check(cudaGraphGetNodes(graph, physical.data(), &count));
  for (const auto node : physical) {
    cudaGraphNodeType type;
    check(cudaGraphNodeGetType(node, &type));
    if (type == cudaGraphNodeTypeMemcpy)
      check(cudaGraphDestroyNode(node));
  }
  check(cudaGraphGetNodes(graph, nullptr, &count));
  require(count == 4, "expected one removable copy");
  check(cudaMemsetAsync(x, 0, 5 * bytes, s));
  check(cudaGraphInstantiate(&exec, graph, 0));
  check(cudaGraphLaunch(exec, s));
  check(cudaStreamSynchronize(s));
  int optimized[width];
  check(cudaMemcpy(optimized, out, bytes, cudaMemcpyDeviceToHost));
  require(std::equal(result, result + width, optimized),
          "scratch removal changed output");
  check(cudaGraphExecDestroy(exec));
  check(cudaGraphDestroy(graph));
  check(cudaFree(x));
  check(cudaEventDestroy(fork));
  check(cudaEventDestroy(join));
  check(cudaStreamDestroy(s));
  check(cudaStreamDestroy(side));
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
