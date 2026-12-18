/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <memory>

#include <c10/core/thread_pool.h>
#include <c10/util/thread_name.h>

#include "fbgemm_gpu/utils/embedding_cpu_threading.h"

namespace fbgemm_gpu {

struct RunInline {
  template <typename Body>
  void operator()(const Body& body) const {
    body();
  }
};

// Runs f(i) for every i in [0, n) on the calling thread plus up to
// num_threads - 1 pool workers, handing out one item at a time, and returns
// once all n have run. The caller always takes part, so a saturated pool
// degrades a call to serial instead of queueing it behind other requests.
//
// wrap_worker(body) runs on each pool worker that claims an item, around that
// worker's whole share (e.g. to install thread-local state), and must call
// body(). The first exception thrown is rethrown after every item has run.
template <typename F, typename WrapWorker = RunInline>
void parallel_for_items(
    c10::TaskThreadPoolBase& pool,
    int64_t n,
    int num_threads,
    const F& f,
    const WrapWorker& wrap_worker = {}) {
  const int64_t num_helpers = std::min<int64_t>(
      {static_cast<int64_t>(num_threads) - 1,
       static_cast<int64_t>(pool.size()),
       n - 1});
  if (num_helpers <= 0) {
    for (int64_t i = 0; i < n; ++i) {
      f(i);
    }
    return;
  }

  // Shared with the queued helper tasks, which may start after this call has
  // returned. A helper that finds no item left touches nothing else.
  struct State {
    explicit State(int64_t n) : pending(n) {}
    std::atomic<int64_t> next{0};
    std::atomic<int64_t> pending;
    std::atomic<bool> have_err{false};
    std::exception_ptr eptr;

    void record_error() {
      if (!have_err.exchange(true, std::memory_order_acq_rel)) {
        eptr = std::current_exception();
      }
    }
  };
  const auto state = std::make_shared<State>(n);

  // Runs `first` and then every further item it can claim. Returns the count.
  const auto run_items = [&f, n, &st = *state](int64_t first) {
    int64_t done = 0;
    for (int64_t i = first; i < n;
         i = st.next.fetch_add(1, std::memory_order_relaxed)) {
      try {
        f(i);
      } catch (...) {
        st.record_error();
      }
      ++done;
    }
    return done;
  };

  // `pending` reaches 0 only after every claimed item is done and its worker
  // has left wrap_worker, so the references below are live whenever used.
  const auto helper = [state, n, &run_items, &wrap_worker] {
    const int64_t first = state->next.fetch_add(1, std::memory_order_relaxed);
    if (first >= n) {
      return;
    }
    int64_t done = 0;
    try {
      wrap_worker([&] { done = run_items(first); });
    } catch (...) {
      state->record_error();
    }
    // wrap_worker threw before body ran: `first` is skipped, and the
    // recorded error fails the call.
    done = std::max<int64_t>(done, 1);
    if (state->pending.fetch_sub(done, std::memory_order_acq_rel) == done) {
      state->pending.notify_all();
    }
  };
  // Helpers already queued still reference this frame, so a failed enqueue
  // must not unwind past the wait below.
  for (int64_t h = 0; h < num_helpers; ++h) {
    try {
      pool.run(helper);
    } catch (...) {
      state->record_error();
      break;
    }
  }

  state->pending.fetch_sub(
      run_items(state->next.fetch_add(1, std::memory_order_relaxed)),
      std::memory_order_acq_rel);
  for (int64_t p = state->pending.load(std::memory_order_acquire); p != 0;
       p = state->pending.load(std::memory_order_acquire)) {
    state->pending.wait(p, std::memory_order_acquire);
  }
  if (state->eptr) {
    std::rethrow_exception(state->eptr);
  }
}

// Persistent workers shared by every CPU TBE call in the process. An OpenMP
// parallel region per call gives each concurrent caller its own team, so N
// in-flight requests at FBGEMM_TBE_MAX_NUM_THREADS=k run N*k threads that all
// contend on libomp's process-wide fork/join lock. Here helper threads stay at
// k - 1 however many requests are in flight; the calling thread is the k-th.
// Leaked so workers never race static destruction at exit.
inline c10::ThreadPool& tbe_thread_pool() {
  static auto* pool = new c10::ThreadPool(
      std::max(1, get_tbe_max_num_threads() - 1), /*numa_node_id=*/-1, [] {
        c10::setThreadName("fbgemm_tbe");
      });
  return *pool;
}

} // namespace fbgemm_gpu
