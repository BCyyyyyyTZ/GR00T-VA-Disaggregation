from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np

from gr00t.serving.batching import MonolithicBatchingPolicy


class FakePolicy:
    def __init__(self, *, fail: bool = False):
        self.batch_sizes = []
        self.fail = fail

    def get_action(self, obs):
        if self.fail:
            raise RuntimeError("bad batch")
        batch_size = int(obs["state"].shape[0])
        self.batch_sizes.append(batch_size)
        return {"action.test": np.arange(batch_size)[:, None]}

    def get_modality_config(self):
        return {"action": object()}


def test_monolithic_batching_policy_batches_compatible_concurrent_requests():
    policy = FakePolicy()
    batching_policy = MonolithicBatchingPolicy(policy, max_batch_size=2, max_wait_ms=50)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(batching_policy.get_action, {"state": np.array([idx])})
            for idx in range(2)
        ]
        results = [future.result(timeout=2) for future in futures]

    assert policy.batch_sizes == [2]
    assert [int(result["action.test"][0]) for result in results] == [0, 1]
    assert batching_policy.get_last_policy_timing() == {}
    batching_policy.shutdown()


def test_monolithic_batching_policy_splits_incompatible_requests_without_reordering():
    policy = FakePolicy()
    batching_policy = MonolithicBatchingPolicy(policy, max_batch_size=2, max_wait_ms=10)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(batching_policy.get_action, {"state": np.zeros(shape)})
            for shape in [(1,), (2,)]
        ]
        results = [future.result(timeout=2) for future in futures]

    assert policy.batch_sizes == [1, 1]
    assert [int(result["action.test"][0]) for result in results] == [0, 0]
    batching_policy.shutdown()


def test_monolithic_batching_policy_surfaces_batch_errors():
    batching_policy = MonolithicBatchingPolicy(
        FakePolicy(fail=True),
        max_batch_size=1,
        max_wait_ms=0,
        result_timeout_s=1,
    )

    try:
        try:
            batching_policy.get_action({"state": np.array([0])})
        except RuntimeError as exc:
            assert "bad batch" in str(exc)
        else:
            raise AssertionError("expected RuntimeError")
    finally:
        batching_policy.shutdown()


def test_monolithic_batching_policy_shutdown_stops_worker():
    batching_policy = MonolithicBatchingPolicy(FakePolicy(), max_batch_size=1, max_wait_ms=0)
    batching_policy.shutdown()
    time.sleep(0.01)
    assert not batching_policy._worker.is_alive()
