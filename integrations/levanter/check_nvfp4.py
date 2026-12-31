"""Replay one expert bank with grouped and linked StableHLO on CPU PJRT."""

import argparse
import json

import numpy as np

from artifact import emit
from direct import Executable
from nvfp4_fixture import reference, request
from nvfp4_oracle import compare_packets, oracle


LOADS = (1, 31, 32, 33, 97, 0)


def assignments():
    """Two slots per token, an always-active expert and an idle expert."""
    second = np.searchsorted(
        np.cumsum(LOADS[:4]), np.arange(97) * 43 % 97, side="right"
    )
    return np.column_stack((np.full(97, 4), second)).astype(np.int32).ravel()


def fixtures(ids, width, hidden):
    rng = np.random.default_rng(19)
    rows = len(ids)
    x = np.repeat(rng.normal(size=(rows // 2, width)), 2, axis=0)
    w = rng.normal(size=(len(LOADS), hidden, width))
    dy = rng.normal(size=(rows, hidden))
    feed = {"ids": ids}
    expected = {}
    blocks = (width + 15) // 16
    # A fixed draw table indexed by physical row and feature tile. The
    # last tile is cropped before feeding the scalar reference.
    table = rng.integers(65536, size=(rows * blocks, 16), dtype=np.uint16)
    rank = np.argsort(np.argsort(ids, kind="stable"))
    cursor = 0
    for expert, weight in enumerate(w):
        index = np.flatnonzero(ids == expert)
        count = len(index)
        if count != LOADS[expert]:
            raise AssertionError(f"unexpected load for expert {expert}")
        req = request(x[index], weight, dy[index], seed=[19, expert])
        draws = table[cursor * blocks : (cursor + count) * blocks]
        req["x_draw"] = draws.reshape(count, blocks * 16)[:, :width].ravel().tolist()
        result = reference(req)
        counters = rank[index, None] * blocks + np.arange(blocks)
        words = table[counters].reshape(count, blocks * 16)[:, :width].ravel()
        np.testing.assert_array_equal(req["x_draw"], words)
        independent = oracle(req | {"x_draw": words})
        compare_packets(result, independent)
        compare_packets(reference(dict(req, recompute=True)), independent)
        for key, shape in (
            ("x4", x.shape),
            ("x8", x.shape),
            ("w4", w.shape),
            ("w8", w.shape),
            ("dy_dx", dy.shape),
            ("dy_dw", dy.shape),
            ("y", dy.shape),
            ("dx", x.shape),
            ("dw", w.shape),
        ):
            if key in ("y", "dx", "dw"):
                dest = expected
                values = result[key]
            else:
                dest = feed
                values = result[key]["decoded"]
            if key not in dest:
                dest[key] = np.empty(shape, np.float32)
            sel = expert if len(shape) == 3 else index
            dest[key][sel] = np.asarray(values, np.float32).reshape(
                dest[key][sel].shape
            )
        cursor += count
    return feed, expected


def check_trace(trace, feed):
    """Recover the physical location of each (token, slot) independently."""
    ids = feed["ids"]
    width = feed["x4"].shape[1]
    blocks = (width + 15) // 16
    order = np.argsort(ids, kind="stable")
    physical = np.empty(len(ids), np.int32)
    physical[order] = np.arange(len(ids))
    expected = {
        "assignment": order,
        "expert": ids[order],
        "counter": physical[:, None] * blocks + np.arange(blocks),
        "saved_x": feed["x4"][order],
        "backward_x": feed["x8"][order],
    }
    for key, value in expected.items():
        np.testing.assert_array_equal(trace[key], value, err_msg=key)


def faults(run, trace, feed):
    # Exchange two rows of one expert and undo the swap at the output.
    # The physical rows in the capture still have to expose the error.
    a, b = trace["assignment"][1:3]
    permutation = np.arange(len(feed["ids"]))
    permutation[[a, b]] = [b, a]
    swapped = run(
        {
            key: value if value.ndim == 3 else value[permutation]
            for key, value in feed.items()
        }
    )
    for name in ("y", "dx"):
        np.testing.assert_array_equal(swapped[name][permutation], trace[name])
    np.testing.assert_array_equal(swapped["dw"], trace["dw"])
    shifted = trace["counter"].copy()
    shifted[0, 0] += 1
    for changed in (swapped, trace | {"counter": shifted}):
        try:
            check_trace(changed, feed)
        except AssertionError:
            continue
        raise AssertionError("accepted a mismatched physical trace")


def check(plugin, width, hidden):
    ids = assignments()
    feed, expected = fixtures(ids, width, hidden)
    for linked in (False, True):
        errors = {}
        for capture in (False, True):
            config = dict(
                rows=len(ids),
                width=width,
                hidden=hidden,
                experts=len(LOADS),
                linked=linked,
                capture=capture,
            )
            spec = json.loads(emit("nvfp4-products", json.dumps(config)))
            with Executable(spec, plugin) as run:
                result = run(feed)
                if capture:
                    check_trace(result, feed)
                    faults(run, result, feed)
                else:
                    plain = result
            for key, value in expected.items():
                got = result[key]
                np.testing.assert_array_equal(
                    got.view(np.uint32), plain[key].view(np.uint32)
                )
                np.testing.assert_allclose(
                    got, value, rtol=2e-5, atol=2e-6, err_msg=key
                )
                errors[key] = dict(
                    differences=int((got != value).sum()),
                    max_abs=float(np.max(np.abs(got - value))),
                )
        print(
            json.dumps(
                dict(
                    width=width,
                    hidden=hidden,
                    linked=linked,
                    loads=LOADS,
                    products=errors,
                    capture="byte-identical",
                )
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pjrt_dir")
    args = parser.parse_args()
    for width in (15, 16, 17):
        check(args.pjrt_dir, width, 33)


if __name__ == "__main__":
    main()
