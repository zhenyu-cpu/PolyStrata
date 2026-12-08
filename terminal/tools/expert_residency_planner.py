"""Plan a *static* expert cache offline; never changes engine options or routing.

Example (synthetic layer sizes; replace them with the measured per-expert payload
for each layer of the SAME model/build that produced the traces):
  {"experts_per_layer": 256, "layer_bytes": [1000, 2000]}

  python expert_residency_planner.py --sizes sizes.json --budget-bytes 3000 \
      --train train.bin --holdout independent.bin

Use --train and --holdout repeatedly for separate --dump-routing captures.
Split by conversation/workload BEFORE capturing; the tool rejects identical
files, but cannot detect shared prompts, related runs or incompatible models.
Use the budget left for expert payloads AFTER weights, KV, scratch and reserve.
Sizes must be positive integer bytes for one complete expert at each layer
(index = trace layer ID), not GGUF file averages or the card's total memory.

The two policies use identical training data, fit rules and byte budget. The
baseline models the use/byte ranking in Engine::fill_expert_cache (not its
allocator); the candidate maximizes avoided bytes per byte, i.e. use count.
Greedy packing is not necessarily optimal with unequal sizes. The holdout-only
fractional oracle bounds possible savings for ANY static placement under this
model; it is never used to construct a plan. JSON is written to stdout.
"""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct

from bench_eviction import decode, read_trace


def sizes_from(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("sizes must be a JSON object")
    n, sizes = data.get("experts_per_layer"), data.get("layer_bytes")
    if type(n) is not int or not 1 <= n <= 65536:
        raise ValueError("experts_per_layer must be an integer in [1, 65536]")
    if not isinstance(sizes, list) or not 1 <= len(sizes) <= 65536 or any(
            type(b) is not int or b <= 0 for b in sizes):
        raise ValueError("layer_bytes must list one positive integer per layer")
    return n, sizes


def counts(paths, n, sizes, seen):
    result = Counter()
    for path in paths:
        # bench_eviction's reader deliberately skips invalid IDs and ignores
        # incomplete tails. For byte accounting neither is a valid zero cost.
        h = hashlib.sha256()
        entries = 0
        with Path(path).open("rb") as f:
            while header := f.read(8):
                if len(header) != 8:
                    raise ValueError(f"{path}: truncated routing header")
                layer, k = struct.unpack("<ii", header)
                if not 0 <= layer < len(sizes) or not 1 <= k <= n:
                    raise ValueError(f"{path}: invalid layer {layer} or k {k}")
                body = f.read(8 * k)
                if len(body) != 8 * k:
                    raise ValueError(f"{path}: truncated routing record")
                h.update(header)
                h.update(body)
                entries += k
        digest = h.digest()
        if digest in seen or not entries:
            raise ValueError(f"{path}: empty or duplicate trace; split captures independently")
        seen.add(digest)
        codes = read_trace(path, n_expert=n, n_layers=len(sizes))
        if len(codes) != entries:
            raise ValueError(f"{path}: out-of-range expert IDs")
        result.update(codes)
    return result


def rank(count, sizes, by_hits):
    def key(code):
        b = sizes[decode(code)[0]]
        density = Fraction(count[code], b) if by_hits else count[code]
        return -density, code
    return sorted(count, key=key)


def pack(order, sizes, budget):
    chosen = []
    for code in order:
        b = sizes[decode(code)[0]]
        if b <= budget:
            budget -= b
            chosen.append(code)
    return chosen


def evaluate(chosen, holdout, sizes, total):
    saved = sum(holdout[c] * sizes[decode(c)[0]] for c in chosen)
    resident = sum(sizes[decode(c)[0]] for c in chosen)
    return dict(resident_bytes=resident, steady_h2d_bytes=total - saved,
                cold_h2d_bytes=total - saved + resident,
                resident_pairs=[decode(c) for c in chosen])


def run(train_paths, eval_paths, size_path, budget):
    if budget < 0:
        raise ValueError("budget must be nonnegative")
    n, sizes = sizes_from(size_path)
    seen = set()
    train = counts(train_paths, n, sizes, seen)
    plans = {name: pack(rank(train, sizes, by_hits), sizes, budget)
             for name, by_hits in (("use_per_byte", True), ("bytes_avoided_per_byte", False))}
    test = counts(eval_paths, n, sizes, seen)
    total = sum(v * sizes[decode(c)[0]] for c, v in test.items())
    remain, max_saved = budget, 0
    for c in rank(test, sizes, False):
        taken = min(remain, sizes[decode(c)[0]])
        max_saved += taken * test[c]
        remain -= taken
        if not remain:
            break
    return dict(budget_bytes=budget, train_entries=sum(train.values()), holdout_entries=sum(test.values()),
                no_residency_h2d_bytes=total, static_h2d_lower_bound_bytes=total - max_saved,
                assumptions=("One full host-to-device payload per nonresident route; cold adds one upload "
                             "per resident once across the entire holdout. No reuse, window coalescing, "
                             "CPU experts, prefetch, allocator padding or overlap modeled. Not a timing "
                             "or actual PCIe measurement. Neither ranking is an engine configuration."),
                policies={k: evaluate(v, test, sizes, total) for k, v in plans.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", required=True, help="JSON file; schema and example above")
    ap.add_argument("--budget-bytes", required=True, type=int, help="usable expert payload budget")
    for flag in ("--train", "--holdout"):
        ap.add_argument(flag, required=True, action="append", help="routing dump; repeat for more captures")
    a = ap.parse_args()
    try:
        print(json.dumps(run(a.train, a.holdout, a.sizes, a.budget_bytes), indent=2))
    except (OSError, ValueError) as e:
        ap.error(str(e))


if __name__ == "__main__":
    main()
