#!/usr/bin/env python3
"""Compare offline inference captures; rank only candidates that preserve output."""

import argparse
import hashlib
import hmac
import json
import math
from pathlib import Path
import re
import sys


SHA = re.compile(r"[a-f0-9]{64}")
SCHEMA = 1
METRICS = ("ttft_ms", "prefill_tps", "decode_tps", "peak_vram_mib")
LOWER_IS_BETTER = {"ttft_ms", "peak_vram_mib"}


def fields(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= value.keys() <= set(required) | set(optional):
        raise ValueError(f"expected fields {', '.join(required)} (optional: {', '.join(optional)})")


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"non-finite JSON constant: {value}")


def read_json(path):
    raw = path.read_bytes()
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_fields,
                      parse_constant=reject_constant), hashlib.sha256(raw).hexdigest()


def sha256(value):
    if not isinstance(value, str) or SHA.fullmatch(value) is None:
        raise ValueError("expected lowercase SHA-256 hex digest")


def version(value):
    if type(value) is not int or value != SCHEMA:
        raise ValueError(f"expected schema_version={SCHEMA}")


def integer(value):
    return type(value) is int and value >= 0


def token_ids(value):
    if not isinstance(value, list) or not value or not all(integer(item) for item in value):
        raise ValueError("token_ids must be a nonempty array of nonnegative integers")


def numeric(value, allow_zero=False):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("measurement must be finite")
    if value < 0 or (not allow_zero and value == 0):
        raise ValueError("measurement must be positive (VRAM alone may be zero)")


def manifest(path):
    data, digest = read_json(path)
    fields(data, ("schema_version", "artifact_sha256", "cases"))
    version(data["schema_version"])
    artifacts = data["artifact_sha256"]
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("artifact_sha256 must be a nonempty object")
    for key, value in artifacts.items():
        if not key:
            raise ValueError("artifact name must not be empty")
        sha256(value)
    cases = data["cases"]
    if not isinstance(cases, dict) or not cases:
        raise ValueError("cases must be a nonempty object")
    for name, case in cases.items():
        if not name:
            raise ValueError("case name must not be empty")
        fields(case, ("request_sha256",))
        sha256(case["request_sha256"])
    return cases, digest


def capture(path, cases, manifest_sha, require_logits):
    data, _ = read_json(path)
    fields(data, ("schema_version", "manifest_sha256", "config_sha256", "cases"))
    version(data["schema_version"])
    sha256(data["config_sha256"])
    sha256(data["manifest_sha256"])
    if not hmac.compare_digest(data["manifest_sha256"], manifest_sha):
        raise ValueError("manifest_sha256 mismatch")
    if not isinstance(data["cases"], dict):
        raise ValueError("capture cases must be an object")
    missing = sorted(set(cases) - set(data["cases"]))
    extra = sorted(set(data["cases"]) - set(cases))
    if missing or extra:
        raise ValueError(f"case mismatch: missing={missing!r}, extra={extra!r}")
    for name, case in data["cases"].items():
        try:
            fields(case, ("status", "request_sha256"), ("token_ids", "logits_sha256", "metrics"))
            if case["status"] != "ok":
                raise ValueError(f"non-success status: {case['status']!r}")
            sha256(case["request_sha256"])
            if case["request_sha256"] != cases[name]["request_sha256"]:
                raise ValueError("request_sha256 mismatch")
            token_ids(case.get("token_ids"))
            if require_logits or "logits_sha256" in case:
                sha256(case.get("logits_sha256"))
            metrics = case.get("metrics")
            fields(metrics, METRICS)
            for key in METRICS:
                numeric(metrics[key], allow_zero=key == "peak_vram_mib")
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"case {name!r}: {exc}") from exc
    return data


def mismatches(baseline, candidate, require_logits):
    errors = []
    for name, base in baseline["cases"].items():
        case = candidate["cases"][name]
        before, after = base["token_ids"], case["token_ids"]
        if before != after:
            first = next((i for i, (a, b) in enumerate(zip(before, after)) if a != b),
                         min(len(before), len(after)))
            errors.append(f"case {name!r}: token IDs differ at index {first} "
                          f"(lengths {len(before)} and {len(after)})")
        if require_logits or "logits_sha256" in base or "logits_sha256" in case:
            if base.get("logits_sha256") != case.get("logits_sha256"):
                errors.append(f"case {name!r}: logits_sha256 mismatch or missing")
    return errors


def dominates(a, b):
    no_worse = []
    for name, case in a["cases"].items():
        for metric in METRICS:
            x, y = case["metrics"][metric], b["cases"][name]["metrics"][metric]
            if metric not in LOWER_IS_BETTER:
                x, y = y, x
            if x > y:
                return False
            no_worse.append(x < y)
    return any(no_worse)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Input contract (UTF-8 JSON, schema_version=1):
  MANIFEST: artifact_sha256 {label: sha256}; cases {id: {request_sha256}}.
  CAPTURE: manifest_sha256 (exact MANIFEST file bytes), config_sha256
           (actual run config bytes), cases {id: {request_sha256, status:"ok",
           token_ids:[...], metrics:{ttft_ms,prefill_tps,decode_tps,peak_vram_mib},
           logits_sha256 (optional)}}.
Hash exact model shards, sidecars, tokenizer/template inputs and each fixed
request (including seed, sampling and cache state controls). Capture actual
generated token IDs at the engine; never retokenize text or count SSE pieces.
If used, hash exact logits in a fixed dtype/byte order, vocab order, position
order and shape for every generated step; compare only captures produced with
the same protocol. This tool trusts capture provenance; it does not launch
servers, measure performance, or prove parity beyond the recorded cases.
Pareto comparison uses every metric for every case and includes the baseline.
Exit status: 0 all pass; 1 candidate rejected; 2 invalid baseline/manifest.""",
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    parser.add_argument("--require-logits", action="store_true",
                        help="require exact logits digests for all cases")
    args = parser.parse_args(argv)
    try:
        cases, digest = manifest(args.manifest)
        base = capture(args.baseline, cases, digest, args.require_logits)
    except (ValueError, OSError, OverflowError) as exc:
        print(f"invalid baseline/manifest: {exc}", file=sys.stderr)
        return 2
    eligible = [(str(args.baseline), base)]
    rejected = []
    for path in args.candidates:
        try:
            candidate = capture(path, cases, digest, args.require_logits)
            reasons = mismatches(base, candidate, args.require_logits)
        except (ValueError, OSError, OverflowError) as exc:
            reasons = [str(exc)]
        if reasons:
            rejected.append({"capture": str(path), "reasons": reasons})
        else:
            eligible.append((str(path), candidate))
    ranking = []
    for index, (path, run) in enumerate(eligible):
        ranking.append({
            "capture": path,
            "config_sha256": run["config_sha256"],
            "pareto_front": not any(
                other != index and dominates(entry, run)
                for other, (_, entry) in enumerate(eligible)
            ),
            "metrics": {name: case["metrics"] for name, case in run["cases"].items()},
        })
    print(json.dumps({"manifest_sha256": digest, "eligible": ranking, "rejected": rejected},
                     indent=2, allow_nan=False))
    return 1 if rejected else 0


if __name__ == "__main__":
    sys.exit(main())
