#!/usr/bin/env python3
"""Compare the model outputs of a run against recorded references.

Checks numerical/output bit-identity per request: per-token hidden digests,
ordered_layer_digest_sha256 (chain over all 43 layers), argmax values, and
layer counts. Peak device memory (peak_device_used_bytes) is reported
separately and does not cause a numerical mismatch.

Usage: python3 outputs_match.py REFERENCE.jsonl FILE [FILE...]
"""
import json
import os
import sys

NUMERIC_KEYS = ("hidden digests", "layer chain", "argmax", "layers")


def last_record(path):
    record = None
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    pass
    return record


def _is_int_bytes(value):
    return isinstance(value, int) and not isinstance(value, bool)


def outputs(path):
    record = last_record(path)
    if not isinstance(record, dict):
        raise ValueError(f"no valid JSON record in {path}")
    requests = record.get("requests")
    if not isinstance(requests, list) or not requests or not isinstance(requests[0], dict):
        raise ValueError(f"no valid request tokens in {path}")
    request = requests[0]
    tokens = request.get("tokens")
    if not isinstance(tokens, list) or not tokens or not all(isinstance(t, dict) for t in tokens):
        raise ValueError(f"no valid tokens in {path}")
    if all(
        token.get("hidden_bf16_digest") is None
        and token.get("ordered_layer_digest_sha256") is None
        and not token.get("layers")
        for token in tokens
    ):
        raise ValueError(f"no valid token digests in {path}")
    finals = request.get("finals") or []
    if not isinstance(finals, list) or not all(isinstance(f, dict) for f in finals):
        raise ValueError(f"invalid finals record in {path}")
    return {
        "hidden digests": [token.get("hidden_bf16_digest") for token in tokens],
        "layer chain": [token.get("ordered_layer_digest_sha256") for token in tokens],
        "argmax": [final.get("argmax") for final in finals],
        "peak device bytes": record.get("peak_device_used_bytes"),
        "layers": [len(token.get("layers") or []) for token in tokens],
    }


def compare_outputs(reference, candidate):
    """Compare candidate outputs against reference.

    Only NUMERIC_KEYS determine numerical equivalence; peak device bytes are
    compared separately as a memory delta.
    """
    for label, item in (("reference", reference), ("candidate", candidate)):
        if not item.get("hidden digests") or not item.get("layers"):
            raise ValueError(f"{label} has no valid tokens")
    mismatched_keys = [
        key for key in NUMERIC_KEYS if reference.get(key) != candidate.get(key)
    ]
    ref_peak = reference.get("peak device bytes")
    cand_peak = candidate.get("peak device bytes")
    if _is_int_bytes(ref_peak) and _is_int_bytes(cand_peak):
        peak_delta_bytes = cand_peak - ref_peak
        peak_match = ref_peak == cand_peak
    else:
        peak_delta_bytes = None
        peak_match = ref_peak is None and cand_peak is None
    return {
        "numeric_match": not mismatched_keys,
        "mismatched_keys": mismatched_keys,
        "peak_match": peak_match,
        "reference_peak_bytes": ref_peak,
        "candidate_peak_bytes": cand_peak,
        "peak_delta_bytes": peak_delta_bytes,
    }


def format_peak_comparison(result):
    ref_peak = result["reference_peak_bytes"]
    cand_peak = result["candidate_peak_bytes"]
    delta = result["peak_delta_bytes"]
    if delta is not None:
        delta_mib = delta / (1024 * 1024)
        return (
            f"peak device bytes: ref={ref_peak} cand={cand_peak} "
            f"delta={delta:+d} B ({delta_mib:+.2f} MiB)"
        )
    return f"peak device bytes: ref={ref_peak} cand={cand_peak}"


def compare_files(reference_path, candidate_paths, stream=None):
    out = sys.stdout if stream is None else stream
    reference = outputs(reference_path)
    print(f"reference {os.path.basename(reference_path)}", file=out)
    for key, value in reference.items():
        shown = value if not isinstance(value, list) or len(value) < 4 else value[:2] + ["..."]
        print(f"   {key:<18} {shown}", file=out)
    print(file=out)

    all_numeric_match = True
    results = []
    for path in candidate_paths:
        candidate = outputs(path)
        result = compare_outputs(reference, candidate)
        results.append((path, result))
        if not result["numeric_match"]:
            all_numeric_match = False
            verdict = "DIFFERS: " + ",".join(result["mismatched_keys"])
        else:
            verdict = "IDENTICAL"
        print(f"   {os.path.basename(path):<44} {verdict}", file=out)
        if not result["peak_match"]:
            print(f"      {format_peak_comparison(result)}", file=out)
    return all_numeric_match, results


def main(argv=None, stream=None):
    out = sys.stdout if stream is None else stream
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) < 2:
        sys.exit("usage: python3 outputs_match.py REFERENCE.jsonl FILE [FILE...]")
    try:
        all_numeric_match, _ = compare_files(args[0], args[1:], stream=out)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=out)
        return 1
    return 0 if all_numeric_match else 1


if __name__ == "__main__":
    sys.exit(main())
