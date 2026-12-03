#!/usr/bin/env python3
"""Verify a Flash-0731 run against the reproducible golden baseline.

Golden values (token_id=0, greedy step 0):
  argmax 55222, hidden digest 5ed8bf88beae3cfe, 43 layers, block32,
  final_head in {gpu_bf16_resident, canonical_cpu_streamed_bf16}.

Usage: python3 verify_baseline.py [--final-head <label>] <result.jsonl>
"""
import argparse
import json
import sys

DEFAULT_ALLOWED_FINAL_HEADS = frozenset(
    {"gpu_bf16_resident", "canonical_cpu_streamed_bf16"}
)
DEFAULT_FINAL_HEAD_LABEL = "gpu_bf16_resident|canonical_cpu_streamed_bf16"


def load_first_record(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.loads(handle.readline())


def evaluate_record(rec, final_head=None):
    """Evaluate a Flash-0731 JSONL record against the golden baseline.

    Returns (all_ok, checks) where each check is (label, expected, actual, ok).
    """
    req = rec["requests"][0]
    tok = req["tokens"][0]
    actual_final_head = rec["final_head"]
    if final_head is not None:
        expected_final_head = final_head
        final_head_ok = actual_final_head == final_head
    else:
        expected_final_head = DEFAULT_FINAL_HEAD_LABEL
        final_head_ok = actual_final_head in DEFAULT_ALLOWED_FINAL_HEADS

    argmax = req["finals"][0]["argmax"]
    gen0 = req["generated_ids"][0]
    hidden_digest = tok["hidden_bf16_digest"]
    layers = rec["layers"]
    fp4_accum = rec["fp4_accum"]
    stop_reason = req["stop_reason"]

    checks = [
        ("argmax", 55222, argmax, argmax == 55222),
        ("generated_ids[0]", 55222, gen0, gen0 == 55222),
        ("hidden digest", "5ed8bf88beae3cfe", hidden_digest, hidden_digest == "5ed8bf88beae3cfe"),
        ("executed layers", 43, layers, layers == 43),
        ("fp4_accum", "block32", fp4_accum, fp4_accum == "block32"),
        ("final_head", expected_final_head, actual_final_head, final_head_ok),
        ("stop_reason", "max_new_tokens", stop_reason, stop_reason == "max_new_tokens"),
    ]
    all_ok = all(ok for _, _, _, ok in checks)
    return all_ok, checks


def verify_file(path, final_head=None, stream=None):
    out = sys.stdout if stream is None else stream
    rec = load_first_record(path)
    all_ok, checks = evaluate_record(rec, final_head=final_head)

    print(f"file: {path}", file=out)
    print(f"model_revision: {rec['model_revision']}", file=out)
    print(file=out)
    print(f"{'check':<20} {'expected':<28} {'actual':<28} verdict", file=out)
    print("-" * 88, file=out)
    for label, expected, actual, good in checks:
        print(
            f"{label:<20} {str(expected):<28} {str(actual):<28} {'OK' if good else 'MISMATCH'}",
            file=out,
        )

    print(file=out)
    print("peak device bytes :", rec["peak_device_used_bytes"], file=out)
    print("request e2e ns    :", rec["request_e2e_ns"], file=out)
    print(file=out)
    print("VERDICT:", "baseline reproduces" if all_ok else "BASELINE BROKEN", file=out)
    return all_ok


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Verify a Flash-0731 run against the reproducible golden baseline."
    )
    parser.add_argument(
        "--final-head",
        default=None,
        help="Require an exact final_head label instead of the default allowed set.",
    )
    parser.add_argument("path", help="Path to result JSONL file.")
    return parser.parse_args(argv)


def main(argv=None, stream=None):
    args = parse_args(argv)
    all_ok = verify_file(args.path, final_head=args.final_head, stream=stream)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
