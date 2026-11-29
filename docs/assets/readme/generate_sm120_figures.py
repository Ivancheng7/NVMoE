#!/usr/bin/env python3
"""Render the sm_120 (RTX 5060 Ti 16 GB) README figures from measured runs.

Historical single-token anchor rows (A, C, D, E-off, E) remain sealed in ROWS,
while Stage 3 same-binary CLI and Live HTTP SSE measurements (binary SHA-256
963e7a32...c1ec6, 100% bit-exact) are recorded in STAGE3_CLI and STAGE3_SERVE.
`--check` verifies that every rendered SVG, CSV, and JSON matches this script.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent
W = 960
C = {
    "ink": "#202124",
    "muted": "#5f6368",
    "grid": "#e5e7eb",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#7B61FF",
    "slate": "#94a3b8",
    "tint": "#f8fafc",
    "paper": "#ffffff",
}


def run(value, e2e, source, order=""):
    return dict(steady=value, e2e=e2e, source=source, order=order)


# Historical sealed single-token gate runs (TOKEN_IDS=0, 8-step greedy).
ROWS = [
    dict(
        arm="A",
        label="pinned baseline (anchor)",
        commit="04bcf43",
        matched=False,
        color=C["blue"],
        runs=[run(12.873, 103.381, "baseline-nonresident-8step.jsonl")],
    ),
    dict(
        arm="C",
        label="residency off",
        commit="b620ef7 tree",
        matched=True,
        color=C["orange"],
        runs=[
            run(3.061, 39.06, "residentfill/r1-stream.jsonl", "stream"),
            run(3.162, 38.19, "residentfill/r2-stream.jsonl", "stream"),
            run(3.243, 39.92, "residentfill/r3-stream.jsonl", "stream"),
            run(3.268, 40.76, "residentfill/r4-stream.jsonl", "stream"),
        ],
    ),
    dict(
        arm="D",
        label="residency on",
        commit="b620ef7",
        matched=True,
        color=C["vermillion"],
        runs=[
            run(2.259, 30.49, "residentfill/r1-resident.jsonl", "resident"),
            run(2.273, 31.92, "residentfill/r2-resident.jsonl", "resident"),
            run(2.376, 33.09, "residentfill/r3-resident.jsonl", "resident"),
            run(2.310, 34.00, "residentfill/r4-resident.jsonl", "resident"),
        ],
    ),
    dict(
        arm="E-off",
        label="routed fanout off",
        commit="9799a0c",
        matched=True,
        color=C["sky"],
        runs=[
            run(2.388, 27.893, "ab-fanout-fanoutflip/8step-fanout-off.jsonl", "fanout-off"),
            run(2.403, 28.496, "ab-fanout-fanoutflip-off/8step-fanout-off.jsonl", "fanout-off"),
        ],
    ),
    dict(
        arm="E",
        label="routed fanout on",
        commit="9799a0c",
        matched=True,
        color=C["sky"],
        runs=[
            run(1.986, 25.114, "ab-fanout-fanoutflip/8step-fanout-on.jsonl", "fanout-on"),
            run(1.977, 25.151, "ab-fanout-fanoutflip-off/8step-fanout-on.jsonl", "fanout-on"),
        ],
    ),
]

FANOUT_BATCH = [
    "ab-fanout-fanoutflip/8step-fanout-on.jsonl",
    "ab-fanout-fanoutflip/8step-fanout-off.jsonl",
    "ab-fanout-fanoutflip-off/8step-fanout-off.jsonl",
    "ab-fanout-fanoutflip-off/8step-fanout-on.jsonl",
]

BATCH_ORDER = [
    "residentfill/r1-stream.jsonl",
    "residentfill/r1-resident.jsonl",
    "residentfill/r2-resident.jsonl",
    "residentfill/r2-stream.jsonl",
    "residentfill/r3-stream.jsonl",
    "residentfill/r3-resident.jsonl",
    "residentfill/r4-resident.jsonl",
    "residentfill/r4-stream.jsonl",
]

GATE = "layers=43;argmax=55222;hidden_bf16=5ed8bf88beae3cfe;fp4_accum=block32;final_head=canonical_cpu_streamed_bf16"

PEAK = {
    "A": 1466499072,
    "C": 1825112064,
    "D": 8175288320,
    "E-off": 8175288320,
    "E": 8242397184,
}

# Current Stage 3 same-binary verified measurements (SHA-256 963e7a32...c1ec6, 100% bit-exact).
STAGE3_BINARY_SHA = "963e7a32...c1ec6"

STAGE3_1TOK_COLD = {
    "off_pos1_7_s": 0.981,
    "on_pos1_7_s": 0.808,
    "off_tail_s": 0.812,
    "on_tail_min_s": 0.622,
    "on_tail_max_s": 0.668,
    "on_tail_tok_s_range": "1.50-1.61",
    "routed_disk_delta_pct": -51.0,
}

STAGE3_CLI = [
    {
        "id": "cli-32-zh",
        "label": "32-tok + 8-step (ZH CLI)",
        "off_s": 0.671,
        "on_s": 0.329,
        "on_tok_s": 3.04,
        "speedup": 2.04,
        "vram_l1_hit_pct": 94.9,
        "note": "94.9% L1 hit, routed 130.9 ms",
    },
    {
        "id": "cli-zh167",
        "label": "zh167 + 16-step (>128 CLI)",
        "off_s": None,
        "on_s": 0.338,
        "on_tok_s": 2.96,
        "speedup": None,
        "vram_l1_hit_pct": 94.6,
        "note": "94.6% L1 hit, routed 138.1 ms",
    },
    {
        "id": "cli-260",
        "label": "260-tok + 8-step (2x128+4)",
        "off_s": 0.653,
        "on_s": 0.290,
        "on_tok_s": 3.45,
        "speedup": 2.25,
        "vram_l1_hit_pct": 98.5,
        "note": "98.5% L1 hit, 263/263x43L exact",
    },
    {
        "id": "cli-512",
        "label": "512-tok + 8-step (4x128)",
        "off_s": 0.653,
        "on_s": 0.289,
        "on_tok_s": 3.46,
        "speedup": 2.26,
        "vram_l1_hit_pct": 98.8,
        "note": "98.8% L1 hit, attn 114.9 ms",
    },
]

STAGE3_SERVE = {
    "workload": "3-turn Chinese HTTP SSE chat (run_flash_serve.sh -> c/openai_server.py), crossing >128 & >256 ctx",
    "itl_off_ms": [664, 681],
    "itl_on_ms": [360, 380],
    "itl_on_tok_s": [2.63, 2.78],
    "itl_speedup_vs_off": [1.79, 1.85],
    "itl_stage12_baseline_ms": [905, 974],
    "turn2_ttft_off_s": 43.59,
    "turn2_ttft_on_s": 16.92,
    "turn2_ttft_delta_pct": -61.2,
    "turn2_prefix_skipped": "105/179",
    "turn3_ttft_off_s": 67.70,
    "turn3_ttft_on_s": 18.84,
    "turn3_ttft_delta_pct": -72.2,
    "turn3_prefix_skipped": "202/287",
    "total_wall_off_s": 180.76,
    "total_wall_on_s": 84.68,
    "total_wall_speedup": 2.13,
    "routed_read_off_gb": 388.14,
    "routed_read_on_gb": 82.36,
    "routed_read_delta_pct": -78.8,
    "vram_l1_hit_pct": [77.3, 77.5],
    "exact_prefix_hit_ttft_ms": 11.99,
    "exact_prefix_hit_tokens": "82/82",
}

VRAM_BUDGET = {
    "gpu_total_gib": 15.93,
    "peak_measured_gib": [14.8, 15.1],
    "fixed_weights_gib": 6.40,
    "bf16_final_head_gib": 1.01,
    "kv_8k_mib": 59,
    "kv_32k_mib": 220,
    "vram_l1_cache_gib": [5.5, 5.9],
    "vram_l1_cache_slots": [440, 476],
    "prefetch_host_pinned_mib": 76.5,
}


def text(x, y, value, size=16, fill=C["ink"], anchor="start", weight="normal"):
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial,Helvetica,sans-serif" '
        f'font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(value))}</text>'
    )


def rect(x, y, width, height, fill, stroke="none", stroke_width=1, rx=0):
    extra = f' rx="{rx}"' if rx else ""
    return (
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(width, 0.0):.2f}" height="{height:.2f}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"{extra}/>'
    )


def line(x1, y1, x2, y2, color=C["ink"], width=1, dash=""):
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{width}"{extra}/>'


def svg(title, desc, body, height):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" '
        f'viewBox="0 0 {W} {height}" role="img" aria-labelledby="title desc">\n'
        f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>'
        f'<rect width="100%" height="100%" fill="{C["paper"]}"/>{body}</svg>\n'
    )


def axis(x0, x1, y, maximum, ticks, label, fmt=str):
    body = line(x0, y, x1, y, C["ink"], 1.5)
    for tick in ticks:
        x = x0 + (x1 - x0) * tick / maximum
        body += line(x, y, x, y + 6, C["ink"])
        body += text(x, y + 21, fmt(tick), 11, C["muted"], "middle")
    return body + text((x0 + x1) / 2, y + 41, label, 12, C["ink"], "middle")


def steady_of(row):
    return [r["steady"] for r in row["runs"]]


def e2e_of(row):
    return [r["e2e"] for r in row["runs"]]


def chain_figure():
    height = 842
    by_arm = {row["arm"]: row for row in ROWS}
    means = {arm: statistics.mean(steady_of(row)) for arm, row in by_arm.items()}

    body = text(
        44,
        38,
        "RTX 5060 Ti 16GB (sm_120): 12.873s -> 0.289-0.360s/tok (2.78-3.46 tok/s)",
        22,
        weight="bold",
    )
    body += text(
        44,
        62,
        "Full-weight DeepSeek-V4-Flash-0731 (156 GiB, 43L, FP4 block32). All bars start at zero; 100% bit-exact.",
        13,
        C["muted"],
    )

    # Panel 1: Historical single-token gate progression (0..14 s)
    body += text(
        44,
        96,
        "1. Single-Token Gate Progression (TOKEN_IDS=0, 8-step cold start)",
        14,
        C["ink"],
        weight="bold",
    )
    x0, x1, max1 = 278.0, 748.0, 14.0
    scale1 = lambda v: x0 + (x1 - x0) * v / max1
    for tick in [2, 4, 6, 8, 10, 12, 14]:
        gx = scale1(tick)
        body += line(gx, 110, gx, 300, C["grid"], 1)

    p1_rows = [
        ("A  pinned baseline (04bcf43)", means["A"], C["blue"], f"{means['A']:.3f}s  (anchor)"),
        (
            "C  residency off (b620ef7)",
            means["C"],
            C["orange"],
            f"{means['C']:.3f}s  (4.0x, n=4)",
        ),
        (
            "D  fixed residency (b620ef7)",
            means["D"],
            C["vermillion"],
            f"{means['D']:.3f}s  (5.6x, n=4)",
        ),
        (
            "E  6-stream fan-out (9799a0c)",
            means["E"],
            C["sky"],
            f"{means['E']:.3f}s  (6.5x, n=2)",
        ),
        (
            "S3  Stage 3 default (pos 1..7)",
            STAGE3_1TOK_COLD["on_pos1_7_s"],
            C["green"],
            f"{STAGE3_1TOK_COLD['on_pos1_7_s']:.3f}s  ({means['A'] / STAGE3_1TOK_COLD['on_pos1_7_s']:.1f}x; warm tail 0.622-0.668s)",
        ),
    ]
    for idx, (label, val, color, note) in enumerate(p1_rows):
        y = 114 + idx * 37
        body += text(x0 - 14, y + 17, label, 13, C["ink"], "end", "bold" if idx == 4 else "normal")
        bw = max(scale1(val) - x0, 2.0)
        body += rect(x0, y, bw, 23, color, color, rx=2)
        body += text(
            x0 + bw + 8,
            y + 16,
            note,
            12,
            C["green"] if idx == 4 else C["ink"],
            weight="bold" if idx in (0, 4) else "normal",
        )
    body += axis(x0, x1, 304, max1, [0, 2, 4, 6, 8, 10, 12, 14], "steady per-token latency, seconds (lower is better)")

    body += line(44, 366, W - 44, 366, C["grid"], 1.5)

    # Panel 2: Zoomed Stage 3 same-binary A/B on real prompts & live SSE (0..0.80 s)
    body += text(
        44,
        396,
        "2. Stage 3 Same-Binary A/B: Real Prompts & Live Multi-Turn SSE (Zoomed 0-0.80 s)",
        14,
        C["ink"],
        weight="bold",
    )
    body += text(
        44,
        416,
        f"Binary SHA-256 {STAGE3_BINARY_SHA} | 100% bit-exact. OFF = GPU chain + 0-stack FP4; ON = + VRAM L1 cache + cross-layer prefetch.",
        12,
        C["muted"],
    )
    # Legend
    body += rect(44, 428, 12, 12, C["sky"], rx=2)
    body += text(62, 439, "Stage 3 OFF (same binary)", 12, C["ink"])
    body += rect(236, 428, 12, 12, C["green"], rx=2)
    body += text(254, 439, "Stage 3 ON (Current Default)", 12, C["ink"], weight="bold")

    x2_0, x2_1, max2 = 278.0, 688.0, 0.80
    scale2 = lambda v: x2_0 + (x2_1 - x2_0) * v / max2
    for tick in [0.2, 0.4, 0.6, 0.8]:
        gx = scale2(tick)
        body += line(gx, 452, gx, 718, C["grid"], 1)

    p2_groups = []
    for item in STAGE3_CLI:
        off_note = f"{item['off_s']:.3f}s  ({1.0 / item['off_s']:.2f} tok/s)" if item["off_s"] else None
        if item["speedup"]:
            on_note = f"{item['on_s']:.3f}s  ({item['on_tok_s']:.2f} tok/s, {item['speedup']:.2f}x, {item['vram_l1_hit_pct']:.1f}% L1)"
        else:
            on_note = f"{item['on_s']:.3f}s  ({item['on_tok_s']:.2f} tok/s, {item['vram_l1_hit_pct']:.1f}% L1)"
        p2_groups.append((item["label"], item["off_s"], off_note, item["on_s"], on_note))

    p2_groups.append(
        (
            "Live HTTP SSE (>256 multi-turn)",
            STAGE3_SERVE["itl_off_ms"][0] / 1000.0,
            "0.664-0.681s  (OFF ITL)",
            STAGE3_SERVE["itl_on_ms"][0] / 1000.0,
            "0.360-0.380s  (2.63-2.78 tok/s, 1.79-1.85x)",
        )
    )

    y = 458
    for label, off_v, off_note, on_v, on_note in p2_groups:
        if off_v is not None:
            body += text(x2_0 - 14, y + 22, label, 13, C["ink"], "end")
            bw_off = scale2(off_v) - x2_0
            body += rect(x2_0, y, bw_off, 16, C["sky"], C["sky"], rx=2)
            body += text(x2_0 + bw_off + 8, y + 13, off_note, 11, C["muted"])
            bw_on = scale2(on_v) - x2_0
            body += rect(x2_0, y + 19, bw_on, 17, C["green"], C["green"], rx=2)
            body += text(x2_0 + bw_on + 8, y + 32, on_note, 12, C["green"], weight="bold")
            y += 54
        else:
            body += text(x2_0 - 14, y + 14, label, 13, C["ink"], "end")
            bw_on = scale2(on_v) - x2_0
            body += rect(x2_0, y, bw_on, 18, C["green"], C["green"], rx=2)
            body += text(x2_0 + bw_on + 8, y + 14, on_note, 12, C["green"], weight="bold")
            y += 38

    body += axis(
        x2_0,
        x2_1,
        720,
        max2,
        [0.0, 0.2, 0.4, 0.6, 0.8],
        "steady decode latency, seconds/token (lower is better)",
        fmt=lambda t: f"{t:.1f}",
    )

    body += text(
        44,
        792,
        "Peak measured decode: 3.46 tok/s (0.289s/tok @ 512-tok CLI, 98.8% VRAM L1 hit) | Live SSE: 2.63-2.78 tok/s (360-380 ms/tok).",
        13,
        C["green"],
        weight="bold",
    )
    body += text(
        44,
        814,
        "All workloads measured on WSL2 + RTX 5060 Ti 16 GB (sm_120) + CUDA 12.8; Stage 3 verified 100% bit-exact across 43 layers.",
        12,
        C["muted"],
    )
    return svg(
        "sm_120 steady per-token optimization chain",
        "Steady per-token latency from the 12.873s baseline through Stage 3 VRAM L1 expert cache and cross-layer prefetch (0.289-0.360s/tok), plotted from zero.",
        body,
        height,
    )


def residency_figure():
    height = 676
    by_arm = {row["arm"]: row for row in ROWS}
    stream_s = statistics.mean(steady_of(by_arm["C"]))

    body = text(
        44,
        38,
        "16 GB VRAM Budget & Multi-Turn Serve Gains (RTX 5060 Ti sm_120)",
        22,
        weight="bold",
    )
    body += text(
        44,
        62,
        "FlashVramBudget turns ~8 GiB of previously idle VRAM into an automatic L1 routed-expert cache (peak 14.8-15.1 / 15.93 GiB, 0 OOM).",
        13,
        C["muted"],
    )

    # Panel 1: 16 GB VRAM budget comparison (0..16 GiB)
    body += text(
        44,
        96,
        "1. Peak VRAM Partitioning Across Configurations (0-16 GiB)",
        14,
        C["ink"],
        weight="bold",
    )
    x0, x1, max_gib = 236.0, 696.0, 16.0
    scale_g = lambda g: x0 + (x1 - x0) * g / max_gib
    for tick in [4, 8, 12, 16]:
        gx = scale_g(tick)
        body += line(gx, 110, gx, 266, C["grid"], 1)
    # 15.93 GiB device ceiling
    lim_x = scale_g(VRAM_BUDGET["gpu_total_gib"])
    body += line(lim_x, 108, lim_x, 268, C["vermillion"], 1.5, dash="4,3")
    body += text(lim_x, 104, "15.93 GiB VRAM", 11, C["vermillion"], "end", "bold")

    # Row 1: C residency off
    y1 = 118
    c_gib = PEAK["C"] / (1024**3)
    body += text(x0 - 14, y1 + 19, "C  residency off", 13, C["ink"], "end")
    body += rect(x0, y1, scale_g(c_gib) - x0, 28, C["orange"], C["orange"], rx=2)
    body += text(
        x1 + 12,
        y1 + 19,
        f"{c_gib:.2f} GiB  |  {stream_s:.3f} s/tok (1-tok)",
        12,
        C["ink"],
    )

    # Row 2: E fixed + 6-stream
    y2 = 166
    e_gib = PEAK["E"] / (1024**3)
    body += text(x0 - 14, y2 + 19, "E  fixed + 6-stream", 13, C["ink"], "end")
    body += rect(x0, y2, scale_g(e_gib) - x0, 28, C["sky"], C["sky"], rx=2)
    body += text(
        x1 + 12,
        y2 + 19,
        f"{e_gib:.2f} GiB  |  1.581 s/tok (32-tok)",
        12,
        C["ink"],
    )

    # Row 3: Stage 3 full 16 GB budget (stacked up to 14.95 GiB midpoint of 14.8-15.1 GiB)
    y3 = 214
    body += text(x0 - 14, y3 + 19, "Stage 3  16 GB default", 13, C["ink"], "end", "bold")
    segments = [
        (6.40, C["blue"], "Fixed 6.40"),
        (1.01, C["purple"], ""),
        (0.06, C["orange"], ""),
        (5.90, C["green"], "VRAM L1 5.5-5.9 GiB"),
        (1.58, C["slate"], ""),
    ]
    cur_x = x0
    for gib, color, inside in segments:
        seg_w = (x1 - x0) * gib / max_gib
        body += rect(cur_x, y3, max(seg_w, 2.5), 28, color, C["paper"], stroke_width=0.7)
        if inside:
            body += text(cur_x + seg_w / 2, y3 + 18, inside, 11, C["paper"], "middle", "bold")
        cur_x += seg_w
    body += text(
        x1 + 12,
        y3 + 19,
        "14.8-15.1 GiB  |  0.289-0.338 s/tok",
        12,
        C["green"],
        weight="bold",
    )

    body += axis(x0, x1, 270, max_gib, [0, 4, 8, 12, 16], "peak VRAM usage on RTX 5060 Ti 16 GB, GiB")

    # Stacked bar legend
    legend_items = [
        (44, C["blue"], "Fixed 43L (6.40 GiB)"),
        (206, C["purple"], "BF16 Head (1.01 GiB)"),
        (372, C["orange"], "GPU KV (59 MiB @ 8K / 220 MiB @ 32K)"),
        (638, C["green"], "VRAM L1 (440-476 slots)"),
        (806, C["slate"], "CUDA ctx/scratch"),
    ]
    for lx, col, lab in legend_items:
        body += rect(lx, 326, 11, 11, col, rx=2)
        body += text(lx + 15, 336, lab, 11, C["muted"])

    body += line(44, 354, W - 44, 354, C["grid"], 1.5)

    # Panel 2: Live 3-turn HTTP SSE Serve impact
    body += text(
        44,
        384,
        "2. Live 3-Turn Chinese HTTP SSE Serve (>128 & >256 Context, Same-Binary OFF vs ON)",
        14,
        C["ink"],
        weight="bold",
    )
    body += rect(44, 396, 11, 11, C["sky"], rx=2)
    body += text(60, 406, "Stage 3 OFF", 11, C["muted"])
    body += rect(154, 396, 11, 11, C["green"], rx=2)
    body += text(170, 406, "Stage 3 ON (VRAM L1 + Prefetch + Prefix KV Reuse)", 11, C["ink"], weight="bold")

    # Left sub-panel: Latency in seconds (0..200 s)
    lx0, lx1, max_s = 178.0, 458.0, 200.0
    scale_s = lambda v: lx0 + (lx1 - lx0) * v / max_s
    body += text(lx0, 430, "TTFT & 3-turn total wall (seconds)", 12, C["ink"], weight="bold")
    for tick in [50, 100, 150, 200]:
        gx = scale_s(tick)
        body += line(gx, 438, gx, 588, C["grid"], 1)

    lat_rows = [
        ("Turn 2 TTFT (203t)", STAGE3_SERVE["turn2_ttft_off_s"], STAGE3_SERVE["turn2_ttft_on_s"], "-61.2%"),
        ("Turn 3 TTFT (311t)", STAGE3_SERVE["turn3_ttft_off_s"], STAGE3_SERVE["turn3_ttft_on_s"], "-72.2%"),
        ("3-Turn Total", STAGE3_SERVE["total_wall_off_s"], STAGE3_SERVE["total_wall_on_s"], "2.13x"),
    ]
    for i, (lab, v_off, v_on, badge) in enumerate(lat_rows):
        ry = 444 + i * 48
        body += text(lx0 - 10, ry + 20, lab, 12, C["ink"], "end")
        w_off = scale_s(v_off) - lx0
        w_on = scale_s(v_on) - lx0
        body += rect(lx0, ry, w_off, 14, C["sky"], rx=2)
        body += text(lx0 + w_off + 6, ry + 11, f"{v_off:.2f}s", 11, C["muted"])
        body += rect(lx0, ry + 17, w_on, 15, C["green"], rx=2)
        body += text(lx0 + w_on + 6, ry + 29, f"{v_on:.2f}s ({badge})", 11, C["green"], weight="bold")
    body += axis(lx0, lx1, 592, max_s, [0, 50, 100, 150, 200], "seconds")

    # Right sub-panel: Routed Disk Read (0..420 GB) + Serve Summary Card
    rx0, rx1, max_gb = 636.0, 886.0, 420.0
    scale_gb = lambda v: rx0 + (rx1 - rx0) * v / max_gb
    body += text(rx0, 430, "3-turn routed expert disk reads (GB)", 12, C["ink"], weight="bold")
    for tick in [100, 200, 300, 400]:
        gx = scale_gb(tick)
        body += line(gx, 438, gx, 496, C["grid"], 1)

    ry = 448
    body += text(rx0 - 10, ry + 20, "Routed I/O", 12, C["ink"], "end")
    w_off_gb = scale_gb(STAGE3_SERVE["routed_read_off_gb"]) - rx0
    w_on_gb = scale_gb(STAGE3_SERVE["routed_read_on_gb"]) - rx0
    body += rect(rx0, ry, w_off_gb, 15, C["sky"], rx=2)
    body += text(rx0 + w_off_gb + 6, ry + 12, "388.1 GB", 11, C["muted"])
    body += rect(rx0, ry + 18, w_on_gb, 16, C["green"], rx=2)
    body += text(rx0 + w_on_gb + 6, ry + 31, "82.4 GB (-78.8%)", 11, C["green"], weight="bold")
    body += axis(rx0, rx1, 498, max_gb, [0, 100, 200, 300, 400], "GB read from NVMe")

    # Compact summary card for ITL & Exact Prefix Hit
    body += rect(532, 550, 392, 86, C["tint"], C["grid"], stroke_width=1, rx=6)
    body += text(546, 571, "Live SSE Steady ITL:", 12, C["muted"], weight="bold")
    body += text(688, 571, "360-380 ms/tok (2.63-2.78 tok/s)", 12, C["green"], weight="bold")
    body += text(546, 593, "Exact Prefix Hit (82/82):", 12, C["muted"], weight="bold")
    body += text(706, 593, "11.99 ms TTFT", 12, C["green"], weight="bold")
    body += text(546, 615, "VRAM L1 Hit / Parity:", 12, C["muted"], weight="bold")
    body += text(688, 615, "77.3-77.5%  |  3/3 turns exact", 12, C["ink"])

    body += text(
        44,
        660,
        "Cross-layer prefetch uses a 76.5 MiB isolated pinned host ring (0 B VRAM); PrefixKvCache defaults to 512 MiB host RAM.",
        12,
        C["muted"],
    )
    return svg(
        "sm_120 16 GB VRAM budget and live serve gains",
        "Peak VRAM partitioning across C, E, and Stage 3 16 GB default, plus live 3-turn Chinese HTTP SSE TTFT, total latency, and NVMe disk-read reductions.",
        body,
        height,
    )


def outputs():
    by_arm = {row["arm"]: row for row in ROWS}
    means = {row["arm"]: statistics.mean(steady_of(row)) for row in ROWS}
    pair = [c / d for c, d in zip(steady_of(by_arm["C"]), steady_of(by_arm["D"]))]
    pair_e2e = [c / d for c, d in zip(e2e_of(by_arm["C"]), e2e_of(by_arm["D"]))]
    fanout_pair = [a / b for a, b in zip(steady_of(by_arm["E-off"]), steady_of(by_arm["E"]))]
    fanout_pair_e2e = [a / b for a, b in zip(e2e_of(by_arm["E-off"]), e2e_of(by_arm["E"]))]

    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        csv_buffer,
        fieldnames=[
            "arm",
            "label",
            "commit",
            "arm_side",
            "batch_position",
            "steady_s_per_token",
            "request_e2e_s",
            "peak_device_bytes",
            "matched_ab",
            "source",
            "pinned_gate",
        ],
        lineterminator="\n",
    )
    writer.writeheader()
    for row in ROWS:
        for r in row["runs"]:
            key = "/srv/localmoe/targets/" + r["source"]
            writer.writerow(
                {
                    "arm": row["arm"],
                    "label": row["label"],
                    "commit": row["commit"],
                    "arm_side": r["order"],
                    "batch_position": (
                        BATCH_ORDER.index(r["source"]) + 1
                        if r["source"] in BATCH_ORDER
                        else FANOUT_BATCH.index(r["source"]) + 1
                        if r["source"] in FANOUT_BATCH
                        else ""
                    ),
                    "steady_s_per_token": f"{r['steady']:.3f}",
                    "request_e2e_s": f"{r['e2e']:.2f}",
                    "peak_device_bytes": PEAK[row["arm"]],
                    "matched_ab": "yes" if row["matched"] else "derived",
                    "source": key,
                    "pinned_gate": GATE,
                }
            )

    return {
        "25-sm120-steady-chain.svg": chain_figure(),
        "26-sm120-residency-tradeoff.svg": residency_figure(),
        "sm120-steady-ab.csv": csv_buffer.getvalue(),
        "sm120-figure-data.json": json.dumps(
            {
                "schema": "localmoe-sm120-readme-figures-v2",
                "machine": "WSL2, RTX 5060 Ti 16 GB (15.93 GiB VRAM, 15 GiB Host RAM), sm_120, CUDA 12.8",
                "workload": "Historical rows A-E: 8-token greedy, token ID 0; Stage 3: same-binary (SHA-256 963e7a32...c1ec6) CLI & Live HTTP SSE",
                "steady_s_per_token": means,
                "derived_chain_A_to_D": means["A"] / means["D"],
                "derived_chain_A_to_E": means["A"] / means["E"],
                "derived_chain_A_to_stage3_1tok_pos1_7": means["A"] / STAGE3_1TOK_COLD["on_pos1_7_s"],
                "matched_residency_ab": {
                    "paired_steady_ratio": pair,
                    "median_paired_steady_ratio": statistics.median(pair),
                    "paired_e2e_ratio": pair_e2e,
                    "median_paired_e2e_ratio": statistics.median(pair_e2e),
                    "batch_order": BATCH_ORDER,
                },
                "matched_fanout_ab": {
                    "paired_steady_ratio": fanout_pair,
                    "median_paired_steady_ratio": statistics.median(fanout_pair),
                    "paired_e2e_ratio": fanout_pair_e2e,
                    "median_paired_e2e_ratio": statistics.median(fanout_pair_e2e),
                    "batch_order": FANOUT_BATCH,
                },
                "residency_cost": {
                    "peak_before_bytes": PEAK["C"],
                    "peak_after_bytes": PEAK["D"],
                    "peak_delta_bytes": PEAK["D"] - PEAK["C"],
                    "steady_saved_per_token": means["C"] - means["D"],
                },
                "fanout_cost": {
                    "peak_before_bytes": PEAK["E-off"],
                    "peak_after_bytes": PEAK["E"],
                    "peak_delta_bytes": PEAK["E"] - PEAK["E-off"],
                    "steady_saved_per_token": means["E-off"] - means["E"],
                },
                "stage3_binary_sha256": STAGE3_BINARY_SHA,
                "stage3_1tok_cold": STAGE3_1TOK_COLD,
                "stage3_cli": STAGE3_CLI,
                "stage3_serve": STAGE3_SERVE,
                "vram_budget": VRAM_BUDGET,
                "rows": [
                    {
                        "arm": r["arm"],
                        "label": r["label"],
                        "commit": r["commit"],
                        "steady_s_per_token": steady_of(r),
                        "request_e2e_s": e2e_of(r),
                        "peak_device_bytes": PEAK[r["arm"]],
                        "matched_ab": r["matched"],
                        "sources": ["/srv/localmoe/targets/" + x["source"] for x in r["runs"]],
                    }
                    for r in ROWS
                ],
                "pinned_gate": GATE,
                "result_files": [
                    "/srv/localmoe/targets/" + s
                    for s in [
                        "baseline-nonresident-8step.jsonl",
                        "deliver-merge-0918/8step-tele.jsonl",
                        "deliver-merge-0918/ab-all1.jsonl",
                        "deliver-merge-0918/ab-all2.jsonl",
                    ]
                    + BATCH_ORDER
                    + FANOUT_BATCH
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    generated = outputs()
    for name, content in generated.items():
        if name.endswith(".svg"):
            assert ET.fromstring(content).tag == "{http://www.w3.org/2000/svg}svg"
    if args.check:
        for name, content in generated.items():
            assert (OUT / name).read_text(encoding="utf-8") == content, name
        return
    for name, content in generated.items():
        (OUT / name).write_text(content, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
