"""Regenerate benchmark figures and Markdown from raw replay observations."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def timeline(folder):
    manifest = json.loads((folder/"manifest.json").read_text())
    origin = manifest["origin"]
    events = [r for r in lines(folder/"scheduler.jsonl") if r["kind"] == "decode" and r["time"] >= origin]
    rows = lines(folder/"requests.jsonl")
    fig, axes = plt.subplots(3, 1, figsize=(9,6), sharex=True, layout="constrained")
    times = [r["time"]-origin for r in events]
    axes[0].step(times,[r["queued"] for r in events],where="post",color="#317365")
    axes[1].step(times,[r["k"] for r in events],where="post",color="#7252a1")
    for kind in sorted({r["kind"] for r in rows}):
        sample = [r for r in rows if r["kind"] == kind and r["deliveries"]]
        axes[2].scatter([r["dispatch"] for r in sample],
                        [1000*(r["deliveries"][0]["at"]-r["dispatch"]) for r in sample],label=kind,s=22)
    for ax, label in zip(axes, ["Waiting requests","Draft length K","First token (ms)"]):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    axes[0].set_title("Queue, controller decisions and client latency")
    axes[1].set_yticks([0,1,2,4])
    axes[2].set_xlabel("Seconds from replay start")
    axes[2].legend()
    fig.savefig(folder/"timeline.png",dpi=150)
    plt.close(fig)
    return Counter(r["k"] for r in events)


def report(root):
    results = json.loads((root/"results.json").read_text())
    frozen = json.loads((root/"frozen.json").read_text())
    groups = defaultdict(list)
    for r in results:
        groups[r["rate"],r["variant"]].append(r)
    rates = sorted({rate for rate, _ in groups})
    variants = list(dict.fromkeys(r["variant"] for r in results))
    fig, ax = plt.subplots(figsize=(9,5),layout="constrained")
    table = ["| Offered base rate | Policy | Goodput mean | Min–max | Met / arrivals |",
             "|---:|---|---:|---:|---:|"]
    for variant in variants:
        avg, low, high = [], [], []
        for rate in rates:
            pair = groups[rate,variant]
            values = [r["goodput"] for r in pair]
            if not values:
                raise ValueError(f"missing {variant} at {rate}")
            avg.append(mean(values))
            low.append(mean(values)-min(values))
            high.append(max(values)-mean(values))
            met = sum(r["met"] for r in pair)
            arrivals = sum(r["arrivals"] for r in pair)
            table.append(f"| {rate:g} | {variant} | {avg[-1]:.2f} | {min(values):.2f}–{max(values):.2f} | {met}/{arrivals} |")
        ax.errorbar(rates, avg, yerr=[low,high],marker="o",capsize=2,label=variant)
    ax.set_xlabel("Trace generator base rate (requests/s)")
    ax.set_ylabel("Requests meeting both deadlines / s")
    ax.legend(ncol=3,fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(root/"goodput.png",dpi=150)
    plt.close(fig)
    sample = next(r for r in results if r["variant"]=="adaptive-none" and r["rate"]==max(rates))
    choices = timeline(root/sample["folder"])
    latencies = defaultdict(list)
    for r in results:
        if r["variant"] in ("adaptive-none","target",f"k{frozen['best_fixed']}"):
            for request in lines(root/r["folder"]/"requests.jsonl"):
                if request["status"]=="complete":
                    latencies[r["variant"],request["kind"]].append(1000*(request["end"]-request["dispatch"]))
    fig, ax = plt.subplots(figsize=(10,5),layout="constrained")
    ax.boxplot(latencies.values(),tick_labels=["\n".join(k) for k in latencies],showfliers=False)
    ax.set_ylabel("Completed request latency (ms)")
    fig.savefig(root/"class-latency.png",dpi=150)
    plt.close(fig)
    config = frozen["config"]
    title = "Real-model GPU study" if config["real"] else "Seeded tiny Qwen2 CPU study"
    observations = [e for r in results if r["variant"]=="k4" for e in lines(root/r["folder"]/"scheduler.jsonl")
                    if e["kind"]=="decode"]
    proposed = sum(r["proposed"] for r in observations)
    accepted = sum(r["accepted"] for r in observations)
    acceptance = accepted/proposed if proposed else 0.
    body = [f"# {title}", "", f"First-token deadline {config['ttft']} s. Maximum delivery gap {config['gap']} s.",
            f"Development-selected fixed K was {frozen['best_fixed']}. Held-out seeds were {config['seeds']}.",
            f"Fixed K=4 accepted {accepted:,} of {proposed:,} proposed tokens ({acceptance:.2%}), including warm-up.",
            "", *table, "", "![Goodput across offered loads](goodput.png)", "",
            "![Per-class completed request latency](class-latency.png)", "",
            f"Observed adaptive decode ticks by K in {sample['folder']}: {dict(choices)}.", "",
            f"![Synchronized trace]({sample['folder']}/timeline.png)", "",
            "Each run directory retains its manifest, arrival trace, request records and summary."]
    (root/"report.md").write_text("\n".join(body)+"\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--timeline", action="store_true")
    args = p.parse_args()
    if args.timeline:
        timeline(args.folder)
    else:
        report(args.folder)
