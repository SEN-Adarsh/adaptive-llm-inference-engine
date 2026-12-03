"""Development-only policy fitting and deterministic runtime selection."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def bucket(active, queued, acceptance, ablation="none"):
    load = 0 if ablation == "load" else int(active + queued >= 4)
    rate = 0 if ablation == "acceptance" else int(acceptance >= 0.5)
    return f"{load}/{rate}"


def fit(paths, ablation):
    totals = defaultdict(lambda: [0, 0.])
    traces = []
    switch_costs = []
    for path in paths:
        manifest = path.parent/"manifest.json"
        origin = json.loads(manifest.read_text())["origin"] if manifest.exists() else 0.
        observations = []
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("time", 0.) < origin:
                continue
            if row["kind"] not in ("decode", "catchup") or "k" not in row:
                continue
            active = row.get("decision_batch", row["batch"])
            key = bucket(active, row["queued"], row["acceptance"], ablation)
            pair = totals[key, row["k"]]
            pair[0] += row.get("committed", 0)
            pair[1] += row["ms"]
            if row["kind"] == "decode":
                observations.append((row, active, key))
                if row["k"] and row["catchup_ms"] > 0:
                    switch_costs.append(row["catchup_ms"])
        traces.append(observations)
    table = {}
    for (key, k), (tokens, ms) in totals.items():
        if tokens:
            table.setdefault(key, {})[str(k)] = tokens / ms
    if not table:
        raise ValueError("no development decode observations")
    # Replay observed development states, scoring equal useful work per state.
    # This is a cost estimate. The subsequent held-out replay measures goodput.
    from statistics import median
    switch_ms = median(switch_costs) if switch_costs else 0.
    candidates = []
    for dwell in (1, 3, 6):
        for wait_ms in (25, 50, 100):
            config = dict(table=table, ablation=ablation, dwell=dwell, wait_ms=wait_ms)
            cost = 0.
            for observations in traces:
                policy = Controller(config)
                for row, active, key in observations:
                    previous = policy.current
                    k = policy.choose(row["feasible"], active, row["queued"], row["acceptance"], row["wait_ms"])
                    score = table.get(key, {}).get(str(k))
                    if score:
                        cost += active / score
                    else:
                        cost += row["ms"]
                    if k and k != previous:
                        cost += switch_ms
            candidates.append((cost, config))
    return min(candidates, key=lambda item: item[0])[1]


class Controller:
    def __init__(self, config):
        self.config = config
        self.current = 0
        self.age = config["dwell"]

    def choose(self, feasible, active, queued, acceptance, wait_ms):
        if wait_ms >= self.config["wait_ms"] and self.config["ablation"] != "load":
            feasible = [0]
        key = bucket(active, queued, acceptance, self.config["ablation"])
        scores = self.config["table"].get(key, {})
        choices = [k for k in feasible if str(k) in scores]
        best = max(choices, key=lambda k: scores[str(k)]) if choices else 0
        if choices and self.current in choices and self.age < self.config["dwell"]:
            best = self.current
        self.age = self.age + 1 if best == self.current else 1
        self.current = best
        return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ablation", choices=["none", "load", "acceptance"], default="none")
    args = parser.parse_args()
    args.out.write_text(json.dumps(fit(args.logs, args.ablation), indent=2))
