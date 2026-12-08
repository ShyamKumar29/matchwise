"""Offline evals: hand-label (user, job) pairs, then score each retrieval variant.

Labels: 2 = great match, 1 = okay, 0 = bad. Jobs are keyed by source:company:ext_id, so labels survive a DB rebuild.
"""

import json
import math
from pathlib import Path

from .match import candidates

LABELS_FILE = Path("evals/labels.jsonl")
MODES = ("fts", "dense", "hybrid")


def job_key(job: dict) -> str:
    return f"{job['source']}:{job['company']}:{job['ext_id']}"


def load_labels(path: Path = LABELS_FILE) -> dict[int, dict[str, int]]:
    out: dict[int, dict[str, int]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out.setdefault(int(row["telegram_id"]), {})[row["job_key"]] = int(row["label"])
    return out


def ndcg(ranked: list[int], all_labels: list[int], k: int = 10) -> float:
    dcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(ranked[:k]))
    ideal = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(sorted(all_labels, reverse=True)[:k]))
    return dcg / ideal if ideal else 0.0


def precision(ranked: list[int], k: int = 5) -> float:
    return sum(r >= 1 for r in ranked[:k]) / k


def label(conn, telegram_id: int, n: int = 20, path: Path = LABELS_FILE) -> None:
    user = conn.execute("select * from users where telegram_id = %s", (telegram_id,)).fetchone()
    if not user or not user["profile"]:
        raise SystemExit("That user has no resume yet. Onboard them in the bot first.")
    done = load_labels(path).get(telegram_id, {})
    pool = {}
    for mode in MODES:  # label the union of every variant's top n, so no variant is favoured
        for job in candidates(conn, user, mode, exclude_sent=False)[:n]:
            pool.setdefault(job_key(job), job)
    todo = [j for k, j in pool.items() if k not in done]
    print(f"{user['profile'].get('headline', '')}\nPrefs: {json.dumps(user['prefs'])}\n{len(todo)} jobs to label. 2=great 1=okay 0=bad s=skip q=quit\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        for i, job in enumerate(todo, 1):
            f = job["fields"] or {}
            print(f"[{i}/{len(todo)}] {job['title']} · {job['company_name']} · {job['location']}")
            print(f"   {f.get('summary', '')}\n   needs: {', '.join(f.get('skills_required', [])[:10])}")
            while (answer := input("   label> ").strip().lower()) not in ("0", "1", "2", "s", "q"):
                pass
            if answer == "q":
                break
            if answer != "s":
                out.write(json.dumps({"telegram_id": telegram_id, "job_key": job_key(job), "label": int(answer)}) + "\n")
                out.flush()


def evaluate(conn, path: Path = LABELS_FILE) -> dict[str, dict[str, float]]:
    labels = load_labels(path)
    if not labels:
        raise SystemExit(f"No labels in {path}. Run `uv run matchwise label --user <telegram_id>` first.")
    totals = {m: {"ndcg@10": 0.0, "p@5": 0.0, "labeled@10": 0.0} for m in MODES}
    users = 0
    for telegram_id, user_labels in labels.items():
        user = conn.execute("select * from users where telegram_id = %s", (telegram_id,)).fetchone()
        if not user or not user["profile"]:
            continue
        users += 1
        for mode in MODES:
            keys = [job_key(j) for j in candidates(conn, user, mode, exclude_sent=False)]
            ranked = [user_labels.get(k, 0) for k in keys]  # unlabeled counts as 0
            totals[mode]["ndcg@10"] += ndcg(ranked, list(user_labels.values()))
            totals[mode]["p@5"] += precision(ranked)
            totals[mode]["labeled@10"] += sum(k in user_labels for k in keys[:10]) / 10
    if not users:
        raise SystemExit("None of the labeled users are in this database.")
    result = {m: {k: round(v / users, 3) for k, v in t.items()} for m, t in totals.items()}
    print(f"users evaluated: {users}\n{'variant':<8} {'nDCG@10':>8} {'P@5':>6} {'labeled@10':>11}")
    for m, r in result.items():
        print(f"{m:<8} {r['ndcg@10']:>8} {r['p@5']:>6} {r['labeled@10']:>11}")
    print("labeled@10 = share of the top 10 you have labels for; below ~0.8, label more before trusting the numbers.")
    return result
