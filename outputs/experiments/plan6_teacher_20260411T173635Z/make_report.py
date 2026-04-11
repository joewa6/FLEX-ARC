import json, sys
from pathlib import Path
from collections import defaultdict, Counter

run_dir      = Path(sys.argv[1])
harvest_path = Path(sys.argv[2])
baseline_run = Path(sys.argv[3])
teacher_run  = Path(sys.argv[4])
timestamp    = sys.argv[5]

def load_metrics(p):
    f = p / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else {}

def family_exact_recall(run_path):
    f = run_path / "search_summary.jsonl"
    if not f.exists():
        return {}
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    fam_exact = defaultdict(int)
    fam_total = defaultdict(int)
    for r in rows:
        fam = r.get("expected_family") or r.get("template_family") or "unknown"
        fam_total[fam] += 1
        if float(r.get("exact_train_consistency", 0)) >= 1.0:
            fam_exact[fam] += 1
    return {f: {"exact": fam_exact[f], "total": fam_total[f],
                "recall": round(fam_exact[f] / max(1, fam_total[f]), 4)}
            for f in sorted(fam_total)}

harvest_rows = []
if harvest_path.exists():
    harvest_rows = [json.loads(l) for l in harvest_path.read_text().splitlines() if l.strip()]

bm = load_metrics(baseline_run)
tm = load_metrics(teacher_run)
key_metrics = ["exact_task_solve_rate", "exact_train_pair_consistency_rate", "final_test_accuracy"]

report = {
    "timestamp": timestamp,
    "harvest_total_rows": len(harvest_rows),
    "harvest_exact_rows": sum(1 for r in harvest_rows if r.get("survived_exact")),
    "harvest_near_rows": sum(1 for r in harvest_rows if r.get("survived_near")),
    "harvest_teacher_exact_by_source": dict(Counter(
        r.get("teacher_source", "shell") for r in harvest_rows if r.get("survived_exact")
    ).most_common()),
    "harvest_exact_by_family": dict(Counter(
        r.get("template_family", "?") for r in harvest_rows if r.get("survived_exact")
    ).most_common()),
    "baseline": {k: bm.get(k) for k in key_metrics},
    "teacher":  {k: tm.get(k) for k in key_metrics},
    "delta":    {k: round((tm.get(k, 0) or 0) - (bm.get(k, 0) or 0), 4) for k in key_metrics},
    "baseline_family_recall": family_exact_recall(baseline_run),
    "teacher_family_recall":  family_exact_recall(teacher_run),
}

out = run_dir / "report.json"
out.write_text(json.dumps(report, indent=2))

W = 55
print()
print("=" * 70)
print("  PLAN6_TEACHER EXPERIMENT — RESULTS")
print("=" * 70)
print(f"  Harvest: {report['harvest_total_rows']} rows | "
      f"exact={report['harvest_exact_rows']} "
      f"({100*report['harvest_exact_rows']/max(1,report['harvest_total_rows']):.1f}%) | "
      f"near={report['harvest_near_rows']}")
print(f"  Exact by source:  {report['harvest_teacher_exact_by_source']}")
print(f"  Exact by family:  {report['harvest_exact_by_family']}")
print()
print("  Metric comparison (baseline → teacher | delta):")
for k in key_metrics:
    b = report["baseline"].get(k)
    t = report["teacher"].get(k)
    d = report["delta"].get(k, 0)
    if b is not None and t is not None:
        arrow = "↑" if d > 0.001 else "↓" if d < -0.001 else "~"
        print(f"    {k:{W}s}: {b:.4f} → {t:.4f}  {arrow}{abs(d):.4f}")
print()
print("  Family exact-hypothesis recall (baseline → teacher):")
all_fams = sorted(set(report["baseline_family_recall"]) | set(report["teacher_family_recall"]))
for fam in all_fams:
    b_r = report["baseline_family_recall"].get(fam, {}).get("recall", 0.0)
    t_r = report["teacher_family_recall"].get(fam, {}).get("recall", 0.0)
    d_r = t_r - b_r
    arrow = "↑" if d_r > 0.01 else "↓" if d_r < -0.01 else "~"
    b_c = report["baseline_family_recall"].get(fam, {}).get("exact", 0)
    t_c = report["teacher_family_recall"].get(fam, {}).get("exact", 0)
    print(f"    {fam:35s}: {b_r:.3f}({b_c:3d}) → {t_r:.3f}({t_c:3d})  {arrow}{abs(d_r):.3f}")
print()
print(f"  Report: {out}")
print("=" * 70)
