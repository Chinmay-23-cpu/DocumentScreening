"""Threshold experiments on per-image scores. Positive = tampered, flag below cutoff."""

import json
from collections import defaultdict
from datetime import UTC, datetime
from hashlib import sha256

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from .ssim_analysis import ALGORITHM, CALIBRATION
from .ssim_calibration import profile, table, write_json
from .ssim_preprocessing import LAYOUTS, VERSION

TARGET = 0.05
MIN_GROUPS = int(np.ceil(np.log(0.05) / np.log(1 - TARGET)))


def aggregate(rows, holdout=None):
    """Drop the outer test identity from BOTH sides before recomputing training scores."""
    by_id = defaultdict(list)
    for r in rows:
        if r["group"] == holdout or r["reference_group"] == holdout:
            continue
        if r["mode"] == "generic" and r["group"] == r["reference_group"]:
            raise ValueError("Self reference in generic fold")
        by_id[r["id"]].append(r)
    return [
        {
            "id": k,
            "group": v[0]["group"],
            "label": v[0]["label"],
            "kind": v[0]["kind"],
            "mode": v[0]["mode"],
            "comparisons": len(v),
            "score": float(np.median([float(r["masked"]) for r in v])),
            "area": float(np.median([float(r["eligible_fraction"]) for r in v])),
        }
        for k, v in by_id.items()
    ]


def describe(rows, label):
    subset = [r for r in rows if r["label"] == label]
    data = np.array([r["score"] for r in subset])
    stats = {"n": len(data), "sources": len({r["group"] for r in subset})}
    if len(data):
        q = np.percentile(data, [0, 5, 25, 50, 75, 95, 100]).tolist()
        stats.update(
            mean=float(data.mean()),
            std=float(data.std()),
            iqr=q[4] - q[2],
            **dict(zip(("min", "p05", "p25", "median", "p75", "p95", "max"), q)),
        )
    return stats


def arrays(rows):
    return np.array([r["label"] == "tampered" for r in rows], dtype=bool), np.array(
        [r["score"] for r in rows]
    )


def candidates(rows):
    y, s = arrays(rows)
    out = {"p05": None, "youden": None, "far05": None}
    if (~y).sum() >= 2:
        out["p05"] = float(np.percentile(s[~y], 5))
    if not y.any() or y.all():
        return out
    fpr, tpr, t = roc_curve(y, -s, drop_intermediate=False)
    # ROC uses >= on -SSIM. Convert to a strict < on SSIM, including ties.
    idx = int(np.argmax(tpr - fpr))
    out["youden"] = float(np.nextafter(-t[idx], np.inf)) if idx else float(s.min())
    if describe(rows, "tampered")["sources"] >= MIN_GROUPS:
        # Worst variant per source. Zero source passes required for the 95% bound at n=59.
        out["far05"] = float(np.nextafter(s[y].max(), np.inf))
    return out


def metrics(y, flag):
    tn, fp, fn, tp = [
        int(x.sum()) for x in (~y & ~flag, ~y & flag, y & ~flag, y & flag)
    ]
    if not (tn + fp and tp + fn):
        return {}
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return {
        "confusion": [[tn, fp], [fn, tp]],
        "far": fn / (tp + fn),
        "frr": fp / (tn + fp),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "recall": sensitivity,
        "precision": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "youden_j": sensitivity + specificity - 1,
    }


def bootstrap(rows, flag):
    """Exploratory percentile intervals conditional on fitted fold predictions."""
    groups = sorted({r["group"] for r in rows})
    if len(groups) < 4:
        return None
    y, s = arrays(rows)
    ids = [np.array([i for i, r in enumerate(rows) if r["group"] == g]) for g in groups]
    rng = np.random.default_rng(19)
    values = []
    # Cache tied ranks for repeated draws of the same small set of groups.
    cache = {}
    for _ in range(2000):
        key = tuple(sorted(rng.integers(len(groups), size=len(groups))))
        if key not in cache:
            i = np.concatenate([ids[j] for j in key])
            m = metrics(y[i], flag[i])
            cache[key] = (
                [
                    m["far"],
                    m["frr"],
                    m["balanced_accuracy"],
                    float(roc_auc_score(y[i], -s[i])),
                ]
                if m
                else None
            )
        if cache[key]:
            values.append(cache[key])
    if not values:
        return None
    return dict(
        zip(
            ("far", "frr", "balanced_accuracy", "auc"),
            np.percentile(values, [2.5, 97.5], axis=0).T.tolist(),
        )
    )


def evaluate(rows, obs):
    result = {
        "genuine": describe(obs, "genuine"),
        "tampered": describe(obs, "tampered"),
        "candidates": candidates(obs),
        "auc": None,
        "folds": [],
        "validation": {},
        "overlap": None,
    }
    y, s = arrays(obs)
    if not y.any() or y.all():
        return result
    fpr, tpr, _t = roc_curve(y, -s, drop_intermediate=False)
    p, r, _ = precision_recall_curve(y, -s)
    k = int(np.argmax(fpr + tpr >= 1))
    a, b = fpr[k - 1] + tpr[k - 1], fpr[k] + tpr[k]
    eer = fpr[k - 1] + (1 - a) / (b - a) * (fpr[k] - fpr[k - 1])
    lo = max(s[y].min(), s[~y].min())
    hi = min(s[y].max(), s[~y].max())
    result.update(
        auc=float(roc_auc_score(y, -s)),
        eer=float(eer),
        roc=[fpr.tolist(), tpr.tolist()],
        pr=[r.tolist(), p.tolist()],
        overlap={
            "interval": [float(lo), float(hi)] if hi >= lo else [],
            "fraction": float(((s >= lo) & (s <= hi)).mean()),
        },
    )
    groups = sorted({r["group"] for r in obs})
    if len(groups) < 3:
        return result
    cuts = {}
    for g in groups:
        train = aggregate(rows, g)
        cuts[g] = candidates(train)
        result["folds"].append(
            {
                "held_out": g,
                "train_sources": len({r["group"] for r in train}),
                "cuts": cuts[g],
            }
        )
    for method in result["candidates"]:
        if any(c[method] is None for c in cuts.values()):
            continue
        flagged = s < np.array([cuts[o["group"]][method] for o in obs])
        result["validation"][method] = dict(
            **metrics(y, flagged), ci95=bootstrap(obs, flagged)
        )
    return result


def summarize(out, inv, scores, index):
    summaries = []
    samples = []
    configs = []
    for kind in LAYOUTS:
        version = sha256(
            json.dumps([r["integrity"] for r in index if r["kind"] == kind]).encode()
        ).hexdigest()
        for mode in ("generic", "paired"):
            rows = [r for r in scores if r["kind"] == kind and r["mode"] == mode]
            obs = aggregate(rows)
            samples.extend(obs)
            stats = evaluate(rows, obs)
            config = dict(
                **profile(kind),
                mode=mode,
                calibration_date=datetime.now(UTC).date().isoformat(),
                calibration_version=CALIBRATION,
                algorithm_version=ALGORITHM,
                preprocessing_version=VERSION,
                reference_version=version,
                status="experimental" if stats["validation"] else "insufficient",
                selected_threshold=None,
                enabled=False,
                method="leave-one-source-out",
                positive_class="tampered",
                independent_sources=len({r["group"] for r in obs}),
                independent_by_label={
                    l: stats[l]["sources"] for l in ("genuine", "tampered")
                },
                candidates=stats["candidates"],
                held_out_metrics=stats["validation"],
                far=None,
                frr=None,
                far_target=TARGET,
                reason="No independent validation set. Insufficient sources for a 5% error bound.",
            )
            configs.append(config)
            summaries.append(
                dict(
                    **profile(kind),
                    mode=mode,
                    **stats,
                    area=float(np.mean([o["area"] for o in obs])) if obs else None,
                    excluded=[
                        r["id"]
                        for r in inv["samples"]
                        if r["kind"] == kind
                        and r["label"] != "reference"
                        and r["id"] not in {o["id"] for o in obs}
                    ],
                )
            )
    table(out / "sample_scores.csv", samples, ["id", "kind", "score"])
    write_json(out / "thresholds.json", configs)
    write_json(out / "calibration_summary.json", summaries)
    return summaries
