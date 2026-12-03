"""Statistics over the finished cases of a study: image-quality means, macro AUROC per arm, paired patient bootstrap,
non-inferiority test against the reference arm.

    H0: AUROC_arm <= AUROC_reference - margin.   z = (AUROC_arm - AUROC_reference + margin) / SE_bootstrap,  p = 1 - Phi(z), one-sided.
    Margins: `relative_margin` x AUROC_reference and `absolute_margin`.
Macro AUROC = mean over findings with at least one positive and one negative case.
"""
import os, json, math, glob
import numpy as np


def _auc(y, p):
    from scipy.stats import rankdata
    r = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def aggregate(out_dir, bootstrap=5000, relative_margin=0.01, absolute_margin=0.01, seed=1, log=print):
    import pandas as pd
    files = sorted(glob.glob(os.path.join(out_dir, "*", "metrics.json"))); R = [json.load(open(f)) for f in files]
    if not R: raise SystemExit(f"no finished cases in {out_dir}")
    S = os.path.join(out_dir, "summary"); os.makedirs(S, exist_ok=True); arms = list(R[0]["arms"]); rows = []
    for r in R:
        for a, m in r["arms"].items():
            row = dict(case=r["case"], arm=a, **{k: v for k, v in m.items() if not isinstance(v, dict)})
            row.update({f"P({k})": v for k, v in (m.get("probability") or {}).items()}); rows.append(row)
    T = pd.DataFrame(rows); T.to_csv(f"{S}/per_case.csv", index=False); summary = dict(n_cases=len(R), arms=arms)
    iq = [c for c in ("rmse_hu", "psnr_db", "ssim", "lpips") if c in T.columns]
    if iq:
        g = T[T.arm != "reference"].groupby("arm", sort=False)[iq]; q = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")); q.to_csv(f"{S}/image_quality.csv"); summary["image_quality"] = json.loads(q.to_json(orient="index"))
        log(q.round(3).to_string())
    if "probability" in R[0]["arms"]["reference"]:
        finds = list(R[0]["arms"]["reference"]["probability"]); Y = np.array([[r["labels"][f] for f in finds] for r in R]); n = len(R)
        P = {a: np.array([[r["arms"][a]["probability"][f] for f in finds] for r in R]) for a in arms}
        def macro(idx):
            ok = [j for j in range(len(finds)) if 0 < Y[idx, j].sum() < len(idx)]
            return np.array([np.mean([_auc(Y[idx, j], P[a][idx, j]) for j in ok]) for a in arms]) if ok else np.full(len(arms), np.nan)
        est = macro(np.arange(n)); rng = np.random.default_rng(seed); bs = np.stack([macro(rng.integers(0, n, n)) for _ in range(bootstrap)]); bs = bs[~np.isnan(bs).any(1)]
        Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2))); rows = [dict(arm=arms[0], macro_auroc=est[0])]
        for i, a in enumerate(arms[1:], 1):
            bd = bs[:, i] - bs[:, 0]; lo, hi = np.percentile(bd, [2.5, 97.5]); r = dict(arm=a, macro_auroc=est[i], change=est[i] - est[0], ci_low=lo, ci_high=hi, se=bd.std(ddof=1))
            for tag, Tm, bT in (("relative", est[i] - (1 - relative_margin) * est[0], bs[:, i] - (1 - relative_margin) * bs[:, 0]), ("absolute", est[i] - est[0] + absolute_margin, bd + absolute_margin)):
                z = Tm / bT.std(ddof=1); r[f"z_{tag}"] = z; r[f"p_{tag}"] = 1 - Phi(z)
            rows.append(r)
        D = pd.DataFrame(rows); D.to_csv(f"{S}/diagnostic_accuracy.csv", index=False); log(D.round(4).to_string(index=False))
        pf = pd.DataFrame({a: [_auc(Y[:, j], P[a][:, j]) if 0 < Y[:, j].sum() < n else np.nan for j in range(len(finds))] for a in arms}, index=finds); pf.insert(0, "n_positive", Y.sum(0)); pf.to_csv(f"{S}/auroc_per_finding.csv")
        summary["diagnostic_accuracy"] = json.loads(D.to_json(orient="records")); summary["margins"] = dict(relative=relative_margin, absolute=absolute_margin, bootstrap=int(len(bs)))
    json.dump(summary, open(f"{S}/summary.json", "w"), indent=1); log(f"{len(R)} cases -> {S}"); return summary
