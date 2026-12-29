"""Figures, results/details.md and README numbers, all from results/results.json."""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results/results.json").read_text())
NAMES = dict(phoenix="Phoenix", athena="Athena")
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
MAX_ERR = 0.35        # vol points: about the half bid-ask of options over 2 years
START = "1.0"         # forward-start quotes: 1-year smile starting in 1 year
SETS = {"Forward skew": ["skew"], "Forward ATM vol": ["atm"], "Both": ["atm", "skew"]}
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": GRID, "text.color": INK,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 170})


def x_of(models, keys):
    return np.array([[m["fwd"][START][k] for k in keys] for m in models])


def fit(note, keys, limit=MAX_ERR):
    """Slopes on the headline date: gap to local vol against difference in forward quotes (no intercept)."""
    lv = R["models"][0]
    m = [z for z in R["models"][1:] if z["vanilla_error"] <= limit]
    y = np.array([z[note]["price"] - lv[note]["price"] for z in m])
    return np.linalg.lstsq(x_of(m, keys) - x_of([lv], keys), y, rcond=None)[0]


def out_of_sample(note, keys, limit=MAX_ERR):
    """Predicted and actual gap to local vol on the other dates, with the headline slopes."""
    b, pred, true = fit(note, keys, limit), [], []
    for d in sorted({m["day"] for m in R["other_days"]}):
        m = [z for z in R["other_days"] if z["day"] == d]
        lv = next(z for z in m if z["spec"] == "lv")
        m = [z for z in m if z["spec"] != "lv" and z["vanilla_error"] <= limit]
        pred += list((x_of(m, keys) - x_of([lv], keys)) @ b)
        true += [z[note]["price"] - lv[note]["price"] for z in m]
    p, t = np.array(pred), np.array(true)
    return p, t, 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum(), np.sqrt(((t - p) ** 2).mean())


def other_family(note):
    """Lognormal-variance models: gap predicted with the Heston-family slopes, and actual gap."""
    b, lv = fit(note, SETS["Both"]), R["models"][0]
    m = [z for z in R["other_family"] if z["vanilla_error"] <= MAX_ERR]
    return m, (x_of(m, SETS["Both"]) - x_of([lv], SETS["Both"])) @ b, np.array([z[note]["price"] - lv[note]["price"] for z in m])


def weekly():
    by = {}
    for m in R["weekly"]:
        by.setdefault(m["day"], {})[m["spec"]] = m
    s = {x["day"]: x for x in R["surfaces"] if "skipped" not in x}
    return [(d, s[d], v["lv"], v["fit"]) for d, v in sorted(by.items())]


def facts():
    W, F = weekly(), [m for m in R["models"] if m["vanilla_error"] <= MAX_ERR]
    lv = R["models"][0]
    seen = [w[1]["smile_1y"]["skew"] for w in W]
    same = [m for m in F if min(seen) <= m["fwd"][START]["skew"] <= max(seen)]
    out = dict(n_models=len(F), n_all=len(R["models"]), n_weeks=len(W), seen=(min(seen), max(seen)), n_same=len(same),
               lv_fwd=[w[2]["fwd"][START]["skew"] for w in W], half_spread=np.median([w[1]["half_spread_long"] for w in W]))
    for n in NAMES:
        p = [m[n]["price"] for m in F]
        out[n] = dict(range=(min(p), max(p)), same=[f([m[n]["price"] for m in same]) - lv[n]["price"] for f in (min, max)],
                      gap=[f(w[3][n]["price"] - w[2][n]["price"] for w in W) for f in (min, max)],
                      band=max(max(abs(b - 100) for b in w[1][n]["band"]) for w in W),
                      tilt=max(max(abs(b - 100) for b in w[1][n]["tilt"]) for w in W),
                      se=max(m[n]["se"] for m in F),
                      other=max(abs(w[1][n]["other_surface"] - 100) for w in W), coupon=100 * W[-1][1][n]["coupon"],
                      slopes=list(fit(n, SETS["Both"])), family_error=float(max(abs(other_family(n)[1] - other_family(n)[2]))))
    return out


def why():
    """Phoenix, average over the weekly dates: what each forward quote contributes, and what changes on the paths."""
    W, b = weekly(), fit("phoenix", SETS["Both"])
    parts = np.mean([(x_of([h], SETS["Both"]) - x_of([l], SETS["Both"]))[0] * b for _, _, l, h in W], axis=0)
    gap = np.mean([h["phoenix"]["price"] - l["phoenix"]["price"] for _, _, l, h in W])
    stat = {k: [float(np.mean([w[i]["phoenix"][k] for w in W])) for i in (2, 3)] for k in ("p_call", "p_loss", "life")}
    return dict(atm=parts[0], skew=parts[1], gap=gap, **stat)


def fig_rule():
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0), sharex=True, sharey=True)
    for ax, name, title in zip(axes, ("Forward skew", "Both"), ("Forward skew alone", "Forward skew + forward ATM vol")):
        p, t, r2, rms = out_of_sample("phoenix", SETS[name])
        ax.plot([-.6, 3], [-.6, 3], color=MUTED, lw=1, zorder=1)
        ax.scatter(p, t, s=42, color=BLUE, edgecolor="white", lw=1, zorder=3)
        ax.set_title(f"{title}\ntypical error {rms:.2f} point", fontsize=10, loc="left")
        ax.set_xlabel("Gap predicted from the forward quotes")
        ax.grid(color=GRID, lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_aspect("equal")
    axes[0].set(xlim=(-.2, 2.8), ylim=(-.2, 2.6), ylabel="Actual gap to local vol,\npoints of notional")
    axes[0].annotate("perfect prediction", (1.3, 1.3), (6, -14), textcoords="offset points", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(ROOT / "results/two_quotes.png")
    plt.close(fig)


def fig_weekly():
    W = weekly()
    x = np.array([np.datetime64(w[0]) for w in W])
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    lo, hi = (np.array([f(w[1]["phoenix"]["band"] + w[1]["phoenix"]["tilt"]) - 100 for w in W]) for f in (min, max))
    ax.fill_between(x, lo, hi, color=BLUE, alpha=.35, lw=0)
    ax.plot(x, [0] * len(x), color=BLUE, lw=2)
    ax.plot(x, [w[3]["phoenix"]["price"] - w[2]["phoenix"]["price"] for w in W], color=ORANGE, lw=2)
    ax.annotate("Local-stochastic vol", (x[3], 2.05), fontsize=9)
    ax.annotate("Local vol, with the bid-ask band of the options", (x[3], .45), fontsize=9)
    ax.set_ylim(-.5, 2.3)
    ax.set_ylabel("Phoenix, points of notional\nabove local vol")
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.tick_params(length=0)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator())
    fig.tight_layout()
    fig.savefig(ROOT / "results/weekly_gap.png")
    plt.close(fig)


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


def rule_table():
    rows = []
    for n, nm in NAMES.items():
        for s, k in SETS.items():
            _, t, r2, rms = out_of_sample(n, k)
            rows.append([nm, s, f"{rms:.2f}", f"{r2:.0%}" if r2 > 0 else "none", f"{t.std():.2f}"])
    return table(["Note", "Quotes used", "Typical error (points)", "Variance explained", "Spread between models"], rows)


def forecast_table():
    rows = []
    for t, l in (("0.25", "3 months"), ("0.5", "6 months"), ("1.0", "1 year")):
        g = lambda f: np.array([f(x)[t]["skew"] for x in R["forecast"]])
        seen = g(lambda x: x["seen"])
        r = [l, f"{seen.mean():.1f}"]
        for v in (g(lambda x: x["model"]["lv"]), g(lambda x: x["model"]["fit"]), g(lambda x: x["today"])):
            r.append(f"{(v - seen).mean():+.1f} ({abs(v - seen).mean():.1f})")
        rows.append(r)
    return table(["Smile maturity", "Skew seen", "Local vol", "Local-stochastic", "Smile unchanged"], rows)


def details():
    f, W = facts(), weekly()
    o = ["# Detailed results\n\nGenerated by `scripts/report.py`. Prices in points of notional, vols and skews in vol points. "
         "Skew is the 90% vol minus the 110% vol. Option data: [HistoricalData.net](https://historicaldata.net).\n"]
    o.append("## Every model on " + R["headline_day"] + "\n\nCoupons make local vol worth 100. *Error* is the worst gap to the fitted "
             f"option surface (12 options, 1 to 4 years, 60% to 120%). Models above {MAX_ERR} are left out of the analysis.\n\n" + table(
                 ["kappa", "vol-of-vol", "rho", "Phoenix", "Athena", "Fwd ATM", "Fwd skew", "Error", "Kept"], [
                     ([m["spec"], "", ""] if isinstance(m["spec"], str) else [f"{z:g}" for z in m["spec"]]) +
                     [f"{m['phoenix']['price']:.2f}", f"{m['athena']['price']:.2f}", f"{m['fwd'][START]['atm']:.1f}",
                      f"{m['fwd'][START]['skew']:.1f}", f"{m['vanilla_error']:.2f}", "yes" if m["vanilla_error"] <= MAX_ERR else "no"]
                     for m in sorted(R["models"], key=lambda m: m["vanilla_error"])]) + "\n")
    o.append("## The rule with other error limits (out of sample, both quotes)\n\n" + table(["Limit", "Note", "Slope ATM", "Slope skew", "Typical error", "Variance explained"], [
        [f"{lim:g}", nm, *[f"{b:+.2f}" for b in fit(n, SETS["Both"], lim)], f"{out_of_sample(n, SETS['Both'], lim)[3]:.2f}", f"{out_of_sample(n, SETS['Both'], lim)[2]:.0%}"]
        for lim in (.25, .35, .5, 9.) for n, nm in NAMES.items()]) + "\n")
    o.append("## The rule on another model family (lognormal variance)\n\nSlopes from the Heston family, not refitted. The rule is a little low each time.\n\n" + table(
        ["kappa", "vol of ln v", "rho", "Note", "Actual gap", "Predicted"], [
            [*[f"{z:g}" for z in m["spec"][1:]], nm, f"{t:+.2f}", f"{p:+.2f}"] for n, nm in NAMES.items() for m, p, t in zip(*other_family(n))]) + "\n")
    g = np.array([h["phoenix"]["price"] - l["phoenix"]["price"] for _, _, l, h in W])
    g = g - g.mean()
    rho = (g[1:] * g[:-1]).sum() / (g**2).sum()
    y = why()
    o.append(f"## Why the Phoenix is worth more\n\nAverage over {len(W)} dates. Of the {y['gap']:+.2f} point gap, the rule gives {y['atm']:+.2f} to the "
             f"forward ATM vol and {y['skew']:+.2f} to the forward skew. The weekly gap has a first-order autocorrelation of {rho:.2f}, so {len(W)} dates "
             f"are worth about {len(W) * (1 - rho) / (1 + rho):.0f} independent ones.\n\n" + table(["Risk-neutral", "Local vol", "Local-stochastic"], [
                 ["Called before maturity", *[f"{100 * v:.1f}%" for v in y["p_call"]]], ["Capital loss", *[f"{100 * v:.1f}%" for v in y["p_loss"]]],
                 ["Mean life, years", *[f"{v:.2f}" for v in y["life"]]]]) + "\n")
    o.append("## Week by week\n\n![Phoenix gap](weekly_gap.png)\n\nThe band in the chart covers *Band* and *Tilt* below.\n\n*Band*: local-vol price refitted on bid vols, then on ask vols. *Tilt*: puts at the ask and calls at the bid, then the reverse. *Other surface*: eSSVI instead of SVI.\n\n" + table(
        ["Day", "Note", "Coupon", "LSV - local vol", "Band", "Tilt", "Other surface", "Fit RMSE", "1y skew today", "1y skew in 1y, local vol", "same, LSV"], [
            [d, nm, f"{100 * s[n]['coupon']:.2f}%", f"{h[n]['price'] - l[n]['price']:+.2f}", f"{s[n]['band'][0] - 100:+.2f} / {s[n]['band'][1] - 100:+.2f}",
             f"{s[n]['tilt'][0] - 100:+.2f} / {s[n]['tilt'][1] - 100:+.2f}",
             f"{s[n]['other_surface'] - 100:+.2f}", f"{s['rmse']:.2f}", f"{s['smile_1y']['skew']:.1f}", f"{l['fwd'][START]['skew']:.1f}", f"{h['fwd'][START]['skew']:.1f}"]
            for d, s, l, h in W for n, nm in NAMES.items()]) + "\n")
    z = [(l[n]["price"] - 100) / l[n]["se"] for _, _, l, _ in W for n in NAMES]
    o.append(f"## PDE against Monte Carlo\n\nThe PDE sets each coupon so that local vol is worth 100. Monte Carlo, through the particle method with "
             f"vol-of-vol near zero, gives back 100 with a largest gap of {max(abs(l[n]['price'] - 100) for _, _, l, _ in W for n in NAMES):.2f} point over {len(z)} cases "
             f"(mean {np.mean([l[n]['price'] - 100 for _, _, l, _ in W for n in NAMES]):+.2f}). Paths share one seed, so these gaps are correlated.\n")
    o.append("## Three-month forecast of the skew\n\nBias, then mean absolute error in brackets. " + f"{len(R['forecast'])} start dates, "
             f"{R['forecast'][0]['start']} to {R['forecast'][-1]['start']}, overlapping.\n\n" + forecast_table() + "\n")
    a = [w[1]["arbitrage"] for w in W]
    o.append(f"## Data and surface checks\n\n{f['n_weeks']} days used, {sum('skipped' in x for x in R['surfaces'])} skipped. "
             f"Smallest density term {min(x['min_density_term'] for x in a):.3f}, smallest calendar slope {min(x['min_calendar_slope'] for x in a):.4f}: both must be positive. "
             f"Rates implied by put-call parity went from {100 * W[0][1]['rate_1y']:.1f}% to {100 * W[-1][1]['rate_1y']:.1f}% at 1 year.\n")
    (ROOT / "results/details.md").write_text("\n".join(o))


def main():
    fig_rule()
    fig_weekly()
    details()
    f = facts()
    f["why"] = why()
    print(json.dumps(f, default=float, indent=1))
    readme = ROOT / "README.md"
    if readme.exists() and not R["quick"]:
        s = readme.read_text()
        for tag, fn in (("rule", rule_table), ("forecast", forecast_table)):
            s = re.sub(rf"(<!-- {tag} -->\n).*?(<!-- /{tag} -->)", lambda m: m[1] + fn() + "\n" + m[2], s, flags=re.S)
        readme.write_text(s)


if __name__ == "__main__":
    main()
