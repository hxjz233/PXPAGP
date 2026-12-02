"""Compare first-spike and convergence-radius scaling in the OBC Gamma_I study."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares


ROOT = Path(__file__).resolve().parents[2]
STUDY = Path(__file__).resolve().parent.name


def fit_scale(lengths, values, law):
    lengths, values = np.asarray(lengths), np.asarray(values)
    if law in ("power", "exponential"):
        x = np.log(lengths) if law == "power" else lengths
        slope, intercept = np.polyfit(x, np.log(values), 1)
        def prediction(L):
            coord = np.log(L) if law == "power" else L
            return np.exp(intercept + slope * coord)
        return prediction, dict(slope=float(slope), intercept=float(intercept), limit=0.)
    origin = lengths[0]
    upper = .999 * min(values)
    def prediction_at(L, params):
        amplitude, rate, offset = params
        return offset + amplitude * np.exp(-rate * (L - origin))
    def residual(params):
        return np.log(prediction_at(lengths, params) / values)
    fit = least_squares(residual, [values[0], .25, .05*upper],
                        bounds=([1.e-12, 0., 0.], [np.inf, np.inf, upper]),
                        xtol=1.e-12, ftol=1.e-12, gtol=1.e-12)
    amplitude, rate, offset = fit.x
    return lambda L: prediction_at(L, fit.x), dict(amplitude=float(amplitude), rate=float(rate),
                                                   limit=float(offset), origin=int(origin))


def scaling(rows):
    if len(rows) < 4:
        return None
    x, y = map(np.asarray, zip(*rows))
    summary = dict(lengths=x.tolist(), values=y.tolist(),
                   local_log_decay_rates=(-np.diff(np.log(y))/np.diff(x)).tolist(),
                   local_power_exponents=(-np.diff(np.log(y))/np.diff(np.log(x))).tolist())
    fits = []
    for skip in range(min(3, len(x)-3)):
        for law in ("power", "exponential", "offset_exponential"):
            holdout, parameters = fit_scale(x[skip:-1], y[skip:-1], law)
            fit, full_parameters = fit_scale(x[skip:], y[skip:], law)
            error = np.sqrt(np.mean(np.log(fit(x[skip:])/y[skip:])**2))
            fits.append(dict(model=law, min_L=int(x[skip]), parameters=full_parameters,
                             rms_log_residual=float(error), holdout_parameters=parameters,
                             predicted_largest=float(holdout(x[-1])),
                             holdout_ratio=float(holdout(x[-1])/y[-1])))
    summary["fits"] = fits
    return summary


def make_figure(rows, scales, path):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.6), layout="constrained")
    colors = {"positive": "#22689a", "negative": "#b04044"}
    ax = axes[0, 0]
    for name, label, color, marker in (
        ("radius", r"Closest driven pole $R$", "#31343c", "x"),
        ("positive", r"First peak, $\lambda>0$", colors["positive"], "o"),
        ("negative", r"First peak, $\lambda<0$", colors["negative"], "s"),
    ):
        sizes, values = zip(*scales[name])
        ax.semilogy(sizes, values, marker=marker, lw=1.5, label=label, color=color)
    ax.set(xlabel=r"$L$", ylabel=r"Coupling magnitude")
    ax.legend(fontsize=9)
    ax = axes[0, 1]
    for side, style in (("positive", "-"), ("negative", "--")):
        points = [(row["L"], row["sides"][side]["verified_peak"], row["anchor"])
                  for row in rows if row["sides"].get(side, {}).get("verified_peak")]
        ls, peaks, anchors = zip(*points)
        color = colors[side]
        ax.plot(ls, [p["entropy"] - a["entropy"] for p, a in zip(peaks, anchors)],
                style, marker="o", color=color, label=f"Eq. (12), {side}")
        ax.plot(ls, [p["comparison"]["entropy"] - a["entropy"] for p, a in zip(peaks, anchors)],
                style, marker="o", markerfacecolor="white", color=color, alpha=.75)
    ax.set(xlabel=r"$L$", ylabel=r"$S_A(\lambda_{\rm pk})-S_A(0)$ (nats)")
    ax.legend(fontsize=8, title="Open markers show projected state", title_fontsize=8)
    ax = axes[1, 0]
    for row in rows:
        peak = row["sides"].get("positive", {}).get("verified_peak")
        if not peak or "hwhm_left" not in peak or row["L"] < 18:
            continue
        ref = row["anchor"]["entropy"]
        x = [(p["coupling"] - peak["coupling"])/peak["hwhm_left"] for p in peak["shoulders"]]
        line, = ax.plot(x, [p["entropy"]-ref for p in peak["shoulders"]], "o-", ms=3, label=f"L = {row['L']}")
        ax.plot(0., peak["comparison"]["entropy"]-ref, "o", mfc="white", mec=line.get_color())
    ax.set(xlabel=r"$(\lambda-\lambda_{\rm pk})/$ left half-width",
           ylabel=r"$S_A(\lambda)-S_A(0)$ (nats)")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for coupling, marker in ((.002, "o"), (.005, "s"), (.01, "^")):
        samples = [(row, point) for row in rows for point in row["fixed"] if point["coupling"] == coupling]
        if not samples:
            continue
        ax.plot([s["L"] for s, _ in samples],
                [p["projected"]["entropy"]-s["anchor"]["entropy"] for s, p in samples],
                marker=marker, label=rf"$\lambda={coupling:g}$")
    ax.set(xlabel=r"$L$", ylabel=r"Projected state $S_A(\lambda)-S_A(0)$ (nats)")
    ax.legend(fontsize=9)
    for ax in axes.flat:
        ax.grid(alpha=.22)
    fig.suptitle(r"OBC $\Gamma_I$ under PXPZ deformation")
    fig.savefig(path, dpi=185)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("spikes", type=Path, nargs="+")
    parser.add_argument("--poles", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    rows = {}
    for filename in args.spikes:
        rows.update((row["L"], row) for row in json.loads(filename.read_text(encoding="utf8"))["sizes"])
    rows = [rows[length] for length in sorted(rows)]
    poles = {}
    for filename in args.poles:
        poles.update((row["L"], row) for row in json.loads(filename.read_text(encoding="utf8")))
    scales = dict(positive=[], negative=[], sharp_positive=[], sharp_negative=[], radius=[])
    for row in rows:
        size = row["L"]
        if size in poles:
            active = [p for p in poles[size]["poles"] if p["residue_norm"] > 1.e-9]
            if active:
                scales["radius"].append((size, active[0]["modulus"]))
        for side in ("positive", "negative"):
            if peak := row["sides"].get(side, {}).get("verified_peak"):
                item = (size, abs(peak["coupling"]))
                scales[side].append(item)
                if "hwhm_left" in peak and "hwhm_right" in peak:
                    if min(peak["hwhm_left"], peak["hwhm_right"]) / item[1] < .05:
                        scales[f"sharp_{side}"].append(item)
    fit_summary = {name: scaling(points) for name, points in scales.items()}
    source = args.spikes[-1]
    output = source.parent / "scaling_summary.json"
    output.write_text(json.dumps(dict(scales=scales, fits=fit_summary), indent=2, allow_nan=False) + "\n",
                      encoding="utf8")
    folder = ROOT / "fig" / STUDY / source.parent.name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "spike_scaling.png"
    make_figure(rows, scales, path)
    print("DATA", output)
    print("FIGURE", path)


if __name__ == "__main__":
    main()
