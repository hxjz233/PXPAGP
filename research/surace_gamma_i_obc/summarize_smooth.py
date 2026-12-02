"""Compare entropy-crossover and susceptibility scaling in the OBC Gamma_I data."""

from argparse import ArgumentParser
import json
from pathlib import Path

from spike_study import ROOT, RunLogger, np, plt


LEVELS = (.25, .50, .75, .90)
REFERENCE_LENGTH = 18.


def local_quantile(values, width, quantile):
    half = width // 2
    return np.array([np.quantile(values[max(0, j-half):j+half+1], quantile)
                     for j in range(len(values))])


def persistent_crossing(x, y, level, count=3):
    """Interpolate the start of the first sampled run of count points above level."""
    above = np.asarray(y) >= level
    for i in range(1, len(x) - count + 1):
        if np.all(above[i:i+count]):
            if above[i-1] or not np.isfinite(y[i-1]):
                return float(x[i])
            return float(np.interp(level, [y[i-1], y[i]], x[i-1:i+1]))
    return None


def prepare(result, sign, branch, radius):
    anchor = next(row for row in result["rows"] if row["coupling"] == 0.)
    rows = sorted((row for row in result["rows"] if sign * row["coupling"] >= 0.),
                  key=lambda row: abs(row["coupling"]))
    if not all("projected" in row for row in rows):
        raise ValueError(f"Incomplete projected data at L={result['L']}")
    entropy0 = anchor[branch]["entropy"]
    chi0 = anchor[branch]["chi"]
    ref_entropy = np.array([np.median(row["projected"]["ref_entropy"]) for row in rows])
    ref_chi = np.array([np.median(row["projected"]["ref_chi_outside"]) for row in rows])
    entropy = np.array([row[branch]["entropy"] for row in rows])
    if np.any(ref_entropy <= entropy0):
        raise ValueError(f"Entanglement benchmark lies below the anchor at L={result['L']}")
    x = np.array([abs(row["coupling"]) for row in rows])
    fraction = (entropy - entropy0) / (ref_entropy - entropy0)
    chi = np.array([row[branch]["chi"] for row in rows])
    log_chi = np.log10(chi / chi0)
    smooth = {f"median_{width}": local_quantile(fraction, width, .5) for width in (3, 5, 7)}
    smooth["lower_quartile_5"] = local_quantile(fraction, 5, .25)
    crossings = {method: {str(level): persistent_crossing(x, signal, level) for level in LEVELS}
                 for method, signal in smooth.items()}
    outside_ratio = None
    if branch == "projected":
        outside_ratio = np.array([row["projected"]["chi_outside"] for row in rows]) / ref_chi
    smooth_chi = local_quantile(log_chi, 5, .5)
    lower_chi = local_quantile(log_chi, 5, .25)
    lost_fidelity = local_quantile(np.array([1. - row[branch]["fidelity"] for row in rows]), 5, .5)
    midpoint = crossings["median_5"]["0.5"]
    return dict(L=result["L"], D=result["D"], x=x, fraction=fraction, log_chi=log_chi,
                smooth=smooth["median_5"], smooth_chi=smooth_chi, lower_chi=lower_chi, crossings=crossings,
                chi_crossings={str(level): persistent_crossing(x, smooth_chi, level) for level in (1., 2., 3.)},
                lower_chi_crossing=persistent_crossing(x, lower_chi, 1.),
                lost_fidelity_at_half=None if midpoint is None else float(np.interp(midpoint, x, lost_fidelity)),
                radius=radius, chi0=chi0, entropy0=entropy0, ref_chi0=ref_chi[0],
                chi_outside_ratio=outside_ratio, entropy=entropy, reference_entropy=ref_entropy,
                reference_chi=ref_chi)


def factors(curves, train, method, crossing):
    chi = np.array([row["chi0"] for row in curves])
    ref = np.array([row["ref_chi0"] for row in curves])
    dimensions = np.array([row["D"] for row in curves])
    lengths = np.array([row["L"] for row in curves])
    radii = np.array([row["radius"] for row in curves])
    constants = dict(raw=np.ones(len(curves)), scar_metric=np.sqrt(chi), reference_metric=np.sqrt(ref),
                     metric_ratio=np.sqrt(ref/chi), radius=1./radii)
    if method in constants:
        return constants[method], None
    design = {"power_L": np.log(lengths/REFERENCE_LENGTH),
              "power_D": np.log(dimensions),
              "mixed": np.column_stack((np.log(lengths/REFERENCE_LENGTH), .5*np.log(ref/chi)))}
    features = design[method].reshape(len(curves), -1)
    target = -np.log(crossing)
    coefficients = np.linalg.lstsq(np.c_[np.ones(len(train)), features[train]], target[train], rcond=None)[0]
    return np.exp(features @ coefficients[1:]), coefficients[1:].tolist()


def heldout_scores(curves, pivot):
    def distance(row):
        return row["crossings"]["median_5"]["0.5"] if pivot == "entropy" else row["chi_crossings"]["1.0"]

    curves = [row for row in curves if distance(row) is not None]
    if len(curves) < 4:
        return {}
    lengths = np.array([row["L"] for row in curves])
    crossing = np.array([distance(row) for row in curves])
    results = {}
    for method in ("raw", "scar_metric", "reference_metric", "metric_ratio", "radius",
                   "power_L", "power_D", "mixed", "align_pivot"):
        prediction, entropy_errors, chi_errors, transported_errors, dimension_errors = [], [], [], [], []
        for index, curve in enumerate(curves):
            train = np.flatnonzero(lengths != curve["L"])
            scale = 1./crossing if method == "align_pivot" else factors(curves, train, method, crossing)[0]
            # Use a fixed relative neighborhood of the held-out midpoint for every candidate.
            x = crossing[index] * np.linspace(.65, 1.35, 33)
            observed = [np.interp(x, curve["x"], curve[key]) for key in ("smooth", "smooth_chi")]
            scaled = x * scale[index]
            predicted = []
            for key in ("smooth", "smooth_chi"):
                samples = [np.interp(scaled, curves[j]["x"]*scale[j], curves[j][key],
                                     left=np.nan, right=np.nan) for j in train]
                predicted.append(np.array([np.median(col[np.isfinite(col)]) if np.any(np.isfinite(col))
                                           else np.nan for col in np.asarray(samples).T]))
            entropy_errors.extend(observed[0] - predicted[0])
            chi_errors.extend(observed[1] - predicted[1])
            # The fidelity metric in x=scale*lambda has a fixed Jacobian.
            reference_chi = np.array([np.interp(scaled, curves[j]["x"] * scale[j], curves[j]["smooth_chi"],
                                               left=np.nan, right=np.nan) for j in train])
            baseline = np.array([curves[j]["chi0"] for j in train])
            for divisor, heldout_divisor, errors in (
                (scale[train]**2, scale[index]**2, transported_errors),
                ([curves[j]["D"] for j in train], curve["D"], dimension_errors),
            ):
                values = reference_chi + np.log10(baseline / divisor)[:, None]
                metric = np.array([np.median(col[np.isfinite(col)]) if np.any(np.isfinite(col))
                                   else np.nan for col in values.T])
                errors.extend(observed[1] + np.log10(curve["chi0"] / heldout_divisor) - metric)
            prediction.append(np.exp(np.mean(np.log(crossing[train]*scale[train])))/
                              (scale[index]*crossing[index]))
        errors = np.array(chi_errors)
        exponents = None
        if method != "align_pivot":
            _, exponents = factors(curves, np.arange(len(curves)), method, crossing)
        results[method] = dict(
            log_midpoint_rmse=float(np.sqrt(np.mean(np.log(prediction)**2))) if method != "align_pivot" else None,
            entropy_rmse=float(np.sqrt(np.nanmean(np.asarray(entropy_errors)**2))),
            susceptibility_rmse_decades=float(np.sqrt(np.nanmean(errors**2))),
            transported_metric_rmse_decades=float(np.sqrt(np.nanmean(np.asarray(transported_errors)**2))),
            dimension_normalized_rmse_decades=float(np.sqrt(np.nanmean(np.asarray(dimension_errors)**2))),
            shape_coverage=float(np.isfinite(errors).mean()),
            exponents=exponents,
            heldout_midpoint_prediction_ratios=dict(zip(map(str, lengths), map(float, prediction)))
            if method != "align_pivot" else None,
        )
    return results


def plateaus(curves):
    coordinates = np.linspace(.2, .4, 41)
    result = {}
    for row in curves:
        median_raw_chi = row["chi0"] * 10**float(np.median(np.interp(coordinates, row["x"], row["smooth_chi"])))
        lower_chi = row["chi0"] * 10**float(np.median(np.interp(coordinates, row["x"], row["lower_chi"])))
        chi_outside_ratio = row["chi_outside_ratio"]
        median_ratio = None if chi_outside_ratio is None else float(np.median(
            np.interp(coordinates, row["x"], local_quantile(chi_outside_ratio, 5, .5))))
        result[str(row["L"])] = dict(chi=median_raw_chi, chi_over_D=median_raw_chi/row["D"],
                                     lower_chi_over_D=lower_chi/row["D"],
                                     chi_outside_over_reference=median_ratio)
    return result


def draw(branch, signed_curves, path):
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.0), layout="constrained",
                             sharey="row", sharex="col")
    for offset, sign, description in zip((0, 2), (-1, 1), ("Negative", "Positive")):
        for j, row in enumerate(signed_curves[sign]):
            color = plt.get_cmap("viridis")(.12 + .77*j/(len(signed_curves[sign])-1))
            x = row["x"]
            a, b = axes[:, offset]
            a.plot(x, row["fraction"], ".", color=color, alpha=.35, ms=3)
            b.plot(x, row["log_chi"], ".", color=color, alpha=.35, ms=3)
            a.plot(x, row["smooth"], color=color, lw=1.6, label=f"$L={row['L']}$")
            b.plot(x, row["smooth_chi"], color=color, lw=1.6)
            midpoint = row["crossings"]["median_5"]["0.5"]
            if midpoint:
                axes[0, offset+1].plot(x/midpoint, row["smooth"], color=color, lw=1.6)
                axes[1, offset+1].plot(x/midpoint, row["smooth_chi"], color=color, lw=1.6)
        axes[0, offset].set_title(f"{description} coupling")
        axes[0, offset+1].set_title(f"{description} · aligned at half rise")
        axes[1, offset].set(xlabel=r"$|\lambda|$", xlim=(0., .49))
        axes[1, offset+1].set(xlabel=r"$|\lambda|/\lambda_{50}$", xlim=(0., 2.6))
        for axis in axes[:, offset+1]:
            axis.axvline(1., color=".5", ls=":", lw=.9)
    for ax in axes[0]:
        ax.axhline(1., color=".4", ls="--", lw=.8)
        ax.axhline(.5, color=".6", ls=":", lw=.8)
    for ax in axes[1]:
        ax.axhline(0., color=".6", ls=":", lw=.8)
    axes[0, 0].set_ylabel(r"Entropy rise $(S-S_0)/(S_{\mathrm{ref}}-S_0)$")
    axes[1, 0].set_ylabel(r"$\log_{10}[\chi_F(\lambda)/\chi_F(0)]$")
    axes[0, 0].legend(loc="lower right", ncols=2, fontsize=8)
    title = "Eq. (12) continuation" if branch == "eq12" else "Anchor projected onto the current zero space"
    fig.suptitle(r"OBC PXP scar $\Gamma_I$ under PXPZ · " + title)
    fig.savefig(path, dpi=190)
    plt.close(fig)


def draw_spectral_metric(projected, comparison, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), layout="constrained", sharey=True)
    for axis, sign in zip(axes, (-1, 1)):
        for j, row in enumerate(projected[sign]):
            color = plt.get_cmap("viridis")(.12 + .77*j/(len(projected[sign])-1))
            axis.semilogy(row["x"], local_quantile(row["chi_outside_ratio"], 5, .5),
                          color=color, lw=1.5, label=f"$L={row['L']}$")
            record = comparison[str(sign)].get("bulk", {}).get(str(row["L"]))
            if record:
                axis.semilogy(record["coupling"], record["eq12_outside_over_reference"],
                              "o", color=color, mfc="white", ms=4)
        axis.axhline(1., ls="--", color=".45", lw=.9)
        axis.set(xlabel=r"$|\lambda|$", title="Negative coupling" if sign < 0 else "Positive coupling")
    axes[0].set_ylabel(r"$\chi_\perp/\mathrm{median}(\chi_{\perp,\mathrm{ref}})$")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(handles, labels, ncols=2, fontsize=8)
    fig.suptitle(r"Susceptibility from motion outside the zero space")
    fig.supxlabel(r"Lines show the projected anchor. Open markers show Eq. (12).", fontsize=9)
    fig.savefig(path, dpi=190)
    plt.close(fig)


def reference_checks(curves, samples):
    result = {}
    for row in curves:
        for sample in samples:
            if row["L"] != sample["L"]:
                continue
            real = [entry for entry in sample["rows"] if entry["coupling"] >= 0.]
            # The caller passes reflected coordinates when checking negative coupling.
            x = np.array([item["coupling"] for item in real])
            ref = np.array([np.median(item["entropy"]) for item in real])
            matched = np.array([int(np.argmin(abs(row["x"]-coordinate))) for coordinate in x])
            shared = np.isclose(row["x"][matched], x, rtol=0., atol=1.e-12)
            matched = matched[shared]
            x, ref = x[shared], ref[shared]
            real = [item for item, accepted in zip(real, shared) if accepted]
            result[str(row["L"])] = dict(
                coupling=x.tolist(), median_bulk_entropy=ref.tolist(),
                eq12_fraction_wrt_bulk=((row["entropy"][matched]-row["entropy0"])/
                                       (ref-row["entropy0"])).tolist(),
                zero_ref_minus_bulk=(row["reference_entropy"][matched]-ref).tolist(),
                eq12_outside=[item["eq12_chi_outside"] for item in real],
                eq12_outside_over_reference=[None if item["eq12_chi_outside"] is None
                                             else float(item["eq12_chi_outside"] / row["reference_chi"][j])
                                             for item, j in zip(real, matched)],
                eq12_outside_over_total=[None if item["eq12_chi_outside"] is None
                                         else float(item["eq12_chi_outside"] /
                                                    (row["chi0"] * 10**row["log_chi"][j]))
                                         for item, j in zip(real, matched)],
            )
    return result


def fixed_bulk_crossings(results, samples, sign):
    """Repeat the entropy threshold with a normalization from actual bulk eigenstates."""
    output = {}
    for result in results:
        sample = next((sample for sample in samples if sample["L"] == result["L"]), None)
        if sample is None:
            continue
        plateau = next(row for row in sample["rows"] if row["coupling"] == sign*.4)
        entropy_ref = float(np.median(plateau["entropy"]))
        base = next(row["eq12"]["entropy"] for row in result["rows"] if row["coupling"] == 0.)
        rows = sorted((row for row in result["rows"] if row["coupling"]*sign >= 0.),
                      key=lambda row: abs(row["coupling"]))
        x = np.array([abs(row["coupling"]) for row in rows])
        s = (np.array([row["eq12"]["entropy"] for row in rows]) - base) / (entropy_ref - base)
        smooth = local_quantile(s, 5, .5)
        output[str(result["L"])] = dict(
            entropy_ref=entropy_ref,
            crossings={str(level): persistent_crossing(x, smooth, level) for level in LEVELS},
        )
    return output


def early_response(curve, data):
    """Check post-filter growth in the older fine grid, within its valid window."""
    radius = curve["radius"]
    x = abs(data[:, 0]) / radius
    tolerance = 2.e-9 / curve["L"]**2
    keep = data[:, 3] <= tolerance
    end = min(8., float(np.max(x[keep])))
    np.testing.assert_allclose(curve["chi0"], data[0, 1], rtol=1.e-7)
    windows = {}
    for half_width in (.1, .2, .4):
        coordinates = np.linspace(.25, end, 250)
        reduced = []
        for coordinate in coordinates:
            inside = abs(x - coordinate) <= half_width
            values = data[inside & keep, 1] / data[0, 1]
            reduced.append(np.quantile(values, [.25, .5]) if len(values) >= max(5, .7*inside.sum())
                           else [np.nan, np.nan])
        windows[str(half_width)] = [persistent_crossing(coordinates, series, 10.)
                                    for series in np.asarray(reduced).T]
    return dict(reliable_max_scaled_coupling=end, half_widths=windows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--smooth", type=Path, nargs="+", required=True)
    parser.add_argument("--radii", type=Path, required=True)
    parser.add_argument("--bulk", type=Path, nargs="+", default=[])
    parser.add_argument("--offset", type=Path)
    parser.add_argument("--fine", type=Path, nargs="+", default=[])
    parser.add_argument("--sizes", type=int, nargs="+")
    args = parser.parse_args()
    results = [read_json(path) for folder in args.smooth for path in sorted(folder.glob("smooth_L*.json"))]
    if args.sizes:
        results = [row for row in results if row["L"] in args.sizes]
    results.sort(key=lambda row: row["L"])
    radii = dict(read_json(args.radii)["scales"]["radius"])
    if len({row["L"] for row in results}) != len(results):
        raise ValueError("Expected one full smooth data set per size")
    samples = [read_json(path) for folder in args.bulk for path in sorted(folder.glob("bulk_L*.json"))]
    offsets = [read_json(path) for path in sorted(args.offset.glob("smooth_L*.json"))] if args.offset else []
    fine_paths = {int(path.stem[1:]): path for folder in args.fine for path in folder.glob("L*.npz")}
    run = RunLogger(args)
    run.set_context(model="PXP + lambda V2", observable="Gamma_I collapse analysis",
                    boundary="OBC", operator="raw OBC V2", system_sizes=[row["L"] for row in results],
                    backend="cpu", sector=None)
    output = ROOT / "fig" / "surace_gamma_i_obc" / run.run_id
    output.mkdir(parents=True)
    summary = {}
    try:
        for row in results:
            run.event("basis_ready", system_size=row["L"], basis_dim=row["D"], inversion=row["parity"])
        for branch in ("eq12", "projected"):
            curves = {sign: [prepare(row, sign, branch, radii[row["L"]]) for row in results]
                      for sign in (-1, 1)}
            summary[branch] = {}
            for sign, signed in curves.items():
                summary[branch][str(sign)] = dict(
                    holdout=heldout_scores(signed, "entropy"),
                    holdout_at_chi10=heldout_scores(signed, "susceptibility"),
                    plateau_0p2_to_0p4=plateaus(signed),
                    sizes=[dict(L=row["L"], D=row["D"], entropy0=row["entropy0"],
                                chi0=row["chi0"], ref_chi0=row["ref_chi0"],
                                radius=row["radius"], crossings=row["crossings"],
                                chi_crossings=row["chi_crossings"],
                                lower_chi_crossing=row["lower_chi_crossing"],
                                lost_fidelity_at_half=row["lost_fidelity_at_half"],
                                last_three_entropy=row["smooth"][-3:].tolist(),
                                last_three_log_chi=row["smooth_chi"][-3:].tolist(),
                                last_three_outside_ratio=None if row["chi_outside_ratio"] is None
                                else row["chi_outside_ratio"][-3:].tolist()) for row in signed])
                if branch == "eq12" and samples:
                    reflected = [dict(L=sample["L"], rows=sorted(
                        [dict(item, coupling=sign*item["coupling"]) for item in sample["rows"]],
                        key=lambda item: item["coupling"])) for sample in samples]
                    summary[branch][str(sign)]["bulk"] = reference_checks(signed, reflected)
                    summary[branch][str(sign)]["fixed_bulk_crossings"] = fixed_bulk_crossings(results, samples, sign)
                if offsets:
                    shifted = [prepare(row, sign, branch, radii[row["L"]]) for row in offsets
                               if all("projected" in item for item in row["rows"])]
                    summary[branch][str(sign)]["offset_grid"] = {
                        str(row["L"]): row["crossings"] for row in shifted
                    }
                    summary[branch][str(sign)]["offset_holdout"] = {
                        name: heldout_scores(shifted, name) for name in ("entropy", "susceptibility")
                    }
                if branch == "eq12" and fine_paths:
                    early = {}
                    for row in signed:
                        if row["L"] in fine_paths:
                            with np.load(fine_paths[row["L"]]) as data:
                                early[str(row["L"])] = early_response(
                                    row, data["positive" if sign > 0 else "negative"])
                    summary[branch][str(sign)]["fine_early_chi"] = early
            figure = output / f"{branch}.png"
            draw(branch, curves, figure)
            run.artifact("figure", figure, "save")
        if samples:
            figure = output / "spectral_metric.png"
            draw_spectral_metric(curves, summary["eq12"], figure)
            run.artifact("figure", figure, "save")
        cache = ROOT / "res" / "surace_gamma_i_obc" / run.run_id
        cache.mkdir(parents=True)
        path = cache / "collapse.json"
        path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
        run.artifact("cache", path, "save")
        print("DATA", path)
        print("FIGURES", output)
    except BaseException as error:
        run.finish(error)
        raise
    run.finish()


if __name__ == "__main__":
    main()
