"""Dispatch and collect the clean projected-state fine-grid extension."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT / ".agent/gamma_i_clean_fine_grid.json").read_text())
DIMENSIONS = {26: 159094, 28: 415715}


def missing(size):
    points = sorted(x for window in SPEC["grace_coverage"][str(size)].values()
                    for x in window["missing"])
    pilot = {26: -0.0925, 28: 0.0525}[size]
    points.remove(pilot)
    return [pilot, *points]


def validate(row):
    for key in ("entropy", "chi", "fidelity", "chi_outside", "residual", "tangent_residual"):
        if not math.isfinite(row[key]) or row[key] < 0:
            raise ValueError(f"Invalid {key} at {row['coupling']}")
    for key in ("ref_entropy", "ref_chi_outside"):
        if len(row[key]) != 8 or not all(math.isfinite(x) and x >= 0 for x in row[key]):
            raise ValueError(f"Invalid {key} at {row['coupling']}")
    if row["residual"] > 2e-8 or row["tangent_residual"] > 2e-8 * max(1, math.sqrt(row["chi"])):
        raise ValueError(f"Projection residual exceeds tolerance at {row['coupling']}")
    return row


def read_job(size, coupling, job):
    log = ROOT / f"log/gamma-fine-{job}.out"
    paths = [Path(line[5:]) for line in log.read_text().splitlines() if line.startswith("DATA ")]
    if len(paths) != 1:
        raise ValueError(f"Expected one result path in {log}")
    path = paths[0]
    data = json.loads(path.read_text())
    if (data["L"], data["D"], data["parity"], data["complete"]) != (
            size, DIMENSIONS[size], -(-1)**(size // 2), True):
        raise ValueError(f"Unexpected result metadata in {path}")
    row, = data["rows"]
    if row["coupling"] != coupling:
        raise ValueError(f"Unexpected coupling in {path}")
    return validate(dict(L=size, coupling=coupling, job_id=job,
                         source=str(path.relative_to(ROOT)), **row["projected"]))


def merged(pilots, arrays):
    coarse = json.loads((ROOT / SPEC["grace_coverage_source"]).read_text())["entropy"]
    for size, pilot, array in zip(DIMENSIONS, pilots, arrays):
        by_coupling = {row["coupling"]: row for row in coarse[str(size)]}
        anchor = validate(by_coupling[0.0])
        new = {point: read_job(size, point, pilot if i == 0 else f"{array}_{i}")
               for i, point in enumerate(missing(size))}
        by_coupling.update(new)
        yield dict(anchor, window="anchor", relative_entropy=0.0,
                   reference_median_nats=median(anchor["ref_entropy"]))
        for name, window in SPEC["grace_coverage"][str(size)].items():
            points = sorted(set(window["cached"]) | set(window["missing"]))
            lo, hi = SPEC["windows"][name]
            expected = [round(lo + i * SPEC["grid_step"], 8) for i in range(21)]
            if points != expected or points[-1] != hi:
                raise ValueError(f"Unexpected signed grid for {size}, {name}")
            for point in points:
                row = validate(by_coupling[point])
                reference = median(row["ref_entropy"])
                if reference <= anchor["entropy"]:
                    raise ValueError(f"Invalid entropy reference at {size}, {point}")
                fraction = (row["entropy"] - anchor["entropy"]) / (reference - anchor["entropy"])
                yield dict(row, window=name, relative_entropy=fraction, reference_median_nats=reference)


def analyze(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import numpy as np
    from scipy.optimize import minimize_scalar

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    report = {}
    for column, name in enumerate(SPEC["windows"]):
        baseline = {int(size): values[name] for size, values in SPEC["baselines"].items()}
        target = {size: [row for row in rows if row["L"] == size and row["window"] == name]
                  for size in DIMENSIONS}
        groups = {size: np.array([(row["coupling"], row["relative_entropy"]) for row in values])
                  for size, values in (baseline | target).items()}
        report[name] = {}
        for family in ("exponential", "power"):
            def coordinate(x):
                if family == "exponential":
                    return abs(x) - (0.075 if name == "negative" else 0.05)
                return np.log(abs(x) / (0.075 if name == "negative" else 0.05))

            def fit(training, sizes):
                def evaluate(exponent):
                    amplitudes = {}
                    error = 0.
                    for size in sizes:
                        x, y = training[size].T
                        basis = np.exp(exponent * coordinate(x))
                        amplitudes[size] = float(basis @ y / (basis @ basis))
                        error += np.sum((y - amplitudes[size] * basis)**2)
                    return error, amplitudes

                bounds = (-150., 150.) if family == "exponential" else (-15., 15.)
                result = minimize_scalar(lambda exponent: evaluate(exponent)[0],
                                         bounds=bounds, method="bounded")
                if not result.success:
                    raise RuntimeError(f"Fit failed for {sizes}, {name}, {family}")
                _, amplitudes = evaluate(result.x)
                return result.x, amplitudes

            for shared in (True, False):
                def predict(training, evaluation):
                    partitions = [list(training)] if shared else [[size] for size in training]
                    return {size: (float(exponent), amplitudes[size],
                                   amplitudes[size] * np.exp(exponent * coordinate(evaluation[size][:, 0])))
                            for sizes in partitions
                            for exponent, amplitudes in [fit(training, sizes)]
                            for size in sizes}

                errors = {size: np.empty(len(data)) for size, data in groups.items()}
                for block in np.array_split(np.arange(21), 4):
                    training = {size: np.delete(data, block, axis=0) for size, data in groups.items()}
                    held = {size: data[block] for size, data in groups.items()}
                    for size, (_, _, prediction) in predict(training, held).items():
                        errors[size][block] = held[size][:, 1] - prediction
                predictions = predict(groups, groups)
                label = f"{family}_{'shared' if shared else 'separate'}"
                report[name][label] = {
                    "pooled_held_out_rmse": float(np.sqrt(np.mean(np.concatenate(list(errors.values()))**2))),
                    "sizes": {size: dict(exponent=exponent, amplitude=amplitude,
                                         held_out_rmse=float(np.sqrt(np.mean(errors[size]**2))),
                                         held_out_residuals=errors[size].tolist())
                              for size, (exponent, amplitude, _) in predictions.items()},
                }
        best = min(report[name], key=lambda label: report[name][label]["pooled_held_out_rmse"])
        for size, data in groups.items():
            axes[0, column].plot(data[:, 0], data[:, 1], ".-", label=f"L={size}")
            axes[1, column].plot(data[:, 0], report[name][best]["sizes"][size]["held_out_residuals"], ".-")
        axes[0, column].set(title=name.capitalize(), ylabel="Entropy fraction")
        axes[1, column].set(xlabel="Raw PXPZ coupling", ylabel="Held-out residual", title=best.replace("_", " "))
        axes[1, column].axhline(0, color="gray", linewidth=0.6)
    axes[0, 1].legend(frameon=False)
    fig.savefig(output / "comparison.pdf")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("grid", "pilot"):
        command = commands.add_parser(name)
        command.add_argument("size", type=int, choices=DIMENSIONS)
        if name == "pilot":
            command.add_argument("job")
    command = commands.add_parser("collect")
    command.add_argument("output", type=Path)
    command.add_argument("pilots", nargs=2)
    command.add_argument("arrays", nargs=2)
    args = parser.parse_args()
    if args.command == "grid":
        print(*missing(args.size), sep="\n")
    elif args.command == "pilot":
        print(json.dumps(read_job(args.size, missing(args.size)[0], args.job), allow_nan=False))
    else:
        rows = list(merged(args.pilots, args.arrays))
        args.output.mkdir(parents=True, exist_ok=True)
        fits = analyze(rows, args.output)
        (args.output / "results.json").write_text(json.dumps(dict(rows=rows, fits=fits),
                                                             indent=2, allow_nan=False) + "\n")
        fields = ["L", "window", "coupling", "entropy", "reference_median_nats", "relative_entropy",
                  "chi", "fidelity", "chi_outside", "residual", "tangent_residual", "job_id", "source"]
        with (args.output / "results.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fields, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
