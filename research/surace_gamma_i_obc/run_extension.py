"""Run one OBC Gamma_I pole search or an independent projected-state job."""

from argparse import ArgumentParser
import json

from check_poles import pole_checks
from smooth_response import ROOT, THERMAL_PROBES, RunLogger, ZeroModeBranch, np, projected_sample
from sparse_solver import PositiveFactor


def nearest_poles(model, size, count):
    factor = PositiveFactor(model.M0)
    try:
        factor.factor(0.)
        return pole_checks(model, {"L": size, "D": model.dimension, "sides": {}}, count,
                           factor=factor)
    finally:
        factor.close()


def projected_rows(model, size, couplings):
    rng = np.random.default_rng(61201 + size)
    probes = rng.normal(size=(len(model.anchor), THERMAL_PROBES))
    for coupling in couplings:
        yield {"coupling": coupling, "projected": projected_sample(model, coupling, probes)}


def write_result(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("poles", "projected"))
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--couplings", type=float, nargs="+")
    parser.add_argument("--count", type=int, default=20, help="Arnoldi eigenpairs per side for poles")
    args = parser.parse_args()
    if args.size < 8 or args.size % 2:
        parser.error("--size must be even and at least 8")
    if args.count < 1:
        parser.error("--count must be positive")
    if args.mode == "projected" and (not args.couplings or not np.all(np.isfinite(args.couplings))):
        parser.error("projected requires finite --couplings")
    if args.mode == "poles" and args.couplings is not None:
        parser.error("--couplings is only used in projected mode")

    run = RunLogger(args)
    print("SUMMARY", run.summary_path, flush=True)
    try:
        parity = -(-1)**(args.size // 2)
        run.set_context(model="PXP + lambda V2", observable=args.mode,
                        operator="raw OBC V2", system_sizes=[args.size], sector=parity,
                        boundary="OBC", backend="cpu")
        model = ZeroModeBranch(args.size)
        run.event("basis_ready", system_size=args.size, basis_dim=model.dimension,
                  inversion=parity, nullity=model.nullity)
        directory = ROOT / "res" / "surace_gamma_i_obc" / run.run_id
        directory.mkdir(parents=True)
        result = dict(L=args.size, D=model.dimension, parity=parity, nullity=model.nullity)
        if args.mode == "poles":
            if args.count >= model.M0.shape[0] - 1:
                raise ValueError("--count must be smaller than the reduced dimension minus one")
            path = directory / f"poles_L{args.size}.json"
            result.update(nearest_poles(model, args.size, args.count))
        else:
            path = directory / f"smooth_L{args.size}.json"
            result["rows"] = []
            for row in projected_rows(model, args.size, args.couplings):
                result["rows"].append(row)
                write_result(path, dict(result, complete=False))
                run.artifact("cache", path, "checkpoint")
                run.event("coupling_complete", coupling=row["coupling"])
        write_result(path, dict(result, complete=True))
        run.artifact("cache", path, "save")
        print("DATA", path, flush=True)
    except BaseException as error:
        run.finish(error)
        raise
    run.finish()


if __name__ == "__main__":
    main()
