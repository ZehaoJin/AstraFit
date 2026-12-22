"""Run python -m benchmarks.device [--device cuda:0] [--quick] [--output report.json].

Time complete nonlinear MAP fits, including data transfer, SciPy optimization,
curvature and forecasts. Exclude data generation and auxiliary ML/evidence fits.
Each workload runs on CPU first. Auto adds CUDA when available. Explicit CUDA
requires that device. Speedups are ratios of median synchronized wall times.
"""

import argparse
import json
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import sympy
import torch

import astrafit as af
from astrafit.data import resolve_device
from examples.generate_data import generate_data


EQUATION = "(a + b*x_1) * exp(-c*x_2**2) + d*x_3"
OPTIONS = dict(
    constraints={"x_3": (0, 1)},
    bounds={"c": (0, None)},
    integration="quadrature",
    seed=42,
    statistics=False,
)
# Allow small changes in where L-BFGS-B stops, especially near zero.
TOLERANCE = dict(atol=2e-5, rtol=2e-5)


def _accelerator(name):
    if name == "auto":
        name = "cuda" if torch.version.cuda and torch.cuda.is_available() else "cpu"
    return None if name == "cpu" else resolve_device(name)


def _process_peak_bytes():
    """Cumulative resident high-water mark, distinct from CUDA allocations."""
    if sys.platform in ("linux", "darwin"):
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss * (1024 if sys.platform == "linux" else 1)
    if sys.platform == "win32":
        try:
            import psutil
        except ImportError:
            return None
        return psutil.Process().memory_info().peak_wset
    return None


def _environment(cuda):
    gpu = None
    if cuda is not None:
        p = torch.cuda.get_device_properties(cuda)
        gpu = dict(
            device=str(cuda),
            name=p.name,
            compute_capability=[p.major, p.minor],
            total_memory_bytes=p.total_memory,
            multiprocessors=p.multi_processor_count,
        )
    return dict(
        os=platform.system(),
        cpu=platform.processor() or platform.machine(),
        torch_threads=torch.get_num_threads(),
        python=platform.python_version(),
        astrafit=af.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        sympy=sympy.__version__,
        torch=str(torch.__version__),
        torch_cuda=torch.version.cuda,
        gpu=gpu,
    )


def _outputs(fit):
    return dict(
        coefficients=np.array([fit.coefficients[k] for k in sorted(fit.coefficients)]),
        intrinsic_scatter=np.array(fit.intrinsic_scatter),
        log_likelihood=np.array(fit.log_likelihood),
        joint_log_likelihood=np.array(fit.joint_log_likelihood),
        standard_errors=fit.standard_errors.to_numpy(),
        forecasts=fit.predictions[["measured_mean", "measured_sd"]].to_numpy(),
        latent_means=fit.latent_means.to_numpy(),
    )


def _compare(values, reference):
    errors = {}
    for key, x in values.items():
        diff = np.abs(x - reference[key])
        errors[key] = float(diff.max()) if np.isfinite(diff).all() else None
    return dict(
        max_absolute_difference=errors,
        passed=all(
            errors[k] is not None and np.allclose(x, reference[k], **TOLERANCE)
            for k, x in values.items()
        ),
    )


def _measure(data, samples, device, warmups, repeats, reference=None):
    cuda = device.type == "cuda"
    records = []
    warmup_converged = True
    for i in range(-warmups, repeats):
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        fit = af.fit(EQUATION, data, device=str(device), samples=samples, **OPTIONS)
        if cuda:
            torch.cuda.synchronize(device)
        duration = perf_counter() - start
        if torch.device(fit.device) != device or fit._engine.x.device != device:
            raise RuntimeError(f"Fit did not use requested device {device}")
        if i < 0:
            warmup_converged &= fit.converged
        else:
            values = _outputs(fit)
            if reference is None:
                reference = values
            row = dict(
                seconds=duration,
                converged=fit.converged,
                process_peak_rss_bytes=_process_peak_bytes(),
                iterations=fit.diagnostics["iterations"],
                gradient=fit.diagnostics["gradient"],
                message=fit.diagnostics["message"],
                warnings=fit.diagnostics["warnings"],
                coefficients=fit.coefficients,
                intrinsic_scatter=fit.intrinsic_scatter,
                log_likelihood=fit.log_likelihood,
                joint_log_likelihood=fit.joint_log_likelihood,
                vs_first_cpu=_compare(values, reference),
            )
            if cuda:
                row.update(
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                )
            records.append(row)
        # Release the fit and its tensors before resetting peak memory counters.
        del fit
    return (
        dict(
            warmup_converged=warmup_converged,
            passed=warmup_converged
            and all(r["converged"] and r["vs_first_cpu"]["passed"] for r in records),
            median_seconds=median(r["seconds"] for r in records),
            repeats=records,
        ),
        reference,
    )


def run(cuda=None, *, quick=False, warmups=1, repeats=3):
    settings = dict(
        equation=EQUATION,
        options=OPTIONS,
        dtype="float64",
        quick=quick,
        warmups=warmups,
        repeats=repeats,
        tolerance=TOLERANCE,
        timing="Wall seconds for af.fit, synchronized on CUDA. CPU runs first.",
        memory=(
            "CUDA allocator peaks per fit, including cached blocks in reserved bytes. "
            "Host peak RSS is cumulative for the entire process, null if unavailable."
        ),
    )
    workloads = []
    samples = 64 if quick else 512
    example = Path(__file__).resolve().parents[1] / "examples" / "synthetic_data.csv"
    for source, data in [
        ("examples/synthetic_data.csv", pd.read_csv(example)),
        ("generate_data(seed=42)", generate_data(480 if quick else 1024, seed=42)),
    ]:
        cpu, reference = _measure(data, samples, torch.device("cpu"), warmups, repeats)
        row = dict(source=source, rows=len(data), samples=samples, cpu=cpu, passed=cpu["passed"])
        if cuda is not None:
            gpu, _ = _measure(data, samples, cuda, warmups, repeats, reference)
            row["cuda"] = gpu
            row["passed"] &= gpu["passed"]
            if row["passed"]:
                row["speedup_cpu_over_cuda"] = cpu["median_seconds"] / gpu["median_seconds"]
        workloads.append(row)
    return dict(
        environment=_environment(cuda),
        settings=settings,
        workloads=workloads,
        passed=all(row["passed"] for row in workloads),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto (default), cpu, cuda or cuda:N")
    parser.add_argument("--quick", action="store_true", help="64 nodes, smaller second workload")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, help="Default 3, or 2 with --quick")
    parser.add_argument("--threads", type=int, default=1, help="Torch CPU threads (default 1)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repeats = args.repeats if args.repeats is not None else (2 if args.quick else 3)
    if min(args.warmups, repeats, args.threads) < 1:
        parser.error("warmups, repeats and threads must all be positive")
    try:
        cuda = _accelerator(args.device)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    torch.set_num_threads(args.threads)
    report = run(cuda, quick=args.quick, warmups=args.warmups, repeats=repeats)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8", newline="\n")
    else:
        print(text, end="")
    if not report["passed"]:
        sys.exit("Convergence or numerical agreement failed. Inspect the report.")


if __name__ == "__main__":
    main()
