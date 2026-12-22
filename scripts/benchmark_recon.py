"""Time and peak memory of shipped reconstruction plugins on virtual acquisitions.

Each case is scanned once, kept under --work, then reconstructed in a fresh
process per repeat. CUDA runs use an explicit reconstruction device and BART
stream count. GPU memory is sampled for the replay process with nvidia-smi,
including BART's own allocations, and is a lower bound on transient peaks.

Examples
--------
::

    python scripts/benchmark_recon.py --work /tmp/bench --out one.json \
        --device cuda:0 --streams 1 --cases epi2d-fmri epi3d-R2x2
    python scripts/benchmark_recon.py --work /tmp/bench --out two.json \
        --device cuda:0 --streams 2 --cases epi2d-fmri epi3d-R2x2 \
        --compare one.json --figure bench.png

The default limits are a virtual 7 T fixture, not a scanner certification.
Supply --limits with the target scanner's exported limits block for a
site-specific virtual acquisition. Keep the same work directory for the two
stream counts so both reconstruct exactly the same raw data. New acquisitions
use the independent scanner installed in a compatible pinned environment;
pass --scanner /path/to/venv/bin/pulserver-virtual-scanner, or put it on PATH.
Replaying cached data requires no scanner installation.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SEQUENCES = ROOT / "src" / "pulserver" / "_zoo" / "sequences"
RECON = ROOT / "src" / "pulserver" / "_zoo" / "recon"

#: The virtual 7 T fixture of grad_layout_timing.py, with an orientation margin.
LIMITS = {
    "max_grad": 40.0,
    "grad_unit": "mT/m",
    "max_slew": 150.0,
    "slew_unit": "T/m/s",
    "B0": 7.0,
    "design_max_grad": 40.0 / 3**0.5,
    "design_max_slew": 150.0 / 3**0.5,
}

#: ``name: (sequence plugin, reconstruction plugin, protocol, coil)``.
CASES = {
    "gre2d": ("gre2d", "pics", {"nx": 192, "ny": 192, "nslices": 8}, "head8/head32"),
    "gre2d-R2": (
        "gre2d",
        "pics",
        {"nx": 192, "ny": 192, "nslices": 8, "Ry": 2},
        "head8/head32",
    ),
    "gre3d": (
        "gre3d",
        "pics_wave",
        {"nx": 128, "ny": 128, "nslices": 32},
        "head8/head32",
    ),
    "radial2d": (
        "gre_radial2d",
        "pics_noncart",
        {"nx": 192, "nslices": 8},
        "head8/head32",
    ),
    "spiral2d": (
        "gre_spiral2d",
        "pics_noncart",
        {"nx": 192, "nslices": 8, "num_shots": 16},
        "head8/head32",
    ),
    "spirals3d": (
        "gre_stack_of_spirals3d",
        "pics_noncart",
        {"nx": 128, "nslices": 32, "num_shots": 16},
        "head8/head32",
    ),
    "stars3d": (
        "gre_stack_of_stars3d",
        "pics_noncart",
        {"nx": 128, "nslices": 32},
        "head8/head32",
    ),
    "epi2d-mb2-fmri": (
        "epi2d",
        "epi_2d",
        {"nx": 96, "ny": 96, "nslices": 12, "num_frames": 10, "multiband": 2},
        "head8/head32",
    ),
    "epi2d-fmri": (
        "epi2d",
        "epi_2d",
        {"nx": 96, "ny": 96, "nslices": 12, "num_frames": 10, "Ry": 2},
        "head8/head32",
    ),
    # The undersampled 3D protocol in tests/test_zoo_evaluation.py.
    "epi3d-R2x2": (
        "epi3d",
        "epi_3d",
        {"nx": 64, "ny": 64, "nslices": 16, "Ry": 2, "Rz": 2},
        "head8/head32",
    ),
}


def scan(
    name: str,
    work: Path,
    limits: str,
    device: str | None,
    scanner: str | None = None,
) -> tuple[Path, Path]:
    """Scan once; reuse raw data only under an identical protocol and limits."""
    from pulserver.protocol._wire import PROTOCOL_BEGIN, PROTOCOL_END

    plugin, _, protocol, coil = CASES[name]
    directory = work / name
    raw, store = directory / "raw.h5", directory / "designs"
    lines = "\n".join(f"{key}: {value}" for key, value in protocol.items())
    block = f"{PROTOCOL_BEGIN}\n{lines}\n{PROTOCOL_END}\n"
    if raw.is_file():
        for path, content in (
            (directory / "limits.txt", limits),
            (directory / "protocol.txt", block),
        ):
            if not path.is_file() or path.read_text() != content:
                raise RuntimeError(
                    f"{name}: cached acquisition uses different inputs; use a new --work"
                )
        if not store.is_dir():
            raise RuntimeError(f"{name}: cached acquisition's design store is missing")
        return raw, store

    executable = shutil.which(scanner or "pulserver-virtual-scanner")
    if executable is None:
        raise RuntimeError(
            "New acquisitions require pulserver-virtual-scanner in a compatible "
            "environment; pass --scanner /path/to/venv/bin/pulserver-virtual-scanner. "
            "Existing cached series can be replayed without the scanner."
        )
    # The scanner process runs from the case directory, not the caller's cwd.
    executable = str(Path(executable).resolve())
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "limits.txt").write_text(limits)
    (directory / "protocol.txt").write_text(block)
    command = [
        executable,
        "scan",
        "--plugins",
        str(SEQUENCES),
        "--plugin",
        plugin,
        "--protocol",
        str(directory / "protocol.txt"),
        "--limits",
        str(directory / "limits.txt"),
        "--store",
        str(store),
        "--mrd",
        str(raw),
        "--coil",
        coil,
        "--phantom",
        "brainweb",
        "--spacing",
        "2",
    ]
    if device is not None:
        command.extend(("--device", device))
    try:
        subprocess.run(command, check=True, cwd=directory)  # noqa: S603 -- this script's own command
    except subprocess.CalledProcessError:
        raw.unlink(missing_ok=True)
        raise
    return raw, store


def _replay_worker(argv: list[str]) -> int:
    import resource

    from pulserver._threads import serial_blas

    serial_blas()

    import bartorch
    import ismrmrd
    import torch

    from pulserver.recon import load_recon_plugin, write_reconstruction_outputs
    from pulserver.recon._runtime.offline import _FileConnection

    raw, store, plugin, output, device_name, streams = argv
    device = torch.device("cuda:0" if device_name == "cuda" else device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available() or not bartorch.cuda_available():
            raise RuntimeError(
                "CUDA reconstruction requires a CUDA-enabled torch and BARTorch"
            )
        torch.cuda.set_device(device)
        bartorch.set_cuda_streams(int(streams))
        torch.cuda.synchronize(device)

    start = time.perf_counter()
    dataset = ismrmrd.Dataset(raw, "dataset", create_if_needed=False, mode="r")
    try:
        for _ in _FileConnection(dataset)._items():
            pass
    finally:
        dataset.close()
    read = time.perf_counter() - start

    recon = load_recon_plugin(Path(plugin))
    start = time.perf_counter()
    items = recon.reconstruct_file(
        raw,
        store=store,
        device=str(device) if device.type == "cuda" else None,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    status = write_reconstruction_outputs(items, Path(output))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    print(f"BENCH {elapsed:.3f} {read:.3f} {peak:.3f}", flush=True)
    return status


def _sample_vram(executable: str, pid: int) -> float | None:
    """Return a process's summed GPU memory in GiB, or None if not queryable."""
    result = subprocess.run(  # noqa: S603 -- executable resolved by shutil.which
        [
            executable,
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=3,
    )
    found = []
    for line in result.stdout.splitlines():
        fields = line.split(",")
        if len(fields) == 2 and fields[0].strip() == str(pid):
            try:
                found.append(float(fields[1]))
            except ValueError:
                return None
    return sum(found) / 1024 if found else None


def replay(
    name: str, raw: Path, store: Path, output: Path, device: str, streams: int
) -> dict[str, Any]:
    """Replay once; measure time, host RSS and sampled process GPU memory."""
    output.mkdir(parents=True, exist_ok=False)
    plugin = RECON / f"{CASES[name][1]}.py"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "_replay_worker",
        str(raw),
        str(store),
        str(plugin),
        str(output),
        device,
        str(streams),
    ]
    executable = shutil.which("nvidia-smi") if device.startswith("cuda") else None
    peak_vram = None
    start = time.perf_counter()
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        with subprocess.Popen(command, stdout=stdout, stderr=stderr) as process:  # noqa: S603 -- this script's own command
            while executable is not None and process.poll() is None:
                try:
                    memory = _sample_vram(executable, process.pid)
                    if memory is not None:
                        peak_vram = max(peak_vram or 0.0, memory)
                except (OSError, subprocess.SubprocessError):
                    executable = None
                time.sleep(0.15)
            status = process.wait()
        wall = time.perf_counter() - start
        stdout.seek(0)
        stderr.seek(0)
        if status != 0:
            raise RuntimeError(
                f"{name} replay failed:\n{stderr.read().decode(errors='replace')[-4000:]}"
            )
        line = next(
            line
            for line in stdout.read().decode(errors="replace").splitlines()
            if line.startswith("BENCH")
        )
    _, recon_s, read_s, peak_gib = line.split()
    images = output / "images.h5"
    if not images.is_file():
        raise RuntimeError(f"{name} replay emitted no images")
    return {
        "recon_s": float(recon_s),
        "read_s": float(read_s),
        "process_s": wall,
        "peak_gib": float(peak_gib),
        "peak_vram_gib_sampled": peak_vram,
        "image_file": str(images),
    }


def compare_images(reference: Path, candidate: Path) -> dict[str, Any]:
    """Compare corresponding emitted MRD pixel arrays, without rescaling."""
    import bartorch
    import ismrmrd
    import numpy as np
    import torch

    before = ismrmrd.Dataset(
        str(reference), "dataset", create_if_needed=False, mode="r"
    )
    try:
        after = ismrmrd.Dataset(
            str(candidate), "dataset", create_if_needed=False, mode="r"
        )
        try:
            count = before.number_of_images("images")
            if count != after.number_of_images("images") or not count:
                raise RuntimeError(
                    "reconstructions emitted different image counts or no images"
                )
            errors = []
            zero_mismatches = 0
            max_abs_error = 0.0
            for index in range(count):
                left = before.read_image("images", index).data
                right = after.read_image("images", index).data
                if left.shape != right.shape:
                    raise RuntimeError(f"image {index}: different shapes")
                dtype = (
                    np.complex64
                    if np.iscomplexobj(left) or np.iscomplexobj(right)
                    else np.float32
                )
                ref = torch.as_tensor(left.astype(dtype))
                image = torch.as_tensor(right.astype(dtype))
                if not torch.isfinite(ref).all() or not torch.isfinite(image).all():
                    raise RuntimeError(f"image {index}: non-finite pixels")
                max_abs_error = max(max_abs_error, float((image - ref).abs().max()))
                if not ref.any():
                    zero_mismatches += int(bool(image.any()))
                else:
                    error = bartorch.tools.nrmse(ref, image)
                    if not math.isfinite(error):
                        raise RuntimeError(f"image {index}: non-finite NRMSE")
                    errors.append(error)
            return {
                "count": count,
                "max_nrmse": max(errors) if errors else None,
                "max_abs_error": max_abs_error,
                "zero_reference_mismatches": zero_mismatches,
            }
        finally:
            after.close()
    finally:
        before.close()


def figure(results: dict, baseline: dict | None, path: Path) -> None:
    """Draw wall time and peak memory per case, beside the baseline's where given."""
    import matplotlib.pyplot as plt
    import numpy as np

    names = list(results)
    x = np.arange(len(names))
    panels = [
        ("recon_s", "Reconstruction time including MRD input (s)"),
        ("peak_gib", "Peak host memory (GiB)"),
    ]
    if any(row.get("peak_vram_gib_sampled") is not None for row in results.values()):
        panels.append(("peak_vram_gib_sampled", "Sampled GPU memory (GiB)"))
    fig, axes = plt.subplots(
        1, len(panels), figsize=(6 * len(panels), 4.2), constrained_layout=True
    )
    width = 0.38 if baseline else 0.6
    for ax, (key, label) in zip(axes, panels, strict=True):
        after = [results[n].get(key) for n in names]
        after = [v if v is not None else np.nan for v in after]
        if baseline:
            before = [baseline.get(n, {}).get(key) for n in names]
            before = [v if v is not None else np.nan for v in before]
            ax.bar(x - width / 2, before, width, label="before", color="#9aa4b1")
            bars = ax.bar(x + width / 2, after, width, label="after", color="#2f6fd6")
            for bar, b, a in zip(bars, before, after, strict=True):
                if np.isfinite(b) and a > 0:
                    ax.annotate(
                        f"{b / a:.1f}x",
                        (bar.get_x() + bar.get_width() / 2, a),
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
            ax.legend(frameon=False)
        else:
            ax.bar(x, after, width, color="#2f6fd6")
        ax.set_xticks(x, names, rotation=30, ha="right")
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--limits",
        type=Path,
        help="scanner limits block; virtual 7 T fixture by default",
    )
    parser.add_argument(
        "--device", default="cpu", help="reconstruction device: cpu, cuda, cuda:N"
    )
    parser.add_argument("--streams", type=int, choices=(1, 2), default=1)
    parser.add_argument(
        "--scan-device",
        help="simulation device for new acquisitions; automatic if omitted",
    )
    parser.add_argument(
        "--scanner",
        help="independent scanner executable (may be in a separate pinned environment)",
    )
    parser.add_argument("--vram-budget-gib", type=float)
    parser.add_argument(
        "--compare", type=Path, help="baseline JSON from the same raw acquisitions"
    )
    parser.add_argument("--figure", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list selected cases without acquiring or replaying",
    )
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least one")
    if args.device != "cpu" and not (
        args.device == "cuda"
        or (args.device.startswith("cuda:") and args.device[5:].isdigit())
    ):
        parser.error("--device must be cpu, cuda or cuda:N")
    if args.device == "cpu" and args.streams != 1:
        parser.error("--streams 2 requires a CUDA reconstruction device")
    if args.vram_budget_gib is not None and args.vram_budget_gib <= 0:
        parser.error("--vram-budget-gib must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        for name in args.cases:
            print(name, CASES[name], args.device, args.streams, flush=True)
        return 0

    from pulserver.host._blocks import format_limits

    limits = args.limits.read_text() if args.limits else format_limits(LIMITS)
    work = args.work.resolve()
    baseline = json.loads(args.compare.read_text()) if args.compare else None
    results = {}
    for name in args.cases:
        raw, store = scan(name, work, limits, args.scan_device, args.scanner)
        runs = [
            replay(
                name,
                raw,
                store,
                work / name / f"images-{args.out.stem}-{repeat}",
                args.device,
                args.streams,
            )
            for repeat in range(args.repeats)
        ]
        measured = [
            run["peak_vram_gib_sampled"]
            for run in runs
            if run["peak_vram_gib_sampled"] is not None
        ]
        identity = {
            "path": str(raw),
            "size": raw.stat().st_size,
            "mtime_ns": raw.stat().st_mtime_ns,
        }
        result = {
            key: statistics.median(run[key] for run in runs)
            for key in ("recon_s", "read_s", "process_s")
        }
        result.update(
            peak_gib=max(run["peak_gib"] for run in runs),
            peak_vram_gib_sampled=max(measured) if measured else None,
            runs_with_vram_sample=len(measured),
            image_file=runs[0]["image_file"],
            raw=identity,
            device=args.device,
            streams=args.streams,
        )
        if args.vram_budget_gib is not None:
            result["sampled_vram_within_budget"] = (
                max(measured) <= args.vram_budget_gib if measured else None
            )
        if args.device.startswith("cuda") and not measured:
            print(f"{name}: GPU memory unavailable from nvidia-smi", file=sys.stderr)
        if baseline is not None and name in baseline:
            if baseline[name].get("raw") != identity or not baseline[name].get(
                "image_file"
            ):
                raise RuntimeError(
                    f"{name}: baseline and candidate do not use the same cached raw file"
                )
            result["comparison"] = compare_images(
                Path(baseline[name]["image_file"]), Path(result["image_file"])
            )
        results[name] = result
        print(name, result, flush=True)
    if args.out.is_file():
        results = {**json.loads(args.out.read_text()), **results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    if args.figure is not None:
        figure(results, baseline, args.figure)
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_replay_worker":
        raise SystemExit(_replay_worker(sys.argv[2:]))
    raise SystemExit(main())
