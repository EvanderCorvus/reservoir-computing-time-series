#!/usr/bin/env python3
"""
Generate a toy multivariate time series of mixed sinusoids.

Each output channel is the sum of several sinusoids with different
amplitudes, frequencies, and phases, optionally corrupted by Gaussian
noise. The result is written as a CSV with columns:

    t, ch1, ch2, ch3, ...

The series is meant as a stress test for the multi-scale RG features
in FinanceMarketsPredictor: each channel mixes a slow, mid, and fast
component, so a coarse-graining stack should be able to separate them.

Usage
-----
    python scripts/gen_toy_data.py
    python scripts/gen_toy_data.py --length 4096 --noise 0.05 --seed 7
    python scripts/gen_toy_data.py --channels 3 --components 3 \\
        --output data/toy_sinusoids.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sinusoid:
    amplitude: float
    frequency: float  # cycles per sample
    phase: float      # radians

    def at(self, t: float) -> float:
        return self.amplitude * math.sin(2.0 * math.pi * self.frequency * t + self.phase)


def sample_components(rng: random.Random, n: int) -> list[Sinusoid]:
    """Draw `n` sinusoids spanning slow → fast bands.

    The frequency range is split into `n` log-spaced bands; one component
    is drawn per band so the channel always has structure at multiple
    scales. Amplitudes decay with frequency (pink-ish), phases uniform.
    """
    f_lo, f_hi = 1.0 / 256.0, 1.0 / 4.0  # 1 cycle per 256 samples ... 1 per 4
    log_lo, log_hi = math.log(f_lo), math.log(f_hi)
    band = (log_hi - log_lo) / n

    components = []
    for k in range(n):
        f_band_lo = math.exp(log_lo + k * band)
        f_band_hi = math.exp(log_lo + (k + 1) * band)
        freq = rng.uniform(f_band_lo, f_band_hi)
        amp = rng.uniform(0.4, 1.0) / (1.0 + freq * 8.0)  # taper highs
        phase = rng.uniform(0.0, 2.0 * math.pi)
        components.append(Sinusoid(amp, freq, phase))
    return components


def build_channels(rng: random.Random, n_channels: int, n_components: int) -> list[list[Sinusoid]]:
    return [sample_components(rng, n_components) for _ in range(n_channels)]


def render(channels: list[list[Sinusoid]], length: int, noise: float, rng: random.Random) -> list[list[float]]:
    rows = []
    for t in range(length):
        row = [float(t)]
        for components in channels:
            value = sum(c.at(t) for c in components)
            if noise > 0.0:
                value += rng.gauss(0.0, noise)
            row.append(value)
        rows.append(row)
    return rows


def write_csv(rows: list[list[float]], n_channels: int, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    header = ["t"] + [f"ch{i + 1}" for i in range(n_channels)]
    with output.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in rows:
            writer.writerow([f"{v:.8f}" for v in row])


def describe(channels: list[list[Sinusoid]]) -> str:
    lines = []
    for i, components in enumerate(channels, start=1):
        parts = [f"A={c.amplitude:.3f} f={c.frequency:.4f} φ={c.phase:.3f}" for c in components]
        lines.append(f"  ch{i}: " + " + ".join(parts))
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--length", type=int, default=2048, help="number of samples (default: 2048)")
    parser.add_argument("--channels", type=int, default=3, help="number of output channels (default: 3)")
    parser.add_argument("--components", type=int, default=3, help="sinusoids summed per channel (default: 3)")
    parser.add_argument("--noise", type=float, default=0.0, help="Gaussian noise std added per sample (default: 0)")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed (default: 0)")
    parser.add_argument("--output", type=Path, default=Path("data/toy_sinusoids.csv"), help="output CSV path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.length <= 0:
        raise SystemExit("--length must be positive")
    if args.channels <= 0:
        raise SystemExit("--channels must be positive")
    if args.components <= 0:
        raise SystemExit("--components must be positive")
    if args.noise < 0.0:
        raise SystemExit("--noise must be non-negative")

    rng = random.Random(args.seed)
    channels = build_channels(rng, args.channels, args.components)
    rows = render(channels, args.length, args.noise, rng)
    write_csv(rows, args.channels, args.output)

    print(f"Wrote {args.length} samples × {args.channels} channels → {args.output}")
    print("Components:")
    print(describe(channels))


if __name__ == "__main__":
    main()
