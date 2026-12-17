"""Reconstructed Infogram and GNInfogram selectors for DamageDetectionTDA.

Place this file next to symulacja_py.py and run

    python infograms.py --workers 8

This writes both matrices to infogram_results/ and checks them against results/.
Add --export-profiles to create the 198 CSVs expected by TDASignaltools.
Requires NumPy and SciPy (tested with Python 3.12, NumPy 2.3.5, SciPy 1.17.0).

For a single 25 kHz, one-second record, use infogram(x, gn=False) or
infogram_selectors(x) for both 256-component band masks.

The Infogram and GNInfogram follow Antoni (2016) and Hebda-Sobkowicz et al.
(2022). The two AR passes and mask encoding were inferred from archived
selectors. This is a reconstruction for DamageDetectionTDA at 50a1eb0.
"""
import argparse
import os
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy import fft, linalg, signal
from scipy.spatial.distance import cdist
from scipy.stats import levy_stable


SAMPLE_RATE = 25_000
METHODS = ("Infogram", "GNInfogram")
# Each row partitions the Nyquist range into equally wide bands.
_SPLITS = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64])
_ROW = np.repeat(np.arange(len(_SPLITS)), _SPLITS)
_BAND = np.concatenate([np.arange(count) for count in _SPLITS])
_LEFT = 192 * _BAND // _SPLITS[_ROW]
_RIGHT = 192 * (_BAND + 1) // _SPLITS[_ROW]
# Column-major maximum on the 12 x 192 map, with one entry per distinct band.
_ORDER = np.lexsort((_ROW, _LEFT))
BANDS_HZ = np.column_stack((_LEFT, _RIGHT)) * (SAMPLE_RATE / 2) / 192


def _profiles():
    bins = np.arange(192)
    masks = (bins >= _LEFT[:, None]) & (bins < _RIGHT[:, None])
    values = signal.resample_poly(masks.astype(float), 4, 3, axis=1,
                                  window=("kaiser", 5.0)).clip(0, 1)
    # The archived full-band convention has no boundary transients.
    values[0] = 1.0
    return np.array([[float(f"{v:.5g}") for v in row] for row in values])


# These are all possible masks, computed from geometry alone.
PROFILES = _profiles()
PROFILES.setflags(write=False)
BANDS_HZ.setflags(write=False)


def _filters():
    low = signal.firwin(17, 0.4) * np.exp(2j * np.pi * np.arange(17) / 8)
    k = np.arange(1, 17)
    high = low[(-k) % 16] * (-1.0) ** k
    phase = 2j * np.pi * np.arange(25)
    first = signal.firwin(25, 2 / 3 * 0.4) * np.exp(phase / 12)
    thirds = (first, first * np.exp(phase / 6), first * np.exp(phase / 3))
    # A leading zero aligns downsampling with lfilter(...)[d-1::d].
    return tuple(np.r_[0.0, h] for h in (low, high, *thirds))


_FILTERS = _filters()


def _whiten(x):
    """Fit one AR(100) prediction-error filter and discard its transient."""
    x = x - x.mean()
    nfft = fft.next_fast_len(x.size + 101, real=True)
    ac = fft.irfft(abs(fft.rfft(x, nfft)) ** 2, nfft)[:101]
    a = np.r_[1.0, linalg.solve_toeplitz(ac[:100], -ac[1:])]
    return signal.lfilter(a, [1.0], x)[100:]


@lru_cache(maxsize=32)
def _window(n):
    return np.hanning(n + 2)[1:-1]


def _negentropy(x):
    mean = x.mean(axis=-1, keepdims=True)
    if np.any(mean <= 0) or not np.isfinite(mean).all():
        raise ValueError("Undefined negentropy for an empty or non-finite spectrum")
    z = x / mean
    z[z <= 0] = np.finfo(float).eps
    return (z * np.log(z)).mean(axis=-1)


def _score(y):
    """SE and SES negentropies for all bands of equal length."""
    se = abs(y) ** 2  # At the root y is real, with no Hilbert transform.
    n = se.shape[-1]
    even = n + n % 2
    centered = (se - se.mean(axis=-1, keepdims=True)) * _window(n) / n
    # Keep DC after windowing, exclude Nyquist.
    ses = abs(fft.rfft(centered, n=even, axis=-1)[..., :even // 2])
    return np.stack((_negentropy(se), _negentropy(ses)))


def _decimate(y, taps, factor):
    filtered = signal.upfirdn(taps, y, down=factor, axis=-1)
    return filtered[:, 1:1 + y.shape[-1] // factor]


def partial_maps(x):
    """Return SE and SES scores with shape (2, 220), in BANDS_HZ order."""
    x = np.asarray(x)
    if x.shape != (SAMPLE_RATE,) or x.dtype.kind not in "iuf":
        raise ValueError("Expected a real, one-dimensional array of 25,000 samples")
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all() or np.ptp(x) == 0:
        raise ValueError("Expected a finite, nonconstant signal")

    x = _whiten(_whiten(x))
    parents = (x - x.mean())[None, :]
    rows = [_score(parents)]
    low, high, *thirds = _FILTERS
    for level in range(6):
        left = _decimate(parents, low, 2)
        right = _decimate(parents, high, 2)
        right[:, ::2] *= -1
        # Interleave lower/upper children of each parent in frequency order.
        binary = np.stack((_score(left[:, 16:]), _score(right[:, 15:])), axis=2)
        rows.append(binary.reshape(2, -1))
        if level < 5:
            tri = np.stack([_decimate(parents, taps, 3) for taps in thirds], axis=1)
            rows.append(_score(tri[..., 16:]).reshape(2, -1))
            # Children retain the transient for the next filtering stage.
            parents = np.stack((left, right), axis=1).reshape(-1, left.shape[-1])
    return np.concatenate(rows, axis=1)


def band_indices(x):
    """Return the winning band IDs in (Infogram, GNInfogram) order."""
    se, ses = partial_maps(x)
    if se.max() <= 0 or ses.max() <= 0:
        raise ValueError("Cannot normalize a zero map")
    arithmetic = (se + ses) / 2
    geometric = np.sqrt((se / se.max()) * (ses / ses.max()))
    return tuple(int(_ORDER[np.argmax(score[_ORDER])])
                 for score in (arithmetic, geometric))


def infogram_selectors(x):
    """Compute both 256-coordinate masks from one common filter bank."""
    return PROFILES[list(band_indices(x))]


def infogram(x, gn=False):
    """Compute one band mask. Select GNInfogram with gn=True."""
    return infogram_selectors(x)[1 if gn else 0]


# Monte Carlo experiment for the two reference power matrices.
ROOT = Path(__file__).resolve().parent
ALPHAS = np.linspace(1.6, 2.0, 9)
AMPLITUDES = np.linspace(5, 9, 9)
N = 1000


@lru_cache(maxsize=10)
def _impulses(amplitude):
    """The deterministic term of TDASignaltools.create_signal, once per B."""
    from symulacja_py import impsim
    return 2 * impsim(SAMPLE_RATE, SAMPLE_RATE, 30, amplitude, 5000, 1500, 0)


def create_signal(alpha, impulse_amplitude, seed):
    """Use the original generator's signal, noise scale and integer seed."""
    noise = levy_stable.rvs(alpha, 0, 0, 1, SAMPLE_RATE, random_state=int(seed))
    return _impulses(impulse_amplitude) + noise


def _groups():
    # Keep the original seed offsets even for short validation runs.
    yield 0.0, 0                 # training
    yield 0.0, N                 # calibration
    for amplitude in AMPLITUDES:
        yield amplitude, int(2 * N * (amplitude + 1))
    yield 0.0, 2 * N             # additional noise-only controls


def _batch(job):
    i, j, amp, base, start, stop = job
    ids = [band_indices(create_signal(ALPHAS[i], amp, base + k))
           for k in range(start, stop)]
    return i, j, start, ids


def simulate(n, workers):
    """Stream signals through both selectors and retain only their band IDs."""
    if not 1 <= n <= N:
        raise ValueError(f"Expected 1..{N} draws per group")
    groups = list(_groups())
    ids = np.empty((len(ALPHAS), len(groups), n, 2), dtype=np.int16)
    jobs = ((i, j, amp, base, k, min(k + 25, n))
            for i in range(len(ALPHAS)) for j, (amp, base) in enumerate(groups)
            for k in range(0, n, 25))
    done = 0
    with get_context("spawn").Pool(workers) as pool:
        for i, j, start, values in pool.imap_unordered(_batch, jobs):
            ids[i, j, start:start + len(values)] = values
            done += len(values)
            if done % 5000 == 0 or done == ids.size // 2:
                print(f"{done:,}/{ids.size // 2:,} signals", flush=True)
    return ids


def calibrate(bands):
    """Calculate all L1 distances and the strict, linearly calibrated test."""
    center = PROFILES[bands[0]].mean(axis=0)
    # A given mask has the same distance at every occurrence.
    distances = cdist(center[None, :], PROFILES, metric="cityblock")[0][bands]
    threshold = np.quantile(distances[1], 0.95, method="linear")
    return threshold, distances > threshold


def export_profiles(ids, directory):
    """Optional legacy input files. Omit the extra noise-only controls."""
    directory.mkdir(exist_ok=False)
    suffixes = ["training0", "training1"] + [f"_amp{b}" for b in AMPLITUDES]
    for m, method in enumerate(METHODS):
        for i, alpha in enumerate(ALPHAS):
            for j, suffix in enumerate(suffixes):
                name = f"{method.lower()}_alpha{alpha}{suffix}.csv"
                np.savetxt(directory / name, PROFILES[ids[i, j, :, m]],
                           fmt="%.5g", delimiter=",")


def report(ids):
    """Write new matrices separately. Read reference results only for validation."""
    if ids.shape != (len(ALPHAS), len(AMPLITUDES) + 3, N, len(METHODS)):
        raise ValueError("Reference comparison requires the full simulation")
    output = ROOT / "infogram_results"
    output.mkdir(exist_ok=True)
    reference = ROOT / "results"
    if output.samefile(reference):
        raise ValueError("Output directory points to the original results")
    mismatches = 0
    for m, method in enumerate(METHODS):
        tests = [calibrate(row[:, :, m]) for row in ids]
        power = np.array([r[2:-1].mean(axis=1) for _, r in tests])
        false_alarms = sum(r[-1].sum() for _, r in tests)
        name = f"{N}iterations_l1-metric_{method}_test_powers.txt"
        np.savetxt(output / name, power)
        expected = np.loadtxt(reference / name)
        if expected.shape != power.shape:
            raise ValueError(f"Unexpected reference shape for {method}")
        bad = np.count_nonzero(power != expected)
        mismatches += bad
        print(f"{method}: power {power.mean():.6%}, "
              f"false alarms {false_alarms}/{len(ALPHAS) * N}, "
              f"matches {power.size - bad}/{power.size}")
    if mismatches:
        raise SystemExit(f"{mismatches} mismatches. Inspect {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--export-profiles", action="store_true",
                        help="also create Gener_data2/ for the legacy scripts")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    legacy = ROOT / "Gener_data2"
    if args.export_profiles and legacy.exists():
        parser.error("Gener_data2 already exists. Omit --export-profiles to preserve it.")
    selected = simulate(N, args.workers)
    report(selected)
    if args.export_profiles:
        export_profiles(selected, legacy)
