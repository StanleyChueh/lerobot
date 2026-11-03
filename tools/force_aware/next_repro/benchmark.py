"""30 Hz compute feasibility and signal-processing delays, no physical accuracy."""

import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .model import NextLSTM


def benchmark(output: Path, iterations: int = 500) -> dict:
    """Time TWO full released-size CPU models, input normalization and OR scoring."""
    if output.exists() or iterations < 10:
        raise ValueError("Need new output and at least ten timing iterations")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    models = [NextLSTM().cpu().eval() for _ in range(2)]
    result = {
        "cpu": platform.processor(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "threads": 1,
        "iterations": iterations,
        "hz": 30,
        "weights": "random, NOT trained",
        "scope": "CPU software only; excludes telemetry acquisition, cameras, VLA and OS contention",
        "history": [],
    }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        result["cpu_model"] = next(
            (
                line.split(":", 1)[1].strip()
                for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")
            ),
            "unknown",
        )
    with torch.inference_mode():
        for history in (1, 10, 15, 30, 50):
            streams = [rng.normal(size=(history, 21)).astype(np.float32) for _ in range(2)]
            center, scale = np.zeros(21, np.float32), np.ones(21, np.float32)

            def tick(streams=streams, center=center, scale=scale) -> float:
                scores = []
                for model, stream in zip(models, streams, strict=True):
                    x = torch.from_numpy(((np.stack(list(stream)) - center) / scale)[None])
                    free = model(x).numpy()[0] * np.ones(7, np.float32) + np.zeros(7, np.float32)
                    residual = np.ones(7, np.float32) - free
                    scores.append(float(np.max(np.abs(residual) / np.ones(7, np.float32))))
                return max(scores)

            for _ in range(30):
                tick()
            elapsed = []
            for _ in range(iterations):
                start = time.perf_counter_ns()
                tick()
                elapsed.append((time.perf_counter_ns() - start) / 1e6)
            result["history"].append(
                {
                    "samples": history,
                    "sample_span_s": (history - 1) / 30,
                    "cold_start_s": (history - 1) / 30,
                    "dual_arm_ms_p50_p95_p99": np.quantile(elapsed, [0.5, 0.95, 0.99]).tolist(),
                    "max_ms": max(elapsed),
                    "deadline_misses": sum(t > 1000 / 30 for t in elapsed),
                }
            )
    result["ema_alpha_0.2"] = {
        "low_frequency_delay_s_at_30hz": 4 / 30,
        "half_step_samples": 4,
        "ninety_percent_step_samples": 11,
        "note": "Step samples include the onset sample; threshold/amplitude determines detection delay",
    }
    result["sampling"] = {
        "phase_delay_s_range": [0, 1 / 30],
        "nyquist_hz": 15,
        "short_impacts": "May fall entirely between samples; cannot establish 30 Hz contact adequacy",
    }
    phase = (np.arange(1000) + 0.5) / (1000 * 30)
    result["ideal_sampling_sweep"] = {
        "scope": "Ideal noiseless contact indicator, not NEXT or OpenArm force accuracy",
        "onset_phases": len(phase),
        "persistent_step_delay_ms_p50_p95_max": np.quantile((1 / 30 - phase) * 1000, [0.5, 0.95, 1]).tolist(),
        "pulse_detection_fraction": {
            str(duration): float(np.mean(1 / 30 - phase < duration))
            for duration in (0.005, 0.01, 0.02, 0.033, 0.05)
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    return result
