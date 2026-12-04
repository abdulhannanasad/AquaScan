import numpy as np

from serving.drift import DriftMonitor, build_reference, image_features, psi


def _reference(seed: int = 0, n: int = 1000) -> dict:
    rng = np.random.default_rng(seed)
    return build_reference(
        {
            "brightness": rng.normal(0.45, 0.10, n),
            "contrast": rng.normal(0.20, 0.05, n),
            "blue_red_ratio": rng.normal(0.10, 0.10, n),
            "green_red_ratio": rng.normal(0.00, 0.10, n),
            "flood_probability": rng.beta(2, 2, n),
            "water_coverage": rng.uniform(0, 60, n),
        }
    )


def _feed(monitor: DriftMonitor, rng, n: int, shift: float = 0.0) -> None:
    for _ in range(n):
        monitor.add(
            {
                "brightness": rng.normal(0.45 + shift, 0.10),
                "contrast": rng.normal(0.20, 0.05),
                "blue_red_ratio": rng.normal(0.10 + shift, 0.10),
                "green_red_ratio": rng.normal(0.00, 0.10),
                "flood_probability": rng.beta(2, 2),
                "water_coverage": rng.uniform(0, 60),
            }
        )


def test_psi_is_zero_for_identical_distributions_and_grows_with_shift():
    expected = [0.2] * 5
    assert psi(expected, [20, 20, 20, 20, 20]) < 1e-9
    assert psi(expected, [40, 30, 20, 10, 0]) > 0.25


def test_reference_fractions_sum_to_one():
    ref = _reference()
    for feature in ref["features"].values():
        assert abs(sum(feature["fractions"]) - 1.0) < 1e-9
        assert len(feature["fractions"]) == len(feature["edges"]) + 1


def test_no_false_alarms_on_in_distribution_traffic():
    """Across many independent windows of 60 samples, the alert threshold is essentially never crossed."""
    ref = _reference()
    false_alarms = 0
    for seed in range(40):
        monitor = DriftMonitor(ref, window=200, min_samples=50, eval_every=1000)
        _feed(monitor, np.random.default_rng(1000 + seed), 60)
        false_alarms += monitor.report()["drift_detected"]
    assert false_alarms == 0


def test_shifted_traffic_is_detected():
    monitor = DriftMonitor(_reference(), window=200, min_samples=50, eval_every=1000)
    _feed(monitor, np.random.default_rng(1), 80, shift=0.25)
    report = monitor.report()
    assert report["drift_detected"] is True
    assert {"brightness", "blue_red_ratio"} <= set(report["drifted_features"])
    assert report["status"] == "drift"


def test_status_transitions():
    assert DriftMonitor(None).report()["status"] == "no_reference"
    monitor = DriftMonitor(_reference(), min_samples=50, eval_every=1000)
    assert monitor.report()["status"] == "collecting"
    _feed(monitor, np.random.default_rng(2), 60)
    assert monitor.report()["status"] in {"ok", "warn"}


def test_add_returns_a_report_only_when_an_evaluation_is_due():
    monitor = DriftMonitor(_reference(), min_samples=2, eval_every=3)
    assert monitor.add({"brightness": 0.4}) is None
    assert monitor.add({"brightness": 0.4}) is None
    assert monitor.add({"brightness": 0.4}) is not None


def test_image_features_are_resolution_independent_and_sensible():
    rng = np.random.default_rng(0)
    small = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    big = np.kron(small, np.ones((4, 4, 1), dtype=np.uint8))  # same picture, 4x the pixels
    a, b = image_features(small), image_features(big)
    assert all(abs(a[k] - b[k]) < 0.02 for k in a)
    dark = (small * 0.3).astype(np.uint8)
    assert image_features(dark)["brightness"] < a["brightness"]
