import threading
import warnings
from types import SimpleNamespace

import pytest

from tile_kernels.testing.pytest import benchmark


@pytest.mark.parametrize(
    'baseline_us, raw_us, expected',
    [
        (20.0, 21.004, False),  # Rounds onto the strict relative threshold.
        (15.0, 15.799, True),  # Rounds up to the minimum absolute increase.
        (20.0, 21.0, False),
        (20.0, 21.01, True),
    ],
)
def test_warning_matches_recorded_regression(monkeypatch, baseline_us, raw_us, expected):
    monkeypatch.setenv('TK_BENCHMARK_REGRESSION_THRESHOLD', '0.05')
    monkeypatch.setenv('TK_BENCHMARK_MIN_DELTA_US', '0.8')
    monkeypatch.setattr(benchmark, '_baselines_dir', lambda config: None)
    monkeypatch.setattr(benchmark, '_load_baselines', lambda folder: {'demo/step[None]': {'time_us': baseline_us}})
    monkeypatch.setattr(benchmark, 'item_source_file', lambda node: None)
    config = SimpleNamespace(getoption=lambda option: None, _benchmark_results=[], _benchmark_results_lock=threading.Lock())
    request = SimpleNamespace(config=config, node=SimpleNamespace())
    record = benchmark.benchmark_record.__wrapped__(request)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        record(kernel='demo', operation='step', params={}, time_us=raw_us)

    results, _, regressions, _, missing = benchmark._detect_regressions(config)
    assert not missing
    assert results[0]['time_us'] == round(raw_us, 2)
    assert bool(regressions) == expected
    assert any(str(w.message).startswith('PERFORMANCE REGRESSION:') for w in caught) == expected
