from unittest.mock import patch

from tilelang import language as T

from tile_kernels.quant.common import _get_best_vectorize_size, get_best_vectorize_size


def test_vectorize_size_cache_tracks_device_capability():
    _get_best_vectorize_size.cache_clear()
    try:
        with patch("torch.cuda.get_device_capability", return_value=(9, 0)):
            assert get_best_vectorize_size(T.float32) == 4
        with patch("torch.cuda.get_device_capability", return_value=(10, 0)):
            assert get_best_vectorize_size(T.float32) == 8
    finally:
        _get_best_vectorize_size.cache_clear()
