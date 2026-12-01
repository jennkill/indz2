import pytest
import numpy as np
from src.hybrid_generator import HybridStructureGenerator
from src.wfc_detailer import TILE_WALL


def test_typical_generation():
    """Типовий випадок: карта 60x40 має містити кімнати та 100% зв'язність."""
    gen = HybridStructureGenerator(width=60, height=40, seed=42)
    res = gen.generate()
    assert len(res["rooms"]) >= 4
    assert res["is_connected"] is True
    assert res["final_grid"].shape == (40, 60)


def test_minimal_boundary_size():
    """Граничний випадок: мінімально допустимий розмір карти 12x12."""
    gen = HybridStructureGenerator(width=12, height=12, seed=1)
    res = gen.generate()
    assert res["is_connected"] is True


def test_degenerate_too_small():
    """Вироджений випадок: занадто мала карта має викликати ValueError."""
    with pytest.raises(ValueError):
        HybridStructureGenerator(width=8, height=8, seed=1)


def test_determinism_with_seed():
    """Перевірка відтворюваності: однаковий seed дає ідентичну карту."""
    g1 = HybridStructureGenerator(50, 50, seed=123).generate()["final_grid"]
    g2 = HybridStructureGenerator(50, 50, seed=123).generate()["final_grid"]
    assert np.array_equal(g1, g2)


def test_perimeter_sealed():
    """Перевірка цілісності: прохідні клітинки не виходять за межі зовнішнього периметра."""
    res = HybridStructureGenerator(50, 50, seed=7).generate()
    grid = res["final_grid"]
    borders = np.concatenate([grid[0, :], grid[-1, :], grid[:, 0], grid[:, -1]])
    assert np.all((borders == 0) | (borders == TILE_WALL))
