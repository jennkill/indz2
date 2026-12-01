import argparse
import random
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from .bsp import generate_bsp_rooms
from .hybrid_generator import HybridStructureGenerator
from .wfc_detailer import (
    TILE_CORRIDOR,
    TILE_DOOR,
    TILE_FLOOR,
    TILE_VOID,
    apply_context_wfc,
)


def generate_naive_bsp_with_wfc(width: int = 60, height: int = 40, seed: int = 42):
    """Класичний наївний BSP + контекстний WFC (без графа Крускала та циклів)."""
    rng = random.Random(seed)
    min_leaf = max(7, min(width, height) // 5)
    min_room = max(4, min_leaf - 4)
    rooms = generate_bsp_rooms(width, height, min_leaf, min_room, rng)

    grid = np.zeros((height, width), dtype=np.int32)
    for r in rooms:
        grid[r.y : r.y + r.h, r.x : r.x + r.w] = TILE_FLOOR

    for i in range(len(rooms) - 1):
        x1, y1 = rooms[i].center
        x2, y2 = rooms[i + 1].center
        for x in range(min(x1, x2), max(x1, x2) + 1):
            if grid[y1, x] == TILE_VOID:
                grid[y1, x] = TILE_CORRIDOR
        for y in range(min(y1, y2), max(y1, y2) + 1):
            if grid[y, x2] == TILE_VOID:
                grid[y, x2] = TILE_CORRIDOR

    final_grid = apply_context_wfc(grid, rooms, rng)
    return final_grid


def compare(width: int = 60, height: int = 40, seed: int = 42, save_path: str = None):
    naive_grid = generate_naive_bsp_with_wfc(width, height, seed)
    hybrid_data = HybridStructureGenerator(width, height, seed).generate()
    hybrid_grid = hybrid_data["final_grid"]

    cmap = ListedColormap(["#1e1e2e", "#cdd6f4", "#89b4fa", "#45475a", "#f9e2af", "#f38ba8"])

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    fig.suptitle(
        f"Порівняння топології при однакових правилах деталізації WFC ({width}x{height}, seed={seed})",
        fontsize=13,
        fontweight="bold",
    )

    c_naive = int(np.sum((naive_grid == TILE_CORRIDOR) | (naive_grid == TILE_DOOR)))
    c_hyb = int(np.sum((hybrid_grid == TILE_CORRIDOR) | (hybrid_grid == TILE_DOOR)))
    saving = round((1 - c_hyb / max(c_naive, 1)) * 100, 1)

    axes[0].imshow(naive_grid, cmap=cmap, vmin=0, vmax=5)
    axes[0].set_title(
        f"1. Базовий підхід (Наївний BSP + WFC)\n"
        f"Довжина коридорів: {c_naive} кл. (надлишкові обходи) | Циклів: 0",
        fontsize=10.5,
    )

    axes[1].imshow(hybrid_grid, cmap=cmap, vmin=0, vmax=5)
    axes[1].set_title(
        f"2. Наш гібрид (BSP + граф Крускала + цикли + WFC)\n"
        f"Довжина коридорів: {c_hyb} кл. (економія {saving}%) | Циклів: {len(hybrid_data['cycle_edges'])}",
        fontsize=10.5,
    )

    for ax in axes:
        ax.set_xlabel("X (клітинки)")
        ax.set_ylabel("Y (клітинки)")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=60)
    parser.add_argument("--height", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", type=str, default=None)
    args = parser.parse_args()
    compare(args.width, args.height, args.seed, args.save)