import argparse
import random
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from .bsp import generate_bsp_rooms
from .graph_builder import build_corridor_graph
from .wfc_detailer import (
    TILE_CORRIDOR,
    TILE_FLOOR,
    TILE_VOID,
    apply_context_wfc,
)


def carve_clean_corridor(grid: np.ndarray, p1, p2, rng: random.Random):
    """Прокладає коридор тільки по порожнечі, не зафарбовуючи підлогу кімнат синім."""
    x1, y1 = p1
    x2, y2 = p2
    if rng.choice([True, False]):
        for x in range(min(x1, x2), max(x1, x2) + 1):
            if grid[y1, x] == TILE_VOID:
                grid[y1, x] = TILE_CORRIDOR
        for y in range(min(y1, y2), max(y1, y2) + 1):
            if grid[y, x2] == TILE_VOID:
                grid[y, x2] = TILE_CORRIDOR
    else:
        for y in range(min(y1, y2), max(y1, y2) + 1):
            if grid[y, x1] == TILE_VOID:
                grid[y, x1] = TILE_CORRIDOR
        for x in range(min(x1, x2), max(x1, x2) + 1):
            if grid[y2, x] == TILE_VOID:
                grid[y2, x] = TILE_CORRIDOR


def visualize_clean_evolution(width: int = 60, height: int = 40, seed: int = 100):
    rng_base = random.Random(seed)
    min_leaf = max(7, min(width, height) // 5)
    min_room = max(4, min_leaf - 4)
    rooms = generate_bsp_rooms(width, height, min_leaf, min_room, rng_base)

    base_grid = np.zeros((height, width), dtype=np.int32)
    for r in rooms:
        base_grid[r.y : r.y + r.h, r.x : r.x + r.w] = TILE_FLOOR

    # --- ВЕРХНІЙ РЯД: Звичайний BSP (фінальний вигляд на 30%, 65% і 100% з'єднань) ---
    naive_steps = []
    n_naive = len(rooms) - 1
    for frac in [0.35, 0.70, 1.0]:
        g = base_grid.copy()
        r_local = random.Random(seed)
        limit = max(1, int(n_naive * frac))
        for i in range(limit):
            carve_clean_corridor(g, rooms[i].center, rooms[i + 1].center, r_local)
        # Приводимо до фінального вигляду (стіни, двері, колони)
        final_g = apply_context_wfc(g, rooms, random.Random(seed))
        naive_steps.append((final_g, int(frac * 100)))

    # --- НИЖНІЙ РЯД: Наш гібридний алгоритм (фінальний вигляд на 35%, 70% і 100%) ---
    mst_edges, cycle_edges = build_corridor_graph(rooms, cycle_ratio=0.30, rng=random.Random(seed))
    all_hybrid_edges = mst_edges + cycle_edges
    hybrid_steps = []
    for frac in [0.35, 0.70, 1.0]:
        g = base_grid.copy()
        r_local = random.Random(seed)
        limit = max(1, int(len(all_hybrid_edges) * frac))
        for u, v in all_hybrid_edges[:limit]:
            carve_clean_corridor(g, rooms[u].center, rooms[v].center, r_local)
        final_g = apply_context_wfc(g, rooms, random.Random(seed))
        hybrid_steps.append((final_g, int(frac * 100)))

    cmap = ListedColormap(["#1e1e2e", "#cdd6f4", "#89b4fa", "#45475a", "#f9e2af", "#f38ba8"])

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    fig.suptitle(
        f"Чисте порівняння еволюції структури у фінальному вигляді (seed={seed})",
        fontsize=14,
        fontweight="bold",
    )

    # Верхній ряд
    for idx, (grid, pct) in enumerate(naive_steps):
        c_len = int(np.sum(grid == TILE_CORRIDOR))
        axes[0, idx].imshow(grid, cmap=cmap, vmin=0, vmax=5)
        axes[0, idx].set_title(
            f"Звичайний BSP ({pct}% з'єднань)\nКоридорів: {c_len} кл.",
            fontsize=10.5,
        )

    # Нижній ряд
    for idx, (grid, pct) in enumerate(hybrid_steps):
        c_len = int(np.sum(grid == TILE_CORRIDOR))
        axes[1, idx].imshow(grid, cmap=cmap, vmin=0, vmax=5)
        axes[1, idx].set_title(
            f"Наш гібрид ({pct}% з'єднань)\nКоридорів: {c_len} кл.",
            fontsize=10.5,
        )

    for ax in axes.flat:
        ax.set_xlabel("X")
        ax.set_ylabel("Y")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=60)
    parser.add_argument("--height", type=int, default=40)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()
    visualize_clean_evolution(args.width, args.height, args.seed)