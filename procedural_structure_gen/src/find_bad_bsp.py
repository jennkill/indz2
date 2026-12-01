import random
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as patches
import numpy as np

from .bsp import generate_bsp_rooms
from .hybrid_generator import HybridStructureGenerator
from .wfc_detailer import (
    TILE_CORRIDOR,
    TILE_FLOOR,
    TILE_VOID,
    apply_context_wfc,
)


def count_room_cuts(width: int, height: int, seed: int):
    """Рахує, скільки клітинок кімнат у наївному BSP були прорізані наскрізними коридорами."""
    rng = random.Random(seed)
    min_leaf = max(7, min(width, height) // 5)
    min_room = max(4, min_leaf - 4)
    rooms = generate_bsp_rooms(width, height, min_leaf, min_room, rng)

    room_mask = np.zeros((height, width), dtype=np.int32)
    for r in rooms:
        room_mask[r.y : r.y + r.h, r.x : r.x + r.w] = r.id + 1

    cuts_per_room = {r.id: 0 for r in rooms}
    r_local = random.Random(seed)

    for i in range(len(rooms) - 1):
        x1, y1 = rooms[i].center
        x2, y2 = rooms[i + 1].center
        path = []
        if r_local.choice([True, False]):
            path += [(x, y1) for x in range(min(x1, x2), max(x1, x2) + 1)]
            path += [(x2, y) for y in range(min(y1, y2), max(y1, y2) + 1)]
        else:
            path += [(x1, y) for y in range(min(y1, y2), max(y1, y2) + 1)]
            path += [(x, y2) for x in range(min(x1, x2), max(x1, x2) + 1)]

        for px, py in path:
            rid = room_mask[py, px] - 1
            # Якщо коридор проходить крізь кімнату, яка не є початком чи кінцем цього відрізка
            if rid >= 0 and rid != rooms[i].id and rid != rooms[i + 1].id:
                cuts_per_room[rid] += 1

    worst_room_id = max(cuts_per_room, key=cuts_per_room.get)
    return cuts_per_room[worst_room_id], worst_room_id, rooms


def find_and_plot(width: int = 60, height: int = 40):
    best_seed = 42
    max_cuts = -1
    worst_room = None

    # Автоматично шукаємо найбільш показовий випадок серед 500 генерацій
    for s in range(1, 500):
        cuts, rid, rooms = count_room_cuts(width, height, s)
        if cuts > max_cuts:
            max_cuts = cuts
            best_seed = s
            worst_room = rooms[rid]

    print(f"Знайдено показовий seed={best_seed}! Кімната №{worst_room.id} прорізана на {max_cuts} клітинок.")

    # Відтворюємо цей seed покроково
    rng = random.Random(best_seed)
    min_leaf = max(7, min(width, height) // 5)
    min_room = max(4, min_leaf - 4)
    rooms = generate_bsp_rooms(width, height, min_leaf, min_room, rng)

    base_grid = np.zeros((height, width), dtype=np.int32)
    for r in rooms:
        base_grid[r.y : r.y + r.h, r.x : r.x + r.w] = TILE_FLOOR

    # 3 кроки деградації у наївному BSP
    naive_stages = []
    n_edges = len(rooms) - 1
    for frac in [0.0, 0.5, 1.0]:
        g = base_grid.copy()
        r_local = random.Random(best_seed)
        limit = int(n_edges * frac)
        for i in range(limit):
            x1, y1 = rooms[i].center
            x2, y2 = rooms[i + 1].center
            if r_local.choice([True, False]):
                for x in range(min(x1, x2), max(x1, x2) + 1):
                    if g[y1, x] == TILE_VOID:
                        g[y1, x] = TILE_CORRIDOR
                for y in range(min(y1, y2), max(y1, y2) + 1):
                    if g[y, x2] == TILE_VOID:
                        g[y, x2] = TILE_CORRIDOR
            else:
                for y in range(min(y1, y2), max(y1, y2) + 1):
                    if g[y, x1] == TILE_VOID:
                        g[y, x1] = TILE_CORRIDOR
                for x in range(min(x1, x2), max(x1, x2) + 1):
                    if g[y2, x] == TILE_VOID:
                        g[y2, x] = TILE_CORRIDOR

        final_g = apply_context_wfc(g, rooms, random.Random(best_seed))
        naive_stages.append((final_g, int(frac * 100)))

    # Наш гібридний алгоритм на цьому ж seed
    hybrid_res = HybridStructureGenerator(width, height, best_seed).generate()
    hybrid_grid = hybrid_res["final_grid"]

    cmap = ListedColormap(["#1e1e2e", "#cdd6f4", "#89b4fa", "#45475a", "#f9e2af", "#f38ba8"])
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        f"Демонстрація дефекту наївного BSP (seed={best_seed}): транзитні коридори «з’їдають» кімнату",
        fontsize=13,
        fontweight="bold",
    )

    titles = [
        "1. Початкова геометрія (0% коридорів)\nЧервона рамка — цільова кімната",
        "2. Наївний BSP (50% з'єднань)\nПерший транзитний коридор пробиває стіни кімнати",
        "3. Наївний BSP (100% з'єднань)\nКімната перетворена на «прохідний двір» із зайвими дверима",
        "4. Наш гібридний підхід на тому ж seed\nКімната зберегла цілісність та ізольованість",
    ]

    grids = [naive_stages[0][0], naive_stages[1][0], naive_stages[2][0], hybrid_grid]

    for ax, grid, title in zip(axes.flat, grids, titles):
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=5)
        # Виділяємо проблемну кімнату яскравою червоною рамкою
        rect = patches.Rectangle(
            (worst_room.x - 1.5, worst_room.y - 1.5),
            worst_room.w + 2,
            worst_room.h + 2,
            linewidth=2.2,
            edgecolor="#ff5555",
            facecolor="none",
            linestyle="--",
        )
        ax.add_patch(rect)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    find_and_plot()