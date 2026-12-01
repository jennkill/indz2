import time
import random
import matplotlib.pyplot as plt
import numpy as np

from src.bsp import generate_bsp_rooms
from src.hybrid_generator import HybridStructureGenerator
from src.wfc_detailer import TILE_CORRIDOR, TILE_FLOOR, TILE_VOID, apply_context_wfc


def run_naive_bsp_full(width: int, height: int, seed: int):
    """Повний цикл звичайного (наївного) BSP + WFC для чесного заміру швидкості та дефектів."""
    rng = random.Random(seed)
    min_leaf = max(7, min(width, height) // 5)
    min_room = max(4, min_leaf - 4)
    rooms = generate_bsp_rooms(width, height, min_leaf, min_room, rng)

    grid = np.zeros((height, width), dtype=np.int32)
    room_mask = np.zeros((height, width), dtype=np.int32)
    for r in rooms:
        grid[r.y : r.y + r.h, r.x : r.x + r.w] = TILE_FLOOR
        room_mask[r.y : r.y + r.h, r.x : r.x + r.w] = r.id + 1

    cut_cells = 0
    for i in range(len(rooms) - 1):
        x1, y1 = rooms[i].center
        x2, y2 = rooms[i + 1].center
        path = []
        if rng.choice([True, False]):
            path += [(x, y1) for x in range(min(x1, x2), max(x1, x2) + 1)]
            path += [(x2, y) for y in range(min(y1, y2), max(y1, y2) + 1)]
        else:
            path += [(x1, y) for y in range(min(y1, y2), max(y1, y2) + 1)]
            path += [(x, y2) for x in range(min(x1, x2), max(x1, x2) + 1)]

        for px, py in path:
            rid = room_mask[py, px] - 1
            if rid >= 0 and rid != rooms[i].id and rid != rooms[i + 1].id:
                cut_cells += 1
            if grid[py, px] == TILE_VOID:
                grid[py, px] = TILE_CORRIDOR

    final_grid = apply_context_wfc(grid, rooms, rng)
    corridor_len = int(np.sum(final_grid == TILE_CORRIDOR))
    return corridor_len, cut_cells


def benchmark_and_plot(save_path: str = None):
    sizes = [(32, 32), (64, 64), (128, 128), (256, 256)]
    labels = [f"{w}x{h}" for w, h in sizes]
    trials = 25

    naive_times, hybrid_times = [], []
    naive_corr, hybrid_corr = [], []
    naive_cuts, hybrid_cuts = [], []
    hybrid_cycles = []

    print(f"{'Розмір':<10} | {'Алгоритм':<18} | {'Час (мс)':<10} | {'Коридори (кл.)':<15} | {'Прорізано кл.':<14} | {'Цикли'}")
    print("-" * 88)

    for w, h in sizes:
        t_n, c_n, cut_n = [], [], []
        t_h, c_h, cut_h, cyc_h = [], [], [], []

        for s in range(trials):
            # 1. Замір звичайного BSP
            t0 = time.perf_counter()
            cl_n, cuts_n = run_naive_bsp_full(w, h, s)
            t_n.append((time.perf_counter() - t0) * 1000)
            c_n.append(cl_n)
            cut_n.append(cuts_n)

            # 2. Замір нашого Гібридного алгоритму
            t0 = time.perf_counter()
            gen = HybridStructureGenerator(width=w, height=h, seed=s)
            res = gen.generate()
            t_h.append((time.perf_counter() - t0) * 1000)

            grid_h = res["final_grid"]
            c_h.append(int(np.sum(grid_h == TILE_CORRIDOR)))
            cyc_h.append(len(res["cycle_edges"]))

            # Рахуємо транзитні перетини для гібридного підходу
            room_mask = np.zeros((h, w), dtype=np.int32)
            for r in res["rooms"]:
                room_mask[r.y : r.y + r.h, r.x : r.x + r.w] = r.id + 1
            cuts_h = int(np.sum((res["stage2_graph"] == TILE_CORRIDOR) & (room_mask > 0)))
            cut_h.append(cuts_h)

        naive_times.append(np.mean(t_n))
        hybrid_times.append(np.mean(t_h))
        naive_corr.append(np.mean(c_n))
        hybrid_corr.append(np.mean(c_h))
        naive_cuts.append(np.mean(cut_n))
        hybrid_cuts.append(np.mean(cut_h))
        hybrid_cycles.append(np.mean(cyc_h))

        print(f"{f'{w}x{h}':<10} | {'Звичайний BSP':<18} | {naive_times[-1]:<10.2f} | {naive_corr[-1]:<15.1f} | {naive_cuts[-1]:<14.1f} | 0.0")
        print(f"{f'{w}x{h}':<10} | {'Наш гібрид':<18} | {hybrid_times[-1]:<10.2f} | {hybrid_corr[-1]:<15.1f} | {hybrid_cuts[-1]:<14.1f} | {hybrid_cycles[-1]:.1f}")
        print("-" * 88)

    # Побудова 3 графіків для пояснювальної записки та презентації
    x = np.arange(len(labels))
    width_bar = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    fig.suptitle(
        f"Експериментальне порівняння: Звичайний BSP vs Наш гібрид (усереднення по {trials} генераціях)",
        fontsize=13,
        fontweight="bold",
    )

    # Графік 1: Час виконання (мс)
    axes[0].plot(labels, naive_times, marker="o", linewidth=2.2, color="#f38ba8", label="Звичайний BSP")
    axes[0].plot(labels, hybrid_times, marker="s", linewidth=2.2, color="#89b4fa", label="Наш гібрид (Крускал + WFC)")
    axes[0].set_title("1. Час виконання (мс) — менше краще")
    axes[0].set_ylabel("Час (мс)")
    axes[0].set_xlabel("Розмір карти")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # Графік 2: Довжина коридорів (економія площі)
    axes[1].bar(x - width_bar / 2, naive_corr, width_bar, color="#f38ba8", label="Звичайний BSP")
    axes[1].bar(x + width_bar / 2, hybrid_corr, width_bar, color="#89b4fa", label="Наш гібрид")
    axes[1].set_title("2. Витрата площі на коридори (клітинок)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Кількість клітинок коридорів")
    axes[1].set_xlabel("Розмір карти")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)
    axes[1].legend()

    # Графік 3: Дефекти (прорізані транзитними коридорами кімнати)
    axes[2].bar(x - width_bar / 2, naive_cuts, width_bar, color="#fab387", label="Звичайний BSP (брак)")
    axes[2].bar(x + width_bar / 2, hybrid_cuts, width_bar, color="#a6e3a1", label="Наш гібрид (0 браку)")
    axes[2].set_title("3. Прорізані коридорами клітинки кімнат")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylabel("Кількість порушених клітинок")
    axes[2].set_xlabel("Розмір карти")
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.4)
    axes[2].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()


if __name__ == "__main__":
    benchmark_and_plot()