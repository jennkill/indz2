import argparse
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from .hybrid_generator import HybridStructureGenerator


def visualize_generation(width: int = 60, height: int = 40, seed: int = 42, save_path: str = None):
    gen = HybridStructureGenerator(width=width, height=height, seed=seed)
    data = gen.generate()

    # Палітра кольорів: 0-Void, 1-Floor, 2-Corridor, 3-Wall, 4-Door, 5-Pillar
    cmap = ListedColormap(["#1e1e2e", "#cdd6f4", "#89b4fa", "#45475a", "#f9e2af", "#f38ba8"])

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        f"Гібридна генерація структури ({width}x{height}, seed={seed}) | Зв'язність: {'100% (OK)' if data['is_connected'] else 'Помилка'}",
        fontsize=14,
        fontweight="bold",
    )

    # Панель 1: BSP-розбиття
    axes[0, 0].imshow(data["stage1_bsp"], cmap=cmap, vmin=0, vmax=5)
    axes[0, 0].set_title(f"Етап 1: BSP-розбиття ({len(data['rooms'])} кімнат)")

    # Панель 2: Топологічний граф + коридори
    axes[0, 1].imshow(data["stage2_graph"], cmap=cmap, vmin=0, vmax=5)
    rooms = data["rooms"]
    for u, v in data["mst_edges"]:
        x1, y1 = rooms[u].center
        x2, y2 = rooms[v].center
        axes[0, 1].plot([x1, x2], [y1, y2], color="#a6e3a1", linewidth=1.5, label="MST" if u == data["mst_edges"][0][0] else "")
    for u, v in data["cycle_edges"]:
        x1, y1 = rooms[u].center
        x2, y2 = rooms[v].center
        axes[0, 1].plot([x1, x2], [y1, y2], color="#fab387", linestyle="--", linewidth=1.2)
    axes[0, 1].set_title("Етап 2: Граф зв'язності (MST + цикли)")

    # Панель 3: Фінальна структура після WFC
    axes[1, 0].imshow(data["final_grid"], cmap=cmap, vmin=0, vmax=5)
    axes[1, 0].set_title("Етап 3: Контекстний WFC (стіни, двері, колони)")

    # Панель 4: Теплова карта досяжності (BFS)
    reach = np.ma.masked_where(data["reachability_map"] == -1, data["reachability_map"])
    axes[1, 1].set_facecolor("#1e1e2e")
    im = axes[1, 1].imshow(reach, cmap="plasma")
    axes[1, 1].set_title("Верифікація: Карта відстаней BFS від старту")
    plt.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)

    for ax in axes.flat:
        ax.set_xlabel("X (клітинки)")
        ax.set_ylabel("Y (клітинки)")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Зображення збережено у {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Візуалізація гібридного генератора структур")
    parser.add_argument("--width", type=int, default=60, help="Ширина карти")
    parser.add_argument("--height", type=int, default=40, help="Висота карти")
    parser.add_argument("--seed", type=int, default=42, help="Зерно генератора (seed)")
    parser.add_argument("--save", type=str, default=None, help="Шлях для збереження PNG")
    args = parser.parse_args()
    visualize_generation(args.width, args.height, args.seed, args.save)
