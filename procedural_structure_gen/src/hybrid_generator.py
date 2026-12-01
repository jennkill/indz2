import random
from collections import deque
from typing import Dict, List, Tuple
import numpy as np

from .bsp import Room, generate_bsp_rooms
from .graph_builder import build_corridor_graph
from .wfc_detailer import (
    TILE_CORRIDOR,
    TILE_DOOR,
    TILE_FLOOR,
    TILE_PILLAR,
    TILE_VOID,
    TILE_WALL,
    apply_context_wfc,
)


class HybridStructureGenerator:
    """Головний клас гібридного генератора складних просторових структур."""

    def __init__(self, width: int = 60, height: int = 40, seed: int = 42):
        if width < 12 or height < 12:
            raise ValueError("Мінімальний розмір карти має бути не менше 12x12.")
        self.width = width
        self.height = height
        self.seed = seed
        self.rng = random.Random(seed)

    def _carve_corridor(self, grid: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int]) -> None:
        """Прокладає Г-подібний коридор між двома точками."""
        x1, y1 = p1
        x2, y2 = p2
        if self.rng.choice([True, False]):
            # Спочатку по горизонталі, потім по вертикалі
            for x in range(min(x1, x2), max(x1, x2) + 1):
                if grid[y1, x] == TILE_VOID:
                    grid[y1, x] = TILE_CORRIDOR
            for y in range(min(y1, y2), max(y1, y2) + 1):
                if grid[y, x2] == TILE_VOID:
                    grid[y, x2] = TILE_CORRIDOR
        else:
            # Спочатку по вертикалі, потім по горизонталі
            for y in range(min(y1, y2), max(y1, y2) + 1):
                if grid[y, x1] == TILE_VOID:
                    grid[y, x1] = TILE_CORRIDOR
            for x in range(min(x1, x2), max(x1, x2) + 1):
                if grid[y2, x] == TILE_VOID:
                    grid[y2, x] = TILE_CORRIDOR

    def generate(self) -> Dict:
        """Виконує повний цикл генерації та повертає проміжні стани для аналізу."""
        self.rng = random.Random(self.seed)

        # Етап 1: BSP-кімнати
        min_leaf = max(7, min(self.width, self.height) // 5)
        min_room = max(4, min_leaf - 4)
        rooms = generate_bsp_rooms(self.width, self.height, min_leaf, min_room, self.rng)

        stage1_grid = np.zeros((self.height, self.width), dtype=np.int32)
        for r in rooms:
            stage1_grid[r.y : r.y + r.h, r.x : r.x + r.w] = TILE_FLOOR

        # Етап 2: Граф зв'язності + коридори
        mst_edges, cycle_edges = build_corridor_graph(rooms, cycle_ratio=0.2, rng=self.rng)
        stage2_grid = stage1_grid.copy()
        for u, v in mst_edges + cycle_edges:
            self._carve_corridor(stage2_grid, rooms[u].center, rooms[v].center)

        # Етап 3: Деталізація WFC
        final_grid = apply_context_wfc(stage2_grid, rooms, self.rng)

        # Перевірка зв'язності за допомогою BFS
        is_connected, reachability_map = self.check_connectivity(final_grid, rooms)

        return {
            "rooms": rooms,
            "mst_edges": mst_edges,
            "cycle_edges": cycle_edges,
            "stage1_bsp": stage1_grid,
            "stage2_graph": stage2_grid,
            "final_grid": final_grid,
            "is_connected": is_connected,
            "reachability_map": reachability_map,
        }

    @staticmethod
    def check_connectivity(grid: np.ndarray, rooms: List[Room]) -> Tuple[bool, np.ndarray]:
        """Пошук у ширину (BFS) для перевірки досяжності всіх кімнат і обчислення відстаней."""
        h, w = grid.shape
        dist_map = np.full((h, w), -1, dtype=np.int32)
        if not rooms:
            return True, dist_map

        walkable = {TILE_FLOOR, TILE_CORRIDOR, TILE_DOOR}
        start_x, start_y = rooms[0].center
        queue = deque([(start_x, start_y)])
        dist_map[start_y, start_x] = 0

        while queue:
            cx, cy = queue.popleft()
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h:
                    if dist_map[ny, nx] == -1 and grid[ny, nx] in walkable:
                        dist_map[ny, nx] = dist_map[cy, cx] + 1
                        queue.append((nx, ny))

        all_reached = all(dist_map[r.center[1], r.center[0]] != -1 for r in rooms)
        return all_reached, dist_map
