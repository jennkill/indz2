import math
import random
from typing import List, Set, Tuple
from .bsp import Room


class DisjointSet:
    """Система неперетинних множин (DSU) для алгоритму Крускала."""
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        if self.parent[i] != i:
            self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i: int, j: int) -> bool:
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            self.parent[root_i] = root_j
            return True
        return False


def build_corridor_graph(
    rooms: List[Room],
    cycle_ratio: float = 0.15,
    rng: random.Random = None,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """
    Етап 2: Побудова мінімального кістякового дерева (MST) між кімнатами
    та повернення частини ребер для формування циклів.
    """
    if rng is None:
        rng = random.Random()

    n = len(rooms)
    if n <= 1:
        return [], []

    # Формуємо зважені ребра між близькими кімнатами (k-найближчих сусідів для розрідження)
    edges = []
    for i in range(n):
        dists = []
        cx1, cy1 = rooms[i].center
        for j in range(n):
            if i == j:
                continue
            cx2, cy2 = rooms[j].center
            dist = math.hypot(cx2 - cx1, cy2 - cy1)
            dists.append((dist, j))
        dists.sort()
        # Беремо 4 найближчі сусіди (апроксимація графа Делоне за O(N log N))
        for dist, j in dists[:4]:
            u, v = min(i, j), max(i, j)
            edges.append((dist, u, v))

    # Видаляємо дублікати та сортуємо за вагою
    unique_edges = sorted(list(set(edges)))

    dsu = DisjointSet(n)
    mst_edges: List[Tuple[int, int]] = []
    extra_edges: List[Tuple[int, int]] = []

    for dist, u, v in unique_edges:
        if dsu.union(u, v):
            mst_edges.append((u, v))
        else:
            extra_edges.append((u, v))

    # Додаємо задану частку циклів для нелінійності маршрутів
    num_cycles = int(len(extra_edges) * cycle_ratio)
    chosen_cycles = rng.sample(extra_edges, min(num_cycles, len(extra_edges))) if extra_edges else []

    return mst_edges, chosen_cycles
