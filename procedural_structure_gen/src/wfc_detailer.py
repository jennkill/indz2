import random
import numpy as np
from typing import List
from .bsp import Room

# Коди тайлів (клітинок карти)
TILE_VOID = 0      # Порожнеча / суцільна стіна
TILE_FLOOR = 1     # Підлога кімнати
TILE_CORRIDOR = 2  # Підлога коридору
TILE_WALL = 3      # Стіна по периметру
TILE_DOOR = 4      # Двері на межі кімнати та коридору
TILE_PILLAR = 5    # Колона / внутрішня перешкода


def apply_context_wfc(
    grid: np.ndarray,
    rooms: List[Room],
    rng: random.Random,
    obstacle_density: float = 0.08,
) -> np.ndarray:
    """
    Етап 3: Контекстно-залежна деталізація (WFC з локальними обмеженнями).
    Розставляє стіни, двері та внутрішні колони так, щоб не перекрити проходи.
    """
    h, w = grid.shape
    result = grid.copy()

    # 1. Будуємо стіни навколо всіх прохідних клітинок (підлога та коридори)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if result[y, x] == TILE_VOID:
                neighbors = result[y - 1 : y + 2, x - 1 : x + 2]
                if np.any((neighbors == TILE_FLOOR) | (neighbors == TILE_CORRIDOR)):
                    result[y, x] = TILE_WALL

    # 2. Розставляємо двері на стику коридору та кімнати (якщо з боків є стіни)
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if result[y, x] == TILE_CORRIDOR:
                has_room = (
                    result[y - 1, x] == TILE_FLOOR
                    or result[y + 1, x] == TILE_FLOOR
                    or result[y, x - 1] == TILE_FLOOR
                    or result[y, x + 1] == TILE_FLOOR
                )
                if has_room:
                    horiz_walls = result[y, x - 1] == TILE_WALL and result[y, x + 1] == TILE_WALL
                    vert_walls = result[y - 1, x] == TILE_WALL and result[y + 1, x] == TILE_WALL
                    if horiz_walls or vert_walls:
                        result[y, x] = TILE_DOOR

    # 3. Колапс станів всередині великих кімнат (розміщення колон/перешкод із перевіркою сусідів)
    for room in rooms:
        if room.w >= 6 and room.h >= 6:
            # Відступаємо 2 клітинки від стін кімнати, щоб ніколи не заблокувати двері
            for y in range(room.y + 2, room.y + room.h - 2):
                for x in range(room.x + 2, room.x + room.w - 2):
                    if result[y, x] == TILE_FLOOR and rng.random() < obstacle_density:
                        # Перевірка локального правила: навколо колони не має бути інших колон або дверей
                        patch = result[y - 1 : y + 2, x - 1 : x + 2]
                        if not np.any((patch == TILE_PILLAR) | (patch == TILE_DOOR)):
                            result[y, x] = TILE_PILLAR

    return result
