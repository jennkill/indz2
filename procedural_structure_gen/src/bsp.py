import random
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class Room:
    id: int
    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> Tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)


class BSPNode:
    def __init__(self, x: int, y: int, w: int, h: int):
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.left: Optional["BSPNode"] = None
        self.right: Optional["BSPNode"] = None
        self.room: Optional[Room] = None

    def split(self, min_leaf_size: int, rng: random.Random) -> bool:
        if self.left or self.right:
            return False

        # Вибір напрямку розрізу залежно від пропорцій блоку
        split_h = rng.choice([True, False])
        if self.w > self.h and self.w / max(self.h, 1) >= 1.25:
            split_h = False
        elif self.h > self.w and self.h / max(self.w, 1) >= 1.25:
            split_h = True

        max_size = (self.h if split_h else self.w) - min_leaf_size
        if max_size <= min_leaf_size:
            return False

        split_pos = rng.randint(min_leaf_size, max_size)
        if split_h:
            self.left = BSPNode(self.x, self.y, self.w, split_pos)
            self.right = BSPNode(self.x, self.y + split_pos, self.w, self.h - split_pos)
        else:
            self.left = BSPNode(self.x, self.y, split_pos, self.h)
            self.right = BSPNode(self.x + split_pos, self.y, self.w - split_pos, self.h)
        return True


def generate_bsp_rooms(
    width: int,
    height: int,
    min_leaf_size: int = 10,
    min_room_size: int = 5,
    rng: Optional[random.Random] = None,
) -> List[Room]:
    """Етап 1: Рекурсивне BSP-розбиття простору та створення кімнат у листках дерева."""
    if rng is None:
        rng = random.Random()

    # Залишаємо рамку в 1 клітинку по периметру карти
    root = BSPNode(1, 1, width - 2, height - 2)
    nodes = [root]
    did_split = True

    while did_split:
        did_split = False
        new_nodes = []
        for node in nodes:
            if not node.left and not node.right:
                if node.w > min_leaf_size * 2 or node.h > min_leaf_size * 2:
                    if node.split(min_leaf_size, rng):
                        new_nodes.extend([node.left, node.right])
                        did_split = True
        nodes.extend(new_nodes)

    rooms: List[Room] = []
    room_id = 0
    for node in nodes:
        if not node.left and not node.right:
            max_w = max(min_room_size, node.w - 2)
            max_h = max(min_room_size, node.h - 2)
            if max_w < min_room_size or max_h < min_room_size:
                continue
            rw = rng.randint(min_room_size, max_w)
            rh = rng.randint(min_room_size, max_h)
            rx = node.x + rng.randint(1, max(1, node.w - rw - 1))
            ry = node.y + rng.randint(1, max(1, node.h - rh - 1))
            rooms.append(Room(id=room_id, x=rx, y=ry, w=rw, h=rh))
            room_id += 1

    return rooms
