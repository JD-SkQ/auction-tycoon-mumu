"""Generate hypothetical Royal boxes without using the real holdout recordings."""

from bisect import bisect_left
from collections import Counter
from dataclasses import replace
from itertools import accumulate
from random import Random

from mumu_catalog_box import CatalogPrior, Layout, Slot, empirical_value_ranges


class RoyalBoardSampler:
    # Evenly sample plausible low, middle and high scenarios around the in-game recommendation.
    value_bands = ((.35, .65), (.65, .9), (.9, 1.2), (1.2, 1.65))

    def __init__(self, catalog, training_layouts: list[Layout], recommended: int, prior: CatalogPrior):
        self.catalog = catalog
        self.recommended = recommended
        self.layouts = tuple(training_layouts)
        self.prior = prior
        self.price_ranges = empirical_value_ranges({layout.recording: layout.value for layout in self.layouts})
        shapes = Counter((slot.width, slot.height) for layout in training_layouts for slot in layout.slots)
        grades = Counter(slot.rarity for layout in training_layouts for slot in layout.slots if slot.rarity)
        by_shape = Counter((slot.width, slot.height, slot.rarity) for layout in training_layouts
                           for slot in layout.slots if slot.rarity)
        self.anchors = []
        for index in range(120):
            row, col = divmod(index, 12)
            choices = []
            for width, height in catalog:
                if col + width <= 12 and row + height <= 10:
                    mask = sum(((1 << width) - 1) << (index + r * 12) for r in range(height))
                    weight = 2 + shapes[width, height] / len(training_layouts)
                    choices.append((width, height, mask, weight))
            self.anchors.append(choices)
        self.price_tables = []
        for index in range(-16, 17):
            tilt = index / 8
            table = {}
            for shape, items in catalog.items():
                width, height = shape
                grade_counts = Counter(item.rarity for item in items)
                weights = [(by_shape[width, height, item.rarity] + .125 * (grades[item.rarity] + 1))
                           * ((item.price + 20_000) / 100_000) ** tilt / grade_counts[item.rarity] for item in items]
                table[shape] = (list(accumulate(weights)),
                                sum(item.price * weight for item, weight in zip(items, weights, strict=True)) / sum(weights))
            self.price_tables.append(table)

    def geometry(self, rng: Random) -> list[tuple[int, int, int, int]]:
        remaining = (1 << rng.randint(72, 120)) - 1
        rectangles = []
        while remaining:
            index = (remaining & -remaining).bit_length() - 1
            row, col = divmod(index, 12)
            legal = [choice for choice in self.anchors[index] if remaining & choice[2] == choice[2]]
            width, height, mask, _ = rng.choices(legal, weights=[choice[3] for choice in legal])[0]
            rectangles.append((row + 1, col + 1, width, height))
            remaining ^= mask
        return rectangles

    @staticmethod
    def shuffle_slots(slots: tuple[Slot, ...], rng: Random) -> tuple[Slot, ...]:
        arranged = list(slots)
        for _ in range(8):
            anchors = {(slot.top, slot.left): index for index, slot in enumerate(arranged)}
            neighbors = []
            for index, slot in enumerate(arranged):
                right = anchors.get((slot.top, slot.left + slot.width))
                below = anchors.get((slot.top + slot.height, slot.left))
                if right is not None and slot.height == arranged[right].height:
                    neighbors.append((index, right, True))
                if below is not None and slot.width == arranged[below].width:
                    neighbors.append((index, below, False))
            if not neighbors:
                break
            first, second, horizontal = rng.choice(neighbors)
            a, b = arranged[first], arranged[second]
            # Both rectangles still fill the same region, with the items swapped within it.
            arranged[first] = replace(a, left=a.left+b.width) if horizontal else replace(a, top=a.top+b.height)
            arranged[second] = replace(b, top=a.top, left=a.left)
        return tuple(arranged)

    def draw(self, seed: int):
        rng = Random(seed)
        layout = rng.choice(self.layouts)
        bounds = self.price_ranges[layout.recording]
        items = self.prior.sample_in_range(layout.recording, rng, bounds)
        if items is None:
            raise ValueError(f"无法按图鉴重建富豪场训练盘面 {layout.recording}")
        return self.shuffle_slots(layout.slots, rng), items

    def draw_stress(self, seed: int):
        rng = Random(seed)
        low, high = rng.choice(self.value_bands)
        target = rng.uniform(low, high) * self.recommended
        rectangles = self.geometry(rng)
        counts = Counter((width, height) for _, _, width, height in rectangles)
        table = min(self.price_tables, key=lambda table: abs(
            target - sum(count * table[shape][1] for shape, count in counts.items())))

        def sample_items():
            items = []
            for _, _, width, height in rectangles:
                shape = (width, height)
                cumulative, _ = table[shape]
                items.append(self.catalog[shape][bisect_left(cumulative, rng.random() * cumulative[-1])])
            return tuple(items)

        items = min((sample_items(), sample_items()), key=lambda draw: abs(target - sum(item.price for item in draw)))
        slots = tuple(Slot(*rect, item.rarity) for rect, item in zip(rectangles, items, strict=True))
        return slots, items

    def wallets(self, seed: int) -> tuple[int, ...]:
        rng = Random(seed)
        return tuple(rng.randint(self.recommended // 2, self.recommended) if rng.random() < .5
                     else rng.randint(self.recommended, self.recommended * 3) for _ in range(4))
