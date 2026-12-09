"""Match visible collectable illustrations against earlier recorded examples."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import cv2
import numpy as np


ARTWORK_TEMPLATES = Path(__file__).resolve().parent / "assets" / "auction-item-templates.npz"
ARTWORK_SUPPLEMENT = ARTWORK_TEMPLATES.with_name("auction-item-supplement.npz")
ARTWORK_RECHECK_SECONDS = 1.5
MIN_ARTWORK_SIMILARITY = .82
MIN_ARTWORK_MARGIN = .065


def item_texture(region: np.ndarray) -> np.ndarray | None:
    crop = cv2.resize(region, (20, 20), interpolation=cv2.INTER_AREA).astype(np.float32)
    crop -= crop.mean(axis=(0, 1))
    norm = np.linalg.norm(crop)
    return crop.flatten()/norm if norm > 1 else None


@dataclass(frozen=True)
class ArtworkTemplate:
    shape: tuple[int, int]
    rarity: str
    category: str
    references: int
    features: np.ndarray
    settlement_price: int | None = None
    price_references: int = 0


@dataclass(frozen=True)
class ArtworkMatch:
    category: str
    similarity: float
    margin: float
    reference_matches: int
    template_index: int
    settlement_price: int | None = None
    price_references: int = 0


class ArtworkIndex:
    def __init__(self, templates: list[ArtworkTemplate], *, category_consensus: bool = False):
        self.category_consensus = category_consensus
        grouped = {}
        for sample in templates:
            grouped.setdefault((*sample.shape, sample.rarity), []).append(sample)
        self.buckets = {
            key: (items, np.cumsum([0, *(len(item.features) for item in items[:-1])]),
                  np.concatenate([item.features for item in items]))
            for key, items in grouped.items()
        }

    def recognize(self, feature: np.ndarray, shape: tuple[int, int], rarity: str) -> ArtworkMatch | None:
        bucket = self.buckets.get((*shape, rarity))
        if bucket is None:
            return None
        items, starts, templates = bucket
        scores = np.maximum.reduceat(np.einsum("ij,j->i", templates, feature), starts)
        best = int(np.argmax(scores))
        other = max(np.delete(scores, best), default=0)
        result = items[best]
        similarity = float(scores[best])
        margin = float(scores[best]-other)
        if self.category_consensus and result.category and similarity >= MIN_ARTWORK_SIMILARITY and margin < MIN_ARTWORK_MARGIN:
            different = max((score for score, item in zip(scores, items, strict=True)
                             if item.category != result.category), default=0.)
            category_margin = similarity-float(different)
            if category_margin >= MIN_ARTWORK_MARGIN:
                return ArtworkMatch(result.category, similarity, category_margin, result.references, best)
        if ((result.category or result.settlement_price is not None)
                and similarity >= MIN_ARTWORK_SIMILARITY and margin >= MIN_ARTWORK_MARGIN):
            return ArtworkMatch(result.category, similarity, margin, result.references, best,
                                result.settlement_price, result.price_references)
        return None


@dataclass(frozen=True)
class ArtworkFallback:
    primary: ArtworkIndex
    supplement: ArtworkIndex
    category_consensus: bool = True

    def recognize(self, feature: np.ndarray, shape: tuple[int, int], rarity: str) -> ArtworkMatch | None:
        if match := self.primary.recognize(feature, shape, rarity):
            return match
        if match := self.supplement.recognize(feature, shape, rarity):
            return replace(match, template_index=-1-match.template_index)
        return None


def save_artwork_templates(path: Path, templates: list[ArtworkTemplate]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, version=np.array(2), shapes=np.asarray([item.shape for item in templates]),
                                rarities=np.asarray([item.rarity for item in templates]),
                                categories=np.asarray([item.category for item in templates]),
                                references=np.asarray([item.references for item in templates]),
                                settlement_prices=np.asarray([item.settlement_price or 0 for item in templates]),
                                price_references=np.asarray([item.price_references for item in templates]),
                                offsets=np.cumsum([0, *(len(item.features) for item in templates)]),
                                features=np.concatenate([item.features for item in templates]))
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def load_artwork_templates(path: Path, *, category_consensus: bool = False) -> ArtworkIndex:
    with np.load(path, allow_pickle=False) as archive:
        offsets = archive["offsets"]
        features = archive["features"]
        version = int(archive["version"])
        if (version not in (1, 2) or features.ndim != 2 or features.shape[1] != 1200
                or len(offsets) < 2 or offsets[0] != 0 or offsets[-1] != len(features)
                or not np.all(np.diff(offsets) > 0) or not np.isfinite(features).all()):
            raise ValueError("藏品图案模板数据无效")
        prices = archive["settlement_prices"] if version == 2 else np.zeros(len(offsets)-1, dtype=int)
        price_references = archive["price_references"] if version == 2 else np.zeros_like(prices)
        if np.any(prices < 0) or np.any((prices > 0) & (price_references < 2)):
            raise ValueError("藏品图案模板缺少独立价格证据")
        templates = [
            ArtworkTemplate((int(shape[0]), int(shape[1])), str(rarity), str(category), int(count),
                            features[start:end], int(price) or None, int(price_count))
            for shape, rarity, category, count, start, end, price, price_count in zip(
                archive["shapes"], archive["rarities"], archive["categories"], archive["references"],
                offsets[:-1], offsets[1:], prices, price_references, strict=True)
        ]
    return ArtworkIndex(templates, category_consensus=category_consensus)


@lru_cache(maxsize=1)
def current_artwork_index() -> ArtworkIndex | ArtworkFallback | None:
    if not ARTWORK_TEMPLATES.is_file():
        return None
    try:
        primary = load_artwork_templates(ARTWORK_TEMPLATES, category_consensus=True)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        print(f"藏品图案模板读取失败：{error}", flush=True)
        return None
    if ARTWORK_SUPPLEMENT.is_file():
        try:
            return ArtworkFallback(primary, load_artwork_templates(ARTWORK_SUPPLEMENT, category_consensus=True))
        except (OSError, ValueError, KeyError, BadZipFile) as error:
            print(f"藏品补充图案模板读取失败：{error}", flush=True)
    return primary
