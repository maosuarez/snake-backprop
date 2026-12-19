"""Lugares con nombre y rutas en texto. Sin MuJoCo: lo usan las dos demos."""

from __future__ import annotations

import re
import unicodedata

from common import ROOT

ARENAS = ROOT / "sim" / "arenas"
FILLER = set(
    "ve ir anda camina vuelve regresa pasa a al hasta hacia por el la los las y e luego despues "
    "entonces primero finalmente ultimo de desde".split()
)


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def parse_route(text: str, places: dict) -> list[str]:
    """'ve a la mesa y luego a la puerta' -> ['mesa', 'puerta']. Falla si no conoce un lugar."""
    known = {normalize(p): p for p in places}
    words = [w for w in re.findall(r"\w+", normalize(text)) if w in known or w not in FILLER]
    unknown = [w for w in words if w not in known]
    if unknown or not words:
        raise ValueError(
            f"No conozco {unknown or 'ningún lugar ahí'}. Lugares: {', '.join(places)}"
        )
    return [known[w] for w in words]


def segment_goal(xy, goal, length: float):
    """Punto al que apunta el próximo tramo: el lugar, o `length` metros hacia él (0 = todo)."""
    d = goal - xy
    dist = float((d @ d) ** 0.5)
    return goal if length <= 0 or dist <= length else xy + d * length / dist
