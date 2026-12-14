import cv2
import numpy as np
from .utils import *
from math import sqrt
from .classes import Point3D


# Все функции ниже принимают hand — словарь {палец: [Point3D]} уже в пикселях кадра
# (результат convert.coords_from_mp_map), а не в нормализованных [0..1].
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
LONG_FINGERS = ("index", "middle", "ring", "pinky")
EXTEND_RATIO = 1.05  # кончик должен быть дальше от запястья, чем сустав сгиба, с запасом против дрожания
THUMB_RATIO = 2.2  # dist(0,3)/dist(1,2): согнутый ~1.5–2, вытянутый больше
THUMB_NEAR_RATIO = 1.5


def _is_extended(hand, name):
    """Палец вытянут, если кончик дальше от запястья, чем сустав сгиба (PIP)."""
    wrist = hand["wrist"][0]
    finger = hand[name]
    return wrist.dist2D(finger[-1]) > wrist.dist2D(finger[1]) * EXTEND_RATIO


def _is_thumb_extended(hand):
    """Большой палец вытянут.

    Согнут, если (ИЛИ):
    - dist(0,3) / dist(1,2) ≤ THUMB_RATIO — обычный кулак;
    - обе точки на конце (2 и 3) ближе к основанию указательного, чем доля ладони —
      так ловится прижатый сбоку большой.
    """
    t = hand["thumb"]
    index_base = hand["index"][0]
    near1 = sum(pt.dist2D(index_base) for pt in (t[2], t[3])) <= index_base.dist2D(hand["middle"][0])*2 * THUMB_NEAR_RATIO
    near2 = sum(pt.dist2D(hand["index"][2]) for pt in (t[2], t[3])) <= hand["index"][2].dist2D(hand["index"][1])*2 * THUMB_NEAR_RATIO
    return t[0].dist2D(t[3]) / max(t[1].dist2D(t[2]), 0.00001) > THUMB_RATIO and not near1 and not near2


def extended_fingers(hand):
    """Список имён вытянутых пальцев: thumb/index/middle/ring/pinky."""
    res = [name for name in LONG_FINGERS if _is_extended(hand, name)]
    if _is_thumb_extended(hand):
        res.insert(0, "thumb")
    return res


def check_palm(hand, lr):
    """Открытая ладонь: все пальцы кроме большого вытянуты."""
    return extended_fingers(hand) == ["index", "middle", "ring", "pinky"]


def check_fist(hand, lr):
    """Кулак: длинные пальцы согнуты и большой не вытянут."""
    return all(not _is_extended(hand, name) for name in LONG_FINGERS) and not _is_thumb_extended(hand)


def check_index_finger(hand, lr):
    """Только указательный: он вытянут, остальные длинные согнуты и большой не вытянут."""
    return (_is_extended(hand, "index") and not _is_thumb_extended(hand)
            and all(not _is_extended(hand, n) for n in LONG_FINGERS if n != "index"))
