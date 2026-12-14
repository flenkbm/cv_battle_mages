"""Распознавание начертанных заклинаний по IoU с эталонами.

Фигура центрируется по центроиду пути (взвешенному по длине сегментов) и
масштабируется в отступ PAD_K. Единственный источник правды о том, как именно
масштабировать, — флаг `keep_xy_ratio` у каждого эталона: эталон с `True`
сохраняет пропорции (нормировка по большей стороне), эталон с `False`
растягивается по осям независимо и получает штраф за вытянутость. Никаких
отдельных списков классов по способу нормализации здесь нет — всё задаётся
таблицей эталонов.
"""

import json
import cv2
import numpy as np
from config import SIGIL_SIZE, SIGIL_THICKNESS, SIGIL_THRESHOLD, STRETCH_PENALTY_K, MAX_END_DIST, END_DIST_PENALTY, PAD_K
from handshaker.classes import Point3D


# name -> список вариантов начертания; каждый вариант — (путь, keep_xy_ratio, closed)
SIGIL_REFS = {
    "circle"     : [("perfect_sigils/circle.json", False, True)],
    #"square"     : [("perfect_sigils/square.json", False, True)],
    # star: базовый + повороты на 15° по и против часовой
    "star"       : [
        ("perfect_sigils/star.json", False, True),
        ("perfect_sigils/star_cw15.json", False, True),
        ("perfect_sigils/star_ccw15.json", False, True),
    ],
    # hourglass с изломом грани в центре (±8 ед. по y): верх/низ × вверх/вниз
    "hourglass"  : [
        ("perfect_sigils/hourglass.json", False, True),
        ("perfect_sigils/hourglass_top_up.json", False, True),
        ("perfect_sigils/hourglass_top_down.json", False, True),
        ("perfect_sigils/hourglass_bottom_up.json", False, True),
        ("perfect_sigils/hourglass_bottom_down.json", False, True),
    ],
    # оба эталона + варианты, где нижний конец продлён вправо почти горизонтально
    "spiral"     : [
        ("perfect_sigils/spiral1.json", False, False),
        ("perfect_sigils/spiral3.json", False, False),
        ("perfect_sigils/spiral1_tail15.json", False, False),
        ("perfect_sigils/spiral1_tail30.json", False, False),
        ("perfect_sigils/spiral3_tail15.json", False, False),
        ("perfect_sigils/spiral3_tail30.json", False, False),
        # повороты на 15° по и против часовой (для обоих эталонов)
        ("perfect_sigils/spiral1_cw15.json", False, False),
        ("perfect_sigils/spiral1_ccw15.json", False, False),
        ("perfect_sigils/spiral3_cw15.json", False, False),
        ("perfect_sigils/spiral3_ccw15.json", False, False),
    ],
    "wave"       : [
        ("perfect_sigils/wave.json", True, False),
        ("perfect_sigils/wave_mirror.json", True, False),
    ],
    # варианты с основанием, заваленным «на угол»: одна вершина в нижнем углу,
    # вторая — чуть выше другого угла (y≈90 из 100); плюс варианты со сдвинутой
    # вершиной (−9% и +9% от середины верхней стороны)
    "triangle"   : [
        ("perfect_sigils/triangle.json", False, True),
        ("perfect_sigils/triangle_apex_left.json", False, True),
        ("perfect_sigils/triangle_apex_right.json", False, True),
        ("perfect_sigils/triangle_corner_left.json", False, True),
        ("perfect_sigils/triangle_corner_left_apex_left.json", False, True),
        ("perfect_sigils/triangle_corner_left_apex_right.json", False, True),
        ("perfect_sigils/triangle_corner_right.json", False, True),
        ("perfect_sigils/triangle_corner_right_apex_left.json", False, True),
        ("perfect_sigils/triangle_corner_right_apex_right.json", False, True),
    ],
    # базовый и повёрнутые на 90° влево/вправо
    "half_circle": [
        ("perfect_sigils/half_circle.json", True, False),
        ("perfect_sigils/half_circle_rot90.json", True, False),
        ("perfect_sigils/half_circle_rot270.json", True, False),
    ],
    # loop: базовый и варианты, где оба конца удлинены / укорочены на 15 ед. (15% фигуры)
    "loop"       : [
        ("perfect_sigils/loop.json", False, False),
        ("perfect_sigils/loop_extended.json", False, False),
        ("perfect_sigils/loop_shortened.json", False, False),
    ],
    # W с хвостом от рисования: конец штриха продлён на разную длину/угол
    "w"          : [
        ("perfect_sigils/w.json", False, False),
        ("perfect_sigils/w_tail1.json", False, False),
        ("perfect_sigils/w_tail2.json", False, False),
    ],
}


def path_centroid(points):
    """Центр контура, взвешенный по длине сегментов.

    Обычное среднее точек зависит от плотности сэмплирования: у эталона
    квадрат — 6 вершин, у живого штриха — сотни точек вдоль линий, и их
    центроиды расходятся. Взвешивание середин сегментов на их длину даёт
    геометрический центр самого пути, одинаковый для любой плотности.
    """
    if not points:
        return 0.0, 0.0
    if len(points) == 1:
        return points[0].x, points[0].y
    total = 0.0
    sx = sy = 0.0
    for a, b in zip(points, points[1:]):
        seg = a.dist2D(b)
        if seg <= 0:
            continue
        total += seg
        sx += (a.x + b.x) * 0.5 * seg
        sy += (a.y + b.y) * 0.5 * seg
    if total <= 3e-16:
        return sum(p.x for p in points) / len(points), sum(p.y for p in points) / len(points)
    return sx / total, sy / total


def normalize(points, keep_xy_ratio=True):
    """Центрирует штрих по центру контура и масштабирует в PAD_K..1-PAD_K.

    Центр — центроид пути (см. path_centroid), поэтому одно и то же начертание
    встаёт в кадре одинаково независимо от того, сколько точек сняла камера.
    Масштаб считается по самому дальнему от центра краю bbox, чтобы фигура
    целиком влезала в отступ PAD_K даже при смещённом центроиде.

    keep_xy_ratio: True — общий масштаб по большей стороне (пропорции фигуры),
    False — каждая ось масштабируется независимо.
    """
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    cx, cy = path_centroid(points)
    half = 0.5 - PAD_K
    # расстояния от центроида до краёв bbox по каждую сторону
    left, right = cx - min(xs), max(xs) - cx
    up, down = cy - min(ys), max(ys) - cy
    if keep_xy_ratio:
        kx = ky = half / max(left, right, up, down, 3e-16)
    else:
        kx = half / max(left, right, 3e-16)
        ky = half / max(up, down, 3e-16)
    return [Point3D(0.5 + (p.x - cx) * kx, 0.5 + (p.y - cy) * ky, 0) for p in points]


def rasterize(points, size=SIGIL_SIZE, thickness=SIGIL_THICKNESS):
    """Отрисовывает контур из точек на бинарную плоскость size x size."""
    line = [p.multed(size, size, 0).xy(True) for p in points]
    res = np.zeros((size, size), np.uint8)
    for i in range(1, len(line)):
        cv2.line(res, line[i - 1], line[i], 1, thickness)
    return res > 0


def iou(a, b):
    """IoU двух бинарных масок одинакового размера."""
    intersection = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    if union <= 3e-16:
        return 0.0
    return intersection / union


def stretch_penalty(points, k=STRETCH_PENALTY_K):
    """1 — квадрат, меньше — вытянутая фигура, возведено в степень k."""
    x_size = max(p.x for p in points) - min(p.x for p in points)
    y_size = max(p.y for p in points) - min(p.y for p in points)
    return pow(min(x_size, y_size) / max(x_size, y_size, 3e-16), k)


def end_dist(points):
    """Нормализованное расстояние между первой и последней точкой (0..1).

    Считается в координатах bbox, делённых на большую сторону, поэтому не
    зависит от PAD_K: иначе смена отступа меняла бы «замкнутость» штриха и
    смысл MAX_END_DIST.
    """
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    size = max(max(xs) - min(xs), max(ys) - min(ys), 3e-16)
    dx = (points[-1].x - points[0].x) / size
    dy = (points[-1].y - points[0].y) / size
    return (dx * dx + dy * dy) ** 0.5


def end_penalty(points, closed, max_dist=MAX_END_DIST, k=END_DIST_PENALTY):
    """Штраф за незамкнутость/замкнутость, 0..1 и больше.

    Замкнутая фигура: max(0, d - max_dist)^k — штраф, если концы далеко.
    Незамкнутая: max(0, max_dist - d)^k — штраф, если концы сошлись.
    """
    d = end_dist(points)
    if closed:
        return pow(max(0.0, d - max_dist), k)
    return pow(max(0.0, max_dist - d), k)


def load_reference(path):
    """Читает эталон из JSON вида {"sigil": [[x, y], ...]}."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)["sigil"]
    return [Point3D(x, y, 0) for x, y in raw]


class SigilRecognizer:
    def __init__(self, refs=SIGIL_REFS, threshold=SIGIL_THRESHOLD):
        self.refs = refs
        self.threshold = threshold
        # name -> [(бинарная маска эталона, keep_xy_ratio, closed)]
        self.templates = {}
        for name, variants in self.refs.items():
            for path, keep_ratio, closed in variants:
                points = load_reference(path)
                mask = rasterize(normalize(points, keep_ratio))
                self.templates.setdefault(name, []).append((mask, keep_ratio, closed))

    def _stroke_masks(self, points, modes):
        return {keep_ratio: rasterize(normalize(points, keep_ratio)) for keep_ratio in modes}

    def scores(self, points):
        """IoU штриха с каждым классом: {имя: лучший confidence}."""
        if not self.templates:
            return {}
        modes = {keep_ratio for variants in self.templates.values() for _, keep_ratio, _ in variants}
        masks = self._stroke_masks(points, modes)
        penalty = stretch_penalty(points) if False in modes else 1.0

        scores = {}
        for name, variants in self.templates.items():
            best = 0.0
            for mask, keep_ratio, closed in variants:
                score = iou(mask, masks[keep_ratio])
                if not keep_ratio:
                    score *= penalty
                score -= end_penalty(points, closed)
                best = max(best, score)
            scores[name] = best
        return scores

    def detect(self, points):
        """Возвращает (имя, confidence) лучшего эталона или None, если ниже порога.

        Имя — ключ из self.templates. Если эталоны не заданы, возвращает None
        вместо падения на пустом списке.
        """
        scores = self.scores(points)
        if not scores:
            return None
        best_name = max(scores, key=scores.get)
        if scores[best_name] < self.threshold:
            return None
        return best_name, scores[best_name]
