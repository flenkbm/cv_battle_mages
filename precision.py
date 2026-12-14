"""Калибровка силы заклинаний по точности начертания.

При старте прогоняет выборку штрихов (test_user_shapes.json) через
SigilRecognizer и для каждого класса считает квартильные границы confidence
(в режиме TP — IoU с эталоном истинного класса). По границам штрих игрока
попадает в тир, тир задаёт множитель к числовым эффектам.

В файл-кэш пишутся только результаты прогона (сырые оценки по классам) вместе
с хешем распознавания. Если конфиг распознавания, эталоны и датасет не менялись,
прогон не повторяется; квартили при этом вычисляются заново в загрузке, поэтому
модель бонусов можно менять без пересчёта датасета.
"""

import hashlib
import json
import os

import config
from handshaker.classes import Point3D
from sigils import SigilRecognizer


def _hash_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def recognition_hash(refs):
    """Хеш всего, что влияет на оценки: конфиг распознавания + эталоны + датасет."""
    parts = [
        f"size={config.SIGIL_SIZE}",
        f"thickness={config.SIGIL_THICKNESS}",
        f"pad_k={config.PAD_K}",
        f"stretch={config.STRETCH_PENALTY_K}",
        f"max_end={config.MAX_END_DIST}",
        f"end_penalty={config.END_DIST_PENALTY}",
        f"norm_k={config.PRECISION_NORM_K}",
    ]
    for name in sorted(refs):
        for path, keep_ratio, closed in refs[name]:
            parts.append(f"{name}|{keep_ratio}|{closed}|{_hash_file(path)}")
    h = hashlib.sha256("\n".join(parts).encode("utf-8"))
    h.update(_hash_file(config.PRECISION_SAMPLE).encode("ascii"))
    return h.hexdigest()


def _class_key(name):
    return name.lower().replace("-", "_")


def run_dataset(recognizer):
    """Прогон датасета: {ключ_класса: [confidence каждого штриха (TP)]}."""
    with open(config.PRECISION_SAMPLE, encoding="utf-8") as f:
        data = json.load(f)
    by_class = {}
    for group in data["groups"]:
        key = _class_key(group["name"])
        values = by_class.setdefault(key, [])
        for shape in group["shapes"]:
            points = [Point3D(x, y, 0) for x, y in shape["points"]]
            scores = recognizer.scores(points)
            if not scores:
                continue
            values.append(scores.get(key, 0.0))
    return by_class


def _quantile(sorted_vals, q):
    """Линейная интерполяция квантиля (как numpy default)."""
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


def quartiles(values):
    """Q1, Q2, Q3, Q4 (max) и верхняя граница выбросов Q3 + 1.5*IQR."""
    s = sorted(values)
    q1, q2, q3 = _quantile(s, 0.25), _quantile(s, 0.5), _quantile(s, 0.75)
    top = s[-1] if s else 0.0
    iqr = q3 - q1
    return {
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "q4": top,
        "fence": q3 + 1.5 * iqr,
        "n": len(s),
    }


def _load_cache(h):
    try:
        with open(config.PRECISION_CACHE, encoding="utf-8") as f:
            cached = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(cached, dict) or cached.get("hash") != h:
        return None
    return cached.get("classes")


def _save_cache(h, classes):
    os.makedirs(os.path.dirname(config.PRECISION_CACHE), exist_ok=True)
    with open(config.PRECISION_CACHE, "w", encoding="utf-8") as f:
        json.dump({"hash": h, "classes": classes}, f, ensure_ascii=False, indent=2)


class PrecisionScaler:
    """Держит квартильные границы по классам и раскладывает штрих по тирам."""

    def __init__(self, recognizer, status=None):
        self.enabled = config.PRECISION_ENABLED
        self.bounds = {}
        if not self.enabled:
            return
        if status:
            status("калибровка точности…")
        h = recognition_hash(recognizer.refs)
        classes = _load_cache(h)
        if classes is None:
            classes = run_dataset(recognizer)
            _save_cache(h, classes)
        for key, values in classes.items():
            self.bounds[key] = quartiles(values)
        # per-class множитель confidence: (среднее_все / среднее_класса)^k.
        # Слабый класс (низкое среднее) получает множитель >1 и подтягивается
        # к общей шкале, сильный — наоборот; k сжимает поправку (1 — полная,
        # 0 — без нормировки).
        all_vals = [v for vals in classes.values() for v in vals]
        global_mean = sum(all_vals) / len(all_vals) if all_vals else 0.0
        self.norm = {}
        for key, values in classes.items():
            mean = sum(values) / len(values) if values else 0.0
            raw = global_mean / mean if mean > 0 else 1.0
            self.norm[key] = raw ** config.PRECISION_NORM_K

    def normalize(self, key, confidence):
        """Приводит confidence класса к общей шкале (для порога и сравнения)."""
        if not self.enabled:
            return confidence
        return confidence * self.norm.get(key, 1.0)

    def tier(self, key, confidence):
        """Тир точности по перцентилям класса: <25 / 25-50 / 50-75 / 75-100 %."""
        if not self.enabled:
            return "normal", 1.0
        b = self.bounds.get(key)
        if not b:
            return "normal", 1.0
        if confidence < b["q1"]:
            return "imprecise", config.PRECISION_MULT["imprecise"]
        if confidence < b["q2"]:
            return "normal", config.PRECISION_MULT["normal"]
        if confidence < b["q3"]:
            return "precise", config.PRECISION_MULT["precise"]
        return "perfect", config.PRECISION_MULT["perfect"]

    def label(self, tier):
        return config.PRECISION_LABEL.get(tier, "")
