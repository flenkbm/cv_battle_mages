"""Демо «битва магов»: pygame-окно с магами и отдельное CV-окно с камерой.

Ход: игрок держит открытую ладонь в боксе (готовность), рисует фигуру указательным
пальцем, завершает кулаком. Фигура распознаётся SigilRecognizer и превращается
в заклинание:
    circle      — огонь: 30 урона и поджог (10 урона цели в конце её хода);
    square      — щит: половина урона в ответ и блок новых статусов на цель;
    loop        — лечение: +25 хп и снятие яда;
    spiral      — яд: 5 урона сразу, DoT держится 2 хода, любой следующий урон по ней ×1.3.
За ход — ACTIONS_PER_TURN действий. Статусы теряют единицу времени в конце хода
владельца, DoT-урон тоже наносится в конце хода владельца. Анимации: огонь и яд — снаряд в цель; защита и лечение — картинка поверх мага.
"""

import math
import os
import random

import cv2
import numpy as np
import pygame
from PIL import Image, ImageDraw, ImageFont

import config
import spells
from precision import PrecisionScaler
from recorder import Detect
from sigils import SigilRecognizer
from handshaker.classes import Point3D

WIDTH, HEIGHT = 1000, 640
FPS = 60

PLAYER_POS = [(250, 470), (750, 470)]
HP_BAR_W, HP_BAR_H = 360, 26
HP_MAX = 180

ACTIONS_PER_TURN = 2# spells per turn
MAGE_SCALE = 0.8# mages are drawn slightly smaller

# показ результата действия: 1.5 с на прочтение, затем 0.5 с выцветания;
# только после этого ход продолжается или переходит к следующему игроку
RESULT_HOLD = 1.5
RESULT_FADE = 0.5

# штрих в CV-окне гаснет ровно 1 с сразу после распознавания
STROKE_FADE = 1.0

# если в кадре нет руки столько секунд подряд — текущее действие обрывается
NO_HAND_TIMEOUT = 3.0

# луч света: 3 кадра на выдвижение, 0.5 с висит, 3 кадра на уборку
BEAM_STEP = 3 / FPS
BEAM_HOLD = 0.5
BEAM_W_K = 0.33  # ширина полосы относительно высоты картинки мага
BEAM_CONE_K = 6      # рассеянный конус в 6 раз шире луча
BEAM_CONE_ALPHA = 51  # ~20% от 255
BEAM_MASK_W = 256        # базовая ширина маски конуса (растягивается по длине)
BEAM_CONE_FAR_K = 1.0    # полувысота маски у цели
BEAM_CONE_RAMP_T = 0.15  # доля длины, на которой край идёт наискось

# спешка: заливка экрана и значок перемотки вперёд, моргающий 2 раза
HASTE_ANIM_DUR = 1.5
HASTE_FLASHES = 2
HASTE_OVERLAY_ALPHA = 51  # ~20% от 255
HASTE_OVERLAY_COLOR = (70, 60, 190)  # сине-фиолетовый
HASTE_ICON_COLOR = (215, 205, 255)


def haste_icon_curve(x):
    """Прозрачность значка: линейно от 100% до 10% за время вспышки."""
    return 1.0 - 0.9 * min(max(x, 0.0), 1.0)

# призма: треугольник вокруг мага — радиус, цвет и прозрачность заливки
PRISM_R = 78
PRISM_COLOR = (180, 140, 255)
PRISM_FILL_ALPHA = 26  # ~10% от 255

# порыв ветра: три дуги по 150°, летят прямой линией, разнесены по вертикали
WIND_ARC_HALF = 75      # половина угла дуги: 150° всего
WIND_ARC_ROT = 29       # наклон боковых дуг «вовне», градусы
WIND_ARC_GAP = 52       # расстояние между дугами
WIND_ARC_GAP_SIDE_K = 0.62  # крайние дуги жмутся к центру
WIND_ARC_BACK = 8       # крайние дуги сдвинуты назад, против хода
WIND_ARC_R = 44         # радиус центральной дуги
WIND_ARC_SIDE_R = 29    # радиус боковых дуг
WIND_ARC_SIDE_ALPHA_K = 0.7  # боковые дуги на треть прозрачнее
WIND_ARC_THICK = 7      # толщина штриха центральной дуги
WIND_ARC_SIDE_THICK = 6  # толщина боковых дуг

# цвет строки действия по тиру точности: сильные — золотые, слабые/неточные — красные
COLOR_STRONG = (240, 200, 60)
COLOR_WEAK = (225, 70, 60)
COLOR_NEUTRAL = (240, 240, 240)
TIER_STRONG = {"perfect"}
TIER_WEAK = {"imprecise"}

# цвет снаряда-сферы по заклинанию: (ядро, свечение/ореол)
SPELL_COLORS = {
    "circle":     ((255, 214, 140), (255, 120, 30)),   # огонь
    "spiral":     ((214, 255, 170), (110, 210, 60)),   # яд
    "wave":       ((190, 230, 255), (40, 130, 245)),   # вода
    "half_circle":((240, 255, 250), (120, 220, 210)),  # ветер
    "w":          ((255, 170, 170), (200, 30, 45)),    # кровь
    "star":       ((255, 252, 220), (250, 225, 120)),  # свет
    "loop":       ((220, 255, 225), (80, 225, 120)),   # лечение
    "hourglass":  ((255, 248, 200), (240, 200, 60)),   # спешка
    "triangle":   ((240, 220, 255), (165, 120, 250)),  # призма
}
SPELL_COLOR_DEFAULT = ((230, 230, 230), (150, 150, 150))

MAGE_PNG = os.path.join("assets", "mage.png")
FIRE_PNG = os.path.join("assets", "fire.png")
POISON_PNG = os.path.join("assets", "poison.png")
SHIELD_PNG = os.path.join("assets", "shield.png")
HEAL_PNG = os.path.join("assets", "heal.png")


def put_text(img, text, pos, color=(255, 255, 255), size=24):
    """Рисует текст с кириллицей через PIL (cv2.putText не знает русские буквы)."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = ImageFont.truetype("arial.ttf", size)
    draw.text(pos, text, font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def load_img(path, size=None):
    """Загружает PNG в pygame-поверхность или None, если файла нет."""
    if not os.path.exists(path):
        return None
    img = pygame.image.load(path).convert_alpha()
    if size:
        img = pygame.transform.smoothscale(img, size)
    return img


class Mage:
    """Визуальный маг: PNG из assets или процедурная фигура, второй развёрнут."""

    def __init__(self, pos, flip):
        self.pos = pos
        self.flip = flip
        self.png = load_img(MAGE_PNG, (180, 260))
        self.surf = self.png if self.png else self._draw_procedural()
        # уменьшение фигуры мага
        self.surf = pygame.transform.smoothscale(
            self.surf, (int(self.surf.get_width() * MAGE_SCALE), int(self.surf.get_height() * MAGE_SCALE)))
        if flip:
            self.surf = pygame.transform.flip(self.surf, True, False)

    def _draw_procedural(self):
        """Простая фигура мага на прозрачной поверхности 180x260."""
        s = pygame.Surface((180, 260), pygame.SRCALPHA)
        # мантия
        pygame.draw.polygon(s, (60, 60, 140), [(90, 90), (30, 250), (150, 250)])
        # голова
        pygame.draw.circle(s, (240, 210, 170), (90, 70), 34)
        # шляпа
        pygame.draw.polygon(s, (40, 40, 90), [(90, 0), (40, 62), (140, 62)])
        pygame.draw.rect(s, (40, 40, 90), (36, 58, 108, 12), border_radius=6)
        # посох
        pygame.draw.line(s, (120, 80, 40), (20, 250), (20, 60), 6)
        pygame.draw.circle(s, (90, 200, 255), (20, 55), 14)
        # рука
        pygame.draw.line(s, (60, 60, 140), (90, 140), (130, 170), 10)
        return s

    def draw(self, screen):
        r = self.surf.get_rect(midbottom=self.pos)
        screen.blit(self.surf, r)

    def effect_center(self):
        return (self.pos[0], self.pos[1] - self.surf.get_height() // 2 - 20)


class Game:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Битва магов")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(None, 30)
        self.small = pygame.font.SysFont(None, 22)
        self.big = pygame.font.SysFont(None, 56)

        self.detector = Detect()
        self.recognizer = SigilRecognizer()
        self.precision = PrecisionScaler(self.recognizer, status=print)

        self.cam = cv2.VideoCapture(0)

        self.mages = [Mage(PLAYER_POS[0], False), Mage(PLAYER_POS[1], True)]
        self.hp = [HP_MAX, HP_MAX]
        # status[i] = {имя: сколько ещё ходов владельца действует}
        self.status = [dict() for _ in range(2)]
        # status_value[i] = {имя: сила эффекта, зафиксированная при наложении}
        self.status_value = [dict() for _ in range(2)]
        # разовый баф урона от яда (не мешает DoT-тику яда)
        self.poison_boost = [False, False]
        self.turn_no = 1  # растёт с каждым началом хода
        self.actions_total = ACTIONS_PER_TURN  # действий в текущем ходу (с учётом спешки)
        self.actions_left = self.actions_total
        self.extra_actions = [0, 0]  # бонусные действия от спешки на следующий ход
        # текст эффекта рядом с магом: [text, ttl] у левого и правого края
        self.side_text = [["", 0.0], ["", 0.0]]
        # крупная строка действия: распознанное заклинание + тир (если не стандартный)
        self.action_text = ""
        self.action_color = COLOR_NEUTRAL
        # фаза показа результата: None / "hold" (чтение) / "fade" (выцветание)
        self.result_stage = None
        self.result_t = 0.0

        self.player = 0
        self.reset_turn()
        self.anim = None
        self._sprites = {}  # кеш статичных спрайтов эффектов: ключ -> Surface
        self.effects = []  # (kind, center, ttl) поверх мага
        self.message = "Ход игрока 1"
        self.game_over = False

        self.fire_png = load_img(FIRE_PNG, (48, 48))
        self.poison_png = load_img(POISON_PNG, (48, 48))
        self.shield_img = load_img(SHIELD_PNG, (120, 140))
        self.heal_img = load_img(HEAL_PNG, (120, 140))

    def reset_turn(self):
        self.phase = "ready"
        self.ready_time = 0.0
        self.stroke = []
        self.draw_start = 0.0
        self.draw_timed = False
        self.fist_time = 0.0
        self.no_hand_time = 0.0
        self.stroke_fade_t = None
        self.last = None

    # ---- CV ----
    def read_frame(self):
        ok, frame = self.cam.read()
        if not ok:
            return None
        return cv2.flip(frame, 1)

    def update_cv(self, frame, dt):
        """Продвигает фазы ready/draw по кадру камеры."""
        # выцветание штриха идёт независимо от анимации и показа результата
        if self.stroke_fade_t is not None:
            self.stroke_fade_t += dt
            if self.stroke_fade_t >= STROKE_FADE:
                self.stroke_fade_t = None
                self.stroke = []
        if frame is None or self.anim or self.result_stage or self.game_over:
            return
        if self.phase == "ready":
            if self.detector.check_ready(frame, config.BOX_P1, config.BOX_P2):
                self.ready_time += dt
                if self.ready_time >= config.READY_HOLD:
                    self.phase = "draw"
                    self.stroke = []
                    self.draw_start = 0.0
                    self.draw_timed = False
                    self.fist_time = 0.0
                    self.no_hand_time = 0.0
            else:
                self.ready_time = 0.0
        elif self.phase == "draw":
            last = self.stroke[-1] if self.stroke else None
            pos = self.detector.get_index_pos(frame, last)
            no_hand = pos is False
            if pos == "not passed" and last is not None:
                # точка не прошла проверку расстояния — пропускаем её, не начиная штрих заново
                pos = self.detector.get_index_pos(frame, None)
                no_hand = pos is False
            # рука не видна 3 с подряд — действие обрывается пустым штрихом
            self.no_hand_time = self.no_hand_time + dt if no_hand else 0.0
            if self.no_hand_time >= NO_HAND_TIMEOUT:
                if self.stroke:
                    self.resolve()
                else:
                    self.abort_no_hand()
                return
            # отсчёт 10 секунд начинается с момента, когда вытянут указательный палец
            if isinstance(pos, Point3D) and not self.draw_timed:
                self.draw_timed = True
                self.draw_start = 0.0
            if self.draw_timed:
                self.draw_start += dt
            # кулак завершает ход только если штрих уже начат и держится FIST_HOLD секунд
            if pos == "stop" and self.stroke:
                self.fist_time += dt
            else:
                self.fist_time = 0.0
            if isinstance(pos, Point3D):
                self.stroke.append(pos)
            done = (self.fist_time >= config.FIST_HOLD
                    or (self.draw_timed and self.draw_start >= config.DRAW_TIME)
                    or len(self.stroke) > 4000)
            if done:
                self.resolve()

    def abort_no_hand(self):
        """Руки нет 3 с и штрих не начат — действие пропускается."""
        self.phase = "resolve"
        self.action_text = "Руки нет 3 с — ход пропущен"
        self.action_color = COLOR_WEAK
        self.message = ""
        self.start_anim("miss", self.player)

    def resolve(self):
        """Распознаёт штрих и запускает эффект заклинания."""
        self.phase = "resolve"
        # штрих больше не нужен — он гаснет в CV-окне сам
        if self.stroke:
            self.stroke_fade_t = 0.0
        if len(self.stroke) < 5:
            self.action_text = "Штрих пуст — ход пропущен"
            self.action_color = COLOR_WEAK
            self.message = ""
            self.start_anim("miss", self.player)
            return
        scores = self.recognizer.scores(self.stroke)
        # нормировка confidence по классу перед порогом и сравнением
        norm_scores = {k: self.precision.normalize(k, v) for k, v in scores.items()} if scores else {}
        rec = None
        if norm_scores:
            best_name = max(norm_scores, key=norm_scores.get)
            if norm_scores[best_name] >= self.recognizer.threshold:
                rec = (best_name, scores[best_name])
        # слепота хранит множитель (1 - штраф)^n; на уверенность она действует
        # так же мультипликативно, но не опускает её ниже порога
        blind = self.status_value[self.player].get("blind", 1.0) if "blind" in self.status[self.player] else 1.0
        if rec is not None and blind < 1.0:
            key0, conf0 = rec
            rec = (key0, max(conf0 * blind, config.SIGIL_THRESHOLD + 1e-6))
        if config.DEBUG:
            self.debug_report(scores, norm_scores, rec)
        if rec is None:
            self.action_text = "Не распознано — ход пропущен"
            self.action_color = COLOR_WEAK
            self.message = ""
            self.start_anim("miss", self.player)
            return
        key, conf = rec
        tier, mult = self.precision.tier(key, conf)
        label = self.precision.label(tier)
        # в CV-окне остаётся только распознанное название, тир показываем в pygame
        sp = spells.spec(key) or {}
        title = sp.get("name", key)
        self.action_text = f"{title} — {label} (x{mult:g})" if label else title
        if tier in TIER_STRONG:
            self.action_color = COLOR_STRONG
        elif tier in TIER_WEAK:
            self.action_color = COLOR_WEAK
        else:
            self.action_color = COLOR_NEUTRAL
        self.apply_spell(key, self.player, mult, tier, label)

    def debug_report(self, scores, norm_scores, rec):
        """Печатает топ-2 классов (сырой и нормированный), порог и итог."""
        if not scores:
            print("[debug] нет оценок")
            return
        ranked = sorted(norm_scores.items(), key=lambda kv: kv[1], reverse=True)[:2]
        top = ", ".join(f"{k}={scores.get(k, 0):.3f}->{v:.3f}" for k, v in ranked)
        passed = rec is not None
        threshold = self.recognizer.threshold
        if passed:
            key, conf = rec
            tier, mult = self.precision.tier(key, conf)
            label = self.precision.label(tier)
            print(f"[debug] top2: {top} | порог {threshold:.2f} | прошло: да "
                  f"({key} {conf:.3f}) | тир {tier} x{mult:.2f}{' (' + label + ')' if label else ''}")
        else:
            best = ranked[0] if ranked else ("—", 0.0)
            print(f"[debug] top2: {top} | порог {threshold:.2f} | прошло: нет "
                  f"(лучший {best[0]} норм {best[1]:.3f})")

    def add_status(self, player, name, turns, power=None, cap=None):
        """Накладывает статус; повторное наложение складывает ходы и силу.

        Сила складывается только у числовых эффектов (DoT, слепота); у состояний
        без силы (мокрый) складывается лишь длительность. cap — потолок ходов,
        чтобы бесконечный стак не превращал дебафф в вечный.
        """
        if turns <= 0:
            return
        st = self.status[player]
        sv = self.status_value[player]
        if name in st:
            st[name] += turns
            if power is not None:
                sv[name] = sv.get(name, 0) + power
        else:
            st[name] = turns
            if power is not None:
                sv[name] = power
        if cap is not None:
            st[name] = min(st[name], cap)

    def add_stack_status(self, player, name, turns, base_penalty, max_turns=None):
        """Стакующийся штраф: множитель перемножается как (1 - p)^n.

        В status_value лежит накопленный множитель (1 = без штрафа), иначе
        штраф считался бы суммой и уходил в минус. Длительность складывается,
        но не выше max_turns, если он задан.
        """
        st = self.status[player]
        sv = self.status_value[player]
        factor = sv.get(name, 1.0) if name in st else 1.0
        sv[name] = factor * (1.0 - base_penalty)
        st[name] = st.get(name, 0) + turns
        if max_turns is not None:
            st[name] = min(st[name], max_turns)

    def stack_cap(self, base_turns):
        """Потолок длительности: STACK_CAP_K обычных значений статуса."""
        return spells.STACK_CAP_K * base_turns

    def reduce_status(self, player, name, n=1):
        """Снимает n ходов статуса; DoT при этом не срабатывает. Возвращает True, если снят полностью."""
        st = self.status[player]
        if name not in st:
            return False
        st[name] -= n
        if st[name] <= 0:
            del st[name]
            self.status_value[player].pop(name, None)
            if name == "poison":
                self.poison_boost[player] = False
            return True
        return False

    def clear_status(self, player, name):
        """Снимает статус целиком, сколько бы слоёв ни накопилось; DoT не срабатывает."""
        if name not in self.status[player]:
            return False
        self.status[player].pop(name, None)
        self.status_value[player].pop(name, None)
        if name == "poison":
            self.poison_boost[player] = False
        return True

    def trigger_bleed_poison(self, target):
        """Комбо кровь+яд: урон = (яд + кровь) * COMBO_K наносится сразу.

        Триггер лишь обнуляет длительности обоих статусов; DoT-тик при этом
        не срабатывает (это «снятие», а не естественное истечение).
        Бафф яда усиливает комбо-урон так же, как обычный урон.
        Атакующего не лечит.
        """
        poison = self.status_value[target].get("poison", 0)
        bleed = self.status_value[target].get("bleed", 0)
        for name in ("bleed", "poison"):
            self.status[target].pop(name, None)
            self.status_value[target].pop(name, None)
        dmg = (poison + bleed) * spells.COMBO_K
        if self.poison_boost[target]:
            dmg *= spells.POISON_BOOST_K
        self.poison_boost[target] = False
        dmg = int(round(dmg))
        self.hp[target] = max(0, self.hp[target] - dmg)
        self.effects.append(["burn", self.mages[target].effect_center(), 0.9])
        self.set_side(target, f"Кровь+яд: -{dmg} хп")
        if self.hp[target] <= 0:
            self.game_over = True

    def expire_defense(self, player):
        """Снять щит/призму, если они уже пережили ход врага (осталось <=1).

        Так защита закрывает ровно один ход противника и снимается к своему
        следующему ходу, а не висит лишний свой ход.
        """
        for name in ("shield", "prism"):
            if self.status[player].get(name, 0) <= 1:
                self.status[player].pop(name, None)
                self.status_value[player].pop(name, None)

    def end_turn(self, player):
        """Конец хода player: его DoT тикает, затем его статусы теряют единицу времени.

        DoT срабатывает в конце хода того, на ком висит. Статусы живут в единицах
        ходов владельца, поэтому один тик = одно снятие единицы.
        Бафф отравы усиливает любой урон, но расходуется только прямым попаданием
        (заклинание/комбо), а не тиком DoT — иначе яд съедал бы свой же бафф.
        """
        st = self.status[player]
        parts = []
        boost_k = spells.POISON_BOOST_K if self.poison_boost[player] else 1.0
        if st.get("poison", 0) > 0:
            dmg = int(round(self.status_value[player].get("poison", 0) * boost_k))
            self.hp[player] = max(0, self.hp[player] - dmg)
            parts.append(f"Яд: -{dmg} хп")
        if st.get("bleed", 0) > 0:
            dmg = int(round(self.status_value[player].get("bleed", 0) * boost_k))
            self.hp[player] = max(0, self.hp[player] - dmg)
            parts.append(f"Кровотечение: -{dmg} хп")
        if st.get("burn", 0) > 0:
            dmg = int(round(self.status_value[player].get("burn", 0) * boost_k))
            self.hp[player] = max(0, self.hp[player] - dmg)
            parts.append(f"Горение: -{dmg} хп")
        if self.hp[player] <= 0:
            self.game_over = True
        for name in list(st):
            st[name] -= 1
            if st[name] <= 0:
                del st[name]
                self.status_value[player].pop(name, None)
        return ", ".join(parts)

    def spell_text_fields(self, sp, mult, dur, tier, wet=1.0):
        """Числа эффектов для подстановки в тексты после масштабирования точностью."""
        k = mult * wet
        return {
            "b": int(round(sp.get("burn", 0) * k)) if sp.get("burn") else 0,
            "p": int(round(sp.get("poison", 0) * k)) if sp.get("poison") else 0,
            "pt": self.until_label(1 if tier == "imprecise" else spells.POISON_TURNS),
            "bl": int(round(sp.get("bleed", 0) * k)) if sp.get("bleed") else 0,
            "s": round(sp.get("blind", 0) * k * 100) if sp.get("blind") else 0,
            "bm": sp.get("burn_mult", 1),
            "w": round(min(spells.WET_BUFF_PENALTY * k, 0.5) * 100) if sp.get("wet") else 0,
        }

    def apply_spell(self, key, attacker, mult=1.0, tier="normal", label=""):
        """Применяет заклинание по описанию из spells.SPELLS и запускает анимацию.

        mult — множитель силы от точности начертания (см. precision.py).
        Все числовые эффекты умножаются на mult; длительность статусов трогает
        только слабый тир (режется до 1 хода). Округление — одно, int(round()).
        """
        sp = spells.spec(key)
        if sp is None:
            self.message = "Заклинание без эффекта"
            self.start_anim("miss", attacker)
            return
        defender = 1 - attacker
        dur = 1 if tier == "imprecise" else spells.STATUS_TURNS
        dst = self.status[defender]
        dsv = self.status_value[defender]
        ast = self.status[attacker]
        # мокрый кастующего ослабляет силу всех накладываемых им статусов
        wet_self = self.status_value[attacker].get("wet", 1.0) if "wet" in ast else 1.0

        # холод (вода + ветер) запрещает огонь на ход цели
        if key == "circle" and "cold" in ast:
            self.message = "Огонь заблокирован: цель во власти холода"
            self.set_side(attacker, "огонь заблокирован холодом")
            self.start_anim("miss", attacker)
            return

        # спешку нельзя повесить повторно, пока она активна
        if sp.get("haste") and "haste" in ast:
            self.message = "Спешка уже действует — приём заблокирован"
            self.set_side(attacker, "спешка уже есть")
            self.start_anim("miss", attacker)
            return

        # кровная цена каста
        if sp.get("self_damage"):
            cost = int(round(sp["self_damage"] * mult))
            self.hp[attacker] = max(0, self.hp[attacker] - cost)

        shielded = False
        n = 0
        # --- урон по врагу ---
        if sp.get("damage"):
            dmg = sp["damage"] * mult
            # бафф яда: усиленный следующий урон; мокрый ослабляет его
            if sp.get("use_poison_boost", True) and self.poison_boost[defender]:
                k = spells.POISON_BOOST_K
                if "wet" in dst:
                    wet_factor = self.status_value[defender].get("wet", 1.0)
                    k = 1 + (k - 1) * wet_factor
                dmg *= k
                self.poison_boost[defender] = False
            # призма перенаправляет часть во врага ДО щита
            back = 0
            if "prism" in dst:
                redirect = dsv.get("prism", spells.PRISM_REDIRECT)
                back = int(round(dmg * redirect))
                dmg -= dmg * redirect
            # щит ослабляет остаток
            if "shield" in dst:
                dmg /= dsv["shield"]
                dst.pop("shield", None)
                dsv.pop("shield", None)
                shielded = True
            n = int(round(dmg))
            self.hp[defender] = max(0, self.hp[defender] - n)
            # отражение призмы бьёт до лечения
            if back:
                self.hp[attacker] = max(0, self.hp[attacker] - back)
            # вампиризм
            if sp.get("lifesteal"):
                heal = int(round(n * sp["lifesteal"]))
                self.hp[attacker] = min(HP_MAX, self.hp[attacker] + heal)
            fmt = self.spell_text_fields(sp, mult, dur, tier, wet_self)
            self.message = sp.get("msg_shielded" if shielded else "msg", "{a}").format(
                n=n, k=spells.POISON_BOOST_K, a=sp.get("name", ""), **fmt)
            self.set_side(defender, sp.get("side_shielded" if shielded else "side", "").format(
                n=n, k=spells.POISON_BOOST_K, **fmt))
            self.start_anim(key, attacker)

        # --- лечение себя и снятие статусов (чистка: статус целиком, без DoT) ---
        removed = []
        for name in sp.get("self_cleanse", []):
            if name in ast:
                self.clear_status(attacker, name)
                removed.append(spells.STATUS_NAME.get(name, name))
        if sp.get("heal"):
            heal = int(round(sp["heal"] * mult))
            self.hp[attacker] = min(HP_MAX, self.hp[attacker] + heal)
            if not sp.get("damage"):
                note = f", снято: {', '.join(removed)}" if removed else ""
                self.message = f"{sp.get('msg', '').format(n=heal)}{note}"
                self.set_side(attacker, f"{sp.get('side', '').format(n=heal)}{note}")
                self.start_anim(key, attacker)

        # --- статусы врагу ---
        # повторное наложение складывает длительность, а DoT/слепоту — и по силе
        if sp.get("burn"):
            if "wet" in dst:
                dst.pop("wet", None)
                dsv.pop("wet", None)
            else:
                self.add_status(defender, "burn", dur, int(round(sp["burn"] * mult * wet_self)),
                                cap=self.stack_cap(spells.STATUS_TURNS))
        # ветер по мокрой цели обращает воду в холод и блокирует огонь
        if sp.get("cold") and "wet" in dst:
            dst.pop("wet", None)
            dsv.pop("wet", None)
            self.add_status(defender, "cold", spells.COLD_TURNS,
                            cap=self.stack_cap(spells.COLD_TURNS))
            if sp.get("cold_msg"):
                fmt = self.spell_text_fields(sp, mult, dur, tier, wet_self)
                self.message = sp["cold_msg"].format(n=n, **fmt)
                self.set_side(defender, sp["cold_side"].format(n=n, **fmt))
        # ветер по горящей цели: удваивает силу огня и добавляет 1 ход
        elif sp.get("burn_mult") and "burn" in dst:
            dsv["burn"] = int(round(dsv.get("burn", 0) * sp["burn_mult"]))
            self.add_status(defender, "burn", 1, cap=self.stack_cap(spells.STATUS_TURNS))
        if sp.get("poison"):
            if "shield" in dst or shielded:
                if not sp.get("damage"):
                    self.message = sp.get("msg_shielded", "Яд заблокирован щитом")
                    self.set_side(defender, sp.get("side_shielded", ""))
                    self.start_anim(key, attacker)
            else:
                pdur = 1 if tier == "imprecise" else spells.POISON_TURNS
                self.add_status(defender, "poison", pdur, int(round(sp["poison"] * mult * wet_self)),
                                cap=self.stack_cap(spells.POISON_TURNS))
                if sp.get("poison_boost", True):
                    self.poison_boost[defender] = True
                if "bleed" in dst:
                    self.trigger_bleed_poison(defender)
                if not sp.get("damage"):
                    fmt = self.spell_text_fields(sp, mult, dur, tier, wet_self)
                    self.message = sp.get("msg", "").format(n=0, k=spells.POISON_BOOST_K, **fmt)
                    self.set_side(defender, sp.get("side", "").format(n=0, k=spells.POISON_BOOST_K, **fmt))
                    self.start_anim(key, attacker)
        if sp.get("bleed"):
            self.add_status(defender, "bleed", dur, int(round(sp["bleed"] * mult * wet_self)),
                            cap=self.stack_cap(spells.STATUS_TURNS))
            # кровь по уже отравленной цели: комбо срабатывает сразу
            if "poison" in dst:
                self.trigger_bleed_poison(defender)
        if sp.get("wet"):
            if "burn" in dst:
                # вода гасит половину горения (вверх): 3 хода -> остаётся 1
                cut = (dst["burn"] + 1) // 2
                dst["burn"] -= cut
                if dst["burn"] <= 0:
                    dst.pop("burn", None)
                    dsv.pop("burn", None)
                # в этом случае мокрый не вешается — правим текст под факт гашения
                gone = dst.get("burn", 0)
                note = (f"горение снято" if gone <= 0 else f"горение -{cut} ход(а)")
                self.message = f"Вода: {n} урона, {note}"
                self.set_side(defender, f"-{n} хп, {note}")
            else:
                # штраф мокрого тоже масштабируется точностью и ослабляется своим мокрым;
                # не выше 50%, чтобы (1 - p) оставался положительным
                wet_penalty = min(spells.WET_BUFF_PENALTY * mult * wet_self, 0.5)
                self.add_stack_status(defender, "wet", spells.WET_TURNS, wet_penalty,
                                      max_turns=self.stack_cap(spells.WET_TURNS))
                if not sp.get("damage"):
                    pct = round(wet_penalty * 100)
                    self.message = sp.get("msg", "").format(n=0, w=pct)
                    self.set_side(defender, sp.get("side", "").format(n=0, w=pct))
                    self.start_anim(key, attacker)
        if sp.get("blind"):
            # слепота складывается перемножением штрафа, не выше общего потолка стака
            self.add_stack_status(defender, "blind", dur, sp["blind"] * mult * wet_self,
                                  max_turns=self.stack_cap(spells.STATUS_TURNS))
        if sp.get("prism"):
            # доля отражения масштабируется точностью и ослабляется мокрым: не выше 50%
            redirect = min(spells.PRISM_REDIRECT * mult * wet_self, 0.5)
            # повторный каст не заменяет призму, а срастается с ней: (старая + новая) * 2/3
            if "prism" in ast:
                redirect = (self.status_value[attacker].get("prism", 0.0) + redirect) * spells.PRISM_MERGE_K
            ast["prism"] = spells.SHIELD_TURNS
            self.status_value[attacker]["prism"] = round(redirect, 4)
            if not sp.get("damage"):
                self.message = sp.get("msg", "Призма").format(r=round(redirect * 100))
                self.set_side(attacker, sp.get("side", "призма"))
                self.start_anim(key, attacker)
        # --- баффы себе ---
        if sp.get("shield"):
            eff = mult * self.status_value[attacker].get("wet", 1.0) if "wet" in ast else mult
            ast["shield"] = 1 if tier == "imprecise" else spells.SHIELD_TURNS
            dsv_s = self.status_value[attacker]
            dsv_s["shield"] = 1 + eff
            if not sp.get("damage"):
                self.message = sp.get("msg", "")
                self.set_side(attacker, sp.get("side", ""))
                self.start_anim(key, attacker)
        if sp.get("haste"):
            ast["haste"] = 2
            self.extra_actions[attacker] = 1
            self.message = sp.get("msg", "Спешка: +1 действие на следующий ход")
            self.set_side(attacker, sp.get("side", "спешка"))
            self.start_anim(key, attacker)
        if self.hp[defender] <= 0:
            self.game_over = True

    def set_side(self, side, text, ttl=1.4):
        """Кладёт текст эффекта к краю окна рядом с магом side."""
        self.side_text[side] = [text, ttl]

    def start_anim(self, key, caster):
        """Запускает снаряд-сферу заклинания key; "miss" — серый промах.

        Боевые заклинания летят в противника, лечебные и баффы вспыхивают
        сферой у самого кастующего.
        """
        sp = spells.spec(key) or {}
        offensive = bool(sp.get("damage"))
        target = 1 - caster if offensive else caster
        core, glow = SPELL_COLORS.get(key, SPELL_COLOR_DEFAULT)
        style = {"star": "beam", "half_circle": "arcs", "hourglass": "haste"}.get(key, "sphere")
        if style == "beam":
            dur = BEAM_STEP * 2 + BEAM_HOLD
        elif style == "arcs":
            dur = 0.55
        elif style == "haste":
            dur = HASTE_ANIM_DUR
        else:
            dur = 0.55 if offensive else 0.8
        self.anim = {
            "key": key,
            "core": core,
            "glow": glow,
            "style": style,
            "offensive": offensive,
            "t": 0.0,
            "dur": dur,
            "src": self.mages[caster].effect_center(),
            "dst": self.mages[target].effect_center(),
            "width": max(6, int(self.mages[caster].surf.get_height() * BEAM_W_K)),
        }

    def update_result(self, dt):
        """Держит результат 2 с, затем выцветает 0.5 с, затем двигает ход дальше."""
        if not self.result_stage:
            return
        self.result_t += dt
        if self.result_stage == "hold":
            if self.result_t >= RESULT_HOLD:
                self.result_stage = "fade"
                self.result_t = 0.0
            return
        if self.result_t >= RESULT_FADE:
            self.result_stage = None
            self.result_t = 0.0
            self.advance_turn()

    def result_alpha(self):
        """Прозрачность текста действия: 1 при чтении, 0..1 при выцветании."""
        if self.result_stage == "fade":
            p = min(self.result_t / RESULT_FADE, 1.0)
            return 1.0 - p
        return 1.0

    def update_anim(self, dt):
        """Продвигает анимацию; в конце действия запускает показ результата."""
        if not self.anim:
            return
        self.anim["t"] += dt
        if self.anim["t"] < self.anim["dur"]:
            return
        self.anim = None
        if self.game_over:
            self.message = f"Победа: {self.winner_name()}"
            self.result_stage = "hold"
            self.result_t = 0.0
            self.reset_turn()
            return
        # анимация закончилась — показываем итог, ход двигаем после выцветания
        self.result_stage = "hold"
        self.result_t = 0.0
        self.phase = "result"

    def advance_turn(self):
        """Следующее действие/ход: вызывается после выцветания текста результата."""
        if self.game_over:
            return
        # итог предыдущего действия больше не показываем
        self.action_text = ""
        self.message = ""
        self.actions_left -= 1
        if self.actions_left > 0:
            # у игрока остались действия — продолжаем его же ход
            done = self.actions_total - self.actions_left + 1
            self.message = f"Ход игрока {self.player + 1}: действие {done}/{self.actions_total}"
            self.reset_turn()
            return
        # ход игрока завершён: его DoT тикает в конце его хода
        turn_msg = self.end_turn(self.player)
        if turn_msg:
            self.effects.append(["burn", self.mages[self.player].effect_center(), 0.9])
            self.set_side(self.player, turn_msg)
        if self.game_over:
            self.message = f"{turn_msg}. Победа: {self.winner_name()}".lstrip(". ") if turn_msg else f"Победа: {self.winner_name()}"
            self.reset_turn()
            return
        # передача хода второму
        self.player = 1 - self.player
        self.expire_defense(self.player)
        self.actions_total = ACTIONS_PER_TURN + self.extra_actions[self.player]
        self.extra_actions[self.player] = 0
        self.actions_left = self.actions_total
        self.message = turn_msg or f"Ход игрока {self.player + 1}"
        self.reset_turn()

    def winner_name(self):
        alive = [i for i in range(2) if self.hp[i] > 0]
        if len(alive) == 2:
            return "никто"
        if len(alive) == 1:
            return f"Игрок {alive[0] + 1}"
        return "ничья"

    # ---- render ----
    def draw_hp(self):
        for i, hp in enumerate(self.hp):
            x = 20 if i == 0 else WIDTH - HP_BAR_W - 20
            y = 20
            frac = hp / HP_MAX
            pygame.draw.rect(self.screen, (60, 60, 60), (x, y, HP_BAR_W, HP_BAR_H), border_radius=6)
            col = (60, 190, 60) if frac > 0.5 else (220, 160, 40) if frac > 0.25 else (200, 60, 60)
            pygame.draw.rect(self.screen, col, (x, y, int(HP_BAR_W * frac), HP_BAR_H), border_radius=6)
            pygame.draw.rect(self.screen, (150, 150, 150), (x, y, HP_BAR_W, HP_BAR_H), 2, border_radius=6)
            label = self.font.render(f"P{i + 1}: {hp}/{HP_MAX}", True, (240, 240, 240))
            self.screen.blit(label, (x + 8, y + 2))

    def draw_sphere(self, center, radius, core, glow, alpha=255):
        """Сфера заклинания: мягкий ореол, цветное тело и яркое ядро.

        Готовая сфера рисуется один раз и кешируется; в кадре меняется только
        общая прозрачность (set_alpha), геометрия не пересчитывается.
        """
        cx, cy = int(center[0]), int(center[1])
        r = max(1, int(radius))
        surf = self._sprites.get(("sphere", core, glow, r))
        if surf is None:
            surf = pygame.Surface((r * 4, r * 4), pygame.SRCALPHA)
            hc = surf.get_width() // 2
            for i in enumerate((1.0, 0.72, 0.45)):
                n, f = i
                surf_alpha = int(255 * (0.16 + 0.12 * n))
                pygame.draw.circle(surf, (*glow, surf_alpha), (hc, hc), int(r * (1.9 - 0.35 * n)))
            pygame.draw.circle(surf, (*glow, 255), (hc, hc), r)
            pygame.draw.circle(surf, (*core, 255), (hc, hc), max(1, int(r * 0.6)))
            self._sprites[("sphere", core, glow, r)] = surf
        surf.set_alpha(alpha)
        self.screen.blit(surf, surf.get_rect(center=(cx, cy)))

    def draw_beam(self, anim):
        """Луч света: растёт от кастующего, висит, затем втягивается в цель."""
        t = anim["t"]
        grow = BEAM_STEP
        retract = False
        if t < grow:
            frac = t / grow
        elif t < grow + BEAM_HOLD:
            frac = 1.0
        else:
            frac = max(0.0, 1.0 - (t - grow - BEAM_HOLD) / grow)
            retract = True
        if frac <= 0:
            return
        sx, sy = anim["src"]
        tx, ty = anim["dst"]
        dx, dy = tx - sx, ty - sy
        full = math.hypot(dx, dy) or 1.0
        ux, uy = dx / full, dy / full
        length = max(2, full * frac)
        width = anim["width"]

        def beam_center():
            # рост: хвост у кастующего; уборка: дальний конец у цели, хвост ползёт к ней
            if retract:
                return (tx - ux * length / 2, ty - uy * length / 2)
            return (sx + ux * length / 2, sy + uy * length / 2)

        angle_deg = math.degrees(math.atan2(-uy, ux))

        # рассеянный свет: тянется от кастующего до края экрана, но выдвигается
        # и гаснет синхронно с лучом — длина пропорциональна той же доле frac.
        # Маска строится на полную длину до края и обрезается, поэтому профиль
        # конуса не сжимается по мере выдвижения.
        edge_len = self.ray_to_edge(sx, sy, ux, uy)
        cone = self.make_beam_cone(int(edge_len), width, anim["core"])
        if cone is not None:
            if retract:
                # уборка: свет сохраняет полную длину и гаснет вместе с лучом,
                # иначе он обрывался бы в воздухе раньше цели
                take = cone.get_width()
                cone.set_alpha(max(0, min(255, int(255 * frac))))
                part = cone
            else:
                # выдвижение: свет удлиняется той же долей, что и луч
                take = max(1, min(cone.get_width(), int(edge_len * frac)))
                cone.set_alpha(255)
                part = cone.subsurface((0, 0, take, cone.get_height()))
            cone_rot = pygame.transform.rotate(part, angle_deg)
            cone_mid = (sx + ux * take / 2, sy + uy * take / 2)
            self.screen.blit(cone_rot, cone_rot.get_rect(
                center=(int(cone_mid[0]), int(cone_mid[1]))))

        h = int(width * 1.9)
        layer = pygame.Surface((int(length), h), pygame.SRCALPHA)
        pygame.draw.rect(layer, (*anim["glow"], 90), (0, (h - width) // 2, int(length), width),
                         border_radius=width // 2)
        core_w = max(3, int(width * 0.45))
        pygame.draw.rect(layer, (*anim["core"], 255), (0, h // 2 - core_w // 2, int(length), core_w),
                         border_radius=core_w // 2)
        layer = pygame.transform.rotate(layer, angle_deg)
        mid = beam_center()
        self.screen.blit(layer, layer.get_rect(center=(int(mid[0]), int(mid[1]))))

    def ray_to_edge(self, sx, sy, ux, uy):
        """Длина луча от точки до границы экрана в направлении (ux, uy)."""
        dists = []
        if ux > 1e-6:
            dists.append((WIDTH - sx) / ux)
        elif ux < -1e-6:
            dists.append(-sx / ux)
        if uy > 1e-6:
            dists.append((HEIGHT - sy) / uy)
        elif uy < -1e-6:
            dists.append(-sy / uy)
        return max(2.0, min(dists) if dists else 2.0)

    def cone_mask(self, cone_h):
        """Бинарная маска конуса: попадание пикселя проверяется подстановкой в функцию.

        Оси нормированы в 0..1: x — вдоль луча, y — поперёк. Полуширина конуса
        линейно растёт от толщины луча до полной за первые RAMP_T длины, дальше
        остаётся постоянной — край конуса сначала идёт наискось, потом
        параллельно лучу.
        Пиксель принадлежит конусу, если |y - 0.5| * 2 <= half(x) — то есть
        фактически для горизонтального луча x и y «поменяны местами»: функция
        считается от x, а сравнивается с поперечной координатой.

        Маска бинарная (альфа 0 или BEAM_CONE_ALPHA) и строится крупнее, затем
        уменьшается smoothscale — отсюда ровный мягкий край без градиента внутри.
        """
        key = ("cone_mask", cone_h)
        mask = self._sprites.get(key)
        if mask is not None:
            return mask
        w = BEAM_MASK_W
        ss = 4  # суперсэмплинг по высоте
        hh_px = cone_h * ss
        xs = (np.arange(w, dtype=np.float32) + 0.5) / w
        ys = (np.arange(hh_px, dtype=np.float32) + 0.5) / hh_px
        dist = np.abs(ys - 0.5) * 2.0                     # 0 на оси, 1 у края
        # первая часть длины — прямая наискось от толщины луча до полной ширины,
        # дальше край строго параллелен лучу
        near = 1.0 / BEAM_CONE_K
        ramp = np.minimum(1.0, xs / BEAM_CONE_RAMP_T)
        half = near + (BEAM_CONE_FAR_K - near) * ramp
        inside = dist[None, :] <= half[:, None]           # (w, hh_px)
        alpha = np.where(inside, BEAM_CONE_ALPHA, 0).astype(np.uint8).T  # (hh_px, w)
        rgba = np.empty((hh_px, w, 4), np.uint8)
        rgba[...] = 255
        rgba[:, :, 3] = alpha
        mask = pygame.image.fromstring(rgba.tobytes(), (w, hh_px), "RGBA").convert_alpha()
        mask = pygame.transform.smoothscale(mask, (w, cone_h))
        self._sprites[key] = mask
        return mask

    def make_beam_cone(self, length, width, color):
        """Конус рассеянного света: однородная заливка, обрезанная маской-параболой."""
        cone_h = max(4, int(width * BEAM_CONE_K))
        w = max(2, length)
        mask = self.cone_mask(cone_h)
        cone = pygame.transform.smoothscale(mask, (w, cone_h))
        # красим маску в цвет луча, прозрачность из маски сохраняется
        cone.fill(color, special_flags=pygame.BLEND_RGB_MULT)
        return cone

    def draw_arc(self, center, radius, rot, core, glow, width, alpha):
        """Дуга 150°: хорда вертикальна, выгиб смотрит по направлению полёта.

        Форма дуги зависит только от радиуса, поворота и цвета — она кешируется,
        прозрачность задаётся при блите.
        """
        key = ("arc", radius, rot, core, glow, width)
        layer = self._sprites.get(key)
        if layer is None:
            pts = []
            n = 20
            cr, sr = math.cos(math.radians(rot)), math.sin(math.radians(rot))
            for i in range(n + 1):
                a = math.radians(-WIND_ARC_HALF + 2 * WIND_ARC_HALF * i / n)
                x, y = radius * math.cos(a), radius * math.sin(a)
                pts.append((radius * 1.5 + x * cr - y * sr, radius * 1.5 + x * sr + y * cr))
            layer = pygame.Surface((radius * 3, radius * 3), pygame.SRCALPHA)
            pygame.draw.lines(layer, (*glow, int(255 * 0.45)), False, pts, width + 5)
            pygame.draw.lines(layer, (*core, 255), False, pts, width)
            self._sprites[key] = layer
        layer.set_alpha(alpha)
        self.screen.blit(layer, layer.get_rect(center=(int(center[0]), int(center[1]))))

    def draw_wind_arcs(self, anim):
        """Три дуги 150° летят прямой линией: центральная ровно, боковые наклонены вовне."""
        p = min(anim["t"] / anim["dur"], 1.0)
        if p >= 1.0:
            return
        sx, sy = anim["src"]
        dx, dy = anim["dst"][0] - sx, anim["dst"][1] - sy
        full = math.hypot(dx, dy) or 1.0
        ux, uy = dx / full, dy / full
        nx, ny = -uy, ux  # нормаль к направлению полёта
        # зеркало: у второго игрока полёт идёт в обратную сторону, наклон дуг тоже
        mirror = 1 if ux >= 0 else -1
        alpha = int(255 * min(1.0, p / 0.15)) if p < 0.15 else int(255 * min(1.0, (1 - p) / 0.3))
        cx, cy = sx + dx * p, sy + dy * p
        for i in (-1, 0, 1):
            side = i != 0
            off = i * WIND_ARC_GAP * (WIND_ARC_GAP_SIDE_K if side else 1.0)
            r = WIND_ARC_SIDE_R if side else WIND_ARC_R
            # крайние дуги отстают от центральной, против направления полёта
            back = WIND_ARC_BACK if side else 0
            center = (cx + nx * off - ux * back, cy + ny * off - uy * back)
            a = max(0, alpha * (WIND_ARC_SIDE_ALPHA_K if side else 1.0))
            self.draw_arc(center, r, i * WIND_ARC_ROT * mirror, anim["core"], anim["glow"],
                          WIND_ARC_THICK if i == 0 else WIND_ARC_SIDE_THICK, int(a))

    def draw_projectile(self):
        """Диспетчер анимаций: луч, дуги ветра или сфера."""
        anim = self.anim
        if not anim or "core" not in anim:
            return
        if anim["style"] == "beam":
            self.draw_beam(anim)
            return
        if anim["style"] == "arcs":
            self.draw_wind_arcs(anim)
            return
        if anim["style"] == "haste":
            self.draw_haste(anim)
            return
        p = min(anim["t"] / anim["dur"], 1.0)
        sx, sy = anim["src"]
        if anim["offensive"]:
            dx, dy = anim["dst"]
            x = sx + (dx - sx) * p
            y = sy + (dy - sy) * p - 70 * np.sin(np.pi * p)
            # сфера чуть раздувается к концу полёта
            r = 14 + 8 * p
            alpha = 255
        else:
            # вспышка на месте: сфера разрастается и гаснет
            x, y = sx, sy
            r = 16 + 34 * p
            alpha = int(255 * (1 - p) ** 1.4)
        self.draw_sphere((x, y), r, anim["core"], anim["glow"], alpha)

    def draw_haste(self, anim):
        """Спешка: весь экран заливается сине-фиолетовым, значок перемотки моргает 2 раза."""
        t = anim["t"]
        # заливка: плавно проявляется и гаснет к концу, пик — 20% непрозрачности
        p = min(t / anim["dur"], 1.0)
        edge = min(1.0, min(p, 1.0 - p) * 6) if 0 < p < 1 else 0.0
        a = int(HASTE_OVERLAY_ALPHA * max(0.0, edge))
        if a > 0:
            layer = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            layer.fill((*HASTE_OVERLAY_COLOR, a))
            self.screen.blit(layer, (0, 0))
        # значок: HASTE_FLASHES морганий; внутри вспышки x идёт 0..1,
        # альфа = 255 * haste_icon_curve(x) — яркий старт и плавное затухание
        cycle = anim["dur"] / HASTE_FLASHES
        phase = (t % cycle) / cycle
        icon_alpha = int(round(255 * haste_icon_curve(phase)))
        if icon_alpha <= 4:
            return
        cx, cy = anim["src"]
        icon = self._sprites.get(("haste_icon",))
        if icon is None:
            size = 46
            icon = pygame.Surface((int(size * 2.8), int(size * 1.6)), pygame.SRCALPHA)
            w, h = icon.get_width(), icon.get_height()
            for k in (0, 1):
                x0 = w // 2 - size + k * (size // 2 + 6)
                pygame.draw.polygon(icon, (*HASTE_ICON_COLOR, 255), [
                    (x0, h // 2 - size // 2),
                    (x0, h // 2 + size // 2),
                    (x0 + size, h // 2),
                ])
            self._sprites[("haste_icon",)] = icon
        icon.set_alpha(icon_alpha)
        self.screen.blit(icon, icon.get_rect(center=(int(cx), int(cy))))

    def draw_effects(self):
        """Короткая вспышка лечения/горения (исчезает по таймеру)."""
        for eff in list(self.effects):
            kind, center, ttl = eff
            eff[2] -= 1 / FPS
            if eff[2] <= 0:
                self.effects.remove(eff)
                continue
            if kind == "heal":
                if self.heal_img:
                    self.screen.blit(self.heal_img, self.heal_img.get_rect(center=center))
                else:
                    col = (90, 230, 120)
                    pygame.draw.rect(self.screen, col, (center[0] - 6, center[1] - 30, 12, 60))
                    pygame.draw.rect(self.screen, col, (center[0] - 30, center[1] - 6, 60, 12))
            elif kind == "burn":
                if self.fire_png:
                    self.screen.blit(self.fire_png, self.fire_png.get_rect(center=center))
                else:
                    pygame.draw.circle(self.screen, (255, 140, 40), center, 24)

    def draw_status(self):
        """Бейджи статусов: у DoT видно урон за ход и сколько ходов осталось."""
        badges = [
            ("poison", "яд", (120, 220, 80)),
            ("burn", "огонь", (255, 140, 40)),
            ("bleed", "кровь", (220, 60, 60)),
            ("wet", "мокрый", (90, 190, 255)),
            ("cold", "холод", (150, 225, 255)),
            ("blind", "слепота", (200, 200, 120)),
            ("haste", "спешка", (240, 220, 90)),
            ("prism", "призма", (180, 140, 255)),
        ]
        for i, mage in enumerate(self.mages):
            center = mage.effect_center()
            if "shield" in self.status[i]:
                if self.shield_img:
                    self.screen.blit(self.shield_img, self.shield_img.get_rect(center=center))
                else:
                    pygame.draw.circle(self.screen, (90, 170, 255), center, 60, 4)
            if "prism" in self.status[i]:
                self.draw_prism(center)
            x = 20 if i == 0 else WIDTH - 20
            y = 60
            for name, text, col in badges:
                if name not in self.status[i]:
                    continue
                img = self.fire_png if name in ("burn", "bleed") else self.poison_png if name == "poison" else None
                # для правого мага зеркалим: иконка внутри края, текст левее неё
                icon_x = x + 16 if i == 0 else x - 16
                if img:
                    self.screen.blit(img, img.get_rect(center=(icon_x, y)))
                else:
                    pygame.draw.circle(self.screen, col, (icon_x, y), 12)
                text_show = self.status_text(name, text, i)
                label = self.small.render(text_show, True, col)
                if i == 0:
                    self.screen.blit(label, (icon_x + 18, y - 10))
                else:
                    self.screen.blit(label, (icon_x - 18 - label.get_width(), y - 10))
                y += 34

    def draw_prism(self, center):
        """Фиолетовый треугольник вокруг мага: обводка + заливка 10%."""
        r = PRISM_R
        pts = [
            (center[0], center[1] - r),                      # вершина
            (center[0] - int(r * 0.866), center[1] + r // 2),  # левый низ
            (center[0] + int(r * 0.866), center[1] + r // 2),  # правый низ
        ]
        layer = self._sprites.get(("prism",))
        if layer is None:
            layer = pygame.Surface((r * 3, r * 3), pygame.SRCALPHA)
            off = (r * 1.5, r * 1.5)
            lp = [(x - center[0] + off[0], y - center[1] + off[1]) for x, y in pts]
            pygame.draw.polygon(layer, (*PRISM_COLOR, PRISM_FILL_ALPHA), lp)
            pygame.draw.polygon(layer, (*PRISM_COLOR, 235), lp, 4)
            self._sprites[("prism",)] = layer
        self.screen.blit(layer, layer.get_rect(center=(int(center[0]), int(center[1]))))

    def status_text(self, name, text, player):
        """Понятная подпись статуса: что делает и до какого момента держится.

        Статусы тикают в конце хода владельца, поэтому вместо счётчика ходов
        подпись говорит, когда эффект ещё сработает, а когда спадёт.
        """
        turns = self.status[player].get(name, 0)
        power = self.status_value[player].get(name)
        if name == "poison":
            return f"яд -{power} хп {self.until_label(turns)}"
        if name == "burn":
            return f"огонь -{power} хп {self.until_label(turns)}"
        if name == "bleed":
            return f"кровь -{power} хп {self.until_label(turns)}"
        if name == "blind":
            return f"слепота -{round((1 - power) * 100)}% точность {self.until_label(turns)}"
        if name == "wet":
            return f"мокрый -{round((1 - (power or 1)) * 100)}% эффектов {self.until_label(turns)}"
        if name == "cold":
            return f"холод: огонь заблокирован {self.until_label(turns)}"
        if name == "haste":
            return f"спешка +1 действие {self.until_label(turns)}"
        if name == "prism":
            redirect = power if power else spells.PRISM_REDIRECT
            return f"призма {round(redirect * 100)}% отражение {self.until_label(turns)}"
        return f"{text} {self.until_label(turns)}"

    def until_label(self, turns):
        """Словами, когда статус сработает ещё раз и когда спадёт."""
        if turns <= 0:
            return "спадает"
        if turns == 1:
            return "до конца этого хода"
        return "до конца следующего хода"

    def draw_side_texts(self):
        """Текст эффектов у магов, ближе к краям окна; живёт по таймеру."""
        for i, (text, ttl) in enumerate(self.side_text):
            if ttl <= 0 or not text:
                continue
            self.side_text[i][1] = ttl - 1 / FPS
            color = (255, 230, 160)
            # перенос по словам, чтобы текст у края не вылезал на середину
            words = text.split()
            lines, cur = [], ""
            for w in words:
                cand = f"{cur} {w}".strip()
                if self.font.size(cand)[0] > 230 and cur:
                    lines.append(cur)
                    cur = w
                else:
                    cur = cand
            if cur:
                lines.append(cur)
            x = 16 if i == 0 else WIDTH - 16
            # ниже бейджей статусов (они начинаются с y=60 и идут по 34 px), но выше магов
            y = 60 + 34 * max(len(self.status[i]), 1) + 8
            for line in lines:
                surf = self.font.render(line, True, color)
                self.screen.blit(surf, (x, y) if i == 0 else (x - surf.get_width(), y))
                y += surf.get_height() + 2

    def draw(self):
        self.screen.fill((0, 0, 0))
        for m in self.mages:
            m.draw(self.screen)
        self.draw_hp()
        self.draw_projectile()
        self.draw_status()
        self.draw_effects()
        self.draw_side_texts()

        turn = self.font.render(
            f"Ход игрока {self.player + 1}" if not self.game_over else "Игра окончена",
            True, (180, 180, 180))
        self.screen.blit(turn, (WIDTH // 2 - turn.get_width() // 2, 24))

        # нижняя строка: итог/победа либо последнее действие с тиром; иначе чей ход
        if self.game_over:
            line = self.message
            color = COLOR_NEUTRAL
        elif self.action_text:
            line = self.action_text
            color = self.action_color
        else:
            line = f"Ход игрока {self.player + 1}"
            color = COLOR_NEUTRAL
        alpha = self.result_alpha()
        msg = self.big.render(line, True, color)
        msg.set_alpha(int(255 * alpha))
        self.screen.blit(msg, (WIDTH // 2 - msg.get_width() // 2, HEIGHT - 96))
        # подробности эффекта (щит, блок статуса, спешка) — отдельной строкой
        if self.message and self.message != line:
            note = self.font.render(self.message, True, (200, 200, 200))
            note.set_alpha(int(255 * alpha))
            self.screen.blit(note, (WIDTH // 2 - note.get_width() // 2, HEIGHT - 138))
        actions = self.font.render(
            f"действие {self.actions_total - self.actions_left + 1}/{self.actions_total}", True, (200, 200, 200))
        self.screen.blit(actions, (WIDTH // 2 - actions.get_width() // 2, HEIGHT - 32))
        pygame.display.flip()

    # ---- cv window ----
    def cv_hint(self):
        """Короткая инструкция по рисованию для CV-окна (единственный текст там)."""
        if self.game_over:
            return "Игра окончена"
        if self.anim or self.result_stage:
            return "Заклинание…"
        if self.phase == "ready":
            return "Покажите ладонь в прямоугольник для готовности"
        if self.phase == "draw":
            if self.no_hand_time > 0.05:
                left = max(0.0, NO_HAND_TIMEOUT - self.no_hand_time)
                return f"Рука не видна — отмена через {left:.1f} с"
            return "Рисуйте указательным, кулак — конец"
        return "Обработка…"

    def draw_cv(self, frame):
        if frame is None:
            return
        view = frame.copy()
        fist = None
        if config.DEBUG:
            hands = self.detector.get_hands(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            view = self.detector.draw_debug(view, hands, frame.shape[:2])
            fist = self.detector.fist_state(hands, frame.shape[:2])
        if self.phase == "ready" and not self.game_over:
            c = (0, 200, 0) if self.ready_time > 0 else (120, 120, 120)
            cv2.rectangle(view, config.BOX_P1, config.BOX_P2, c, 2)
            frac = min(self.ready_time / config.READY_HOLD, 1.0)
            y = config.BOX_P1[1] - 12
            cv2.rectangle(view, (config.BOX_P1[0], y),
                          (config.BOX_P1[0] + int((config.BOX_P2[0] - config.BOX_P1[0]) * frac), y + 6),
                          c, -1)
        if self.stroke:
            pts = np.array([[int(p.x), int(p.y)] for p in self.stroke], np.int32)
            if self.stroke_fade_t is None:
                cv2.polylines(view, [pts], False, (0, 255, 255), 3)
            else:
                # штрих плавно гаснет: цвет домешивается с убывающим весом
                k = max(0.0, 1.0 - self.stroke_fade_t / STROKE_FADE)
                layer = np.zeros_like(view)
                cv2.polylines(layer, [pts], False, (0, 255, 255), 3)
                view = cv2.addWeighted(view, 1.0, layer, k, 0)
        view = put_text(view, self.cv_hint(), (10, view.shape[0] - 34), (0, 255, 255), 22)
        if fist is not None:
            text = "кулак: да" if fist else "кулак: нет"
            color = (0, 180, 0) if fist else (120, 120, 220)
            view = put_text(view, text, (10, 4), color, 22)
        cv2.imshow("CV", view)

    def run(self):
        running = True
        while running:
            dt = self.clock.tick(FPS) / 1000.0
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    running = False
                elif e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                    running = False
            frame = self.read_frame()
            self.update_cv(frame, dt)
            self.update_anim(dt)
            self.update_result(dt)
            self.draw()
            self.draw_cv(frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                running = False
        self.cam.release()
        cv2.destroyAllWindows()
        pygame.quit()


if __name__ == "__main__":
    Game().run()
