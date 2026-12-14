import cv2
import numpy as np
import mediapipe.python.solutions.hands as mp_hands

from config import INDEX_TRACKING_MIN, INDEX_TRACKING_MAX
from handshaker import draw as mdraw
from handshaker import convert as mcvt, recognize as mrcg
from handshaker.classes import Point3D
from sigils import SigilRecognizer


class Detect:
    def __init__(self):
        self.hand_detector = mp_hands.Hands(False, 1, 1, 0.8, 0.5)

    def get_hands(self, frame) -> list:
        res = []
        detected = self.hand_detector.process(frame)
        if detected.multi_hand_landmarks:
            for i in range(len(detected.multi_hand_landmarks)):
                res.append([mcvt.map_mediapipe(detected.multi_hand_landmarks[i]), detected.multi_handedness[i]])
        return res

    def map_hands(self, hands, xy) -> list:
        return [[mcvt.coords_from_mp_map(hand[0], xy), hand[1]] for hand in hands]

    def draw_debug(self, frame, hands, xy):
        """Рисует скелет руки (DEBUG в config) и возвращает кадр."""
        hands_px = self.map_hands(hands, xy)
        out = frame
        for hand_px, _ in hands_px:
            out = mdraw.draw_hand(out, hand_px, auto_w=5)
        return out

    def check_ready(self, frame, p1, p2) -> bool:
        mask = np.zeros(frame.shape, np.uint8)
        mask = cv2.rectangle(mask, p1, p2, [1, 1, 1], -1)
        frame = frame * np.logical_and(frame, mask)
        hands = self.get_hands(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        hands_px = self.map_hands(hands, frame.shape[:2])
        if len(hands) != 1:
            return False
        hand, lr = hands[0]
        hand_px = hands_px[0][0]
        return mrcg.check_palm(hand_px, lr)

    def get_index_pos(self, frame, last):
        """Позиция кончика указательного в пикселях либо статус строкой.

        last: предыдущая точка (Point3D) или None для первой точки штриха.
        'stop' — кулак (конец рисования); 'not passed' — скачок дальше INDEX_TRACKING_MAX;
        False — рука не найдена или их несколько.
        """
        hands = self.get_hands(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        hands_px = self.map_hands(hands, frame.shape[:2])
        if len(hands) != 1:
            return False
        hand, lr = hands[0]
        hand_px = hands_px[0][0]
        # указательный в приоритете: кулак засчитываем только если палец не вытянут,
        # иначе наклон/поворот руки к камере ложно читается как конец рисования
        if not mrcg.check_index_finger(hand_px, lr):
            return "stop" if mrcg.check_fist(hand_px, lr) else "not passed"
        point = hand_px["index"][-1]
        if not last:
            return point
        dist = last.dist2D(point)
        if dist < INDEX_TRACKING_MIN:
            return "not passed"
        if dist > INDEX_TRACKING_MAX:
            return "not passed"
        return point

    def check_fist(self, frame) -> bool:
        """Сжат ли кулак — сигнал закончить рисование."""
        hands = self.get_hands(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if len(hands) != 1:
            return False
        hands_px = self.map_hands(hands, frame.shape[:2])
        hand, lr = hands[0]
        return mrcg.check_fist(hands_px[0][0], lr)

    def fist_state(self, hands, xy) -> bool:
        """Кулак по уже распознанным рукам (чтобы не гонять детектор второй раз)."""
        if len(hands) != 1:
            return False
        hands_px = self.map_hands(hands, xy)
        hand, lr = hands[0]
        return mrcg.check_fist(hands_px[0][0], lr)