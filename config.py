INDEX_TRACKING_MIN = 1.0# min distance in px between recorded index points (filters a still hand)
INDEX_TRACKING_MAX = 6000.0# max distance in px between points (filters mediapipe jumps), disabled for now

SIGIL_SIZE = 100# sigil is rasterized into a square SIGIL_SIZE x SIGIL_SIZE
SIGIL_THICKNESS = 9# stroke width in px, already on the SIGIL_SIZE plane
PAD_K = 0.2# centroid-ish centered coords in PAD_K..1-PAD_K; bigger margin forgives shape drift
SIGIL_THRESHOLD = 0.33# minimal IoU for a sigil to be accepted
STRETCH_PENALTY_K = 0.5# 1..0 how much to decrease confidence for stretched sigils

# CV window: hand box for readiness, in camera pixels (x1, y1) and (x2, y2)
BOX_P1 = (242, 114)
BOX_P2 = (419, 374)
READY_HOLD = 0.5# seconds to hold an open palm in the box to start drawing
DRAW_TIME = 10.0# max seconds for one sigil
FIST_HOLD = 0.4# seconds to hold a fist to finish drawing (filters false stops)

DEBUG = False# draw the hand skeleton in the CV window and other debug

MAX_END_DIST = 0.35# normalized start-end distance: <= this means a closed sigil
END_DIST_PENALTY = 0.7# 1..0 power of the endpoint-gap penalty subtracted from confidence

# --- Precision-based effect scaling (careful strokes are stronger) ---
PRECISION_ENABLED = True# scale spell numbers by how accurately the sigil was drawn
PRECISION_SAMPLE = "new_test_user_shapes.json"# dataset used to build per-class quartiles
PRECISION_CACHE = ".temp/precision_cache.json"# cached dataset run keyed by a config hash
PRECISION_GOOD_MARK = 0.70# matches sigil_tester GOOD_MARK; used only for reporting
# k for per-class confidence normalization: multiplier = (mean_all/mean_class)^k,
# 1 = full normalization, 0 = off. 0.3 matched the dataset best.
PRECISION_NORM_K = 0.3
# in-game multipliers by percentile tier of the class:
#   imprecise (<25%), normal (25-50%), precise (50-75%), perfect (75-100%)
PRECISION_MULT = {
    "imprecise": 0.8,
    "normal": 1.0,
    "precise": 1.15,
    "perfect": 1.35,
}
PRECISION_LABEL = {
    "imprecise": "неточно",
    "normal": "",
    "precise": "точно",
    "perfect": "идеально",
}
