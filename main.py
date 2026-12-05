"""Undervisited Radar v2 — archetype-generative breakout forecaster.

Each snapshot lists games still under 25,000 visits. The entry estimates,
for every eligible game, the probability that it crosses 100,000 visits
within the next 30 days, ranks games by that probability, and then picks
the shortlist length (0..10) that maximises expected points under the
exact scoring rule for that snapshot.

Model outline
-------------
1. Snapshot context: the platform drift (median log-slope of established
   games) and the grower fraction fg feed a posterior over week kinds
   (quiet / normal / viral / nothing).
2. Per-game features from the daily-visits series: Theil-Sen and OLS
   log-slopes, a peak-removed slope, recent-window slopes, momentum,
   spike-vs-step diagnostics, engagement terms.
3. A generative probability p_gen mixes four archetypes fitted offline
   by maximum likelihood on the continuous 30-day outcome: launch games
   (few active days, Bayesian slope posterior per week kind), growers
   (decayed-growth projection), spike games (isolated peak discounted),
   and flat games (dead-vs-riser mixture gated by |g|).
4. A 50-tree gradient-boosted ensemble p_gbm over 41 features corrects
   the generative estimate; p = 0.7 * p_gen + 0.3 * p_gbm.
5. List policy: for each candidate length L, enumerate subsets of the
   top-L picks, combine with a Poisson-binomial distribution over the
   rest, reweight total breakouts by the week-kind posterior, and keep
   the L with the highest expected points (ties go to the shorter list).

Standard library only. Deterministic: no randomness, no clock reads.
"""

import json
import math
import os

# ---------------------------------------------------------------------------
# Fitted constants (offline training; see README for the fitting protocol).
# G: grower archetype. F: flat archetype. L: launch archetype.
# SP: spike archetype. KC: week-kind centres (drift, grower fraction).
# ---------------------------------------------------------------------------
G = {"t0": 3.395836, "t1": 1.448668, "t2": 0.719415, "sT": 0.135335,
     "al": 0.471611, "be": 0.853485, "sg": 0.509965, "w": 0.998629}
F = {"r1": 0.799084, "r2": 0.401626, "mr0": 5.159215, "mr1": -0.907707,
     "mr2": 0.770702, "sr": 1.180620, "sd": 0.401019,
     "rk": [-3.987361, -3.231646, -2.820969, -12.0]}
L = {"m1": 0.037618, "m2": 0.063279, "sg0": 0.041985, "se": 0.703576,
     "mst": 3.752974, "sst": 0.456257, "mf": 2.721500, "sf": 0.400317,
     "mk": [0.028556, 0.030902, 0.092810, 0.032174],
     "dk": [-0.977429, -1.380913, -0.651640, 0.414649],
     "sk": [-1.966641, -2.097599, -5.427652, 4.431766]}
SP = {"al": -5.256040, "be": 2.663442, "ss": 0.851750}
KC = [(-0.008410, 0.087659), (0.001017, 0.168906),
      (0.026978, 0.253001), (-0.023389, 0.019423)]  # quiet, normal, viral, nothing
PRIOR = [6 / 17, 3 / 17, 6 / 17, 2 / 17]
RANGES = [(2, 4), (4, 8), (11, 18), (0, 0)]  # plausible breakout totals per kind
W_ENS = 0.7

GBM_BASE = -3.215645
GBM_LR = 0.06
TREES = [[39, -0.05917, [1, 0.1401, [39, -2.81013, -0.9505, 1.8246], [39, -5.204, 0.6959, 7.7183]], [9, 0.9549, [27, -0.05173, 1.9751, 14.8406], [25, 9.90893, 16.643, 24.7926]]], [39, -0.71565, [1, 0.12473, [39, -3.30701, -0.973, 0.6984], [39, -4.09276, 0.8633, 4.5486]], [9, 0.95141, [5, 0.06688, 3.224, 7.3669], [25, 9.9145, 6.4429, 6.4035]]], [39, -0.15608, [9, -0.96483, [1, 0.17876, -0.8906, 2.1377], [31, 0.07408, 8.6504, 1.9527]], [3, 0.08404, [0, 7.99132, 1.6859, 4.7467], [25, 9.60808, 4.8318, 4.9923]]], [39, -0.71565, [1, 0.12338, [39, -3.14154, -0.9564, 0.6362], [31, 0.07845, 5.3211, 1.2594]], [3, 0.08501, [0, 8.05211, 1.9007, 3.9147], [39, 0.56976, 3.6991, 3.9739]]], [39, -0.71565, [1, 0.15667, [39, -2.60857, -0.9042, 1.1485], [31, 0.03942, 5.5093, 1.4766]], [3, 0.04433, [40, 3.0147, 3.4416, 1.1684], [25, 9.66409, 3.0138, 3.3085]]], [39, -0.7001, [1, 0.12338, [39, -2.71398, -0.9396, 0.8153], [39, -4.09138, 0.4815, 2.274]], [3, 0.0803, [0, 8.10887, 1.2737, 2.8343], [25, 8.52039, 2.0991, 2.8233]]], [39, 0.12793, [39, -2.03759, [1, 0.12473, -0.9072, 0.826], [3, 0.05034, 0.4663, 2.3744]], [0, 8.04795, [3, 0.10097, 1.2646, 2.4581], [39, 0.62107, 0.8834, 2.7055]]], [39, -0.70322, [1, 0.10289, [23, 1.24245, 0.5555, -0.9528], [39, -6.42102, -0.3962, 1.663]], [5, 0.07651, [40, 3.17639, 2.2847, 0.831], [25, 9.66046, 1.9694, 2.3636]]], [39, -1.01039, [1, 0.17963, [39, -2.8204, -0.8606, 0.7252], [31, 0.07857, 3.0067, 0.5323]], [3, 0.0453, [10, 0.3865, 0.6474, 2.1579], [7, 0.60265, 1.8158, 2.0975]]], [39, -1.07815, [1, 0.12473, [28, 177.5, -0.8792, 1.4394], [31, 0.0703, 2.2218, 0.5751]], [3, 0.04538, [0, 8.05211, 0.3139, 1.8337], [0, 7.84008, 1.6017, 1.9931]]], [39, -1.15716, [1, 0.10135, [28, 502.5, -0.9044, 2.042], [39, -6.42102, -0.3352, 1.2801]], [3, 0.07235, [0, 8.04844, 0.6578, 1.7173], [18, 0.6268, 0.5424, 1.7546]]], [39, -0.74231, [1, 0.17689, [39, -3.3084, -0.8505, 0.6128], [31, 0.07301, 2.0899, 0.5106]], [3, 0.11002, [0, 7.91975, 0.6334, 1.6548], [31, 0.70407, 1.7687, 0.4393]]], [39, -0.72545, [9, -1.19102, [6, 0.33635, -1.0062, -0.029], [31, 0.06715, 1.8101, 0.6222]], [3, 0.08501, [0, 8.05211, 0.5812, 1.5023], [25, 8.08887, 0.7204, 1.5498]]], [39, -1.05105, [20, 0.65152, [28, 169.5, -0.8545, 1.1857], [14, 1.6206, 0.428, 2.1537]], [3, 0.04794, [10, 0.3865, 0.3753, 1.4955], [25, 9.74634, 1.1134, 1.5698]]], [39, -1.15729, [1, 0.10135, [23, 1.24245, 0.5363, -0.9303], [39, -5.57579, -0.2099, 1.0027]], [3, 0.04433, [0, 7.91975, 0.2302, 1.1902], [18, 0.60388, 0.1255, 1.3089]]], [39, -1.15729, [1, 0.10135, [28, 169.5, -0.876, 1.2315], [39, -6.52815, -0.3643, 0.8793]], [5, 0.06246, [40, 3.0147, 1.4056, 0.3962], [25, 8.52208, 0.7411, 1.343]]], [39, 0.45238, [39, -2.81284, [9, -1.52088, -0.8521, 0.5347], [17, 1.5, 0.9967, -0.3907]], [27, -0.07469, [10, 0.23057, -0.7579, 1.5364], [0, 7.88189, 0.9959, 1.5226]]], [39, 0.45211, [39, -2.8204, [20, 0.67949, -0.8416, 0.4104], [17, 1.5, 0.8638, -0.3839]], [3, 0.11859, [0, 8.04929, 0.327, 1.4115], [5, -0.05714, -1.8598, 1.3588]]], [39, 0.45238, [9, -1.19471, [6, 0.33188, -0.9921, 0.0746], [35, 0.01369, 0.1323, 1.1177]], [27, -0.06796, [40, 3.17063, 1.425, -0.5586], [3, 0.11972, 0.8889, 1.3042]]], [39, -1.80998, [9, -1.59208, [23, 1.24245, 0.434, -0.902], [35, 0.02099, 0.0223, 1.4835]], [3, 0.02913, [0, 8.05211, -0.0258, 0.8993], [35, 0.01125, 0.5846, 1.1311]]], [39, 0.55436, [39, -3.14149, [31, 0.24672, 0.5185, -0.7875], [17, 1.5, 0.7286, -0.4185]], [23, 3.11327, [13, 2.31549, 1.2154, -1.9063], [27, -0.08453, -1.3999, 0.6851]]], [39, -1.4414, [2, 0.11125, [28, 153.5, -0.7335, 0.9647], [18, 0.64471, -0.4561, 1.1683]], [7, 0.59287, [27, -0.05137, -0.3927, 0.6435], [25, 8.81015, 0.3211, 1.2164]]], [39, -1.15729, [20, 0.65152, [23, 1.24245, 0.5388, -0.8248], [30, 0.87337, 0.0634, 1.2191]], [3, 0.11773, [0, 7.91892, 0.2677, 0.9413], [25, 8.15205, 0.25, 1.1782]]], [39, 0.61713, [1, 0.08697, [0, 8.24609, -0.6999, -1.7664], [18, 0.6321, -0.482, 0.7254]], [23, 3.11327, [0, 7.91975, 0.8302, 1.2675], [27, -0.07564, -1.1965, 0.5946]]], [39, -1.44433, [20, 0.65152, [23, 1.24245, 0.5749, -0.835], [30, 0.7324, -0.0193, 1.0669]], [35, 0.01121, [0, 7.91975, 0.1704, 0.8521], [31, 0.68627, 0.9674, 0.1633]]], [39, -1.44332, [9, -1.59208, [23, 1.24245, 0.4802, -0.8575], [35, 0.0145, 0.0125, 1.0598]], [17, 1.5, [25, 8.56598, 0.3324, 0.9136], [40, 3.28425, 0.792, -0.267]]], [39, 0.61713, [39, -3.14149, [1, 0.10663, -0.8442, 0.2643], [17, 1.5, 0.5629, -0.4087]], [27, -0.06847, [10, 0.23057, -0.5543, 1.2363], [36, 0.96733, 0.5877, 1.0534]]], [39, 0.61436, [39, -4.07487, [31, 0.24672, 0.4123, -0.7882], [17, 1.5, 0.5498, -0.3843]], [27, -0.06804, [40, 3.16352, 1.2132, -0.6805], [11, 0.05751, 0.63, 1.0039]]], [39, -1.15818, [6, 0.25745, [1, 0.13269, -0.9526, -1.0101], [9, -1.59235, -0.079, 0.5433]], [3, 0.11773, [0, 7.91975, 0.1107, 0.7647], [18, 0.60417, -0.2786, 0.8833]]], [39, 0.63578, [6, 0.25694, [0, 8.10105, -0.8794, -1.5164], [36, 0.63502, -0.0486, 0.7245]], [0, 7.92075, [3, 0.11006, -0.0872, 0.6764], [8, 0.37298, 1.9848, 1.0049]]], [39, -1.99504, [9, -1.59208, [23, 1.24245, 0.4698, -0.8439], [31, 0.37933, 0.9302, -0.2485]], [17, 1.5, [14, 1.58524, 0.4509, 1.1255], [7, 0.86093, -0.1515, 1.006]]], [39, 0.62618, [39, -3.54303, [31, 0.24589, 0.3732, -0.7111], [17, 2.5, 0.3987, -0.6393]], [23, 3.11327, [16, -0.65129, -2.3778, 0.9014], [11, 0.05936, -0.2051, 0.6325]]], [8, 0.28254, [39, -3.3084, [9, -1.57735, -0.7459, 0.2943], [17, 1.5, 0.357, -0.3125]], [31, 0.71745, [27, -0.07683, 0.0978, 0.9237], [12, 2.69124, 0.6008, -0.5719]]], [7, 0.09706, [17, 1.5, [39, -3.31018, 0.1341, 0.3629], [2, 0.15605, -0.8123, -0.9767]], [25, 9.96065, [27, -0.07467, -1.1557, 0.3648], [2, -0.04148, -1.1059, 0.9835]]], [39, 0.99871, [17, 0.5, [35, 0.01928, 0.1471, 0.6029], [10, 0.2786, -0.5408, -1.0921]], [23, 3.11327, [37, 0.99772, 0.9859, -2.6231], [3, 0.11006, -0.254, 0.6186]]], [39, 1.04041, [20, 0.65152, [8, 0.19715, -0.4701, -0.9246], [14, 1.62289, 0.1664, 1.1145]], [27, -0.08386, [10, 0.19266, -1.0166, 1.0411], [25, 9.30869, 0.0726, 0.7917]]], [7, 0.59287, [39, -3.54236, [1, 0.10663, -0.7631, 0.2501], [31, 0.04771, 0.8862, 0.1811]], [9, 0.5774, [19, 0.19447, -3.0792, -3.1264], [5, 0.03366, 0.2445, 0.9348]]], [39, 0.61713, [31, 0.03939, [19, 0.45249, 1.3237, -1.113], [6, 0.21383, -0.8851, 0.1694]], [27, -0.02895, [10, 0.23012, -0.3014, 1.0757], [23, 3.62425, 0.8275, 0.0464]]], [39, -2.01633, [31, 0.25924, [19, 0.45318, 0.7865, -1.0047], [28, 78.5, -0.5882, 0.8164]], [26, 0.01686, [6, 0.53838, -0.2787, 0.2994], [25, 8.15621, 0.0829, 0.6616]]], [0, 7.91975, [31, 0.0361, [14, 2.86184, 1.242, -1.0938], [6, 0.24616, -0.8445, 0.1652]], [32, -0.02743, [3, -0.07424, 0.5683, -1.0389], [0, 7.92878, 2.9832, 0.8486]]], [0, 7.37488, [31, 0.0308, [19, 0.49482, 1.1273, -1.0698], [17, 1.5, 0.1435, -0.811]], [26, 0.00146, [31, 0.88815, 0.3961, -0.3954], [27, -0.04371, 0.1275,  0.8918]]], [7, 0.93102, [31, 0.03994, [19, 0.45249, 0.968, -0.9603], [2, 0.22353, -0.1055, -0.4917]], [23, 3.09001, [39, -2.8953, 4.8366, 0.9403], [27, -0.07948, -1.8423, 0.6786]]], [39, 1.58105, [39, -4.09122, [9, -1.63433, -0.6869, 0.2913], [17, 1.5, 0.2844, -0.2103]], [27, -0.08312, [10, 0.23773, -1.0228, 1.1255], [23, 3.79543, 0.6742, -0.561]]], [39, -1.84463, [6, 0.25745, [1, 0.17627, -0.9025, -1.1871], [36, 0.77172, -0.1042, 0.8184]], [37, 0.00068, [25, 8.19533, 0.0609, 0.5828], [19, 0.15528, 0.9425, -0.0438]]], [39, 1.04041, [31, 0.47115, [1, 0.2915, 0.1824, 1.2116], [2, 0.14377, -0.31, -0.5302]], [27, -0.07934, [40, 3.17063, 1.0199, -1.1384], [19, 0.48745, 0.5301, -2.0183]]], [7, 0.93102, [6, 0.21879, [1, 0.12785, -0.7425, -1.0535], [26, 0.01512, -0.0539, 0.4734]], [23, 3.09001, [39, -2.8953, 3.9311, 0.9094], [27, -0.08174, -1.7127, 0.6768]]], [0, 7.99132, [31, 0.03618, [19, 0.50094, 1.0504, -1.0739], [6, 0.21879, -0.8112, 0.1422]], [32, -0.02743, [25, 9.05602, 2.6788, -0.5598], [6, -0.03137, 1.6426, 0.8111]]], [0, 7.84008, [31, 0.0306, [27, 0.14833, 1.0214, -1.0663], [26, 0.01686, -0.3606, 0.2357]], [38, 0.31537, [32, -0.02743, -0.3373, 0.7885], [9, 1.22156, -1.4707, 0.6364]]], [39, -4.09122, [9, -1.62222, [6, 3.06495, -0.7603, 0.7726], [35, 0.0145, -0.2598, 1.0374]], [17, 1.5, [35, -0.01848, -0.3938, 0.3475], [1, 0.13059, 0.1521, -0.4942]]], [0, 7.91975, [31, 0.0308, [19, 0.50094, 1.0351, -1.0706], [2, 0.22378, -0.0679, -0.4746]], [1, -0.04065, [26, 0.0205, -1.0565, 0.698], [0, 7.92878, 2.2826, 0.7535]]]]

# Quadrature nodes/weights for the two Gaussian integrals (decay horizon T
# and launch-slope posterior), weights proportional to exp(-z^2/2).
ZT = [-1.4, -0.7, 0.0, 0.7, 1.4]
ZT_W = [math.exp(-0.5 * z * z) for z in ZT]
ZT_W = [w / sum(ZT_W) for w in ZT_W]
Z = [-1.8, -1.1, -0.55, 0.0, 0.55, 1.1, 1.8]
Z_W = [math.exp(-0.5 * z * z) for z in Z]
Z_W = [w / sum(Z_W) for w in Z_W]

# Scoring weights: position i (0-based) is worth 1/log2(i+2).
W = [1.0 / math.log2(i + 2) for i in range(10)]
D = [0.0]
for _w in W:
    D.append(D[-1] + _w)


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def sig(z):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def med(v):
    if not v:
        return 0.0
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def ols(xs, ys):
    """Least-squares slope/intercept; degenerate inputs stay finite."""
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return b, my - b * mx


_coef_cache = {}


def growth_sum(g, T):
    """30-day visit multiplier sum for decayed growth: sum_t exp(g*T*(1-e^-t/T))."""
    g = max(-0.2, min(0.35, g))
    coef = _coef_cache.get(T)
    if coef is None:
        coef = [T * (1.0 - math.exp(-t / T)) for t in range(1, 31)]
        _coef_cache[T] = coef
    return sum(math.exp(g * c) for c in coef)


def num(x, default=0.0):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def daily_series(game):
    raw = game.get("daily_visits") or []
    if not isinstance(raw, list):
        return []
    return [num(x) for x in raw]


def platform_drift(games):
    """Median log-slope of established games (>= 25k visits, >= 2 active days)."""
    slopes = []
    for game in games:
        if num(game.get("visits")) >= 25000:
            d = daily_series(game)
            act = [i for i, x in enumerate(d) if x > 0]
            if len(act) >= 2:
                b, _ = ols(act, [math.log(d[i]) for i in act])
                slopes.append(b)
    return med(slopes) if slopes else 0.0


def game_features(game, drift):
    """All per-game quantities the two probability models consume."""
    d = daily_series(game)
    n = len(d)
    act = [i for i, x in enumerate(d) if x > 0]
    a = len(act)
    last3 = sum(d[-3:]) / max(min(3, n), 1) if n else 0.0

    if a >= 2:
        pair_slopes = [
            (math.log(d[act[j]]) - math.log(d[act[i]])) / (act[j] - act[i])
            for i in range(a) for j in range(i + 1, a)
        ]
        ts = med(pair_slopes)
        slope, intercept = ols(act, [math.log(d[i]) for i in act])
        lev = math.exp(intercept + slope * (n - 1))
    else:
        ts = 0.0
        slope = 0.0
        lev = d[-1] if n else 0.0

    imax = max(range(n), key=lambda i: d[i]) if n else 0
    peak = d[imax] if n else 0.0
    others = [d[i] for i in act if i != imax]
    pr = peak / max(med(others), 1.0) if others else 1.0
    if len(others) >= 2:
        rest_idx = [i for i in act if i != imax]
        onm, _ = ols(rest_idx, [math.log(d[i]) for i in rest_idx])
    else:
        onm = slope

    g_raw = 0.5 * ts + 0.5 * onm if pr > 5 else 0.65 * ts + 0.35 * onm
    g = drift + (g_raw - drift) * (a / (a + 4.0)) if a >= 3 else g_raw

    grec = g
    if a >= 3:
        recent = act[-6:]
        gr, _ = ols(recent, [math.log(d[i]) for i in recent])
        grec = drift + (gr - drift) * (len(recent) / (len(recent) + 3.0))

    levb = max(0.5 * last3 + 0.5 * lev, 1.0)
    if pr > 5 and others:
        levb = max(med(others), 1.0) * (1.0 + 0.3 * max(g, 0.0))
    base = med(others) if others else levb

    gobs = slope if a >= 2 else None
    gobsx = gobs
    burst = 1.0
    if a >= 3:
        burst = d[act[0]] / max(d[act[-1]], 1.0)
        gobsx, _ = ols(act[1:], [math.log(d[i]) for i in act[1:]])

    diffs = [math.log(d[act[i + 1]] / d[act[i]])
             for i in range(a - 1) if act[i + 1] - act[i] == 1]
    if len(diffs) > 2:
        mean_diff = sum(diffs) / len(diffs)
        vol = math.sqrt(sum((x - mean_diff) ** 2 for x in diffs) / len(diffs))
    else:
        vol = 0.3
    upfrac = sum(1 for x in diffs if x > 0) / len(diffs) if diffs else 0.5
    cons = (sum(1 for i in range(a - 1) if d[act[i + 1]] >= 0.8 * d[act[i]]) / (a - 1)
            if a >= 2 else 0.5)

    def window_slope(lo, hi):
        idx = [i for i in act if lo <= i < hi]
        if len(idx) < 2:
            return ts
        b, _ = ols(idx, [math.log(d[i]) for i in idx])
        return b

    sl7 = window_slope(n - 7, n)
    sl4 = window_slope(n - 4, n)
    prev4 = sum(d[-7:-3]) / 4.0 if n >= 7 else last3
    mom = math.log((last3 + 5.0) / (prev4 + 5.0))
    pps = (math.log(max(d[-1], 1.0) / peak) / (n - 1 - imax)
           if imax < n - 1 and peak > 0 else 0.0)
    neighbours = [d[i] for i in (imax - 1, imax + 1) if 0 <= i < n]
    iso = peak / max(max(neighbours) if neighbours else 1.0, 1.0)
    early = [d[i] for i in act if i <= n - 5]
    step = last3 / max(med(early), 1.0) if early else 1.0

    visits = num(game.get("visits"))
    favsh = num(game.get("favorites")) / max(visits, 1.0)
    logsess = math.log(max(num(game.get("avg_session_min"), 1.0), 0.5))
    need = max(100000.0 - visits, 1.0)

    return {
        "id": str(game.get("id", "")),
        "a": a, "n": n, "imax": imax, "peak": peak, "last3": last3,
        "ts": ts, "g": g, "grec": grec, "pr": pr, "base": base,
        "levb": levb, "gobs": gobs, "gobsx": gobsx, "burst": burst,
        "vol": vol, "upfrac": upfrac, "cons": cons, "sl7": sl7, "sl4": sl4,
        "mom": mom, "pps": pps, "iso": iso, "step": step,
        "favsh": favsh, "logsess": logsess, "visits": visits, "need": need,
        "age": num(game.get("days_since_release")), "drift": drift,
    }


def kind_posterior(drift, fg):
    """Posterior over week kinds from platform drift + grower fraction."""
    weights = []
    for k in range(4):
        cd, cf = KC[k]
        weights.append(PRIOR[k] * math.exp(
            -0.5 * ((drift - cd) / 0.0065) ** 2 - 0.5 * ((fg - cf) / 0.028) ** 2))
    total = sum(weights)
    return [w / total for w in weights]


def gen_probability(f, kp):
    """Archetype-generative breakout probability."""
    q1 = (f["favsh"] - 0.05) * 10.0
    q2 = f["logsess"] - 2.5
    logR = math.log(f["need"] / f["levb"])
    muT = G["t0"] + G["t1"] * q1 + G["t2"] * q2
    horizons = [math.exp(max(math.log(2.0), min(math.log(60.0), muT + G["sT"] * z)))
                for z in ZT]

    def grow_prob(g):
        return sum(wt * phi((G["al"] + G["be"] * math.log(growth_sum(g, T)) - logR) / G["sg"])
                   for T, wt in zip(horizons, ZT_W))

    def launch_grow_prob(g):
        return sum(wt * phi((math.log(growth_sum(g, T)) - logR) / L["se"])
                   for T, wt in zip(horizons, ZT_W))

    if f["a"] <= 4:
        # Launch archetype: Bayesian slope posterior, mixed per week kind
        # over grow / stall / fade outcomes.
        var0 = L["sg0"] ** 2
        wobs = (f["a"] - 1) / 0.0144 if f["a"] >= 2 else 0.0
        vpost = 1.0 / (1.0 / var0 + wobs)
        ge = f["gobsx"] if (f["a"] >= 3 and f["burst"] > 1.25) else f["gobs"]
        if ge is None:
            ge = 0.0
        sd_post = math.sqrt(vpost)
        p = 0.0
        for k in range(4):
            m = L["mk"][k] + L["m1"] * q1 + L["m2"] * q2
            mpost = vpost * (m / var0 + ge * wobs)
            pg = sum(wz * launch_grow_prob(mpost + sd_post * z) for z, wz in zip(Z, Z_W))
            d_die = sig(L["dk"][k])
            s_stall = sig(L["sk"][k])
            pk = ((1 - d_die) * (1 - s_stall) * pg
                  + (1 - d_die) * s_stall * phi((L["mst"] - logR) / L["sst"])
                  + d_die * phi((L["mf"] - logR) / L["sf"]))
            p += kp[k] * pk
        return p

    gm = G["w"] * f["g"] + (1 - G["w"]) * f["grec"]
    p_base = grow_prob(gm)
    if f["pr"] > 4:
        # Spike archetype: an isolated peak mostly reverts to base level.
        mu_s = SP["al"] + SP["be"] * (math.log(max(f["base"] * 30.0 / f["levb"], 0.05))
                                      + f["drift"] * 10.0)
        p_spike = phi((mu_s - logR) / SP["ss"])
        w_spike = sig((f["pr"] - 5.0) * 1.5)
        if f["last3"] >= 0.75 * f["peak"]:
            w_spike *= 0.25
        p_base = (1 - w_spike) * p_base + w_spike * p_spike

    # Flat archetype: near-zero growth splits into dead vs late-riser.
    mu_g = G["al"] + G["be"] * sum(wt * math.log(growth_sum(gm, T))
                                   for T, wt in zip(horizons, ZT_W))
    p_dead = phi((mu_g - logR) / F["sd"])
    mu_r = F["mr0"] + F["mr1"] * q1 + F["mr2"] * q2
    p_rise = phi((mu_r - logR) / F["sr"])
    r = sum(kp[k] * sig(F["rk"][k] + F["r1"] * q1 + F["r2"] * q2) for k in range(4))
    r *= sig((0.06 - abs(f["g"])) * 40.0)
    p_flat = (1 - r) * p_dead + r * p_rise
    w_flat = sig((0.05 - abs(f["g"])) * 30.0)
    return (1 - w_flat) * p_base + w_flat * p_flat


def gbm_probability(f, kp, p_gen):
    """Gradient-boosted correction over 41 features (order is contractual)."""
    logR = math.log(f["need"] / f["levb"])
    g = f["g"]
    x = [
        math.log(f["levb"] + 10.0), f["ts"], g, f["grec"], f["sl7"], f["sl4"], f["mom"],
        math.log(growth_sum(g, 7.0)) - logR,
        math.log(growth_sum(g, 10.0)) - logR,
        math.log(growth_sum(g, 21.0)) - logR,
        math.log(max(f["levb"] * 30.0, 1.0) / f["need"]),
        f["favsh"], f["logsess"],
        (f["favsh"] - 0.05) * 8.0 + (f["logsess"] - 2.5) * 0.8,
        math.log(max(f["pr"], 1.0)), 1.0 if f["pr"] > 5 else 0.0,
        f["pps"], float(f["n"] - 1 - f["imax"]),
        f["last3"] / max(f["peak"], 1.0), f["vol"], f["upfrac"], f["cons"],
        float(f["a"]), math.log(max(f["age"], 0.0) + 1.0),
        1.0 if f["a"] <= 4 else 0.0, math.log(f["visits"] + 100.0),
        f["drift"], f["sl7"] - f["ts"], f["iso"],
        1.0 if (f["iso"] > 3 and f["pr"] > 4) else 0.0,
        math.log(max(f["step"], 0.05)), f["burst"], f["gobsx"] or 0.0,
        1.0 if f["a"] == 1 else 0.0, 1.0 if f["a"] == 2 else 0.0,
        f["drift"] * g * 10.0, kp[2], kp[0], kp[3],
        math.log(max(p_gen, 1e-4) / (1.0 - min(p_gen, 0.9999))), logR,
    ]
    raw = GBM_BASE
    for tree in TREES:
        node = tree
        while isinstance(node, list):
            node = node[2] if x[node[0]] <= node[1] else node[3]
        raw += GBM_LR * node
    return sig(raw)


def rest_distribution(rest):
    """Poisson-binomial over non-picked candidates, capped at 30 breakouts."""
    dist = [1.0] + [0.0] * 30
    for p in rest[:80]:
        nd = [0.0] * 31
        for t in range(31):
            if dist[t] == 0:
                continue
            nd[t] += dist[t] * (1 - p)
            if t < 30:
                nd[t + 1] += dist[t] * p
        dist = nd
    tail = sum(rest[80:])
    if tail > 0.01:
        pois = [math.exp(-tail) * tail ** k / math.factorial(k) for k in range(15)]
        nd = [0.0] * 31
        for t in range(31):
            if dist[t] == 0:
                continue
            for k, pk in enumerate(pois):
                nd[min(t + k, 30)] += dist[t] * pk
        dist = nd
    return dist


def expected_points(length, rp, kp, truncate):
    picks = rp[:length]
    dist = rest_distribution(rp[length:])
    entries = []
    for mask in range(1 << length):
        pr = 1.0
        gain = 0.0
        hits = 0
        for i in range(length):
            if mask >> i & 1:
                pr *= picks[i]
                gain += W[i]
                hits += 1
            else:
                pr *= 1 - picks[i]
        if pr < 1e-12:
            continue
        for tr in range(31):
            if dist[tr] >= 1e-9:
                entries.append((pr * dist[tr], gain, hits + tr))
    if truncate:
        # Reweight total-breakout totals toward the week-kind posterior.
        pbT = {}
        for pr, gain, T in entries:
            pbT[T] = pbT.get(T, 0.0) + pr
        factor = {}
        for T in pbT:
            factor[T] = sum(
                kp[k] / max(sum(v for t2, v in pbT.items()
                                if RANGES[k][0] <= t2 <= RANGES[k][1]), 1e-9)
                for k in range(4) if RANGES[k][0] <= T <= RANGES[k][1])
        tot = sum(pr * factor.get(T, 0.0) for pr, gain, T in entries)
        if tot > 0:
            entries = [(pr * factor.get(T, 0.0) / tot, gain, T) for pr, gain, T in entries]
    ep = 0.0
    for pr, gain, T in entries:
        if T == 0:
            ep += pr * (5 if length == 0 else 0)
        else:
            s = gain / D[max(length, min(T, 10))]
            ep += pr * 2 * ((s >= 0.2) + (s >= 0.4) + (s >= 0.6))
    return ep


def choose_length(rp, kp):
    if not rp:
        return 0
    truncate = len(rp) >= 20
    best_length = 0
    best = -1.0
    for length in range(0, min(10, len(rp)) + 1):
        ep = expected_points(length, rp, kp, truncate)
        if ep > best:
            best = ep
            best_length = length
    return best_length


def solve_snapshot(games):
    drift = platform_drift(games)
    eligible = []
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if gid is None or str(gid) == "":
            continue
        if num(game.get("visits")) < 25000:
            eligible.append(game_features(game, drift))
    if not eligible:
        return []
    fg = sum(1 for f in eligible if f["a"] >= 7 and f["ts"] > 0.07) / len(eligible)
    kp = kind_posterior(drift, fg)
    scored = []
    for f in eligible:
        p_gen = gen_probability(f, kp)
        p = W_ENS * p_gen + (1 - W_ENS) * gbm_probability(f, kp, p_gen)
        scored.append((max(1e-4, min(0.9999, p)), f["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    seen = set()
    unique = []
    for p, gid in scored:
        if gid not in seen:
            seen.add(gid)
            unique.append((p, gid))
    length = choose_length([p for p, _ in unique], kp)
    return [gid for _, gid in unique[:length]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        ranked = []
        try:
            with open(os.path.join(in_dir, name), encoding="utf-8-sig") as fh:
                payload = json.load(fh)
            games = payload.get("games", []) if isinstance(payload, dict) else []
            ranked = solve_snapshot(games if isinstance(games, list) else [])
        except Exception:
            ranked = []
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh)


if __name__ == "__main__":
    main()
