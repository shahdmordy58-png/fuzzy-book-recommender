"""
Fuzzy Logic-Based Book Recommendation System (Mamdani)
Inputs : Interest Match (0-10), Book Rating (0-5), Reading Level Match (0-10)
Output : Recommendation Score (0-100)
Needs  : numpy (matplotlib optional, for plots)
"""
import numpy as np


# ---------------- Membership functions ----------------
def trap(x, a, b, c, d):
    """Trapezoid (a,b,c,d). Triangle when b == c. Works on scalars or arrays."""
    x = np.asarray(x, dtype=float)
    left = np.where(b > a, (x - a) / (b - a + 1e-12), (x >= b).astype(float))
    right = np.where(d > c, (d - x) / (d - c + 1e-12), (x <= c).astype(float))
    return np.clip(np.minimum(np.minimum(left, 1.0), right), 0.0, 1.0)


# Table 1 in the report
INTEREST = {"Low": (0, 0, 2, 5), "Medium": (2, 5, 5, 8), "High": (5, 8, 10, 10)}
RATING   = {"Low": (0, 0, 1, 2.5), "Medium": (1, 2.5, 2.5, 4), "High": (2.5, 4, 5, 5)}
LEVEL    = {"Poor": (0, 0, 2, 5), "Acceptable": (2, 5, 5, 8), "Good": (5, 8, 10, 10)}
OUTPUT   = {"Low": (0, 0, 20, 45), "Medium": (25, 50, 50, 75), "High": (55, 80, 100, 100)}


def fuzzify(value, mf_dict):
    return {name: float(trap(value, *p)) for name, p in mf_dict.items()}


# ---------------- Rule base (Table 2) ----------------
# (interest, rating, level, output)  -> None means "not used"
RULES = [
    ("High",   "High",   "Good",       "High"),    # R1
    ("High",   "High",   "Acceptable", "High"),    # R2
    ("High",   "Medium", "Good",       "High"),    # R3
    ("High",   "Medium", "Acceptable", "Medium"),  # R4
    ("High",   "Low",    None,         "Medium"),  # R5
    ("Medium", "High",   "Good",       "High"),    # R6
    ("Medium", "High",   "Acceptable", "Medium"),  # R7
    ("Medium", "Medium", None,         "Medium"),  # R8
    ("Medium", "Low",    None,         "Low"),     # R9
    ("Low",    None,     None,         "Low"),     # R10
    (None,     None,     "Poor",       "Low"),     # R11
]


# ---------------- Inference ----------------
def recommend(interest, rating, level, return_details=False):
    xs = np.linspace(0, 100, 1001)  # output universe

    # 1) Fuzzification
    fi = fuzzify(interest, INTEREST)
    fr = fuzzify(rating, RATING)
    fl = fuzzify(level, LEVEL)

    # 2) Rule evaluation (AND = min)
    strengths = []
    for (i, r, l, out) in RULES:
        conds = []
        if i is not None:
            conds.append(fi[i])
        if r is not None:
            conds.append(fr[r])
        if l is not None:
            conds.append(fl[l])
        strengths.append((min(conds), out))

    # 3) Implication (clip) + Aggregation (max)
    out_mfs = {name: trap(xs, *p) for name, p in OUTPUT.items()}
    aggregated = np.zeros_like(xs)
    for s, out in strengths:
        aggregated = np.maximum(aggregated, np.minimum(out_mfs[out], s))

    # 4) Defuzzification (centroid)
    if aggregated.sum() == 0:
        score = 0.0
    else:
        score = float((xs * aggregated).sum() / aggregated.sum())

    # 5) Final label
    if score < 35:
        label = "Low"
    elif score < 65:
        label = "Medium"
    else:
        label = "High"

    if return_details:
        return score, label, dict(
            xs=xs,
            aggregated=aggregated,
            out_mfs=out_mfs,
            strengths=strengths,
            fuzz=(fi, fr, fl),
        )
    return score, label


# ---------------- Plots ----------------
def plot_mfs():
    import matplotlib.pyplot as plt

    specs = [
        ("Interest Match", INTEREST, 10),
        ("Book Rating", RATING, 5),
        ("Reading Level Match", LEVEL, 10),
        ("Recommendation Score", OUTPUT, 100),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(7, 12))
    for ax, (title, mfs, top) in zip(axes, specs):
        x = np.linspace(0, top, 500)
        for name, p in mfs.items():
            ax.plot(x, trap(x, *p), label=name, lw=2)
        ax.set_title(title)
        ax.set_ylabel("Degree of membership")
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.show()


def plot_aggregation(interest, rating, level):
    import matplotlib.pyplot as plt

    score, label, d = recommend(interest, rating, level, return_details=True)
    plt.figure(figsize=(7, 4))
    for name, mf in d["out_mfs"].items():
        plt.plot(d["xs"], mf, "--", alpha=0.4)
    plt.fill_between(d["xs"], d["aggregated"], alpha=0.5, label="Aggregated output")
    plt.axvline(score, color="red", label=f"Centroid = {score:.1f}")
    plt.xlabel("Recommendation Score")
    plt.ylabel("Membership")
    plt.title("Aggregation and Centroid Defuzzification")
    plt.legend()
    plt.show()


# ---------------- Test cases (Table 3) ----------------
if __name__ == "__main__":
    tests = [
        ("T1", 8, 4, 7),
        ("T2", 9, 4.8, 9),
        ("T3", 3, 4.5, 8),
        ("T4", 6, 3, 4),
        ("T5", 5, 2, 5),
        ("T6", 9, 4.5, 1),
        ("T7", 2, 1, 3),
    ]

    print(f"{'Test':<5}{'Interest':>9}{'Rating':>8}{'Level':>7}{'Score':>8}  Result")
    for name, i, r, l in tests:
        s, lab = recommend(i, r, l)
        print(f"{name:<5}{i:>9}{r:>8}{l:>7}{s:>8.1f}  {lab}")

    # Uncomment to see plots:
    # plot_mfs()
    # plot_aggregation(8, 4, 7)
