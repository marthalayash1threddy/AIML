#   BANGALORE HOUSE PRICE PREDICTOR                              
#   Step 1: python bangalore_dataset_generator.py                
#   Step 2: python bangalore_house_finder.py                     

import csv
import os
import random
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

random.seed(42)

# ─────────────────────────────────────────────
# 1. CONSTANTS  (2026 rates — NoBroker.in)
# ─────────────────────────────────────────────
LOCALITY_RATE = {
    "Indiranagar":       15000,
    "Koramangala":       14000,
    "Jayanagar":         11000,
    "HSR Layout":        10500,
    "BTM Layout":         9000,
    "Banashankari":       8500,
    "Marathahalli":       8000,
    "Whitefield":         8500,
    "Electronic City":    6200,
    "Yelahanka":          6000,
}
METRO_DIST = {
    "Indiranagar":     0.3,  "Koramangala":     1.2,
    "Jayanagar":       0.8,  "HSR Layout":      2.1,
    "BTM Layout":      1.5,  "Banashankari":    0.5,
    "Marathahalli":    0.6,  "Whitefield":      1.0,
    "Electronic City": 3.5,  "Yelahanka":       1.8,
}
FURNISHING_COST = {
    "Unfurnished":     0.0,
    "Semi-Furnished":  5.0,
    "Fully Furnished": 10.0,
}
PARKING_COST = {0: 0.0, 1: 1.0, 2: 1.9}
LOC_NAMES    = list(LOCALITY_RATE.keys())
FURN_NAMES   = list(FURNISHING_COST.keys())
SEP          = "=" * 60
LINE         = "─" * 56

# ─────────────────────────────────────────────
# 2. PRICE FORMULA
# ─────────────────────────────────────────────
def floor_premium(floor):
    if floor == 0:    return -0.05
    elif floor <= 2:  return  0.00
    elif floor <= 4:  return  0.02
    elif floor <= 7:  return  0.05
    elif floor <= 10: return  0.08
    else:             return  0.10

def calc_house_price(locality, sqft, bhk, floor):
    price  = LOCALITY_RATE[locality] * sqft
    price += bhk * 150000
    price *= (1 + floor_premium(floor))
    price *= (1 + max(0, 0.06 - METRO_DIST[locality] * 0.01))
    return round(price / 100000, 2)

def calc_total(locality, sqft, bhk, floor, parking, furnishing):
    house = calc_house_price(locality, sqft, bhk, floor)
    park  = PARKING_COST[parking]
    furn  = FURNISHING_COST[furnishing]
    return {"house": house, "parking": park,
            "furnishing": furn, "total": round(house + park + furn, 2)}

# ─────────────────────────────────────────────
# 3. LOAD DATASET
# ─────────────────────────────────────────────
def load_dataset(filepath="bangalore_houses.csv"):
    if not os.path.exists(filepath):
        print(f"\n  ❌  {filepath} not found.")
        print(f"  Run bangalore_dataset_generator.py first.\n")
        exit()
    rows = []
    with open(filepath, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "locality":    r["locality"],
                "sqft":        float(r["sqft"]),
                "bhk":         int(r["bhk"]),
                "floor":       int(r["floor"]),
                "parking":     int(r["parking"]),
                "furnishing":  r["furnishing"],
                "metro_km":    float(r["metro_km"]),
                "total_price": float(r["total_price"]),
            })
    return rows

# ─────────────────────────────────────────────
# 4. ML MODEL — Ridge Regression
# ─────────────────────────────────────────────
MIN_RATE = min(LOCALITY_RATE.values())
MAX_RATE = max(LOCALITY_RATE.values())
N_FEAT   = 10

def encode(locality, sqft, bhk, floor, parking, furnishing):
    rate = LOCALITY_RATE[locality]
    return [
        (rate - MIN_RATE) / (MAX_RATE - MIN_RATE),
        sqft, bhk, floor, parking,
        FURN_NAMES.index(furnishing) / 2.0,
        METRO_DIST[locality],
        sqft / bhk,
        rate / 1000.0,
        floor_premium(floor),
    ]

def train(dataset):
    X_raw = [encode(r["locality"], r["sqft"], r["bhk"],
                    r["floor"], r["parking"], r["furnishing"])
             for r in dataset]
    Y = [r["total_price"] for r in dataset]

    f_min = [min(x[i] for x in X_raw) for i in range(N_FEAT)]
    f_max = [max(x[i] for x in X_raw) for i in range(N_FEAT)]

    def nx(x):
        return [(x[i]-f_min[i])/(f_max[i]-f_min[i])
                if f_max[i] != f_min[i] else 0.0
                for i in range(N_FEAT)]

    y_min, y_max = min(Y), max(Y)
    Xn = [nx(x) for x in X_raw]
    Yn = [(y-y_min)/(y_max-y_min) for y in Y]
    W  = [0.0]*N_FEAT; b = 0.0

    for _ in range(3000):
        dw = [0.0]*N_FEAT; db = 0.0
        for x, y in zip(Xn, Yn):
            p = sum(x[i]*W[i] for i in range(N_FEAT)) + b
            e = p - y
            for i in range(N_FEAT):
                dw[i] += e*x[i] + 0.01*W[i]
            db += e
        n = len(Xn)
        W = [W[i] - 0.05*dw[i]/n for i in range(N_FEAT)]
        b -= 0.05*db/n

    return W, b, f_min, f_max, y_min, y_max

def predict(W, b, f_min, f_max, y_min, y_max,
            locality, sqft, bhk, floor, parking, furnishing):
    x  = encode(locality, sqft, bhk, floor, parking, furnishing)
    xn = [(x[i]-f_min[i])/(f_max[i]-f_min[i])
          if f_max[i] != f_min[i] else 0.0
          for i in range(N_FEAT)]
    yn = sum(xn[i]*W[i] for i in range(N_FEAT)) + b
    return round(yn*(y_max-y_min)+y_min, 2)

# ─────────────────────────────────────────────
# 5. TIER
# ─────────────────────────────────────────────
def get_tier(budget, sqft):
    bps = (budget * 100000) / sqft
    if bps >= 10000: return "🟢 Premium"
    if bps >= 7000:  return "🔵 Upper-Mid"
    if bps >= 5000:  return "🟠 Mid"
    return "🟡 Budget"

# ─────────────────────────────────────────────
# 6. RECOMMENDATIONS
#    Always produces 3 DISTINCT options.
#    Priority: different localities.
#    Fallback: same locality, different furnishing.
# ─────────────────────────────────────────────
def get_recommendations(budget, sqft, bhk, floor, parking, furnishing):
    # All locality+furnishing combos within budget
    all_options = []
    for loc in LOC_NAMES:
        for furn in FURN_NAMES:
            p = calc_total(loc, sqft, bhk, floor, parking, furn)
            if p["total"] <= budget:
                all_options.append({
                    "locality":   loc,
                    "furnishing": furn,
                    "rate":       LOCALITY_RATE[loc],
                    "metro":      METRO_DIST[loc],
                    "price":      p,
                    "saves":      round(budget - p["total"], 2),
                })

    if not all_options:
        return None

    by_rate   = sorted(all_options, key=lambda x: x["rate"],  reverse=True)
    by_saves  = sorted(all_options, key=lambda x: x["saves"], reverse=True)
    by_close  = sorted(all_options, key=lambda x: x["saves"])

    recs  = {}
    used  = []   # track (locality, furnishing) pairs already picked

    # A — best locality (highest rate), prefer user's chosen furnishing
    for c in by_rate:
        key = (c["locality"], c["furnishing"])
        if key not in used:
            recs["A"] = {**c, "label": "🏆 Best Match",      "key": "A"}
            used.append(key)
            break

    # C — saves most, must be different from A
    for c in by_saves:
        key = (c["locality"], c["furnishing"])
        if key not in used:
            recs["C"] = {**c, "label": "💰 Budget Friendly", "key": "C"}
            used.append(key)
            break

    # B — closest to budget, different from A and C
    for c in by_close:
        key = (c["locality"], c["furnishing"])
        if key not in used:
            recs["B"] = {**c, "label": "✅ Perfect Fit",     "key": "B"}
            used.append(key)
            break

    # Ensure all 3 slots filled
    for slot, label, k in [("B","✅ Perfect Fit","B"),
                            ("C","💰 Budget Friendly","C")]:
        if slot not in recs:
            for c in all_options:
                key = (c["locality"], c["furnishing"])
                if key not in used:
                    recs[slot] = {**c, "label": label, "key": k}
                    used.append(key)
                    break

    return recs

# ─────────────────────────────────────────────
# 7. DISPLAY HELPERS
# ─────────────────────────────────────────────
def print_header(title):
    print(f"\n{SEP}\n   {title}\n{SEP}")

def status_line(budget, total):
    diff = round(budget - total, 2)
    if diff >= 0: return f"✅ Within budget  (₹{diff}L headroom)"
    return f"⚠️  Over budget by ₹{abs(diff)}L"

def print_estimate(locality, sqft, bhk, floor, parking, furnishing, budget):
    p  = calc_total(locality, sqft, bhk, floor, parking, furnishing)
    fp = floor_premium(floor) * 100

    print(f"\n  📍 {locality} | {sqft:.0f}sqft | {bhk}BHK | "
          f"Floor {floor} | {parking} Parking | {furnishing}")
    print(f"  {LINE}")
    print(f"  🏠 House Price       :  ₹{p['house']:.2f}L")
    if fp != 0:
        fc   = round(p["house"] * abs(fp/100), 2)
        sign = "+" if fp > 0 else "-"
        print(f"  🏢 Floor ({sign}{abs(fp):.0f}%)       :  ₹{fc:.2f}L")
    print(f"  🚗 Parking Cost      :  +₹{p['parking']:.2f}L"
          f"  ({'no parking' if parking==0 else str(parking)+' spot(s)'})")
    print(f"  🛋  Furnishing Cost  :  +₹{p['furnishing']:.2f}L"
          f"   ({furnishing})")
    print(f"  {LINE}")
    print(f"  🏷️  Total Price      :  ₹{p['total']:.2f}L")
    print(f"  💰 Your Budget       :  ₹{budget:.2f}L")
    print(f"  {status_line(budget, p['total'])}")
    print(f"  {LINE}")

def print_rec(rec, sqft, bhk, floor, parking):
    p   = rec["price"]
    W   = 54
    def row(text):
        # pad to fixed width inside box
        print(f"  │  {text:<{W-4}}│")

    print(f"  ┌{'─'*W}┐")
    row(f"{rec['key']}  {rec['label']}")
    row(f"📍 {rec['locality']:<18} ₹{rec['rate']:,}/sqft  🚇 {rec['metro']}km")
    row(f"{'─'*(W-4)}")
    row(f"🏠 House Price  :  ₹{p['house']:.2f}L")
    row(f"🚗 Parking      :  +₹{p['parking']:.2f}L  "
        f"({parking} spot(s))")
    row(f"🛋  Furnishing  :  +₹{p['furnishing']:.2f}L  "
        f"({rec['furnishing']})")
    row(f"{'─'*(W-4)}")
    row(f"🏷️  Total Price :  ₹{p['total']:.2f}L")
    row(f"✅ Saves        :  ₹{rec['saves']:.2f}L")
    print(f"  └{'─'*W}┘")

# ─────────────────────────────────────────────
# 8. TWEAK
# ─────────────────────────────────────────────
def tweak(rec, budget, sqft, bhk, floor, parking, furnishing):
    curr = {
        "locality":   rec["locality"],
        "sqft":       sqft,  "bhk":      bhk,
        "floor":      floor, "parking":  parking,
        "furnishing": rec["furnishing"],
    }
    orig_price = rec["price"]["total"]

    while True:
        print(f"\n  Tweaking Option {rec['key']} — "
              f"{curr['locality']} | {curr['furnishing']}")
        print(f"  Press ENTER to keep current value")
        print(f"  {LINE}")

        print(f"\n  Localities:")
        for i, loc in enumerate(LOC_NAMES, 1):
            print(f"    {i:>2}. {loc:<20} ₹{LOCALITY_RATE[loc]:,}/sqft")
        val = input(f"\n  Locality    [{curr['locality']}] (1-10) : ").strip()
        if val:
            try:
                c = int(val)
                if 1 <= c <= 10: curr["locality"] = LOC_NAMES[c-1]
            except ValueError: pass

        val = input(f"  Sqft        [{curr['sqft']:.0f}]           : ").strip()
        if val:
            try: curr["sqft"] = float(val)
            except ValueError: pass

        val = input(f"  BHK         [{curr['bhk']}]             : ").strip()
        if val:
            try:
                b = int(val)
                if b in [1,2,3,4]: curr["bhk"] = b
            except ValueError: pass

        val = input(f"  Floor       [{curr['floor']}]             : ").strip()
        if val:
            try: curr["floor"] = int(val)
            except ValueError: pass

        print(f"  Parking: 0 → +₹0L   1 → +₹1L   2 → +₹1.9L")
        val = input(f"  Parking     [{curr['parking']}]             : ").strip()
        if val:
            try:
                p = int(val)
                if p in [0,1,2]: curr["parking"] = p
            except ValueError: pass

        print(f"  Furnishing: 1.Unfurnished(+₹0L)  "
              f"2.Semi-Furnished(+₹5L)  3.Fully Furnished(+₹10L)")
        val = input(f"  Furnishing  [{curr['furnishing']}] (1/2/3) : ").strip()
        if val:
            try:
                fc = int(val)
                if 1 <= fc <= 3: curr["furnishing"] = FURN_NAMES[fc-1]
            except ValueError: pass

        p         = calc_total(curr["locality"], curr["sqft"], curr["bhk"],
                               curr["floor"],    curr["parking"],
                               curr["furnishing"])
        new_price = p["total"]
        diff      = round(new_price - orig_price, 2)
        sign      = "+" if diff >= 0 else "-"

        print(f"\n  {LINE}")
        print(f"  🏠 House Price    :  ₹{p['house']:.2f}L")
        print(f"  🚗 Parking        :  +₹{p['parking']:.2f}L")
        print(f"  🛋  Furnishing    :  +₹{p['furnishing']:.2f}L"
              f"  ({curr['furnishing']})")
        print(f"  {LINE}")
        print(f"  Original Price  :  ₹{orig_price:.2f}L")
        print(f"  New Price       :  ₹{new_price:.2f}L"
              f"  ({sign}₹{abs(diff):.2f}L from original)")
        print(f"  {status_line(budget, new_price)}")
        print(f"  {LINE}")

        again = input("\n  Tweak again? (y/n): ").strip().lower()
        if again != "y":
            accept = input(
                "  Accept this as your final choice? (y/n): "
            ).strip().lower()
            if accept == "y":
                return curr, new_price
            return None, None

# ─────────────────────────────────────────────
# 9. FINAL SUMMARY
# ─────────────────────────────────────────────
def print_final(budget, choice, final_price):
    print_header("🏡  YOUR FINAL RECOMMENDATION")
    p     = calc_total(choice["locality"], choice["sqft"], choice["bhk"],
                       choice["floor"],    choice["parking"],
                       choice["furnishing"])
    saves = round(budget - final_price, 2)
    save_line = (f"✅ You save      : ₹{saves}L"
                 if saves >= 0 else
                 f"⚠️  Over budget  : ₹{abs(saves)}L")
    print(f"""
  ┌────────────────────────────────────────────────────┐
  │   📍 Locality      : {choice['locality']:<28}│
  │   📐 Size          : {choice['sqft']:.0f} sqft{'':<23}│
  │   🛏  BHK          : {choice['bhk']} BHK{'':<28}│
  │   🏢 Floor         : {choice['floor']}{'':<30}│
  │   🚗 Parking       : {choice['parking']} spot(s){'':<24}│
  │   🛋  Furnishing   : {choice['furnishing']:<28}│
  │   🚇 Metro dist    : {METRO_DIST[choice['locality']]} km{'':<27}│
  │  {'─'*50}│
  │   🏠 House Price   : ₹{p['house']:.2f}L{'':<25}│
  │   🚗 Parking       : +₹{p['parking']:.2f}L{'':<25}│
  │   🛋  Furnishing   : +₹{p['furnishing']:.2f}L{'':<25}│
  │  {'─'*50}│
  │   💰 Budget        : ₹{budget:.2f}L{'':<25}│
  │   🏷️  Final Price  : ₹{final_price:.2f}L{'':<25}│
  │   {save_line:<50}│
  └────────────────────────────────────────────────────┘

  Happy house hunting in Bangalore! 🏙️
""")

# ─────────────────────────────────────────────
# 10. ACCURACY GRAPH
# ─────────────────────────────────────────────
def plot_accuracy(actuals, preds, errors, mae, r2, w5, w10, w20, dataset):
    BG   = "#0d1117"
    BG2  = "#161b22"
    TEAL = "#22d3a0"
    BLUE = "#6c8eff"
    GOLD = "#f0c060"
    RED  = "#f4566b"
    PURP = "#c084fc"
    GREY = "#7a82a0"
    EDGE = "#252a3a"

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(16, 10), facecolor=BG)
    fig.suptitle("Bangalore House Price Predictor — Model Accuracy Report",
                 fontsize=15, fontweight="bold", color="white", y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

    def style_ax(ax, title):
        ax.set_facecolor(BG2)
        ax.set_title(title, color="white", fontsize=11,
                     pad=10, fontweight="bold")
        ax.tick_params(colors=GREY, labelsize=8)
        for sp in ax.spines.values(): sp.set_edgecolor(EDGE)
        ax.xaxis.label.set_color(GREY); ax.xaxis.label.set_size(9)
        ax.yaxis.label.set_color(GREY); ax.yaxis.label.set_size(9)

    # ── 1. Actual vs Predicted scatter ──
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1, "① Actual vs Predicted (₹L)")
    mn, mx = min(actuals), max(actuals)
    ax1.plot([mn, mx], [mn, mx], color=GREY, ls="--", lw=1.2, label="Perfect fit")
    colors_pt = [TEAL if abs(p-a)/a <= 0.10 else
                 GOLD  if abs(p-a)/a <= 0.20 else RED
                 for p, a in zip(preds, actuals)]
    ax1.scatter(actuals, preds, c=colors_pt, alpha=0.7, s=18, zorder=3)
    ax1.set_xlabel("Actual Price (₹L)")
    ax1.set_ylabel("Predicted Price (₹L)")
    from matplotlib.patches import Patch
    ax1.legend(handles=[
        Patch(color=TEAL, label="≤10% error"),
        Patch(color=GOLD, label="≤20% error"),
        Patch(color=RED,  label=">20% error"),
        plt.Line2D([0],[0], color=GREY, ls="--", label="Perfect"),
    ], fontsize=7, facecolor=BG2, labelcolor="white")

    # ── 2. Error distribution histogram ──
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2, "② Prediction Error Distribution")
    ax2.hist(errors, bins=30, color=BLUE, alpha=0.85, edgecolor=BG)
    ax2.axvline(mae, color=RED, ls="--", lw=1.8,
                label=f"MAE = ₹{mae:.2f}L")
    ax2.axvline(mae*0.5, color=TEAL, ls=":", lw=1.2,
                label=f"±₹{mae*0.5:.1f}L")
    ax2.set_xlabel("Absolute Error (₹L)")
    ax2.set_ylabel("Number of Predictions")
    ax2.legend(fontsize=8, facecolor=BG2, labelcolor="white")

    # ── 3. Accuracy within thresholds bar ──
    ax3 = fig.add_subplot(gs[0, 2])
    style_ax(ax3, "③ Prediction Accuracy Breakdown")
    labels  = ["Within ±5%", "Within ±10%", "Within ±20%"]
    values  = [w5, w10, w20]
    colors3 = [TEAL, BLUE, PURP]
    bars = ax3.barh(labels, values, color=colors3,
                    edgecolor=BG, height=0.5)
    for bar, val in zip(bars, values):
        ax3.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                 f"{val:.1f}%", va="center", color="white",
                 fontsize=10, fontweight="bold")
    ax3.set_xlim(0, 105)
    ax3.set_xlabel("% of Predictions")

    # ── 4. Avg price by locality (actual vs predicted) ──
    ax4 = fig.add_subplot(gs[1, 0])
    style_ax(ax4, "④ Avg Actual vs Predicted by Locality")
    from collections import defaultdict
    loc_act  = defaultdict(list)
    loc_pred = defaultdict(list)
    for r, p in zip(dataset, preds):
        loc_act[r["locality"]].append(r["total_price"])
        loc_pred[r["locality"]].append(p)
    locs     = list(loc_act.keys())
    act_avg  = [sum(loc_act[l])/len(loc_act[l])  for l in locs]
    pred_avg = [sum(loc_pred[l])/len(loc_pred[l]) for l in locs]
    short    = [l.replace(" ", "\n") for l in locs]
    x_pos    = range(len(locs))
    w        = 0.38
    ax4.bar([p - w/2 for p in x_pos], act_avg,  width=w,
            color=TEAL, alpha=0.85, label="Actual",    edgecolor=BG)
    ax4.bar([p + w/2 for p in x_pos], pred_avg, width=w,
            color=BLUE, alpha=0.85, label="Predicted", edgecolor=BG)
    ax4.set_xticks(list(x_pos))
    ax4.set_xticklabels(short, fontsize=6)
    ax4.set_ylabel("Avg Price (₹L)")
    ax4.legend(fontsize=8, facecolor=BG2, labelcolor="white")

    # ── 5. Error % by locality box ──
    ax5 = fig.add_subplot(gs[1, 1])
    style_ax(ax5, "⑤ Error % by Locality")
    loc_err = defaultdict(list)
    for r, p, a in zip(dataset, preds, actuals):
        loc_err[r["locality"]].append(abs(p-a)/a*100)
    loc_names_s = list(loc_err.keys())
    err_data = [loc_err[l] for l in loc_names_s]
    bp = ax5.boxplot(err_data, patch_artist=True,
                     medianprops=dict(color=GOLD, linewidth=2),
                     whiskerprops=dict(color=GREY),
                     capprops=dict(color=GREY),
                     flierprops=dict(marker="o", color=RED,
                                     markersize=3, alpha=0.5))
    for patch, col in zip(bp["boxes"], [TEAL,BLUE,PURP,GOLD,RED,
                                         TEAL,BLUE,PURP,GOLD,RED]):
        patch.set_facecolor(col); patch.set_alpha(0.5)
    ax5.axhline(10, color=TEAL, ls="--", lw=1,  label="10% line")
    ax5.axhline(20, color=GOLD, ls="--", lw=1,  label="20% line")
    ax5.set_xticklabels([l.replace(" ","\n") for l in loc_names_s], fontsize=6)
    ax5.set_ylabel("Error %")
    ax5.legend(fontsize=7, facecolor=BG2, labelcolor="white")

    # ── 6. Metrics summary ──
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(BG2)
    ax6.axis("off")
    ax6.set_title("⑥ Model Metrics Summary", color="white",
                  fontsize=11, pad=10, fontweight="bold")
    metrics = [
        ("MAE",             f"₹{mae:.2f} Lakhs",  TEAL  ),
        ("R² Score",        f"{r2:.4f}",           BLUE  ),
        ("Accuracy ±5%",    f"{w5:.1f}%",          GOLD  ),
        ("Accuracy ±10%",   f"{w10:.1f}%",         PURP  ),
        ("Accuracy ±20%",   f"{w20:.1f}%",         TEAL  ),
        ("Dataset Rows",    f"{len(actuals)}",     GREY  ),
        ("Features",        "10",                  GREY  ),
    ]
    for i, (label, value, color) in enumerate(metrics):
        y = 0.90 - i * 0.13
        ax6.text(0.05, y, label, transform=ax6.transAxes,
                 color=GREY, fontsize=10, va="center")
        ax6.text(0.95, y, value, transform=ax6.transAxes,
                 color=color, fontsize=12, fontweight="bold",
                 va="center", ha="right")
        ax6.plot([0.05, 0.95], [y-0.055, y-0.055],
                 color=EDGE, lw=0.8, transform=ax6.transAxes)

    plt.savefig("bangalore_accuracy_report.png",
                dpi=150, bbox_inches="tight", facecolor=BG)
    print("\n  ✓ Graph saved → bangalore_accuracy_report.png")
    plt.show()


# ─────────────────────────────────────────────
# 11. MAIN
# ─────────────────────────────────────────────
def main():
    print(f"\n{SEP}")
    print("   🏠  BANGALORE HOUSE PRICE PREDICTOR")
    print(SEP)

    dataset = load_dataset("bangalore_houses.csv")
    print(f"\n  ✓ Dataset loaded  ({len(dataset)} rows)")
    print(f"  ⏳ Training model ...")

    W, b, f_min, f_max, y_min, y_max = train(dataset)

    preds   = [predict(W, b, f_min, f_max, y_min, y_max,
                       r["locality"], r["sqft"], r["bhk"],
                       r["floor"], r["parking"], r["furnishing"])
               for r in dataset]
    actuals = [r["total_price"] for r in dataset]
    errors  = [abs(p-a) for p,a in zip(preds, actuals)]
    mae     = sum(errors) / len(errors)
    ss_res  = sum((p-a)**2 for p,a in zip(preds,actuals))
    ss_tot  = sum((a-sum(actuals)/len(actuals))**2 for a in actuals)
    r2      = round(1 - ss_res/ss_tot, 4)
    w5      = sum(1 for e,a in zip(errors,actuals) if e/a<=0.05)/len(actuals)*100
    w10     = sum(1 for e,a in zip(errors,actuals) if e/a<=0.10)/len(actuals)*100
    w20     = sum(1 for e,a in zip(errors,actuals) if e/a<=0.20)/len(actuals)*100
    print(f"  ✓ Model ready  |  MAE: ₹{mae:.2f}L  |  R²: {r2}")

    # ── MODEL ACCURACY REPORT ──
    print(f"\n{SEP}")
    print(f"   📊  MODEL ACCURACY REPORT")
    print(SEP)
    print(f"\n  {'Metric':<35} {'Value':>10}")
    print(f"  {'─'*47}")
    print(f"  {'Mean Absolute Error (MAE)':<35} {'₹'+str(round(mae,2))+'L':>10}")
    print(f"  {'R² Score (closer to 1 = better)':<35} {r2:>10}")
    print(f"  {'Predictions within ±5%':<35} {w5:>9.1f}%")
    print(f"  {'Predictions within ±10%':<35} {w10:>9.1f}%")
    print(f"  {'Predictions within ±20%':<35} {w20:>9.1f}%")
    print(f"  {'Total rows trained on':<35} {len(dataset):>10}")
    print(f"  {'─'*47}")

    # Sample actual vs predicted table (10 random rows)
    import random as _r
    sample = _r.sample(list(zip(actuals, preds, dataset)), 10)
    sample.sort(key=lambda x: x[0])

    print(f"\n  Sample — Actual vs Predicted (10 rows):\n")
    print(f"  {'Locality':<20} {'Sqft':>5} {'BHK':>4}  "
          f"{'Actual':>9}  {'Predicted':>9}  {'Error':>7}  {'Status'}")
    print(f"  {'─'*75}")
    for actual, pred, row in sample:
        err  = abs(pred - actual)
        pct  = err / actual * 100
        flag = "✅" if pct <= 10 else "🟡" if pct <= 20 else "❌"
        print(f"  {row['locality']:<20} {row['sqft']:>5.0f} "
              f"{row['bhk']:>4}  "
              f"₹{actual:>7.2f}L  "
              f"₹{pred:>7.2f}L  "
              f"₹{err:>5.2f}L  {flag} {pct:.1f}%")
    print(f"\n  ✅ = within 10%   🟡 = within 20%   ❌ = over 20% error")
    print(f"  {LINE}")

    # ── ACCURACY GRAPH ──
    print(f"\n  ⏳ Generating accuracy graph ...")
    plot_accuracy(actuals, preds, errors, mae, r2, w5, w10, w20, dataset)

    # ── STEP 1: Budget ──
    print_header("💰  WHAT IS YOUR BUDGET?")
    while True:
        try:
            budget = float(input("\n  💰 What is your budget? (in Lakhs): "))
            if budget > 0: break
            print("  Enter a positive number.")
        except ValueError:
            print("  Invalid input.")

    # ── STEP 2: House details ──
    print_header("📋  TELL US ABOUT THE HOUSE YOU WANT")
    while True:
        try:
            print("\n  Localities:")
            for i, loc in enumerate(LOC_NAMES, 1):
                print(f"   {i:>2}. {loc:<20} ₹{LOCALITY_RATE[loc]:,}/sqft"
                      f"   🚇 {METRO_DIST[loc]}km")

            c = int(input("\n  Choose locality (1-10)    : "))
            if not 1 <= c <= 10: raise ValueError
            locality = LOC_NAMES[c-1]

            sqft = float(input("  Size in sqft              : "))
            if sqft <= 0: raise ValueError

            bhk = int(input("  BHK (1/2/3/4)             : "))
            if bhk not in [1,2,3,4]: raise ValueError

            floor = int(input("  Floor number (0=Ground)   : "))
            if floor < 0: raise ValueError

            print("\n  Parking:")
            print("    0 spots  →  +₹0.0L")
            print("    1 spot   →  +₹1.0L")
            print("    2 spots  →  +₹1.9L  (10% discount on 2nd spot)")
            parking = int(input("  Parking spots (0/1/2)     : "))
            if parking not in [0,1,2]: raise ValueError

            print("\n  Furnishing:")
            print("   1. Unfurnished       +₹0L   (bare house)")
            print("   2. Semi-Furnished    +₹5L   "
                  "(fans, lights, wardrobes, kitchen)")
            print("   3. Fully Furnished   +₹10L  "
                  "(AC, beds, sofa, fridge, washing machine)")
            fc = int(input("  Choose furnishing (1/2/3) : "))
            if not 1 <= fc <= 3: raise ValueError
            furnishing = FURN_NAMES[fc-1]
            break
        except (ValueError, IndexError):
            print("\n  ⚠️  Invalid input — please try again.\n")

    # ── STEP 3: Estimate ──
    print_header("🏷️   YOUR ESTIMATE")
    print_estimate(locality, sqft, bhk, floor, parking, furnishing, budget)

    # ── STEP 4: Recommendations ──
    print_header("🔍  TOP 3 LOCALITY RECOMMENDATIONS")
    tier = get_tier(budget, sqft)
    bps  = (budget * 100000) / sqft
    print(f"\n  Your Profile  →  {sqft:.0f}sqft | {bhk}BHK | "
          f"Floor {floor} | {parking} Parking | {furnishing}")
    print(f"  Budget Tier   →  {tier}  "
          f"(₹{bps:,.0f}/sqft effective)\n")

    recs = get_recommendations(budget, sqft, bhk, floor, parking, furnishing)

    if not recs:
        print(f"\n  ⚠️  No locality fits within ₹{budget}L "
              f"for this configuration.")
        print(f"  Try increasing your budget or reducing "
              f"sqft / BHK / furnishing.\n")
        return

    for key in ["A","B","C"]:
        if key in recs:
            print_rec(recs[key], sqft, bhk, floor, parking)

    # ── STEP 5: Tweak ──
    print_header("🔧  TWEAK A RECOMMENDATION")
    final_choice = None
    final_price  = None

    while True:
        pick = input(
            "\n  Which option to tweak? (A / B / C / skip): "
        ).strip().upper()

        if pick == "SKIP":
            direct = input(
                "  Accept a recommendation directly? (A / B / C / no): "
            ).strip().upper()
            if direct in recs:
                r = recs[direct]
                final_choice = {
                    "locality":   r["locality"],
                    "sqft":       sqft,    "bhk":        bhk,
                    "floor":      floor,   "parking":    parking,
                    "furnishing": r["furnishing"],
                }
                final_price = r["price"]["total"]
            break

        elif pick in recs:
            fc, fp = tweak(recs[pick], budget, sqft, bhk,
                           floor, parking, furnishing)
            if fc is not None:
                final_choice = fc
                final_price  = fp
                break
            print("  Back to recommendations.")

        else:
            print("  Please enter A, B, C, or skip.")

    # ── Final Summary ──
    if final_choice and final_price:
        print_final(budget, final_choice, final_price)
    else:
        print(f"\n  Your options summary:\n")
        for key in ["A","B","C"]:
            if key in recs:
                r = recs[key]
                print(f"  {key}. {r['locality']:<20} "
                      f"{r['furnishing']:<18} "
                      f"₹{r['price']['total']:.2f}L  "
                      f"(saves ₹{r['saves']:.2f}L)")
        print(f"\n  Happy house hunting in Bangalore! 🏙️\n")

if __name__ == "__main__":
    main()