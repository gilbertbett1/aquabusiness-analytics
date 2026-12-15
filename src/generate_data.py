"""Generate synthetic data for a Lake Victoria cage-tilapia company.

Everything here is made up. Farm, customer and feed names are invented, and any
resemblance to real businesses is a coincidence. No real company data is used.
The numbers below are ASSUMPTIONS informed by public information about cage
tilapia farming in Lake Victoria; they are not any company's real figures.

Shape of the world being simulated (all adjustable in the constants below):
    - 5 lake farms, 14-26 cages each, scaled down from a real commercial operation
    - cages commissioned over time, so 2025 production is higher than 2024
    - most cages already hold fish on 1 Jan 2024; those carry-over batches have a
      stocking row dated 2023, but their 2023 feed and mortality rows are not included
    - fish stocked at 15-40 g, partial harvests from about 340-420 g, final
      harvest after 4-6 weekly visits; a cycle lasts roughly 5.5-7 months
    - mortality is higher right after stocking and in the long-rains months
    - growth slows in the cool months (June-August)
    - fish sold as whole tilapia in size grades, to ~70 customers in Kenyan towns

Tables written (CSV):
    cages.csv        one row per cage (master list)
    stocking.csv     one row per cage per batch, on the day fish are stocked
    harvests.csv     one row per harvest visit (partial or final) per cage
    mortality.csv    one row per cage per day on which fish died
    feeding.csv      one row per cage per day per feeding session
    sales.csv        one row per invoice line
    feed_prices.csv  price per kg of each feed, with the date it took effect

Usage:
    python generate_data.py --out-dir data/raw                  # clean data
    python generate_data.py --out-dir data/raw_messy --messy    # same data + defects
    python generate_data.py --farms 3 --min-cages 10 --max-cages 15 --seed 7
"""

import argparse
import itertools
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# (farm name, farm type). Nearshore cages get a slightly higher mortality rate.
FARMS = [
    ("Kisima Bay", "Offshore"),
    ("Jua Cove", "Nearshore"),
    ("Samaki Point", "Offshore"),
    ("Ziwa Reach", "Nearshore"),
    ("Upepo Bay", "Offshore"),
]
MORTALITY_MULTIPLIER = {"Offshore": 0.9, "Nearshore": 1.25}
CAGE_VOLUMES = [250, 400, 600, 1000]  # cubic metres
CAGE_VOLUME_WEIGHTS = [0.20, 0.35, 0.30, 0.15]

# (max ABW in grams, FEED_NAME, LABEL, PELLET_SIZE, base price KES per kg)
FEED_STAGES = [
    (40, "Tilapia Fingerling 38%", "TF38-2MM", "2 mm", 150.0),
    (120, "Tilapia Grower 32%", "TG32-3MM", "3 mm", 125.0),
    (280, "Tilapia Grower Plus 30%", "TGP30-4MM", "4 mm", 115.0),
    (float("inf"), "Tilapia Finisher 28%", "TFN28-6MM", "6 mm", 105.0),
]
# Feed as a fraction of biomass per day, by average body weight in grams.
FEED_W = [15, 50, 150, 300, 500]
FEED_RATE = [0.05, 0.038, 0.025, 0.018, 0.014]
# Months after the start date when a new feed price takes effect, and the change.
FEED_PRICE_CHANGES = [(0, 1.00), (6, 1.05), (14, 1.04), (21, 1.03)]

MORTALITY_CAUSES = ["Unknown", "Disease", "Handling stress", "Low oxygen",
                    "Predation", "Algal bloom"]
EARLY_WEIGHTS = [0.25, 0.10, 0.45, 0.05, 0.10, 0.05]  # first 10 days after stocking
LATER_WEIGHTS = [0.40, 0.20, 0.03, 0.17, 0.10, 0.10]
LONG_RAINS = (3, 4, 5)  # months with more bad-water events

# (upper ABW bound in grams, item name, base price in KES per kg)
GRADES = [
    (350, "Tilapia under 350g", 330.0),
    (450, "Tilapia 350-450g", 370.0),
    (550, "Tilapia 450-550g", 410.0),
    (float("inf"), "Tilapia 550g and over", 450.0),
]
TERRITORIES = ["Nairobi", "Kisumu", "Mombasa", "Nakuru", "Eldoret", "Kisii", "Thika"]
TERRITORY_WEIGHTS = [0.50, 0.15, 0.10, 0.08, 0.07, 0.05, 0.05]
NAME_PREFIXES = ["Sunrise", "Lakeview", "Savanna", "Harbour", "Green Valley", "Blue Wave",
                 "Golden Net", "Riverside", "Highland", "Coastal", "Pearl", "Fresh Catch",
                 "Baraka", "Jamii", "Umoja", "Kilele", "Mwangaza", "Tamu"]
NAME_SUFFIXES = ["Supermarket", "Fresh Foods", "Fish Traders", "Hotel", "Distributors",
                 "Catering", "Wholesalers", "Restaurant", "Retail Outlet", "Fish Mart"]

COLUMNS = {
    "cages": ["CAGE_NAME", "FARM_NAME", "FARM_TYPE", "CAGE_VOLUME", "COMMISSIONED_DATE"],
    "stocking": ["ID", "DATE", "BATCH_NO", "CAGE_NAME", "CAGE_VOLUME", "FARM_NAME",
                 "FARM_TYPE", "NUMBER_STOCKED", "INITIAL_ABW"],
    "harvests": ["ID", "DATE", "BATCH_NO", "CAGE_NAME", "CAGE_VOLUME", "FARM_NAME",
                 "FARM_TYPE", "HARVEST_TYPE", "ABW", "NUMBER_OF_INDIVIDUALS",
                 "TOTAL_VOLUME_HARVESTED_IN_KG"],
    "mortality": ["ID", "DATE", "BATCH_NO", "CAGE_NAME", "CAGE_VOLUME", "FARM_NAME",
                  "FARM_TYPE", "MORTALITIES", "CAUSE_OF_MORTALITY"],
    "feeding": ["ID", "DATE", "FEED_SESSION", "BATCH_NO", "CAGE_NAME", "CAGE_VOLUME",
                "FEED_NAME", "LABEL", "PELLET_SIZE", "FARM_NAME", "FARM_TYPE",
                "QUANTITY_CALCULATED", "QUANTITY_APPROVED", "QUANTITY_FED"],
    "sales": ["NAME", "SALES_INVOICE_ID", "CUSTOMER", "CUSTOMER_NAME", "POSTING_DATE",
              "POSTING_TIME", "TERRITORY", "FARM_NAME", "BATCH_NO", "ITEM_NAME", "QTY",
              "STOCK_UOM", "RATE", "AMOUNT", "CURRENCY"],
}


def make_cages(n_farms, min_cages, max_cages, start, rng):
    """One dict per cage. Cage names are unique across farms (prefixed by farm)."""
    cages = []
    for f in range(n_farms):
        farm, farm_type = FARMS[f % len(FARMS)]
        for c in range(1, int(rng.integers(min_cages, max_cages + 1)) + 1):
            if rng.random() < 0.65:  # most cages already hold fish when the data starts...
                offset = -int(rng.integers(0, 180))
            else:  # ...the rest are added over time, so output grows year on year
                offset = int(rng.integers(30, 540))
            cages.append({
                "name": f"{farm[:3].upper()}-C{c:02d}",
                "volume": int(rng.choice(CAGE_VOLUMES, p=CAGE_VOLUME_WEIGHTS)),
                "farm": farm,
                "farm_type": farm_type,
                "commissioned": start + timedelta(days=offset),
            })
    return cages


def feed_stage(abw):
    for max_abw, name, label, pellet, _price in FEED_STAGES:
        if abw < max_abw:
            return name, label, pellet


def simulate_cage(cage, rng, end, batch_ids):
    """Run one cage day by day through repeated stock -> grow -> harvest cycles."""
    stocking, harvests, mortality, feeding = [], [], [], []
    day = cage["commissioned"]
    mort_mult = MORTALITY_MULTIPLIER[cage["farm_type"]]

    while day <= end:
        batch = f"B{next(batch_ids):04d}"
        ident = {
            "BATCH_NO": batch,
            "CAGE_NAME": cage["name"],
            "CAGE_VOLUME": cage["volume"],
            "FARM_NAME": cage["farm"],
            "FARM_TYPE": cage["farm_type"],
        }
        density = int(rng.integers(70, 111))  # fish per cubic metre at stocking
        n = int(round(cage["volume"] * density / 500) * 500)  # fish alive in the cage
        w = float(rng.uniform(15, 40))  # average body weight in grams
        target_w = float(rng.uniform(340, 420))  # weight at which harvesting starts
        n_visits = int(rng.integers(4, 7))  # weekly harvest visits, the last is final
        stocking.append({"DATE": day, **ident, "NUMBER_STOCKED": n, "INITIAL_ABW": round(w, 1)})

        cycle_day, first_harvest, finished = 0, None, False
        while day <= end:
            # --- mortality ---------------------------------------------------
            p = (0.00025 + 0.003 * np.exp(-cycle_day / 12)) * mort_mult
            deaths = int(rng.binomial(n, p))
            cause = str(rng.choice(MORTALITY_CAUSES,
                                   p=EARLY_WEIGHTS if cycle_day < 10 else LATER_WEIGHTS))
            spike_prob = 0.003 * (2.5 if day.month in LONG_RAINS else 1.0)
            if rng.random() < spike_prob:  # a bad-water or disease event
                deaths += int(n * rng.uniform(0.004, 0.015))
                cause = str(rng.choice(["Low oxygen", "Algal bloom", "Disease"]))
            deaths = min(deaths, n - 1)
            if deaths > 0:
                mortality.append({"DATE": day, **ident, "MORTALITIES": deaths,
                                  "CAUSE_OF_MORTALITY": cause})
                n -= deaths

            # --- feeding: 3 sessions for small fish, 2 for larger ones -----------
            daily_feed = n * w / 1000 * float(np.interp(w, FEED_W, FEED_RATE))  # kg
            name, label, pellet = feed_stage(w)
            sessions = (("MORNING", 0.40), ("MIDDAY", 0.30), ("AFTERNOON", 0.30)) \
                if w < 60 else (("MORNING", 0.55), ("AFTERNOON", 0.45))
            fed_total = 0.0
            for session, share in sessions:
                calculated = round(daily_feed * share, 1)
                approved = round(calculated * rng.uniform(0.95, 1.0), 1)
                fed = round(approved * rng.uniform(0.93, 1.0), 1)
                fed_total += fed
                feeding.append({"DATE": day, "FEED_SESSION": session, **ident,
                                "FEED_NAME": name, "LABEL": label, "PELLET_SIZE": pellet,
                                "QUANTITY_CALCULATED": calculated,
                                "QUANTITY_APPROVED": approved, "QUANTITY_FED": fed})

            # --- harvest: weekly visits once target weight is reached -----------
            if first_harvest is None and w >= target_w:
                first_harvest = cycle_day
            if first_harvest is not None and (cycle_day - first_harvest) % 7 == 0:
                visit = (cycle_day - first_harvest) // 7
                final = visit == n_visits - 1
                take = n if final else int(n * rng.uniform(0.15, 0.30))
                abw = round(w * rng.uniform(0.97, 1.03), 1)
                harvests.append({"DATE": day, **ident,
                                 "HARVEST_TYPE": "FINAL" if final else "PARTIAL",
                                 "ABW": abw, "NUMBER_OF_INDIVIDUALS": take,
                                 "TOTAL_VOLUME_HARVESTED_IN_KG": round(take * abw / 1000, 2)})
                n -= take
                if final:
                    finished = True
                    break

            # --- growth: weight gained = feed eaten / feed conversion ratio ------
            cool = 1.08 if day.month in (6, 7, 8) else 1.0  # slower growth in cool months
            fcr = (1.3 + w / 1200 + rng.normal(0, 0.06)) * cool
            w += (fed_total / fcr) * 1000 / n
            day += timedelta(days=1)
            cycle_day += 1

        if not finished:
            break  # simulation window ended mid-cycle
        fallow = int(rng.integers(8, 16))  # fallow period before restocking
        if rng.random() < 0.15:  # sometimes a cage waits longer (repairs, no fingerlings)
            fallow += int(rng.integers(20, 70))
        day += timedelta(days=fallow)

    return stocking, harvests, mortality, feeding


def make_customers(rng, n):
    names = set()
    while len(names) < n:
        names.add(f"{rng.choice(NAME_PREFIXES)} {rng.choice(NAME_SUFFIXES)}")
    customers = []
    for i, name in enumerate(sorted(names), start=1):
        customers.append({
            "code": f"CUST-{i:03d}",
            "name": name,
            "territory": str(rng.choice(TERRITORIES, p=TERRITORY_WEIGHTS)),
            "discount": float(rng.uniform(0.95, 1.0)),  # big or loyal buyers pay a bit less
        })
    return customers


def grade_for(abw):
    for max_abw, item, base in GRADES:
        if abw < max_abw:
            return item, base


def build_sales(harvests, rng, start, end, n_customers):
    """Split each harvest into customer-sized lines; group lines into invoices."""
    customers = make_customers(rng, n_customers)
    weights = 1 / np.arange(1, len(customers) + 1) ** 0.8  # a few big buyers, many small
    rng.shuffle(weights)
    weights = weights / weights.sum()
    chars = np.array(list("abcdefghijklmnopqrstuvwxyz0123456789"))

    rows = []
    for h in harvests.itertuples():
        item, base_rate = grade_for(h.ABW)
        remaining = h.TOTAL_VOLUME_HARVESTED_IN_KG * rng.uniform(0.97, 0.995)  # shrinkage
        while remaining > 1:
            qty = min(remaining, float(np.clip(rng.lognormal(np.log(350), 0.8), 30, 3000)))
            remaining -= qty
            c = customers[int(rng.choice(len(customers), p=weights))]
            posting = min(h.DATE + timedelta(days=int(rng.integers(0, 2))), end)
            trend = 1 + 0.00012 * (posting - start).days  # slow price increase over time
            december = 1.05 if posting.month == 12 else 1.0  # festive-season demand
            rate = round(base_rate * trend * december * c["discount"]
                         * rng.uniform(0.97, 1.03), 2)
            qty = round(qty, 4)
            rows.append({
                "NAME": "".join(rng.choice(chars, 10)),
                "CUSTOMER": c["code"],
                "CUSTOMER_NAME": c["name"],
                "POSTING_DATE": posting,
                "POSTING_TIME": f"{rng.integers(6, 18):02d}:{rng.integers(0, 60):02d}:"
                                f"{rng.integers(0, 60):02d}",
                "TERRITORY": c["territory"],
                "FARM_NAME": h.FARM_NAME,
                "BATCH_NO": h.BATCH_NO,
                "ITEM_NAME": item,
                "QTY": qty,
                "STOCK_UOM": "Kg",
                "RATE": rate,
                "AMOUNT": round(qty * rate, 2),
                "CURRENCY": "KES",
            })
    sales = pd.DataFrame(rows).sort_values(["POSTING_DATE", "POSTING_TIME"], kind="stable")
    # One invoice per customer per day; several lines can share an invoice.
    invoice_no = sales.groupby(["POSTING_DATE", "CUSTOMER"], sort=False).ngroup() + 1
    sales["SALES_INVOICE_ID"] = invoice_no.map(lambda n: f"SINV-{n:05d}")
    return sales[COLUMNS["sales"]].reset_index(drop=True)


def add_months(d, months):
    index = d.year * 12 + (d.month - 1) + months
    return date(index // 12, index % 12 + 1, 1)


def build_feed_prices(start):
    rows = []
    for _max_abw, name, _label, _pellet, base in FEED_STAGES:
        price = base
        for months, bump in FEED_PRICE_CHANGES:
            price = round(price * bump * 2) / 2  # nearest 0.5 KES
            rows.append({"FEED_NAME": name, "PRICE_PER_KG": price, "CURRENCY": "KES",
                         "EFFECTIVE_DATE": add_months(start, months)})
    return pd.DataFrame(rows)


def add_mess(df, rng, text_cols=(), null_cols=()):
    """Inject realistic defects: missing values, sloppy text, duplicate rows."""
    df = df.copy()
    for col in null_cols:
        df.loc[df.sample(frac=0.01, random_state=int(rng.integers(1e9))).index, col] = np.nan
    for col in text_cols:
        idx = df.sample(frac=0.005, random_state=int(rng.integers(1e9))).index
        df.loc[idx, col] = df.loc[idx, col].astype(str).str.lower() + " "
    dupes = df.sample(frac=0.002, random_state=int(rng.integers(1e9)))
    return pd.concat([df, dupes], ignore_index=True)


def to_frame(rows, columns):
    df = pd.DataFrame(rows).sort_values("DATE", kind="stable").reset_index(drop=True)
    df.insert(0, "ID", df.index + 1)
    return df[columns]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default="data/raw")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--farms", type=int, default=5)
    parser.add_argument("--min-cages", type=int, default=14, help="cages per farm, minimum")
    parser.add_argument("--max-cages", type=int, default=26, help="cages per farm, maximum")
    parser.add_argument("--customers", type=int, default=70)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--messy", action="store_true", help="inject data-quality problems")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    batch_ids = itertools.count(1)

    cages = make_cages(args.farms, args.min_cages, args.max_cages, start, rng)
    stocking, harvests, mortality, feeding = [], [], [], []
    for cage in cages:
        s, h, m, f = simulate_cage(cage, rng, end, batch_ids)
        stocking += s  # batches stocked before `start` keep their stocking record
        harvests += [r for r in h if r["DATE"] >= start]
        mortality += [r for r in m if r["DATE"] >= start]
        feeding += [r for r in f if r["DATE"] >= start]

    tables = {
        "cages": pd.DataFrame([
            {"CAGE_NAME": c["name"], "FARM_NAME": c["farm"], "FARM_TYPE": c["farm_type"],
             "CAGE_VOLUME": c["volume"], "COMMISSIONED_DATE": c["commissioned"]}
            for c in cages])[COLUMNS["cages"]],
        "stocking": to_frame(stocking, COLUMNS["stocking"]),
        "harvests": to_frame(harvests, COLUMNS["harvests"]),
        "mortality": to_frame(mortality, COLUMNS["mortality"]),
        "feeding": to_frame(feeding, COLUMNS["feeding"]),
    }
    tables["sales"] = build_sales(tables["harvests"], rng, start, end, args.customers)
    tables["feed_prices"] = build_feed_prices(start)

    if args.messy:
        tables["harvests"] = add_mess(tables["harvests"], rng, ["FARM_NAME"], ["ABW"])
        tables["mortality"] = add_mess(tables["mortality"], rng, ["FARM_NAME"],
                                       ["CAUSE_OF_MORTALITY"])
        tables["feeding"] = add_mess(tables["feeding"], rng, ["FEED_NAME"], ["QUANTITY_FED"])
        tables["sales"] = add_mess(tables["sales"], rng, ["CUSTOMER_NAME"], ["RATE"])

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"{name:12s} {len(df):>8,} rows -> {out / (name + '.csv')}")


if __name__ == "__main__":
    main()
