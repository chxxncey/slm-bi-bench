"""Deterministic synthetic hospitality dataset generator for slm-bi-bench.

Generates 90 days of operational data across 3 UK restaurant locations
(~10,000 orders) using a fixed random seed, and writes intentionally messy
raw CSV exports simulating:
- EPOS sales export (epos_sales.csv)
- Xero-style accounting export (xero_accounting.csv)
- Inventory management export (inventory_stock.csv)
- Staff scheduling export (staff_shifts.csv)
- Reference exports (restaurants.csv, products.csv, permissions.csv)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_SEED = 42
DEFAULT_RAW_DIR = Path("data/raw")
START_DATE = date(2026, 1, 1)
NUM_DAYS = 90
TARGET_ORDERS = 10_000


@dataclass(frozen=True)
class RestaurantSpec:
    location_id: str
    name: str
    demand_weight: float


@dataclass(frozen=True)
class ProductSpec:
    product_id: str
    name: str
    category: str
    selling_price: float
    ingredient_cost: float
    popularity: float
    messy_aliases: tuple[str, ...]


RESTAURANTS: tuple[RestaurantSpec, ...] = (
    RestaurantSpec("LOC_SOHO", "Soho Kitchen", 0.42),
    RestaurantSpec("LOC_SHOREDITCH", "Shoreditch Bistro", 0.34),
    RestaurantSpec("LOC_CAMDEN", "Camden Grill", 0.24),
)

PRODUCTS: tuple[ProductSpec, ...] = (
    ProductSpec("PROD_01", "Truffle Burger", "Mains", 16.50, 5.20, 0.14, ("truffle burger", "TRUFFLE BURGER", "Truffle-Burger", "  Truffle Burger ")),
    ProductSpec("PROD_02", "Margherita Pizza", "Mains", 13.00, 3.40, 0.13, ("margherita pizza", "MARGHERITA PIZZA", "Margherita  Pizza")),
    ProductSpec("PROD_03", "Grilled Sea Bass", "Mains", 22.00, 8.90, 0.07, ("grilled sea bass", "Grilled Seabass", "GRILLED SEA BASS")),
    ProductSpec("PROD_04", "Wild Mushroom Risotto", "Mains", 15.50, 4.30, 0.08, ("wild mushroom risotto", "Mushroom Risotto", "  Wild Mushroom Risotto")),
    ProductSpec("PROD_05", "Crispy Calamari", "Starters", 9.50, 3.10, 0.09, ("crispy calamari", "CRISPY CALAMARI", "Crispy-Calamari")),
    ProductSpec("PROD_06", "Burrata Salad", "Starters", 10.50, 3.60, 0.07, ("burrata salad", "BURRATA SALAD", "Burrata  Salad")),
    ProductSpec("PROD_07", "Truffle Fries", "Sides", 6.50, 1.45, 0.11, ("truffle fries", "TRUFFLE FRIES", "Truffle-Fries")),
    ProductSpec("PROD_08", "Garlic Focaccia", "Sides", 5.50, 1.10, 0.08, ("garlic focaccia", "GARLIC FOCACCIA", "Garlic Focaccia ")),
    ProductSpec("PROD_09", "Tiramisu", "Desserts", 8.00, 2.10, 0.06, ("tiramisu", "TIRAMISU", "  Tiramisu")),
    ProductSpec("PROD_10", "Flat White", "Drinks", 3.80, 0.65, 0.07, ("flat white", "FLAT WHITE", "Flat-White")),
    ProductSpec("PROD_11", "Craft IPA", "Drinks", 6.80, 2.05, 0.06, ("craft ipa", "CRAFT IPA", "Craft  IPA")),
    ProductSpec("PROD_12", "House Negroni", "Drinks", 11.50, 2.95, 0.04, ("house negroni", "HOUSE NEGRONI", "House-Negroni")),
)

EXPENSE_CATEGORIES: tuple[tuple[str, float, float], ...] = (
    ("Rent", 4200.0, 5800.0),
    ("Utilities", 650.0, 1100.0),
    ("Suppliers", 1800.0, 3200.0),
    ("Marketing", 300.0, 850.0),
    ("Maintenance", 200.0, 750.0),
)

PERMISSIONS_ROWS: list[dict[str, str]] = [
    {"user_id": "dir_alice", "role": "director", "authorised_locations": "LOC_SOHO,LOC_SHOREDITCH,LOC_CAMDEN"},
    {"user_id": "mgr_soho", "role": "manager", "authorised_locations": "LOC_SOHO"},
    {"user_id": "mgr_shoreditch", "role": "manager", "authorised_locations": "LOC_SHOREDITCH"},
    {"user_id": "mgr_camden", "role": "manager", "authorised_locations": "LOC_CAMDEN"},
]

# Realistic restaurant hourly distribution (11:00 - 22:00, lunch + dinner peaks)
OPEN_HOURS = np.arange(11, 23)
HOUR_WEIGHTS = np.array([0.04, 0.11, 0.14, 0.08, 0.04, 0.04, 0.06, 0.12, 0.16, 0.12, 0.06, 0.03])
HOUR_WEIGHTS = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()


def _format_messy_date(d: date, rng: np.random.Generator) -> str:
    roll = rng.random()
    if roll < 0.60:
        return d.strftime("%Y-%m-%d")
    if roll < 0.85:
        return d.strftime("%d/%m/%Y")
    return d.strftime("%d-%b-%Y")


def _format_messy_currency(value: float, rng: np.random.Generator) -> str:
    roll = rng.random()
    if roll < 0.55:
        return f"£{value:.2f}"
    if roll < 0.80:
        return f"{value:.2f}"
    return f"{value:.2f} GBP"


def _messy_product_name(prod: ProductSpec, rng: np.random.Generator) -> str:
    if rng.random() < 0.30:
        return str(rng.choice(prod.messy_aliases))
    return prod.name


def generate_raw_datasets(
    output_dir: Path | str = DEFAULT_RAW_DIR,
    *,
    seed: int = DEFAULT_SEED,
    target_orders: int = TARGET_ORDERS,
    num_days: int = NUM_DAYS,
) -> dict[str, Path]:
    """Generate deterministic raw CSV exports in output_dir and return file paths."""
    rng = np.random.default_rng(seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    days = [START_DATE + timedelta(days=i) for i in range(num_days)]

    # 1. Restaurants & Products & Permissions reference exports
    restaurants_df = pd.DataFrame(
        [{"location_id": r.location_id, "name": r.name} for r in RESTAURANTS]
    )
    products_df = pd.DataFrame(
        [
            {
                "product_id": p.product_id,
                "name": p.name,
                "category": p.category,
                "selling_price": p.selling_price,
                "ingredient_cost": p.ingredient_cost,
            }
            for p in PRODUCTS
        ]
    )
    permissions_df = pd.DataFrame(PERMISSIONS_ROWS)

    # 2. EPOS Sales (~target_orders orders with weekend + seasonal demand curve)
    day_weights = np.array(
        [
            (1.45 if d.weekday() in (4, 5) else (1.20 if d.weekday() == 6 else 0.88))
            * (1.0 + 0.15 * np.sin(2 * np.pi * idx / num_days))
            for idx, d in enumerate(days)
        ]
    )
    day_weights = day_weights / day_weights.sum()
    orders_per_day = rng.multinomial(target_orders, day_weights)

    loc_ids = [r.location_id for r in RESTAURANTS]
    loc_weights = np.array([r.demand_weight for r in RESTAURANTS])
    loc_weights = loc_weights / loc_weights.sum()

    prod_weights = np.array([p.popularity for p in PRODUCTS])
    prod_weights = prod_weights / prod_weights.sum()

    epos_rows: list[dict[str, object]] = []
    order_seq = 1
    for d, n_orders in zip(days, orders_per_day):
        if n_orders == 0:
            continue
        chosen_locs = rng.choice(loc_ids, size=n_orders, p=loc_weights)
        chosen_hours = rng.choice(OPEN_HOURS, size=n_orders, p=HOUR_WEIGHTS)
        chosen_mins = rng.integers(0, 60, size=n_orders)
        items_counts = rng.choice([1, 2, 3, 4], size=n_orders, p=[0.28, 0.42, 0.22, 0.08])

        for loc, hr, mn, n_items in zip(chosen_locs, chosen_hours, chosen_mins, items_counts):
            order_id = f"ORD_{order_seq:06d}"
            order_seq += 1
            order_time = f"{int(hr):02d}:{int(mn):02d}:00"
            chosen_prods = rng.choice(len(PRODUCTS), size=int(n_items), replace=False, p=prod_weights)
            for p_idx in chosen_prods:
                prod = PRODUCTS[int(p_idx)]
                qty = int(rng.choice([1, 2, 3], p=[0.74, 0.21, 0.05]))
                price_str = (
                    ""
                    if rng.random() < 0.005
                    else _format_messy_currency(prod.selling_price, rng)
                )
                epos_rows.append(
                    {
                        "order_id": order_id,
                        "order_date": _format_messy_date(d, rng),
                        "order_time": order_time,
                        "location_id": str(loc),
                        "product_name": _messy_product_name(prod, rng),
                        "quantity": qty,
                        "selling_price": price_str,
                    }
                )

    epos_df = pd.DataFrame(epos_rows)
    # Inject ~1.2% duplicate rows
    dup_count = max(1, int(len(epos_df) * 0.012))
    dup_indices = rng.choice(len(epos_df), size=dup_count, replace=False)
    epos_df = pd.concat([epos_df, epos_df.iloc[dup_indices]], ignore_index=True)

    # 3. Xero-style Accounting Expenses (monthly rent + weekly/biweekly operational bills)
    expense_rows: list[dict[str, object]] = []
    exp_seq = 1
    for r in RESTAURANTS:
        scale = r.demand_weight / 0.34
        for idx, d in enumerate(days):
            # Rent on day 1 of each month
            if d.day == 1:
                amt = round(float(rng.uniform(4200, 5800) * scale), 2)
                expense_rows.append(
                    {
                        "expense_id": f"EXP_{exp_seq:05d}",
                        "expense_date": _format_messy_date(d, rng),
                        "location_id": r.location_id,
                        "category": "  Rent " if rng.random() < 0.2 else "Rent",
                        "amount": _format_messy_currency(amt, rng),
                    }
                )
                exp_seq += 1
            # Weekly supplier & utilities/marketing/maintenance bills
            if idx % 7 == 0:
                for cat, lo, hi in EXPENSE_CATEGORIES[1:]:
                    if cat == "Maintenance" and rng.random() < 0.45:
                        continue
                    amt = round(float(rng.uniform(lo, hi) * scale), 2)
                    expense_rows.append(
                        {
                            "expense_id": f"EXP_{exp_seq:05d}",
                            "expense_date": _format_messy_date(d, rng),
                            "location_id": r.location_id,
                            "category": cat.lower() if rng.random() < 0.25 else cat,
                            "amount": _format_messy_currency(amt, rng),
                        }
                    )
                    exp_seq += 1

    expenses_df = pd.DataFrame(expense_rows)
    exp_dups = rng.choice(len(expenses_df), size=max(1, int(len(expenses_df) * 0.02)), replace=False)
    expenses_df = pd.concat([expenses_df, expenses_df.iloc[exp_dups]], ignore_index=True)

    # 4. Inventory Stock & Waste (daily snapshots per location & product)
    inv_rows: list[dict[str, object]] = []
    for d in days:
        for r in RESTAURANTS:
            for prod in PRODUCTS:
                base_stock = int(rng.integers(25, 140))
                waste = int(rng.poisson(lam=1.8 if prod.category in ("Mains", "Starters") else 0.7))
                # Inject occasional missing/negative waste noise
                raw_waste: object = waste
                if rng.random() < 0.008:
                    raw_waste = ""
                elif rng.random() < 0.004:
                    raw_waste = -1
                inv_rows.append(
                    {
                        "inventory_date": _format_messy_date(d, rng),
                        "location_id": r.location_id,
                        "product_name": _messy_product_name(prod, rng),
                        "stock_level": base_stock,
                        "waste_quantity": raw_waste,
                    }
                )

    inventory_df = pd.DataFrame(inv_rows)
    inv_dups = rng.choice(len(inventory_df), size=max(1, int(len(inventory_df) * 0.01)), replace=False)
    inventory_df = pd.concat([inventory_df, inventory_df.iloc[inv_dups]], ignore_index=True)

    # 5. Staff Shifts (synthetic employee IDs, hours, labour cost)
    staff_rows: list[dict[str, object]] = []
    shift_seq = 1
    for r_idx, r in enumerate(RESTAURANTS):
        emp_ids = [f"EMP_{r_idx + 1}_{e:02d}" for e in range(1, 11)]
        for d in days:
            n_shifts = 6 if d.weekday() in (4, 5, 6) else 4
            chosen_emps = rng.choice(emp_ids, size=n_shifts, replace=False)
            for emp_id in chosen_emps:
                hours = float(rng.choice([4.0, 6.0, 8.0, 9.5], p=[0.15, 0.30, 0.40, 0.15]))
                hourly_rate = float(rng.uniform(12.5, 17.5))
                labour_cost = round(hours * hourly_rate, 2)
                staff_rows.append(
                    {
                        "shift_id": f"SHF_{shift_seq:06d}",
                        "employee_id": str(emp_id),
                        "shift_date": _format_messy_date(d, rng),
                        "location_id": r.location_id,
                        "hours": hours,
                        "labour_cost": _format_messy_currency(labour_cost, rng),
                    }
                )
                shift_seq += 1

    staff_df = pd.DataFrame(staff_rows)

    paths = {
        "restaurants": out / "restaurants.csv",
        "products": out / "products.csv",
        "permissions": out / "permissions.csv",
        "epos_sales": out / "epos_sales.csv",
        "xero_accounting": out / "xero_accounting.csv",
        "inventory_stock": out / "inventory_stock.csv",
        "staff_shifts": out / "staff_shifts.csv",
    }
    restaurants_df.to_csv(paths["restaurants"], index=False)
    products_df.to_csv(paths["products"], index=False)
    permissions_df.to_csv(paths["permissions"], index=False)
    epos_df.to_csv(paths["epos_sales"], index=False)
    expenses_df.to_csv(paths["xero_accounting"], index=False)
    inventory_df.to_csv(paths["inventory_stock"], index=False)
    staff_df.to_csv(paths["staff_shifts"], index=False)
    return paths


if __name__ == "__main__":
    written = generate_raw_datasets()
    for name, path in written.items():
        rows = sum(1 for _ in path.open("r", encoding="utf-8")) - 1
        print(f"Generated {name:16s} -> {path} ({rows:,} rows)")
