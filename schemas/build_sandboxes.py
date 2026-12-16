"""Deterministic SQLite sandbox generator for Phase 1 of sql-distill-3b.

Builds 15 training databases under ``schemas/train_dbs/`` and 5 holdout test
databases under ``schemas/test_dbs/`` with ``seed=42``, 4-6 normalized tables
per database, ``PRAGMA foreign_keys = ON``, 150-1,500 realistic rows per table,
and exports ``schemas/schema_manifest.json``.
"""

from __future__ import annotations

import datetime as dt
import json
import random
import sqlite3
from pathlib import Path
from typing import Any, Callable, Sequence

from faker import Faker

SEED = 42
MIN_TABLES = 4
MAX_TABLES = 6
MIN_ROWS = 150
MAX_ROWS = 1500

TRAIN_DB_IDS: tuple[str, ...] = (
    "ecommerce_retail",
    "saas_billing",
    "hospital_clinic",
    "logistics_fleet",
    "university_registrar",
    "fintech_ledger",
    "hr_payroll",
    "real_estate_crm",
    "supply_chain_warehouse",
    "media_streaming",
    "airline_operations",
    "energy_smart_grid",
    "insurance_claims",
    "restaurant_pos",
    "cybersec_soc",
)

TEST_DB_IDS: tuple[str, ...] = (
    "pharma_clinical_trials",
    "agritech_farm_ops",
    "edtech_learning_platform",
    "hotel_hospitality",
    "municipal_transit",
)


def _rand_date(
    rng: random.Random,
    start: dt.date = dt.date(2024, 1, 1),
    end: dt.date = dt.date(2025, 12, 31),
) -> str:
    delta = (end - start).days
    return (start + dt.timedelta(days=rng.randint(0, max(0, delta)))).isoformat()


def _rand_ts(
    rng: random.Random,
    start: dt.date = dt.date(2024, 1, 1),
    end: dt.date = dt.date(2025, 12, 31),
) -> str:
    d = _rand_date(rng, start, end)
    h = rng.randint(0, 23)
    m = rng.randint(0, 59)
    s = rng.randint(0, 59)
    return f"{d} {h:02d}:{m:02d}:{s:02d}"


def _add_days(date_str: str, days: int) -> str:
    d = dt.date.fromisoformat(date_str[:10]) + dt.timedelta(days=days)
    return d.isoformat()


def _parent_id(idx: int, parent_count: int, rng: random.Random) -> int:
    """Guarantee broad coverage across parent IDs before random sampling."""
    if idx < parent_count:
        return idx + 1
    return rng.randint(1, parent_count)


def _exec_many(
    conn: sqlite3.Connection,
    sql: str,
    rows: Sequence[tuple[Any, ...]],
) -> None:
    conn.executemany(sql, rows)


def _create_fk_indexes(conn: sqlite3.Connection) -> None:
    """Create indexes on foreign key columns so multi-table joins stay lightweight."""
    tables = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]
    for table in tables:
        fks = conn.execute(f"PRAGMA foreign_key_list({table})").fetchall()
        for fk in fks:
            from_col = fk[3]
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table}_{from_col} ON {table}({from_col})"
            )


def extract_clean_ddl(conn: sqlite3.Connection) -> str:
    """Extract formatted CREATE TABLE statements from sqlite_master."""
    rows = conn.execute(
        """
        SELECT sql
        FROM sqlite_master
        WHERE type = 'table'
          AND name NOT LIKE 'sqlite_%'
          AND sql IS NOT NULL
        ORDER BY rowid
        """
    ).fetchall()
    statements = [row[0].strip().rstrip(";") + ";" for row in rows]
    return "\n\n".join(statements)


def verify_database(conn: sqlite3.Connection, db_id: str) -> None:
    """Assert schema constraints, row bounds, and referential integrity."""
    fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    if fk_violations:
        raise AssertionError(f"{db_id}: foreign key violations detected: {fk_violations[:3]}")

    tables = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]
    if not (MIN_TABLES <= len(tables) <= MAX_TABLES):
        raise AssertionError(
            f"{db_id}: expected {MIN_TABLES}-{MAX_TABLES} tables, found {len(tables)}"
        )

    for table in tables:
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if not (MIN_ROWS <= count <= MAX_ROWS):
            raise AssertionError(
                f"{db_id}.{table}: row count {count} outside [{MIN_ROWS}, {MAX_ROWS}]"
            )


# ---------------------------------------------------------------------------
# 15 Training Database Builders
# ---------------------------------------------------------------------------


def _build_ecommerce_retail(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            loyalty_tier TEXT NOT NULL,
            city TEXT NOT NULL,
            country TEXT NOT NULL,
            signup_date TEXT NOT NULL
        );
        CREATE TABLE suppliers (
            supplier_id INTEGER PRIMARY KEY,
            company_name TEXT NOT NULL,
            contact_email TEXT NOT NULL,
            country TEXT NOT NULL,
            lead_time_days INTEGER NOT NULL,
            rating REAL NOT NULL
        );
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            supplier_id INTEGER NOT NULL,
            sku TEXT NOT NULL UNIQUE,
            product_name TEXT NOT NULL,
            category TEXT NOT NULL,
            unit_price REAL NOT NULL,
            stock_qty INTEGER NOT NULL,
            FOREIGN KEY (supplier_id) REFERENCES suppliers(supplier_id)
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            order_date TEXT NOT NULL,
            status TEXT NOT NULL,
            payment_method TEXT NOT NULL,
            shipping_fee REAL NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        );
        CREATE TABLE order_items (
            item_id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            unit_price REAL NOT NULL,
            discount_pct REAL NOT NULL,
            FOREIGN KEY (order_id) REFERENCES orders(order_id),
            FOREIGN KEY (product_id) REFERENCES products(product_id)
        );
        CREATE TABLE returns (
            return_id INTEGER PRIMARY KEY,
            item_id INTEGER NOT NULL,
            order_id INTEGER NOT NULL,
            return_date TEXT NOT NULL,
            reason TEXT NOT NULL,
            refund_amount REAL NOT NULL,
            approved INTEGER NOT NULL,
            FOREIGN KEY (item_id) REFERENCES order_items(item_id),
            FOREIGN KEY (order_id) REFERENCES orders(order_id)
        );
        """
    )

    tiers = ["bronze", "silver", "gold", "platinum"]
    countries = ["USA", "Canada", "UK", "Germany", "Australia"]
    customers = [
        (
            i + 1,
            fake.name(),
            f"cust{i+1}@shopmail.example",
            rng.choices(tiers, weights=[40, 30, 20, 10])[0],
            fake.city(),
            rng.choice(countries),
            _rand_date(rng, dt.date(2023, 1, 1), dt.date(2025, 6, 30)),
        )
        for i in range(210)
    ]
    _exec_many(conn, "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?)", customers)

    suppliers = [
        (
            i + 1,
            fake.company(),
            f"supply{i+1}@vendor.example",
            rng.choice(["USA", "China", "Germany", "Vietnam", "Mexico"]),
            rng.randint(2, 21),
            round(rng.uniform(3.2, 5.0), 2),
        )
        for i in range(160)
    ]
    _exec_many(conn, "INSERT INTO suppliers VALUES (?, ?, ?, ?, ?, ?)", suppliers)

    categories = ["Electronics", "Home", "Apparel", "Fitness", "Office", "Beauty"]
    adjectives = ["Pro", "Ultra", "Compact", "Eco", "Studio", "Classic", "Smart", "Air"]
    nouns = ["Headphones", "Lamp", "Jacket", "Bottle", "Keyboard", "Mixer", "Chair", "Watch"]
    product_prices: dict[int, float] = {}
    products = []
    for i in range(200):
        price = round(rng.uniform(12.0, 480.0), 2)
        product_prices[i + 1] = price
        products.append(
            (
                i + 1,
                _parent_id(i, len(suppliers), rng),
                f"SKU-{10000 + i}",
                f"{rng.choice(adjectives)} {rng.choice(nouns)} {i+1}",
                rng.choice(categories),
                price,
                rng.randint(0, 450),
            )
        )
    _exec_many(conn, "INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)", products)

    statuses = ["completed", "shipped", "processing", "cancelled", "returned"]
    pay_methods = ["card", "paypal", "apple_pay", "bank_transfer"]
    orders = []
    order_dates: dict[int, str] = {}
    for i in range(360):
        od = _rand_date(rng, dt.date(2024, 1, 1), dt.date(2025, 11, 30))
        order_dates[i + 1] = od
        orders.append(
            (
                i + 1,
                _parent_id(i, len(customers), rng),
                od,
                rng.choices(statuses, weights=[50, 20, 12, 10, 8])[0],
                rng.choice(pay_methods),
                round(rng.choice([0.0, 4.99, 9.99, 14.99]), 2),
            )
        )
    _exec_many(conn, "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", orders)

    order_items = []
    item_meta: list[tuple[int, int, float]] = []
    for i in range(460):
        oid = _parent_id(i, len(orders), rng)
        pid = rng.randint(1, len(products))
        qty = rng.randint(1, 5)
        uprice = product_prices[pid]
        disc = rng.choice([0.0, 5.0, 10.0, 15.0, 20.0])
        order_items.append((i + 1, oid, pid, qty, uprice, disc))
        item_meta.append((i + 1, oid, round(qty * uprice * (1.0 - disc / 100.0), 2)))
    _exec_many(conn, "INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?)", order_items)

    reasons = ["defective", "wrong_size", "damaged_in_transit", "changed_mind", "late_delivery"]
    chosen_items = rng.sample(item_meta, 175)
    returns = []
    for i, (item_id, oid, total_paid) in enumerate(chosen_items):
        rdate = _add_days(order_dates[oid], rng.randint(3, 25))
        approved = 1 if rng.random() < 0.82 else 0
        refund = total_paid if approved else 0.0
        returns.append((i + 1, item_id, oid, rdate, rng.choice(reasons), refund, approved))
    _exec_many(conn, "INSERT INTO returns VALUES (?, ?, ?, ?, ?, ?, ?)", returns)


def _build_saas_billing(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE accounts (
            account_id INTEGER PRIMARY KEY,
            company_name TEXT NOT NULL,
            industry TEXT NOT NULL,
            country TEXT NOT NULL,
            created_date TEXT NOT NULL,
            account_owner TEXT NOT NULL
        );
        CREATE TABLE users (
            user_id INTEGER PRIMARY KEY,
            account_id INTEGER NOT NULL,
            email TEXT NOT NULL UNIQUE,
            role TEXT NOT NULL,
            is_active INTEGER NOT NULL,
            last_login_date TEXT NOT NULL,
            FOREIGN KEY (account_id) REFERENCES accounts(account_id)
        );
        CREATE TABLE subscriptions (
            subscription_id INTEGER PRIMARY KEY,
            account_id INTEGER NOT NULL,
            plan_name TEXT NOT NULL,
            billing_cycle TEXT NOT NULL,
            monthly_price REAL NOT NULL,
            start_date TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (account_id) REFERENCES accounts(account_id)
        );
        CREATE TABLE invoices (
            invoice_id INTEGER PRIMARY KEY,
            subscription_id INTEGER NOT NULL,
            account_id INTEGER NOT NULL,
            issued_date TEXT NOT NULL,
            due_date TEXT NOT NULL,
            subtotal REAL NOT NULL,
            tax_amount REAL NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (subscription_id) REFERENCES subscriptions(subscription_id),
            FOREIGN KEY (account_id) REFERENCES accounts(account_id)
        );
        CREATE TABLE usage_events (
            event_id INTEGER PRIMARY KEY,
            account_id INTEGER NOT NULL,
            user_id INTEGER NOT NULL,
            feature_name TEXT NOT NULL,
            units_consumed INTEGER NOT NULL,
            event_timestamp TEXT NOT NULL,
            FOREIGN KEY (account_id) REFERENCES accounts(account_id),
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        );
        """
    )

    industries = ["Fintech", "Healthcare", "Retail", "Logistics", "Software", "Media"]
    countries = ["USA", "UK", "Germany", "Canada", "France", "Singapore"]
    accounts = [
        (
            i + 1,
            fake.company(),
            rng.choice(industries),
            rng.choice(countries),
            _rand_date(rng, dt.date(2023, 1, 1), dt.date(2025, 3, 1)),
            fake.name(),
        )
        for i in range(210)
    ]
    _exec_many(conn, "INSERT INTO accounts VALUES (?, ?, ?, ?, ?, ?)", accounts)

    roles = ["admin", "analyst", "developer", "viewer", "billing"]
    users = []
    user_acct: dict[int, int] = {}
    for i in range(280):
        aid = _parent_id(i, len(accounts), rng)
        user_acct[i + 1] = aid
        users.append(
            (
                i + 1,
                aid,
                f"user{i+1}@saasclient.example",
                rng.choice(roles),
                1 if rng.random() < 0.85 else 0,
                _rand_date(rng, dt.date(2024, 6, 1), dt.date(2025, 12, 31)),
            )
        )
    _exec_many(conn, "INSERT INTO users VALUES (?, ?, ?, ?, ?, ?)", users)

    plan_prices = {"starter": 49.0, "growth": 199.0, "pro": 499.0, "enterprise": 1499.0}
    sub_meta: dict[int, tuple[int, float, str]] = {}
    subscriptions = []
    for i in range(210):
        aid = _parent_id(i, len(accounts), rng)
        plan = rng.choices(list(plan_prices), weights=[30, 35, 25, 10])[0]
        cycle = rng.choice(["monthly", "annual"])
        price = plan_prices[plan] * (0.85 if cycle == "annual" else 1.0)
        sdate = _rand_date(rng, dt.date(2023, 6, 1), dt.date(2025, 8, 1))
        sub_meta[i + 1] = (aid, round(price, 2), sdate)
        subscriptions.append(
            (
                i + 1,
                aid,
                plan,
                cycle,
                round(price, 2),
                sdate,
                rng.choices(["active", "past_due", "canceled", "trialing"], weights=[70, 10, 12, 8])[0],
            )
        )
    _exec_many(conn, "INSERT INTO subscriptions VALUES (?, ?, ?, ?, ?, ?, ?)", subscriptions)

    invoices = []
    for i in range(380):
        sid = _parent_id(i, len(subscriptions), rng)
        aid, mprice, sdate = sub_meta[sid]
        issued = _add_days(sdate, rng.randint(0, 360))
        due = _add_days(issued, 30)
        sub = round(mprice * rng.choice([1, 1, 1, 12]), 2)
        tax = round(sub * rng.choice([0.0, 0.08, 0.1, 0.2]), 2)
        invoices.append(
            (
                i + 1,
                sid,
                aid,
                issued,
                due,
                sub,
                tax,
                rng.choices(["paid", "open", "overdue", "void"], weights=[72, 12, 11, 5])[0],
            )
        )
    _exec_many(conn, "INSERT INTO invoices VALUES (?, ?, ?, ?, ?, ?, ?, ?)", invoices)

    features = ["api_call", "export_csv", "sso_login", "webhook_dispatch", "sql_query", "ai_copilot"]
    events = []
    for i in range(450):
        uid = _parent_id(i, len(users), rng)
        events.append(
            (
                i + 1,
                user_acct[uid],
                uid,
                rng.choice(features),
                rng.randint(1, 500),
                _rand_ts(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 31)),
            )
        )
    _exec_many(conn, "INSERT INTO usage_events VALUES (?, ?, ?, ?, ?, ?)", events)


def _build_hospital_clinic(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE departments (
            department_id INTEGER PRIMARY KEY,
            dept_name TEXT NOT NULL,
            specialty TEXT NOT NULL,
            building TEXT NOT NULL,
            floor_num INTEGER NOT NULL,
            annual_budget REAL NOT NULL
        );
        CREATE TABLE physicians (
            physician_id INTEGER PRIMARY KEY,
            department_id INTEGER NOT NULL,
            full_name TEXT NOT NULL,
            specialty TEXT NOT NULL,
            license_no TEXT NOT NULL UNIQUE,
            hire_date TEXT NOT NULL,
            FOREIGN KEY (department_id) REFERENCES departments(department_id)
        );
        CREATE TABLE patients (
            patient_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            birth_date TEXT NOT NULL,
            gender TEXT NOT NULL,
            blood_type TEXT NOT NULL,
            insurance_provider TEXT NOT NULL,
            city TEXT NOT NULL
        );
        CREATE TABLE appointments (
            appointment_id INTEGER PRIMARY KEY,
            patient_id INTEGER NOT NULL,
            physician_id INTEGER NOT NULL,
            department_id INTEGER NOT NULL,
            visit_date TEXT NOT NULL,
            visit_type TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id),
            FOREIGN KEY (physician_id) REFERENCES physicians(physician_id),
            FOREIGN KEY (department_id) REFERENCES departments(department_id)
        );
        CREATE TABLE diagnoses (
            diagnosis_id INTEGER PRIMARY KEY,
            appointment_id INTEGER NOT NULL,
            icd10_code TEXT NOT NULL,
            condition_name TEXT NOT NULL,
            severity TEXT NOT NULL,
            diagnosed_at TEXT NOT NULL,
            FOREIGN KEY (appointment_id) REFERENCES appointments(appointment_id)
        );
        CREATE TABLE prescriptions (
            prescription_id INTEGER PRIMARY KEY,
            appointment_id INTEGER NOT NULL,
            patient_id INTEGER NOT NULL,
            medication_name TEXT NOT NULL,
            dosage_mg INTEGER NOT NULL,
            duration_days INTEGER NOT NULL,
            refills_allowed INTEGER NOT NULL,
            FOREIGN KEY (appointment_id) REFERENCES appointments(appointment_id),
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
        );
        """
    )

    specialties = ["Cardiology", "Neurology", "Oncology", "Orthopedics", "Pediatrics", "Primary Care"]
    buildings = ["North Wing", "South Pavilion", "Heart Center", "Outpatient Tower"]
    departments = []
    dept_spec: dict[int, str] = {}
    for i in range(160):
        sp = specialties[i % len(specialties)]
        dept_spec[i + 1] = sp
        departments.append(
            (
                i + 1,
                f"{sp} Unit {i + 101}",
                sp,
                rng.choice(buildings),
                rng.randint(1, 8),
                round(rng.uniform(450000.0, 4200000.0), 2),
            )
        )
    _exec_many(conn, "INSERT INTO departments VALUES (?, ?, ?, ?, ?, ?)", departments)

    physicians = []
    phys_dept: dict[int, int] = {}
    for i in range(220):
        did = _parent_id(i, len(departments), rng)
        phys_dept[i + 1] = did
        physicians.append(
            (
                i + 1,
                did,
                f"Dr. {fake.name()}",
                dept_spec[did],
                f"MD-{20000 + i}",
                _rand_date(rng, dt.date(2012, 1, 1), dt.date(2024, 12, 1)),
            )
        )
    _exec_many(conn, "INSERT INTO physicians VALUES (?, ?, ?, ?, ?, ?)", physicians)

    insurers = ["BlueCross", "Aetna", "UnitedHealth", "Cigna", "Medicare", "Self-Pay"]
    bloods = ["O+", "A+", "B+", "AB+", "O-", "A-", "B-", "AB-"]
    patients = [
        (
            i + 1,
            fake.name(),
            _rand_date(rng, dt.date(1945, 1, 1), dt.date(2015, 12, 31)),
            rng.choice(["F", "M", "Non-binary"]),
            rng.choice(bloods),
            rng.choice(insurers),
            fake.city(),
        )
        for i in range(240)
    ]
    _exec_many(conn, "INSERT INTO patients VALUES (?, ?, ?, ?, ?, ?, ?)", patients)

    appointments = []
    appt_meta: dict[int, tuple[int, str]] = {}
    for i in range(380):
        pid = _parent_id(i, len(patients), rng)
        phid = _parent_id(i, len(physicians), rng)
        vdate = _rand_date(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 31))
        appt_meta[i + 1] = (pid, vdate)
        appointments.append(
            (
                i + 1,
                pid,
                phid,
                phys_dept[phid],
                vdate,
                rng.choice(["in_person", "telehealth", "follow_up", "urgent"]),
                rng.choices(["completed", "scheduled", "no_show", "cancelled"], weights=[70, 15, 8, 7])[0],
            )
        )
    _exec_many(conn, "INSERT INTO appointments VALUES (?, ?, ?, ?, ?, ?, ?)", appointments)

    conds = [
        ("I10", "Essential Hypertension"),
        ("E11.9", "Type 2 Diabetes"),
        ("J45.9", "Mild Asthma"),
        ("M54.5", "Low Back Pain"),
        ("G43.9", "Migraine"),
        ("K21.9", "Acid Reflux"),
    ]
    diagnoses = []
    for i in range(310):
        aid = _parent_id(i, len(appointments), rng)
        code, name = rng.choice(conds)
        diagnoses.append(
            (
                i + 1,
                aid,
                code,
                name,
                rng.choices(["mild", "moderate", "severe"], weights=[45, 38, 17])[0],
                appt_meta[aid][1],
            )
        )
    _exec_many(conn, "INSERT INTO diagnoses VALUES (?, ?, ?, ?, ?, ?)", diagnoses)

    meds = ["Lisinopril", "Metformin", "Atorvastatin", "Albuterol", "Omeprazole", "Amoxicillin"]
    prescriptions = []
    for i in range(320):
        aid = _parent_id(i, len(appointments), rng)
        pid, _ = appt_meta[aid]
        prescriptions.append(
            (
                i + 1,
                aid,
                pid,
                rng.choice(meds),
                rng.choice([10, 20, 40, 100, 250, 500]),
                rng.choice([7, 14, 30, 60, 90]),
                rng.randint(0, 5),
            )
        )
    _exec_many(conn, "INSERT INTO prescriptions VALUES (?, ?, ?, ?, ?, ?, ?)", prescriptions)


def _build_logistics_fleet(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE hubs (
            hub_id INTEGER PRIMARY KEY,
            hub_code TEXT NOT NULL UNIQUE,
            city TEXT NOT NULL,
            region TEXT NOT NULL,
            capacity_tons INTEGER NOT NULL,
            manager_name TEXT NOT NULL
        );
        CREATE TABLE drivers (
            driver_id INTEGER PRIMARY KEY,
            home_hub_id INTEGER NOT NULL,
            full_name TEXT NOT NULL,
            license_class TEXT NOT NULL,
            hire_date TEXT NOT NULL,
            safety_score REAL NOT NULL,
            FOREIGN KEY (home_hub_id) REFERENCES hubs(hub_id)
        );
        CREATE TABLE vehicles (
            vehicle_id INTEGER PRIMARY KEY,
            home_hub_id INTEGER NOT NULL,
            vin TEXT NOT NULL UNIQUE,
            vehicle_type TEXT NOT NULL,
            capacity_kg INTEGER NOT NULL,
            model_year INTEGER NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (home_hub_id) REFERENCES hubs(hub_id)
        );
        CREATE TABLE shipments (
            shipment_id INTEGER PRIMARY KEY,
            origin_hub_id INTEGER NOT NULL,
            dest_hub_id INTEGER NOT NULL,
            client_name TEXT NOT NULL,
            weight_kg REAL NOT NULL,
            priority TEXT NOT NULL,
            created_date TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (origin_hub_id) REFERENCES hubs(hub_id),
            FOREIGN KEY (dest_hub_id) REFERENCES hubs(hub_id)
        );
        CREATE TABLE route_legs (
            leg_id INTEGER PRIMARY KEY,
            shipment_id INTEGER NOT NULL,
            vehicle_id INTEGER NOT NULL,
            driver_id INTEGER NOT NULL,
            departure_ts TEXT NOT NULL,
            arrival_ts TEXT NOT NULL,
            distance_km REAL NOT NULL,
            fuel_liters REAL NOT NULL,
            FOREIGN KEY (shipment_id) REFERENCES shipments(shipment_id),
            FOREIGN KEY (vehicle_id) REFERENCES vehicles(vehicle_id),
            FOREIGN KEY (driver_id) REFERENCES drivers(driver_id)
        );
        """
    )

    regions = ["Northeast", "Midwest", "South", "West", "Central"]
    hubs = [
        (
            i + 1,
            f"HUB-{i+100}",
            fake.city(),
            regions[i % len(regions)],
            rng.randint(250, 2500),
            fake.name(),
        )
        for i in range(160)
    ]
    _exec_many(conn, "INSERT INTO hubs VALUES (?, ?, ?, ?, ?, ?)", hubs)

    drivers = [
        (
            i + 1,
            _parent_id(i, len(hubs), rng),
            fake.name(),
            rng.choice(["Class A", "Class B", "Hazmat"]),
            _rand_date(rng, dt.date(2016, 1, 1), dt.date(2024, 10, 1)),
            round(rng.uniform(72.0, 99.8), 1),
        )
        for i in range(230)
    ]
    _exec_many(conn, "INSERT INTO drivers VALUES (?, ?, ?, ?, ?, ?)", drivers)

    vehicles = [
        (
            i + 1,
            _parent_id(i, len(hubs), rng),
            f"1FTFW1E{i:010d}",
            rng.choice(["semi_truck", "box_truck", "sprinter_van", "refrigerated"]),
            rng.choice([3500, 8000, 18000, 24000]),
            rng.randint(2018, 2025),
            rng.choices(["active", "maintenance", "standby"], weights=[80, 12, 8])[0],
        )
        for i in range(210)
    ]
    _exec_many(conn, "INSERT INTO vehicles VALUES (?, ?, ?, ?, ?, ?, ?)", vehicles)

    shipments = []
    ship_dates: dict[int, str] = {}
    for i in range(360):
        o = _parent_id(i, len(hubs), rng)
        d = (o % len(hubs)) + 1
        cd = _rand_date(rng, dt.date(2024, 1, 1), dt.date(2025, 11, 30))
        ship_dates[i + 1] = cd
        shipments.append(
            (
                i + 1,
                o,
                d,
                fake.company(),
                round(rng.uniform(45.0, 14500.0), 1),
                rng.choices(["standard", "express", "overnight"], weights=[55, 30, 15])[0],
                cd,
                rng.choices(["delivered", "in_transit", "delayed", "pending"], weights=[68, 18, 8, 6])[0],
            )
        )
    _exec_many(conn, "INSERT INTO shipments VALUES (?, ?, ?, ?, ?, ?, ?, ?)", shipments)

    legs = []
    for i in range(440):
        sid = _parent_id(i, len(shipments), rng)
        dep_day = _add_days(ship_dates[sid], rng.randint(0, 3))
        dep_h = rng.randint(4, 16)
        dur_h = rng.randint(2, 10)
        dist = round(dur_h * rng.uniform(55.0, 85.0), 1)
        legs.append(
            (
                i + 1,
                sid,
                _parent_id(i, len(vehicles), rng),
                _parent_id(i, len(drivers), rng),
                f"{dep_day} {dep_h:02d}:00:00",
                f"{dep_day} {min(23, dep_h + dur_h):02d}:30:00",
                dist,
                round(dist * rng.uniform(0.24, 0.38), 1),
            )
        )
    _exec_many(conn, "INSERT INTO route_legs VALUES (?, ?, ?, ?, ?, ?, ?, ?)", legs)


def _build_university_registrar(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE programs (
            program_id INTEGER PRIMARY KEY,
            program_code TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            faculty TEXT NOT NULL,
            degree_level TEXT NOT NULL,
            required_credits INTEGER NOT NULL
        );
        CREATE TABLE instructors (
            instructor_id INTEGER PRIMARY KEY,
            program_id INTEGER NOT NULL,
            full_name TEXT NOT NULL,
            rank TEXT NOT NULL,
            hire_date TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            FOREIGN KEY (program_id) REFERENCES programs(program_id)
        );
        CREATE TABLE students (
            student_id INTEGER PRIMARY KEY,
            program_id INTEGER NOT NULL,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            enrollment_year INTEGER NOT NULL,
            standing TEXT NOT NULL,
            gpa REAL NOT NULL,
            FOREIGN KEY (program_id) REFERENCES programs(program_id)
        );
        CREATE TABLE courses (
            course_id INTEGER PRIMARY KEY,
            program_id INTEGER NOT NULL,
            instructor_id INTEGER NOT NULL,
            course_code TEXT NOT NULL UNIQUE,
            course_title TEXT NOT NULL,
            credits INTEGER NOT NULL,
            semester TEXT NOT NULL,
            FOREIGN KEY (program_id) REFERENCES programs(program_id),
            FOREIGN KEY (instructor_id) REFERENCES instructors(instructor_id)
        );
        CREATE TABLE enrollments (
            enrollment_id INTEGER PRIMARY KEY,
            student_id INTEGER NOT NULL,
            course_id INTEGER NOT NULL,
            term TEXT NOT NULL,
            enrolled_date TEXT NOT NULL,
            grade_points REAL,
            status TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students(student_id),
            FOREIGN KEY (course_id) REFERENCES courses(course_id)
        );
        """
    )

    faculties = ["Engineering", "Arts & Sciences", "Business", "Medicine", "Law"]
    levels = ["BSc", "BA", "MSc", "MBA", "PhD"]
    programs = [
        (
            i + 1,
            f"PRG-{i+100}",
            f"{rng.choice(['Applied', 'Computational', 'Quantitative', 'Global'])} {fake.job().split()[0]} Track {i+1}",
            faculties[i % len(faculties)],
            rng.choice(levels),
            rng.choice([36, 48, 120, 128]),
        )
        for i in range(160)
    ]
    _exec_many(conn, "INSERT INTO programs VALUES (?, ?, ?, ?, ?, ?)", programs)

    instructors = [
        (
            i + 1,
            _parent_id(i, len(programs), rng),
            fake.name(),
            rng.choice(["Assistant Professor", "Associate Professor", "Professor", "Lecturer"]),
            _rand_date(rng, dt.date(2005, 8, 1), dt.date(2024, 8, 15)),
            f"prof{i+1}@uni.example",
        )
        for i in range(210)
    ]
    _exec_many(conn, "INSERT INTO instructors VALUES (?, ?, ?, ?, ?, ?)", instructors)

    students = [
        (
            i + 1,
            _parent_id(i, len(programs), rng),
            fake.name(),
            f"stu{i+1}@uni.example",
            rng.randint(2020, 2025),
            rng.choices(["good_standing", "honors", "probation"], weights=[68, 22, 10])[0],
            round(rng.uniform(2.0, 4.0), 2),
        )
        for i in range(260)
    ]
    _exec_many(conn, "INSERT INTO students VALUES (?, ?, ?, ?, ?, ?, ?)", students)

    courses = [
        (
            i + 1,
            _parent_id(i, len(programs), rng),
            _parent_id(i, len(instructors), rng),
            f"CS{100 + i}",
            f"Seminar on {fake.bs().title()}",
            rng.choice([3, 3, 4]),
            rng.choice(["Fall", "Spring", "Summer"]),
        )
        for i in range(190)
    ]
    _exec_many(conn, "INSERT INTO courses VALUES (?, ?, ?, ?, ?, ?, ?)", courses)

    terms = ["2024-Spring", "2024-Fall", "2025-Spring", "2025-Fall"]
    enrollments = []
    for i in range(440):
        st = rng.choices(["completed", "enrolled", "dropped"], weights=[68, 24, 8])[0]
        gp = round(rng.choice([2.0, 2.5, 3.0, 3.3, 3.7, 4.0]), 2) if st == "completed" else None
        enrollments.append(
            (
                i + 1,
                _parent_id(i, len(students), rng),
                _parent_id(i, len(courses), rng),
                rng.choice(terms),
                _rand_date(rng, dt.date(2024, 1, 10), dt.date(2025, 9, 15)),
                gp,
                st,
            )
        )
    _exec_many(conn, "INSERT INTO enrollments VALUES (?, ?, ?, ?, ?, ?, ?)", enrollments)


def _build_fintech_ledger(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            kyc_status TEXT NOT NULL,
            risk_tier TEXT NOT NULL,
            country TEXT NOT NULL,
            onboarded_date TEXT NOT NULL
        );
        CREATE TABLE accounts (
            account_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            account_number TEXT NOT NULL UNIQUE,
            account_type TEXT NOT NULL,
            currency TEXT NOT NULL,
            opened_date TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        );
        CREATE TABLE merchants (
            merchant_id INTEGER PRIMARY KEY,
            merchant_name TEXT NOT NULL,
            mcc_category TEXT NOT NULL,
            country TEXT NOT NULL,
            is_verified INTEGER NOT NULL
        );
        CREATE TABLE transactions (
            tx_id INTEGER PRIMARY KEY,
            account_id INTEGER NOT NULL,
            merchant_id INTEGER NOT NULL,
            tx_type TEXT NOT NULL,
            amount REAL NOT NULL,
            currency TEXT NOT NULL,
            tx_timestamp TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (account_id) REFERENCES accounts(account_id),
            FOREIGN KEY (merchant_id) REFERENCES merchants(merchant_id)
        );
        CREATE TABLE fraud_alerts (
            alert_id INTEGER PRIMARY KEY,
            tx_id INTEGER NOT NULL,
            account_id INTEGER NOT NULL,
            rule_triggered TEXT NOT NULL,
            risk_score REAL NOT NULL,
            created_at TEXT NOT NULL,
            resolution TEXT NOT NULL,
            FOREIGN KEY (tx_id) REFERENCES transactions(tx_id),
            FOREIGN KEY (account_id) REFERENCES accounts(account_id)
        );
        """
    )

    customers = [
        (
            i + 1,
            fake.name(),
            f"fin{i+1}@ledger.example",
            rng.choices(["verified", "pending", "enhanced_dd"], weights=[80, 12, 8])[0],
            rng.choices(["low", "medium", "high"], weights=[68, 24, 8])[0],
            rng.choice(["USA", "UK", "Canada", "Germany", "Singapore"]),
            _rand_date(rng, dt.date(2022, 1, 1), dt.date(2025, 4, 1)),
        )
        for i in range(240)
    ]
    _exec_many(conn, "INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?)", customers)

    accounts = []
    acct_curr: dict[int, str] = {}
    for i in range(340):
        curr = rng.choices(["USD", "EUR", "GBP", "CAD"], weights=[65, 15, 12, 8])[0]
        acct_curr[i + 1] = curr
        accounts.append(
            (
                i + 1,
                _parent_id(i, len(customers), rng),
                f"ACCT-{800000 + i}",
                rng.choice(["checking", "savings", "treasury", "card"]),
                curr,
                _rand_date(rng, dt.date(2023, 1, 1), dt.date(2025, 6, 1)),
                rng.choices(["active", "frozen", "closed"], weights=[88, 7, 5])[0],
            )
        )
    _exec_many(conn, "INSERT INTO accounts VALUES (?, ?, ?, ?, ?, ?, ?)", accounts)

    merchants = [
        (
            i + 1,
            fake.company(),
            rng.choice(["Groceries", "Airlines", "SaaS", "Crypto", "Utilities", "Travel"]),
            rng.choice(["USA", "UK", "Ireland", "Singapore", "Germany"]),
            1 if rng.random() < 0.85 else 0,
        )
        for i in range(180)
    ]
    _exec_many(conn, "INSERT INTO merchants VALUES (?, ?, ?, ?, ?)", merchants)

    transactions = []
    tx_meta: list[tuple[int, int, str]] = []
    for i in range(460):
        aid = _parent_id(i, len(accounts), rng)
        ts = _rand_ts(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 31))
        tx_meta.append((i + 1, aid, ts))
        transactions.append(
            (
                i + 1,
                aid,
                _parent_id(i, len(merchants), rng),
                rng.choice(["debit", "credit", "wire", "ach"]),
                round(rng.uniform(4.5, 9500.0), 2),
                acct_curr[aid],
                ts,
                rng.choices(["settled", "pending", "declined", "reversed"], weights=[78, 10, 8, 4])[0],
            )
        )
    _exec_many(conn, "INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?)", transactions)

    rules = ["velocity_spike", "geo_mismatch", "high_value_wire", "new_merchant_burst"]
    resolutions = ["false_positive", "confirmed_fraud", "under_review", "escalated"]
    alerts = []
    for i, (tid, aid, ts) in enumerate(rng.sample(tx_meta, 185)):
        alerts.append(
            (
                i + 1,
                tid,
                aid,
                rng.choice(rules),
                round(rng.uniform(0.55, 0.99), 3),
                ts,
                rng.choices(resolutions, weights=[50, 20, 20, 10])[0],
            )
        )
    _exec_many(conn, "INSERT INTO fraud_alerts VALUES (?, ?, ?, ?, ?, ?, ?)", alerts)


def _build_hr_payroll(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE offices (
            office_id INTEGER PRIMARY KEY,
            office_code TEXT NOT NULL UNIQUE,
            city TEXT NOT NULL,
            country TEXT NOT NULL,
            region TEXT NOT NULL,
            headcount_cap INTEGER NOT NULL
        );
        CREATE TABLE departments (
            dept_id INTEGER PRIMARY KEY,
            office_id INTEGER NOT NULL,
            dept_name TEXT NOT NULL,
            cost_center TEXT NOT NULL,
            annual_budget REAL NOT NULL,
            FOREIGN KEY (office_id) REFERENCES offices(office_id)
        );
        CREATE TABLE employees (
            employee_id INTEGER PRIMARY KEY,
            dept_id INTEGER NOT NULL,
            full_name TEXT NOT NULL,
            job_title TEXT NOT NULL,
            employment_type TEXT NOT NULL,
            hire_date TEXT NOT NULL,
            base_salary REAL NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (dept_id) REFERENCES departments(dept_id)
        );
        CREATE TABLE payroll_runs (
            payroll_id INTEGER PRIMARY KEY,
            employee_id INTEGER NOT NULL,
            pay_period_start TEXT NOT NULL,
            pay_period_end TEXT NOT NULL,
            gross_pay REAL NOT NULL,
            tax_withheld REAL NOT NULL,
            bonus_pay REAL NOT NULL,
            net_pay REAL NOT NULL,
            FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
        );
        CREATE TABLE leave_requests (
            leave_id INTEGER PRIMARY KEY,
            employee_id INTEGER NOT NULL,
            leave_type TEXT NOT NULL,
            start_date TEXT NOT NULL,
            days_requested INTEGER NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (employee_id) REFERENCES employees(employee_id)
        );
        """
    )

    offices = [
        (
            i + 1,
            f"OFC-{100 + i}",
            fake.city(),
            rng.choice(["USA", "UK", "Canada", "Germany", "India"]),
            rng.choice(["AMER", "EMEA", "APAC"]),
            rng.randint(50, 600),
        )
        for i in range(160)
    ]
    _exec_many(conn, "INSERT INTO offices VALUES (?, ?, ?, ?, ?, ?)", offices)

    dept_names = ["Engineering", "Sales", "Finance", "People Ops", "Legal", "Support"]
    departments = [
        (
            i + 1,
            _parent_id(i, len(offices), rng),
            f"{dept_names[i % len(dept_names)]} Team {i + 1}",
            f"CC-{3000 + i}",
            round(rng.uniform(250000.0, 3500000.0), 2),
        )
        for i in range(175)
    ]
    _exec_many(conn, "INSERT INTO departments VALUES (?, ?, ?, ?, ?)", departments)

    titles = ["Software Engineer", "Account Executive", "Data Analyst", "HR Partner", "Staff Manager"]
    employees = []
    emp_sal: dict[int, float] = {}
    for i in range(360):
        sal = round(rng.uniform(52000.0, 210000.0), 2)
        emp_sal[i + 1] = sal
        employees.append(
            (
                i + 1,
                _parent_id(i, len(departments), rng),
                fake.name(),
                rng.choice(titles),
                rng.choices(["full_time", "contractor", "part_time"], weights=[80, 12, 8])[0],
                _rand_date(rng, dt.date(2018, 1, 1), dt.date(2025, 5, 1)),
                sal,
                rng.choices(["active", "on_leave", "terminated"], weights=[86, 6, 8])[0],
            )
        )
    _exec_many(conn, "INSERT INTO employees VALUES (?, ?, ?, ?, ?, ?, ?, ?)", employees)

    payroll_runs = []
    for i in range(440):
        eid = _parent_id(i, len(employees), rng)
        start = _rand_date(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 1))
        end = _add_days(start, 14)
        gross = round(emp_sal[eid] / 24.0, 2)
        bonus = round(rng.choice([0.0, 0.0, 0.0, 500.0, 1500.0]), 2)
        tax = round((gross + bonus) * rng.uniform(0.18, 0.30), 2)
        net = round(gross + bonus - tax, 2)
        payroll_runs.append((i + 1, eid, start, end, gross, tax, bonus, net))
    _exec_many(conn, "INSERT INTO payroll_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)", payroll_runs)

    leaves = [
        (
            i + 1,
            _parent_id(i, len(employees), rng),
            rng.choice(["pto", "sick", "parental", "bereavement"]),
            _rand_date(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 20)),
            rng.randint(1, 14),
            rng.choices(["approved", "pending", "denied"], weights=[78, 14, 8])[0],
        )
        for i in range(260)
    ]
    _exec_many(conn, "INSERT INTO leave_requests VALUES (?, ?, ?, ?, ?, ?)", leaves)


def _build_real_estate_crm(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE agents (
            agent_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            license_no TEXT NOT NULL UNIQUE,
            region TEXT NOT NULL,
            commission_rate REAL NOT NULL,
            joined_date TEXT NOT NULL
        );
        CREATE TABLE clients (
            client_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            client_type TEXT NOT NULL,
            budget_max REAL NOT NULL,
            preferred_city TEXT NOT NULL
        );
        CREATE TABLE properties (
            property_id INTEGER PRIMARY KEY,
            listing_agent_id INTEGER NOT NULL,
            address TEXT NOT NULL,
            city TEXT NOT NULL,
            property_type TEXT NOT NULL,
            bedrooms INTEGER NOT NULL,
            sqft INTEGER NOT NULL,
            list_price REAL NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (listing_agent_id) REFERENCES agents(agent_id)
        );
        CREATE TABLE showings (
            showing_id INTEGER PRIMARY KEY,
            property_id INTEGER NOT NULL,
            client_id INTEGER NOT NULL,
            agent_id INTEGER NOT NULL,
            showing_date TEXT NOT NULL,
            feedback_score INTEGER NOT NULL,
            outcome TEXT NOT NULL,
            FOREIGN KEY (property_id) REFERENCES properties(property_id),
            FOREIGN KEY (client_id) REFERENCES clients(client_id),
            FOREIGN KEY (agent_id) REFERENCES agents(agent_id)
        );
        CREATE TABLE closings (
            closing_id INTEGER PRIMARY KEY,
            property_id INTEGER NOT NULL,
            buyer_client_id INTEGER NOT NULL,
            agent_id INTEGER NOT NULL,
            closing_date TEXT NOT NULL,
            sale_price REAL NOT NULL,
            commission_earned REAL NOT NULL,
            FOREIGN KEY (property_id) REFERENCES properties(property_id),
            FOREIGN KEY (buyer_client_id) REFERENCES clients(client_id),
            FOREIGN KEY (agent_id) REFERENCES agents(agent_id)
        );
        """
    )

    regions = ["Metro North", "Coastal", "Suburban East", "Downtown"]
    agents = []
    agent_rate: dict[int, float] = {}
    for i in range(170):
        rate = round(rng.uniform(0.02, 0.035), 3)
        agent_rate[i + 1] = rate
        agents.append(
            (
                i + 1,
                fake.name(),
                f"RE-{50000 + i}",
                rng.choice(regions),
                rate,
                _rand_date(rng, dt.date(2017, 1, 1), dt.date(2024, 12, 1)),
            )
        )
    _exec_many(conn, "INSERT INTO agents VALUES (?, ?, ?, ?, ?, ?)", agents)

    clients = [
        (
            i + 1,
            fake.name(),
            f"client{i+1}@homes.example",
            rng.choice(["buyer", "investor", "relocation"]),
            round(rng.uniform(280000.0, 2200000.0), 2),
            fake.city(),
        )
        for i in range(320)
    ]
    _exec_many(conn, "INSERT INTO clients VALUES (?, ?, ?, ?, ?, ?)", clients)

    properties = []
    prop_meta: dict[int, tuple[int, float]] = {}
    for i in range(300):
        aid = _parent_id(i, len(agents), rng)
        lp = round(rng.uniform(220000.0, 1950000.0), 2)
        prop_meta[i + 1] = (aid, lp)
        properties.append(
            (
                i + 1,
                aid,
                fake.street_address(),
                fake.city(),
                rng.choice(["single_family", "condo", "townhouse", "multi_family"]),
                rng.randint(1, 6),
                rng.randint(750, 4800),
                lp,
                rng.choices(["active", "pending", "sold", "withdrawn"], weights=[35, 15, 42, 8])[0],
            )
        )
    _exec_many(conn, "INSERT INTO properties VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", properties)

    showings = [
        (
            i + 1,
            _parent_id(i, len(properties), rng),
            _parent_id(i, len(clients), rng),
            _parent_id(i, len(agents), rng),
            _rand_date(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 15)),
            rng.randint(1, 5),
            rng.choices(["interested", "offer_submitted", "passed", "follow_up"], weights=[35, 22, 28, 15])[0],
        )
        for i in range(380)
    ]
    _exec_many(conn, "INSERT INTO showings VALUES (?, ?, ?, ?, ?, ?, ?)", showings)

    closings = []
    for i in range(180):
        pid = _parent_id(i, len(properties), rng)
        aid, lp = prop_meta[pid]
        sale = round(lp * rng.uniform(0.94, 1.06), 2)
        comm = round(sale * agent_rate[aid], 2)
        closings.append(
            (
                i + 1,
                pid,
                _parent_id(i, len(clients), rng),
                aid,
                _rand_date(rng, dt.date(2024, 2, 1), dt.date(2025, 12, 31)),
                sale,
                comm,
            )
        )
    _exec_many(conn, "INSERT INTO closings VALUES (?, ?, ?, ?, ?, ?, ?)", closings)


def _build_supply_chain_warehouse(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE warehouses (
            warehouse_id INTEGER PRIMARY KEY,
            wh_code TEXT NOT NULL UNIQUE,
            city TEXT NOT NULL,
            region TEXT NOT NULL,
            capacity_pallets INTEGER NOT NULL,
            climate_controlled INTEGER NOT NULL
        );
        CREATE TABLE vendors (
            vendor_id INTEGER PRIMARY KEY,
            vendor_name TEXT NOT NULL,
            country TEXT NOT NULL,
            reliability_score REAL NOT NULL,
            payment_terms_days INTEGER NOT NULL
        );
        CREATE TABLE skus (
            sku_id INTEGER PRIMARY KEY,
            vendor_id INTEGER NOT NULL,
            sku_code TEXT NOT NULL UNIQUE,
            item_name TEXT NOT NULL,
            category TEXT NOT NULL,
            unit_cost REAL NOT NULL,
            reorder_point INTEGER NOT NULL,
            FOREIGN KEY (vendor_id) REFERENCES vendors(vendor_id)
        );
        CREATE TABLE inventory_levels (
            inv_id INTEGER PRIMARY KEY,
            warehouse_id INTEGER NOT NULL,
            sku_id INTEGER NOT NULL,
            qty_on_hand INTEGER NOT NULL,
            qty_reserved INTEGER NOT NULL,
            last_counted_date TEXT NOT NULL,
            FOREIGN KEY (warehouse_id) REFERENCES warehouses(warehouse_id),
            FOREIGN KEY (sku_id) REFERENCES skus(sku_id)
        );
        CREATE TABLE purchase_orders (
            po_id INTEGER PRIMARY KEY,
            warehouse_id INTEGER NOT NULL,
            vendor_id INTEGER NOT NULL,
            sku_id INTEGER NOT NULL,
            order_qty INTEGER NOT NULL,
            unit_cost REAL NOT NULL,
            order_date TEXT NOT NULL,
            received_date TEXT,
            status TEXT NOT NULL,
            FOREIGN KEY (warehouse_id) REFERENCES warehouses(warehouse_id),
            FOREIGN KEY (vendor_id) REFERENCES vendors(vendor_id),
            FOREIGN KEY (sku_id) REFERENCES skus(sku_id)
        );
        """
    )

    warehouses = [
        (
            i + 1,
            f"WH-{i+100}",
            fake.city(),
            rng.choice(["East", "Central", "West", "Europe", "APAC"]),
            rng.randint(1000, 12000),
            1 if rng.random() < 0.35 else 0,
        )
        for i in range(160)
    ]
    _exec_many(conn, "INSERT INTO warehouses VALUES (?, ?, ?, ?, ?, ?)", warehouses)

    vendors = [
        (
            i + 1,
            fake.company(),
            rng.choice(["USA", "Germany", "Japan", "Taiwan", "Mexico"]),
            round(rng.uniform(0.75, 0.99), 3),
            rng.choice([15, 30, 45, 60]),
        )
        for i in range(170)
    ]
    _exec_many(conn, "INSERT INTO vendors VALUES (?, ?, ?, ?, ?)", vendors)

    sku_meta: dict[int, tuple[int, float]] = {}
    skus = []
    for i in range(280):
        vid = _parent_id(i, len(vendors), rng)
        uc = round(rng.uniform(4.0, 240.0), 2)
        sku_meta[i + 1] = (vid, uc)
        skus.append(
            (
                i + 1,
                vid,
                f"SC-SKU-{1000+i}",
                f"{rng.choice(['Industrial', 'Heavy', 'Precision', 'Bulk'])} Part {i+1}",
                rng.choice(["Fasteners", "Packaging", "Sensors", "Motors", "Valves"]),
                uc,
                rng.randint(25, 250),
            )
        )
    _exec_many(conn, "INSERT INTO skus VALUES (?, ?, ?, ?, ?, ?, ?)", skus)

    inv = []
    for i in range(380):
        on_hand = rng.randint(10, 1200)
        reserved = rng.randint(0, min(on_hand, 250))
        inv.append(
            (
                i + 1,
                _parent_id(i, len(warehouses), rng),
                _parent_id(i, len(skus), rng),
                on_hand,
                reserved,
                _rand_date(rng, dt.date(2024, 6, 1), dt.date(2025, 12, 31)),
            )
        )
    _exec_many(conn, "INSERT INTO inventory_levels VALUES (?, ?, ?, ?, ?, ?)", inv)

    pos = []
    for i in range(340):
        sid = _parent_id(i, len(skus), rng)
        vid, uc = sku_meta[sid]
        od = _rand_date(rng, dt.date(2024, 1, 1), dt.date(2025, 11, 15))
        st = rng.choices(["received", "in_transit", "ordered", "cancelled"], weights=[65, 15, 12, 8])[0]
        rec = _add_days(od, rng.randint(4, 28)) if st == "received" else None
        pos.append(
            (
                i + 1,
                _parent_id(i, len(warehouses), rng),
                vid,
                sid,
                rng.randint(50, 1000),
                uc,
                od,
                rec,
                st,
            )
        )
    _exec_many(conn, "INSERT INTO purchase_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", pos)


def _build_media_streaming(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE subscribers (
            subscriber_id INTEGER PRIMARY KEY,
            username TEXT NOT NULL UNIQUE,
            country TEXT NOT NULL,
            plan_tier TEXT NOT NULL,
            signup_date TEXT NOT NULL,
            is_active INTEGER NOT NULL
        );
        CREATE TABLE creators (
            creator_id INTEGER PRIMARY KEY,
            studio_name TEXT NOT NULL,
            country TEXT NOT NULL,
            verified INTEGER NOT NULL,
            joined_date TEXT NOT NULL
        );
        CREATE TABLE titles (
            title_id INTEGER PRIMARY KEY,
            creator_id INTEGER NOT NULL,
            title_name TEXT NOT NULL,
            genre TEXT NOT NULL,
            release_year INTEGER NOT NULL,
            duration_mins INTEGER NOT NULL,
            age_rating TEXT NOT NULL,
            FOREIGN KEY (creator_id) REFERENCES creators(creator_id)
        );
        CREATE TABLE watch_sessions (
            session_id INTEGER PRIMARY KEY,
            subscriber_id INTEGER NOT NULL,
            title_id INTEGER NOT NULL,
            started_at TEXT NOT NULL,
            minutes_watched INTEGER NOT NULL,
            device_type TEXT NOT NULL,
            completed INTEGER NOT NULL,
            FOREIGN KEY (subscriber_id) REFERENCES subscribers(subscriber_id),
            FOREIGN KEY (title_id) REFERENCES titles(title_id)
        );
        CREATE TABLE ratings (
            rating_id INTEGER PRIMARY KEY,
            subscriber_id INTEGER NOT NULL,
            title_id INTEGER NOT NULL,
            stars INTEGER NOT NULL,
            rated_date TEXT NOT NULL,
            review_helpful_votes INTEGER NOT NULL,
            FOREIGN KEY (subscriber_id) REFERENCES subscribers(subscriber_id),
            FOREIGN KEY (title_id) REFERENCES titles(title_id)
        );
        """
    )

    subscribers = [
        (
            i + 1,
            f"viewer_{i+1}",
            rng.choice(["USA", "UK", "Brazil", "Japan", "Canada", "Germany"]),
            rng.choices(["ad_supported", "standard", "premium_4k"], weights=[35, 40, 25])[0],
            _rand_date(rng, dt.date(2022, 1, 1), dt.date(2025, 8, 1)),
            1 if rng.random() < 0.88 else 0,
        )
        for i in range(320)
    ]
    _exec_many(conn, "INSERT INTO subscribers VALUES (?, ?, ?, ?, ?, ?)", subscribers)

    creators = [
        (
            i + 1,
            f"{fake.last_name()} Productions {i+1}",
            rng.choice(["USA", "UK", "South Korea", "France", "Japan"]),
            1 if rng.random() < 0.78 else 0,
            _rand_date(rng, dt.date(2020, 1, 1), dt.date(2024, 12, 1)),
        )
        for i in range(165)
    ]
    _exec_many(conn, "INSERT INTO creators VALUES (?, ?, ?, ?, ?)", creators)

    genres = ["Drama", "Sci-Fi", "Documentary", "Comedy", "Thriller", "Animation"]
    title_dur: dict[int, int] = {}
    titles = []
    for i in range(200):
        dur = rng.randint(25, 165)
        title_dur[i + 1] = dur
        titles.append(
            (
                i + 1,
                _parent_id(i, len(creators), rng),
                f"{fake.catch_phrase().title()}",
                rng.choice(genres),
                rng.randint(2016, 2025),
                dur,
                rng.choice(["G", "PG", "PG-13", "R", "TV-MA"]),
            )
        )
    _exec_many(conn, "INSERT INTO titles VALUES (?, ?, ?, ?, ?, ?, ?)", titles)

    sessions = []
    for i in range(460):
        tid = _parent_id(i, len(titles), rng)
        dur = title_dur[tid]
        comp = 1 if rng.random() < 0.62 else 0
        watched = dur if comp else rng.randint(3, max(4, dur - 1))
        sessions.append(
            (
                i + 1,
                _parent_id(i, len(subscribers), rng),
                tid,
                _rand_ts(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 31)),
                watched,
                rng.choice(["smart_tv", "mobile", "web", "tablet", "console"]),
                comp,
            )
        )
    _exec_many(conn, "INSERT INTO watch_sessions VALUES (?, ?, ?, ?, ?, ?, ?)", sessions)

    ratings = [
        (
            i + 1,
            _parent_id(i, len(subscribers), rng),
            _parent_id(i, len(titles), rng),
            rng.choices([1, 2, 3, 4, 5], weights=[6, 10, 22, 34, 28])[0],
            _rand_date(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 31)),
            rng.randint(0, 120),
        )
        for i in range(280)
    ]
    _exec_many(conn, "INSERT INTO ratings VALUES (?, ?, ?, ?, ?, ?)", ratings)


def _build_airline_operations(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE airports (
            airport_id INTEGER PRIMARY KEY,
            iata_code TEXT NOT NULL UNIQUE,
            airport_name TEXT NOT NULL,
            city TEXT NOT NULL,
            country TEXT NOT NULL,
            elevation_ft INTEGER NOT NULL
        );
        CREATE TABLE aircraft (
            aircraft_id INTEGER PRIMARY KEY,
            tail_number TEXT NOT NULL UNIQUE,
            model TEXT NOT NULL,
            seat_capacity INTEGER NOT NULL,
            manufacture_year INTEGER NOT NULL,
            maintenance_status TEXT NOT NULL
        );
        CREATE TABLE crew_members (
            crew_id INTEGER PRIMARY KEY,
            base_airport_id INTEGER NOT NULL,
            full_name TEXT NOT NULL,
            role TEXT NOT NULL,
            seniority_years INTEGER NOT NULL,
            certified INTEGER NOT NULL,
            FOREIGN KEY (base_airport_id) REFERENCES airports(airport_id)
        );
        CREATE TABLE flights (
            flight_id INTEGER PRIMARY KEY,
            flight_number TEXT NOT NULL,
            aircraft_id INTEGER NOT NULL,
            origin_airport_id INTEGER NOT NULL,
            dest_airport_id INTEGER NOT NULL,
            scheduled_dep TEXT NOT NULL,
            delay_minutes INTEGER NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (aircraft_id) REFERENCES aircraft(aircraft_id),
            FOREIGN KEY (origin_airport_id) REFERENCES airports(airport_id),
            FOREIGN KEY (dest_airport_id) REFERENCES airports(airport_id)
        );
        CREATE TABLE flight_crew_assignments (
            assignment_id INTEGER PRIMARY KEY,
            flight_id INTEGER NOT NULL,
            crew_id INTEGER NOT NULL,
            duty_role TEXT NOT NULL,
            duty_hours REAL NOT NULL,
            FOREIGN KEY (flight_id) REFERENCES flights(flight_id),
            FOREIGN KEY (crew_id) REFERENCES crew_members(crew_id)
        );
        """
    )

    airports = []
    for i in range(160):
        c1 = chr(65 + (i // 26) % 26)
        c2 = chr(65 + (i % 26))
        c3 = chr(65 + ((i * 7 + 3) % 26))
        city = fake.city()
        airports.append(
            (
                i + 1,
                f"{c1}{c2}{c3}",
                f"{city} International Airport",
                city,
                rng.choice(["USA", "Canada", "UK", "Germany", "Spain", "Japan"]),
                rng.randint(15, 5400),
            )
        )
    _exec_many(conn, "INSERT INTO airports VALUES (?, ?, ?, ?, ?, ?)", airports)

    models = [("A320neo", 180), ("B737-MAX8", 178), ("B787-9", 290), ("A350-900", 315), ("E175", 76)]
    aircraft = []
    for i in range(180):
        mdl, seats = rng.choice(models)
        aircraft.append(
            (
                i + 1,
                f"N{1000 + i}AG",
                mdl,
                seats,
                rng.randint(2012, 2025),
                rng.choices(["airworthy", "scheduled_check", "grounded"], weights=[85, 11, 4])[0],
            )
        )
    _exec_many(conn, "INSERT INTO aircraft VALUES (?, ?, ?, ?, ?, ?)", aircraft)

    crew = [
        (
            i + 1,
            _parent_id(i, len(airports), rng),
            fake.name(),
            rng.choice(["captain", "first_officer", "purser", "flight_attendant"]),
            rng.randint(1, 28),
            1 if rng.random() < 0.96 else 0,
        )
        for i in range(280)
    ]
    _exec_many(conn, "INSERT INTO crew_members VALUES (?, ?, ?, ?, ?, ?)", crew)

    flights = []
    for i in range(380):
        orig = _parent_id(i, len(airports), rng)
        dest = (orig % len(airports)) + 1
        st = rng.choices(["arrived", "delayed", "cancelled", "scheduled"], weights=[66, 18, 6, 10])[0]
        delay = 0 if st in ("scheduled", "cancelled") else rng.choices([0, 10, 25, 55, 120], weights=[50, 20, 15, 10, 5])[0]
        flights.append(
            (
                i + 1,
                f"AG{100 + (i % 899)}",
                _parent_id(i, len(aircraft), rng),
                orig,
                dest,
                _rand_ts(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 31)),
                delay,
                st,
            )
        )
    _exec_many(conn, "INSERT INTO flights VALUES (?, ?, ?, ?, ?, ?, ?, ?)", flights)

    assignments = [
        (
            i + 1,
            _parent_id(i, len(flights), rng),
            _parent_id(i, len(crew), rng),
            rng.choice(["PIC", "SIC", "Lead Cabin", "Cabin"]),
            round(rng.uniform(2.5, 11.5), 1),
        )
        for i in range(440)
    ]
    _exec_many(conn, "INSERT INTO flight_crew_assignments VALUES (?, ?, ?, ?, ?)", assignments)


def _build_energy_smart_grid(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE substations (
            substation_id INTEGER PRIMARY KEY,
            station_code TEXT NOT NULL UNIQUE,
            region TEXT NOT NULL,
            voltage_kv INTEGER NOT NULL,
            capacity_mw REAL NOT NULL,
            commissioned_year INTEGER NOT NULL
        );
        CREATE TABLE smart_meters (
            meter_id INTEGER PRIMARY KEY,
            substation_id INTEGER NOT NULL,
            customer_type TEXT NOT NULL,
            city TEXT NOT NULL,
            install_date TEXT NOT NULL,
            firmware_version TEXT NOT NULL,
            FOREIGN KEY (substation_id) REFERENCES substations(substation_id)
        );
        CREATE TABLE generators (
            generator_id INTEGER PRIMARY KEY,
            substation_id INTEGER NOT NULL,
            energy_source TEXT NOT NULL,
            rated_mw REAL NOT NULL,
            operational_status TEXT NOT NULL,
            FOREIGN KEY (substation_id) REFERENCES substations(substation_id)
        );
        CREATE TABLE meter_readings (
            reading_id INTEGER PRIMARY KEY,
            meter_id INTEGER NOT NULL,
            reading_ts TEXT NOT NULL,
            kwh_consumed REAL NOT NULL,
            peak_kw REAL NOT NULL,
            tariff_tier TEXT NOT NULL,
            FOREIGN KEY (meter_id) REFERENCES smart_meters(meter_id)
        );
        CREATE TABLE outage_events (
            outage_id INTEGER PRIMARY KEY,
            substation_id INTEGER NOT NULL,
            started_ts TEXT NOT NULL,
            restored_ts TEXT NOT NULL,
            cause TEXT NOT NULL,
            customers_affected INTEGER NOT NULL,
            FOREIGN KEY (substation_id) REFERENCES substations(substation_id)
        );
        """
    )

    substations = [
        (
            i + 1,
            f"SUB-{1000 + i}",
            rng.choice(["NorthGrid", "SouthGrid", "Coastal", "Highland", "Metro"]),
            rng.choice([69, 138, 230, 345]),
            round(rng.uniform(40.0, 450.0), 1),
            rng.randint(1995, 2024),
        )
        for i in range(160)
    ]
    _exec_many(conn, "INSERT INTO substations VALUES (?, ?, ?, ?, ?, ?)", substations)

    meters = [
        (
            i + 1,
            _parent_id(i, len(substations), rng),
            rng.choices(["residential", "commercial", "industrial"], weights=[60, 28, 12])[0],
            fake.city(),
            _rand_date(rng, dt.date(2020, 1, 1), dt.date(2025, 3, 1)),
            rng.choice(["v3.1.0", "v3.2.4", "v4.0.1"]),
        )
        for i in range(340)
    ]
    _exec_many(conn, "INSERT INTO smart_meters VALUES (?, ?, ?, ?, ?, ?)", meters)

    generators = [
        (
            i + 1,
            _parent_id(i, len(substations), rng),
            rng.choice(["solar", "wind", "natural_gas", "hydro", "battery_storage"]),
            round(rng.uniform(5.0, 180.0), 1),
            rng.choices(["online", "maintenance", "standby"], weights=[78, 10, 12])[0],
        )
        for i in range(175)
    ]
    _exec_many(conn, "INSERT INTO generators VALUES (?, ?, ?, ?, ?)", generators)

    readings = [
        (
            i + 1,
            _parent_id(i, len(meters), rng),
            _rand_ts(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 31)),
            round(rng.uniform(1.2, 145.0), 2),
            round(rng.uniform(0.5, 42.0), 2),
            rng.choice(["off_peak", "mid_peak", "on_peak"]),
        )
        for i in range(460)
    ]
    _exec_many(conn, "INSERT INTO meter_readings VALUES (?, ?, ?, ?, ?, ?)", readings)

    outages = []
    for i in range(210):
        d = _rand_date(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 30))
        sh = rng.randint(0, 19)
        dur = rng.randint(1, 4)
        outages.append(
            (
                i + 1,
                _parent_id(i, len(substations), rng),
                f"{d} {sh:02d}:15:00",
                f"{d} {sh + dur:02d}:45:00",
                rng.choice(["storm", "equipment_fault", "overload", "vegetation", "scheduled"]),
                rng.randint(15, 4800),
            )
        )
    _exec_many(conn, "INSERT INTO outage_events VALUES (?, ?, ?, ?, ?, ?)", outages)


def _build_insurance_claims(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE policyholders (
            holder_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            birth_date TEXT NOT NULL,
            state TEXT NOT NULL,
            credit_band TEXT NOT NULL,
            joined_date TEXT NOT NULL
        );
        CREATE TABLE agents (
            agent_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            agency_name TEXT NOT NULL,
            state TEXT NOT NULL,
            license_status TEXT NOT NULL
        );
        CREATE TABLE policies (
            policy_id INTEGER PRIMARY KEY,
            holder_id INTEGER NOT NULL,
            agent_id INTEGER NOT NULL,
            policy_type TEXT NOT NULL,
            annual_premium REAL NOT NULL,
            deductible REAL NOT NULL,
            effective_date TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (holder_id) REFERENCES policyholders(holder_id),
            FOREIGN KEY (agent_id) REFERENCES agents(agent_id)
        );
        CREATE TABLE claims (
            claim_id INTEGER PRIMARY KEY,
            policy_id INTEGER NOT NULL,
            incident_date TEXT NOT NULL,
            filed_date TEXT NOT NULL,
            claim_type TEXT NOT NULL,
            claimed_amount REAL NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (policy_id) REFERENCES policies(policy_id)
        );
        CREATE TABLE payouts (
            payout_id INTEGER PRIMARY KEY,
            claim_id INTEGER NOT NULL,
            approved_amount REAL NOT NULL,
            payout_date TEXT NOT NULL,
            payment_method TEXT NOT NULL,
            FOREIGN KEY (claim_id) REFERENCES claims(claim_id)
        );
        """
    )

    states = ["CA", "TX", "NY", "FL", "IL", "WA", "MA"]
    holders = [
        (
            i + 1,
            fake.name(),
            _rand_date(rng, dt.date(1952, 1, 1), dt.date(2002, 12, 31)),
            rng.choice(states),
            rng.choice(["excellent", "good", "fair"]),
            _rand_date(rng, dt.date(2020, 1, 1), dt.date(2025, 3, 1)),
        )
        for i in range(310)
    ]
    _exec_many(conn, "INSERT INTO policyholders VALUES (?, ?, ?, ?, ?, ?)", holders)

    agents = [
        (
            i + 1,
            fake.name(),
            f"{fake.last_name()} Insurance Group",
            rng.choice(states),
            rng.choices(["active", "probation", "inactive"], weights=[88, 7, 5])[0],
        )
        for i in range(160)
    ]
    _exec_many(conn, "INSERT INTO agents VALUES (?, ?, ?, ?, ?)", agents)

    policies = []
    pol_dates: dict[int, str] = {}
    for i in range(420):
        ed = _rand_date(rng, dt.date(2023, 1, 1), dt.date(2025, 6, 1))
        pol_dates[i + 1] = ed
        policies.append(
            (
                i + 1,
                _parent_id(i, len(holders), rng),
                _parent_id(i, len(agents), rng),
                rng.choice(["auto", "home", "life", "commercial"]),
                round(rng.uniform(650.0, 4800.0), 2),
                rng.choice([250.0, 500.0, 1000.0, 2500.0]),
                ed,
                rng.choices(["active", "expired", "cancelled"], weights=[78, 14, 8])[0],
            )
        )
    _exec_many(conn, "INSERT INTO policies VALUES (?, ?, ?, ?, ?, ?, ?, ?)", policies)

    claims = []
    approved_claims: list[tuple[int, float, str]] = []
    for i in range(380):
        pid = _parent_id(i, len(policies), rng)
        inc = _add_days(pol_dates[pid], rng.randint(5, 220))
        filed = _add_days(inc, rng.randint(1, 14))
        amt = round(rng.uniform(350.0, 38000.0), 2)
        st = rng.choices(["approved", "under_review", "denied", "partially_approved"], weights=[45, 20, 18, 17])[0]
        claims.append(
            (
                i + 1,
                pid,
                inc,
                filed,
                rng.choice(["collision", "water_damage", "theft", "liability", "storm"]),
                amt,
                st,
            )
        )
        if st in ("approved", "partially_approved"):
            approved_claims.append((i + 1, amt, filed))
    _exec_many(conn, "INSERT INTO claims VALUES (?, ?, ?, ?, ?, ?, ?)", claims)

    payouts = []
    for i, (cid, amt, filed) in enumerate(approved_claims[:260]):
        payouts.append(
            (
                i + 1,
                cid,
                round(amt * rng.uniform(0.75, 1.0), 2),
                _add_days(filed, rng.randint(5, 30)),
                rng.choice(["ach", "check", "wire"]),
            )
        )
    _exec_many(conn, "INSERT INTO payouts VALUES (?, ?, ?, ?, ?)", payouts)


def _build_restaurant_pos(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE locations (
            location_id INTEGER PRIMARY KEY,
            store_code TEXT NOT NULL UNIQUE,
            city TEXT NOT NULL,
            region TEXT NOT NULL,
            seating_capacity INTEGER NOT NULL,
            opened_date TEXT NOT NULL
        );
        CREATE TABLE menu_items (
            menu_item_id INTEGER PRIMARY KEY,
            item_name TEXT NOT NULL,
            category TEXT NOT NULL,
            unit_price REAL NOT NULL,
            cost_price REAL NOT NULL,
            is_vegan INTEGER NOT NULL
        );
        CREATE TABLE staff (
            staff_id INTEGER PRIMARY KEY,
            location_id INTEGER NOT NULL,
            full_name TEXT NOT NULL,
            role TEXT NOT NULL,
            hourly_wage REAL NOT NULL,
            hire_date TEXT NOT NULL,
            FOREIGN KEY (location_id) REFERENCES locations(location_id)
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            location_id INTEGER NOT NULL,
            server_staff_id INTEGER NOT NULL,
            order_ts TEXT NOT NULL,
            order_channel TEXT NOT NULL,
            tip_amount REAL NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (location_id) REFERENCES locations(location_id),
            FOREIGN KEY (server_staff_id) REFERENCES staff(staff_id)
        );
        CREATE TABLE order_lines (
            line_id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL,
            menu_item_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            line_total REAL NOT NULL,
            FOREIGN KEY (order_id) REFERENCES orders(order_id),
            FOREIGN KEY (menu_item_id) REFERENCES menu_items(menu_item_id)
        );
        """
    )

    locations = [
        (
            i + 1,
            f"POS-{100 + i}",
            fake.city(),
            rng.choice(["Northeast", "Southeast", "Midwest", "West"]),
            rng.randint(24, 180),
            _rand_date(rng, dt.date(2016, 1, 1), dt.date(2024, 9, 1)),
        )
        for i in range(160)
    ]
    _exec_many(conn, "INSERT INTO locations VALUES (?, ?, ?, ?, ?, ?)", locations)

    cats = ["Appetizer", "Entree", "Dessert", "Beverage", "Side"]
    foods = ["Burger", "Bowl", "Tacos", "Pasta", "Salad", "Latte", "Tart", "Soup"]
    menu_prices: dict[int, float] = {}
    menu = []
    for i in range(180):
        up = round(rng.uniform(4.5, 36.0), 2)
        menu_prices[i + 1] = up
        menu.append(
            (
                i + 1,
                f"{rng.choice(['Crispy', 'Roasted', 'Herb', 'Spicy', 'Classic'])} {rng.choice(foods)} #{i+1}",
                rng.choice(cats),
                up,
                round(up * rng.uniform(0.25, 0.45), 2),
                1 if rng.random() < 0.28 else 0,
            )
        )
    _exec_many(conn, "INSERT INTO menu_items VALUES (?, ?, ?, ?, ?, ?)", menu)

    staff = []
    staff_loc: dict[int, int] = {}
    for i in range(280):
        lid = _parent_id(i, len(locations), rng)
        staff_loc[i + 1] = lid
        staff.append(
            (
                i + 1,
                lid,
                fake.name(),
                rng.choice(["server", "bartender", "chef", "manager", "host"]),
                round(rng.uniform(15.0, 38.0), 2),
                _rand_date(rng, dt.date(2019, 1, 1), dt.date(2025, 5, 1)),
            )
        )
    _exec_many(conn, "INSERT INTO staff VALUES (?, ?, ?, ?, ?, ?)", staff)

    orders = []
    for i in range(380):
        sid = _parent_id(i, len(staff), rng)
        orders.append(
            (
                i + 1,
                staff_loc[sid],
                sid,
                _rand_ts(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 31)),
                rng.choices(["dine_in", "takeout", "delivery"], weights=[55, 25, 20])[0],
                round(rng.uniform(0.0, 22.0), 2),
                rng.choices(["paid", "voided", "refunded"], weights=[92, 4, 4])[0],
            )
        )
    _exec_many(conn, "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", orders)

    lines = []
    for i in range(460):
        mid = _parent_id(i, len(menu), rng)
        qty = rng.randint(1, 4)
        lines.append(
            (
                i + 1,
                _parent_id(i, len(orders), rng),
                mid,
                qty,
                round(qty * menu_prices[mid], 2),
            )
        )
    _exec_many(conn, "INSERT INTO order_lines VALUES (?, ?, ?, ?, ?)", lines)


def _build_cybersec_soc(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE assets (
            asset_id INTEGER PRIMARY KEY,
            hostname TEXT NOT NULL UNIQUE,
            ip_address TEXT NOT NULL,
            asset_type TEXT NOT NULL,
            environment TEXT NOT NULL,
            criticality TEXT NOT NULL,
            owner_team TEXT NOT NULL
        );
        CREATE TABLE analysts (
            analyst_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            tier_level TEXT NOT NULL,
            shift TEXT NOT NULL,
            hired_date TEXT NOT NULL
        );
        CREATE TABLE threat_rules (
            rule_id INTEGER PRIMARY KEY,
            rule_name TEXT NOT NULL,
            mitre_tactic TEXT NOT NULL,
            severity TEXT NOT NULL,
            enabled INTEGER NOT NULL
        );
        CREATE TABLE security_alerts (
            alert_id INTEGER PRIMARY KEY,
            asset_id INTEGER NOT NULL,
            rule_id INTEGER NOT NULL,
            detected_ts TEXT NOT NULL,
            src_ip TEXT NOT NULL,
            severity_score INTEGER NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (asset_id) REFERENCES assets(asset_id),
            FOREIGN KEY (rule_id) REFERENCES threat_rules(rule_id)
        );
        CREATE TABLE incident_tickets (
            ticket_id INTEGER PRIMARY KEY,
            alert_id INTEGER NOT NULL,
            analyst_id INTEGER NOT NULL,
            opened_ts TEXT NOT NULL,
            resolved_ts TEXT,
            disposition TEXT NOT NULL,
            mttr_minutes INTEGER,
            FOREIGN KEY (alert_id) REFERENCES security_alerts(alert_id),
            FOREIGN KEY (analyst_id) REFERENCES analysts(analyst_id)
        );
        """
    )

    assets = [
        (
            i + 1,
            f"srv-{i+100}.{rng.choice(['prod', 'stg', 'corp'])}.internal",
            f"10.{(i // 250) + 1}.{i % 250}.{(i * 7) % 250 + 1}",
            rng.choice(["web_server", "database", "k8s_node", "workstation", "bastion"]),
            rng.choices(["production", "staging", "corporate"], weights=[55, 20, 25])[0],
            rng.choices(["critical", "high", "medium", "low"], weights=[20, 30, 35, 15])[0],
            rng.choice(["platform", "payments", "identity", "core_infra", "data"]),
        )
        for i in range(250)
    ]
    _exec_many(conn, "INSERT INTO assets VALUES (?, ?, ?, ?, ?, ?, ?)", assets)

    analysts = [
        (
            i + 1,
            fake.name(),
            rng.choices(["L1", "L2", "L3"], weights=[50, 35, 15])[0],
            rng.choice(["day", "swing", "night"]),
            _rand_date(rng, dt.date(2019, 1, 1), dt.date(2025, 4, 1)),
        )
        for i in range(160)
    ]
    _exec_many(conn, "INSERT INTO analysts VALUES (?, ?, ?, ?, ?)", analysts)

    tactics = ["Initial Access", "Execution", "Persistence", "Credential Access", "Exfiltration"]
    rules = [
        (
            i + 1,
            f"SOC-Rule-{i+100}: {rng.choice(['BruteForce', 'Anomaly', 'ShellExec', 'TokenTheft'])} {i+1}",
            rng.choice(tactics),
            rng.choices(["low", "medium", "high", "critical"], weights=[20, 35, 30, 15])[0],
            1 if rng.random() < 0.9 else 0,
        )
        for i in range(175)
    ]
    _exec_many(conn, "INSERT INTO threat_rules VALUES (?, ?, ?, ?, ?)", rules)

    alerts = []
    alert_ts: dict[int, str] = {}
    for i in range(420):
        ts = _rand_ts(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 30))
        alert_ts[i + 1] = ts
        alerts.append(
            (
                i + 1,
                _parent_id(i, len(assets), rng),
                _parent_id(i, len(rules), rng),
                ts,
                f"198.51.{(i % 250)}.{(i * 13) % 250 + 1}",
                rng.randint(15, 100),
                rng.choices(["closed", "investigating", "escalated", "open"], weights=[60, 18, 12, 10])[0],
            )
        )
    _exec_many(conn, "INSERT INTO security_alerts VALUES (?, ?, ?, ?, ?, ?, ?)", alerts)

    tickets = []
    for i in range(300):
        aid = _parent_id(i, len(alerts), rng)
        ots = alert_ts[aid]
        resolved = rng.random() < 0.78
        mttr = rng.randint(12, 480) if resolved else None
        rts = _add_days(ots, 1) + " 12:00:00" if resolved else None
        disp = rng.choice(["benign_positive", "true_positive", "false_positive"]) if resolved else "pending"
        tickets.append(
            (
                i + 1,
                aid,
                _parent_id(i, len(analysts), rng),
                ots,
                rts,
                disp,
                mttr,
            )
        )
    _exec_many(conn, "INSERT INTO incident_tickets VALUES (?, ?, ?, ?, ?, ?, ?)", tickets)


# ---------------------------------------------------------------------------
# 5 Holdout Test Database Builders
# ---------------------------------------------------------------------------


def _build_pharma_clinical_trials(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE trial_sites (
            site_id INTEGER PRIMARY KEY,
            site_code TEXT NOT NULL UNIQUE,
            institution_name TEXT NOT NULL,
            country TEXT NOT NULL,
            principal_investigator TEXT NOT NULL,
            activated_date TEXT NOT NULL
        );
        CREATE TABLE trials (
            trial_id INTEGER PRIMARY KEY,
            protocol_code TEXT NOT NULL UNIQUE,
            compound_name TEXT NOT NULL,
            therapeutic_area TEXT NOT NULL,
            phase TEXT NOT NULL,
            start_date TEXT NOT NULL,
            status TEXT NOT NULL
        );
        CREATE TABLE participants (
            participant_id INTEGER PRIMARY KEY,
            site_id INTEGER NOT NULL,
            trial_id INTEGER NOT NULL,
            age INTEGER NOT NULL,
            sex TEXT NOT NULL,
            arm_group TEXT NOT NULL,
            enrolled_date TEXT NOT NULL,
            dropout_flag INTEGER NOT NULL,
            FOREIGN KEY (site_id) REFERENCES trial_sites(site_id),
            FOREIGN KEY (trial_id) REFERENCES trials(trial_id)
        );
        CREATE TABLE lab_visits (
            visit_id INTEGER PRIMARY KEY,
            participant_id INTEGER NOT NULL,
            visit_week INTEGER NOT NULL,
            visit_date TEXT NOT NULL,
            biomarker_score REAL NOT NULL,
            systolic_bp INTEGER NOT NULL,
            adherence_pct REAL NOT NULL,
            FOREIGN KEY (participant_id) REFERENCES participants(participant_id)
        );
        CREATE TABLE adverse_events (
            ae_id INTEGER PRIMARY KEY,
            participant_id INTEGER NOT NULL,
            reported_date TEXT NOT NULL,
            event_term TEXT NOT NULL,
            severity_grade INTEGER NOT NULL,
            serious_flag INTEGER NOT NULL,
            resolved INTEGER NOT NULL,
            FOREIGN KEY (participant_id) REFERENCES participants(participant_id)
        );
        """
    )

    sites = [
        (
            i + 1,
            f"SITE-{100 + i}",
            f"{fake.city()} Medical Research Center",
            rng.choice(["USA", "Germany", "UK", "Japan", "Canada", "France"]),
            f"Dr. {fake.name()}",
            _rand_date(rng, dt.date(2023, 1, 1), dt.date(2024, 6, 1)),
        )
        for i in range(160)
    ]
    _exec_many(conn, "INSERT INTO trial_sites VALUES (?, ?, ?, ?, ?, ?)", sites)

    areas = ["Oncology", "Cardiology", "Immunology", "Neurology", "Metabolic"]
    phases = ["Phase I", "Phase II", "Phase III", "Phase IV"]
    trials = []
    trial_starts: dict[int, str] = {}
    for i in range(170):
        sd = _rand_date(rng, dt.date(2023, 6, 1), dt.date(2024, 9, 1))
        trial_starts[i + 1] = sd
        trials.append(
            (
                i + 1,
                f"PROTO-{2024}-{100 + i}",
                f"CMP-{rng.choice(['AX', 'BX', 'NV', 'ZL'])}-{100 + i}",
                rng.choice(areas),
                rng.choices(phases, weights=[18, 34, 38, 10])[0],
                sd,
                rng.choices(["recruiting", "active", "completed", "suspended"], weights=[25, 45, 22, 8])[0],
            )
        )
    _exec_many(conn, "INSERT INTO trials VALUES (?, ?, ?, ?, ?, ?, ?)", trials)

    participants = []
    part_enrolled: dict[int, str] = {}
    for i in range(240):
        tid = _parent_id(i, len(trials), rng)
        ed = _add_days(trial_starts[tid], rng.randint(5, 90))
        part_enrolled[i + 1] = ed
        participants.append(
            (
                i + 1,
                _parent_id(i, len(sites), rng),
                tid,
                rng.randint(21, 78),
                rng.choice(["F", "M"]),
                rng.choices(["treatment_low", "treatment_high", "placebo"], weights=[34, 34, 32])[0],
                ed,
                1 if rng.random() < 0.14 else 0,
            )
        )
    _exec_many(conn, "INSERT INTO participants VALUES (?, ?, ?, ?, ?, ?, ?, ?)", participants)

    visits = []
    weeks = [1, 4, 8, 12, 24]
    for i in range(420):
        pid = _parent_id(i, len(participants), rng)
        wk = weeks[i % len(weeks)]
        visits.append(
            (
                i + 1,
                pid,
                wk,
                _add_days(part_enrolled[pid], wk * 7),
                round(rng.uniform(12.0, 98.0), 2),
                rng.randint(102, 158),
                round(rng.uniform(62.0, 100.0), 1),
            )
        )
    _exec_many(conn, "INSERT INTO lab_visits VALUES (?, ?, ?, ?, ?, ?, ?)", visits)

    terms = ["Headache", "Nausea", "Fatigue", "Rash", "Hypertension", "Dizziness"]
    aes = []
    for i in range(240):
        pid = _parent_id(i, len(participants), rng)
        grade = rng.choices([1, 2, 3, 4], weights=[45, 32, 16, 7])[0]
        serious = 1 if grade >= 3 else 0
        aes.append(
            (
                i + 1,
                pid,
                _add_days(part_enrolled[pid], rng.randint(3, 120)),
                rng.choice(terms),
                grade,
                serious,
                1 if rng.random() < 0.78 else 0,
            )
        )
    _exec_many(conn, "INSERT INTO adverse_events VALUES (?, ?, ?, ?, ?, ?, ?)", aes)


def _build_agritech_farm_ops(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE farms (
            farm_id INTEGER PRIMARY KEY,
            farm_name TEXT NOT NULL,
            region TEXT NOT NULL,
            total_hectares REAL NOT NULL,
            soil_type TEXT NOT NULL,
            irrigation_system TEXT NOT NULL
        );
        CREATE TABLE fields (
            field_id INTEGER PRIMARY KEY,
            farm_id INTEGER NOT NULL,
            field_code TEXT NOT NULL UNIQUE,
            crop_variety TEXT NOT NULL,
            hectares REAL NOT NULL,
            planting_date TEXT NOT NULL,
            elevation_m INTEGER NOT NULL,
            FOREIGN KEY (farm_id) REFERENCES farms(farm_id)
        );
        CREATE TABLE sensors (
            sensor_id INTEGER PRIMARY KEY,
            field_id INTEGER NOT NULL,
            sensor_model TEXT NOT NULL,
            installed_date TEXT NOT NULL,
            battery_pct REAL NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (field_id) REFERENCES fields(field_id)
        );
        CREATE TABLE soil_telemetry (
            telemetry_id INTEGER PRIMARY KEY,
            sensor_id INTEGER NOT NULL,
            recorded_ts TEXT NOT NULL,
            moisture_pct REAL NOT NULL,
            nitrogen_ppm REAL NOT NULL,
            soil_temp_c REAL NOT NULL,
            FOREIGN KEY (sensor_id) REFERENCES sensors(sensor_id)
        );
        CREATE TABLE harvest_yields (
            harvest_id INTEGER PRIMARY KEY,
            field_id INTEGER NOT NULL,
            harvest_date TEXT NOT NULL,
            yield_kg REAL NOT NULL,
            grade TEXT NOT NULL,
            water_used_m3 REAL NOT NULL,
            FOREIGN KEY (field_id) REFERENCES fields(field_id)
        );
        """
    )

    farms = [
        (
            i + 1,
            f"{fake.last_name()} Valley Farm {i+1}",
            rng.choice(["Central Valley", "Great Plains", "Pacific NW", "Heartland", "Delta"]),
            round(rng.uniform(45.0, 950.0), 1),
            rng.choice(["loam", "clay", "sandy_loam", "silt"]),
            rng.choice(["drip", "center_pivot", "subsurface", "flood"]),
        )
        for i in range(160)
    ]
    _exec_many(conn, "INSERT INTO farms VALUES (?, ?, ?, ?, ?, ?)", farms)

    crops = ["Winter Wheat", "Sweet Corn", "Soybean", "Almonds", "Tomato", "Barley"]
    fields = []
    plant_dates: dict[int, str] = {}
    for i in range(220):
        pd = _rand_date(rng, dt.date(2024, 2, 1), dt.date(2025, 5, 15))
        plant_dates[i + 1] = pd
        fields.append(
            (
                i + 1,
                _parent_id(i, len(farms), rng),
                f"FLD-{1000 + i}",
                rng.choice(crops),
                round(rng.uniform(4.5, 85.0), 1),
                pd,
                rng.randint(25, 1100),
            )
        )
    _exec_many(conn, "INSERT INTO fields VALUES (?, ?, ?, ?, ?, ?, ?)", fields)

    sensors = [
        (
            i + 1,
            _parent_id(i, len(fields), rng),
            rng.choice(["AgroProbe-X2", "SoilSense-Pro", "TerraNode-v4"]),
            _rand_date(rng, dt.date(2023, 3, 1), dt.date(2025, 4, 1)),
            round(rng.uniform(12.0, 100.0), 1),
            rng.choices(["online", "low_battery", "offline"], weights=[78, 14, 8])[0],
        )
        for i in range(250)
    ]
    _exec_many(conn, "INSERT INTO sensors VALUES (?, ?, ?, ?, ?, ?)", sensors)

    telemetry = [
        (
            i + 1,
            _parent_id(i, len(sensors), rng),
            _rand_ts(rng, dt.date(2024, 3, 1), dt.date(2025, 12, 31)),
            round(rng.uniform(11.0, 52.0), 2),
            round(rng.uniform(18.0, 95.0), 1),
            round(rng.uniform(6.5, 31.0), 1),
        )
        for i in range(430)
    ]
    _exec_many(conn, "INSERT INTO soil_telemetry VALUES (?, ?, ?, ?, ?, ?)", telemetry)

    harvests = []
    for i in range(280):
        fid = _parent_id(i, len(fields), rng)
        harvests.append(
            (
                i + 1,
                fid,
                _add_days(plant_dates[fid], rng.randint(95, 165)),
                round(rng.uniform(3200.0, 48000.0), 1),
                rng.choices(["Grade A", "Grade B", "Grade C"], weights=[55, 33, 12])[0],
                round(rng.uniform(400.0, 9500.0), 1),
            )
        )
    _exec_many(conn, "INSERT INTO harvest_yields VALUES (?, ?, ?, ?, ?, ?)", harvests)


def _build_edtech_learning_platform(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE instructors (
            instructor_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            expertise TEXT NOT NULL,
            country TEXT NOT NULL,
            joined_date TEXT NOT NULL,
            avg_rating REAL NOT NULL
        );
        CREATE TABLE learners (
            learner_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            country TEXT NOT NULL,
            subscription_plan TEXT NOT NULL,
            signup_date TEXT NOT NULL,
            daily_goal_mins INTEGER NOT NULL
        );
        CREATE TABLE courses (
            course_id INTEGER PRIMARY KEY,
            instructor_id INTEGER NOT NULL,
            course_title TEXT NOT NULL,
            subject TEXT NOT NULL,
            difficulty TEXT NOT NULL,
            price_usd REAL NOT NULL,
            published_date TEXT NOT NULL,
            FOREIGN KEY (instructor_id) REFERENCES instructors(instructor_id)
        );
        CREATE TABLE course_enrollments (
            enrollment_id INTEGER PRIMARY KEY,
            learner_id INTEGER NOT NULL,
            course_id INTEGER NOT NULL,
            enrolled_date TEXT NOT NULL,
            progress_pct REAL NOT NULL,
            completed_date TEXT,
            FOREIGN KEY (learner_id) REFERENCES learners(learner_id),
            FOREIGN KEY (course_id) REFERENCES courses(course_id)
        );
        CREATE TABLE quiz_submissions (
            submission_id INTEGER PRIMARY KEY,
            enrollment_id INTEGER NOT NULL,
            quiz_module TEXT NOT NULL,
            submitted_ts TEXT NOT NULL,
            score_pct REAL NOT NULL,
            attempt_number INTEGER NOT NULL,
            passed INTEGER NOT NULL,
            FOREIGN KEY (enrollment_id) REFERENCES course_enrollments(enrollment_id)
        );
        """
    )

    subjects = ["Data Science", "Python", "Cloud Architecture", "Product Design", "Machine Learning"]
    instructors = [
        (
            i + 1,
            fake.name(),
            subjects[i % len(subjects)],
            rng.choice(["USA", "UK", "India", "Germany", "Canada"]),
            _rand_date(rng, dt.date(2020, 1, 1), dt.date(2024, 10, 1)),
            round(rng.uniform(3.8, 5.0), 2),
        )
        for i in range(165)
    ]
    _exec_many(conn, "INSERT INTO instructors VALUES (?, ?, ?, ?, ?, ?)", instructors)

    learners = [
        (
            i + 1,
            fake.name(),
            rng.choice(["USA", "India", "UK", "Brazil", "Germany", "Nigeria"]),
            rng.choices(["free", "plus", "team_pro"], weights=[45, 35, 20])[0],
            _rand_date(rng, dt.date(2023, 1, 1), dt.date(2025, 8, 1)),
            rng.choice([15, 30, 45, 60]),
        )
        for i in range(260)
    ]
    _exec_many(conn, "INSERT INTO learners VALUES (?, ?, ?, ?, ?, ?)", learners)

    courses = [
        (
            i + 1,
            _parent_id(i, len(instructors), rng),
            f"Mastering {subjects[i % len(subjects)]} Module {i + 1}",
            subjects[i % len(subjects)],
            rng.choices(["beginner", "intermediate", "advanced"], weights=[40, 40, 20])[0],
            rng.choice([0.0, 29.0, 49.0, 79.0, 129.0]),
            _rand_date(rng, dt.date(2022, 1, 1), dt.date(2025, 3, 1)),
        )
        for i in range(180)
    ]
    _exec_many(conn, "INSERT INTO courses VALUES (?, ?, ?, ?, ?, ?, ?)", courses)

    enrollments = []
    enroll_dates: dict[int, str] = {}
    for i in range(360):
        ed = _rand_date(rng, dt.date(2024, 1, 1), dt.date(2025, 11, 1))
        enroll_dates[i + 1] = ed
        completed = rng.random() < 0.38
        prog = 100.0 if completed else round(rng.uniform(5.0, 95.0), 1)
        cdate = _add_days(ed, rng.randint(7, 55)) if completed else None
        enrollments.append(
            (
                i + 1,
                _parent_id(i, len(learners), rng),
                _parent_id(i, len(courses), rng),
                ed,
                prog,
                cdate,
            )
        )
    _exec_many(conn, "INSERT INTO course_enrollments VALUES (?, ?, ?, ?, ?, ?)", enrollments)

    submissions = []
    for i in range(420):
        eid = rng.randint(1, len(enrollments))
        sub_day = _add_days(enroll_dates[eid], rng.randint(1, 35))
        score = round(rng.uniform(35.0, 100.0), 1)
        submissions.append(
            (
                i + 1,
                eid,
                f"Module {rng.randint(1, 6)} Quiz",
                f"{sub_day} {rng.randint(8, 22):02d}:15:00",
                score,
                rng.choices([1, 2, 3], weights=[68, 22, 10])[0],
                1 if score >= 70.0 else 0,
            )
        )
    _exec_many(conn, "INSERT INTO quiz_submissions VALUES (?, ?, ?, ?, ?, ?, ?)", submissions)


def _build_hotel_hospitality(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE properties (
            property_id INTEGER PRIMARY KEY,
            property_name TEXT NOT NULL,
            city TEXT NOT NULL,
            country TEXT NOT NULL,
            star_rating INTEGER NOT NULL,
            total_rooms INTEGER NOT NULL
        );
        CREATE TABLE rooms (
            room_id INTEGER PRIMARY KEY,
            property_id INTEGER NOT NULL,
            room_number TEXT NOT NULL,
            room_type TEXT NOT NULL,
            nightly_rate REAL NOT NULL,
            floor_num INTEGER NOT NULL,
            is_smoking INTEGER NOT NULL,
            FOREIGN KEY (property_id) REFERENCES properties(property_id)
        );
        CREATE TABLE guests (
            guest_id INTEGER PRIMARY KEY,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            loyalty_status TEXT NOT NULL,
            nationality TEXT NOT NULL,
            joined_date TEXT NOT NULL
        );
        CREATE TABLE bookings (
            booking_id INTEGER PRIMARY KEY,
            guest_id INTEGER NOT NULL,
            room_id INTEGER NOT NULL,
            check_in_date TEXT NOT NULL,
            check_out_date TEXT NOT NULL,
            booking_channel TEXT NOT NULL,
            total_amount REAL NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (guest_id) REFERENCES guests(guest_id),
            FOREIGN KEY (room_id) REFERENCES rooms(room_id)
        );
        CREATE TABLE folio_charges (
            charge_id INTEGER PRIMARY KEY,
            booking_id INTEGER NOT NULL,
            charge_date TEXT NOT NULL,
            category TEXT NOT NULL,
            amount REAL NOT NULL,
            settled INTEGER NOT NULL,
            FOREIGN KEY (booking_id) REFERENCES bookings(booking_id)
        );
        """
    )

    properties = [
        (
            i + 1,
            f"Grand {fake.last_name()} Hotel {i+1}",
            fake.city(),
            rng.choice(["USA", "UK", "France", "Italy", "Spain", "Japan"]),
            rng.choices([3, 4, 5], weights=[30, 48, 22])[0],
            rng.randint(45, 420),
        )
        for i in range(160)
    ]
    _exec_many(conn, "INSERT INTO properties VALUES (?, ?, ?, ?, ?, ?)", properties)

    rates = {"standard": 140.0, "deluxe": 230.0, "suite": 410.0, "penthouse": 780.0}
    room_rate: dict[int, float] = {}
    rooms = []
    for i in range(240):
        rt = rng.choices(list(rates), weights=[45, 32, 18, 5])[0]
        rate = round(rates[rt] * rng.uniform(0.85, 1.25), 2)
        room_rate[i + 1] = rate
        rooms.append(
            (
                i + 1,
                _parent_id(i, len(properties), rng),
                f"{rng.randint(1, 14)}{i % 90 + 10:02d}",
                rt,
                rate,
                rng.randint(1, 14),
                1 if rng.random() < 0.08 else 0,
            )
        )
    _exec_many(conn, "INSERT INTO rooms VALUES (?, ?, ?, ?, ?, ?, ?)", rooms)

    guests = [
        (
            i + 1,
            fake.name(),
            f"guest{i+1}@stay.example",
            rng.choices(["member", "silver", "gold", "platinum"], weights=[45, 25, 20, 10])[0],
            rng.choice(["USA", "UK", "Germany", "Canada", "Australia", "Japan"]),
            _rand_date(rng, dt.date(2020, 1, 1), dt.date(2025, 5, 1)),
        )
        for i in range(220)
    ]
    _exec_many(conn, "INSERT INTO guests VALUES (?, ?, ?, ?, ?, ?)", guests)

    bookings = []
    bk_dates: dict[int, str] = {}
    for i in range(380):
        rid = _parent_id(i, len(rooms), rng)
        ci = _rand_date(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 10))
        nights = rng.randint(1, 8)
        co = _add_days(ci, nights)
        bk_dates[i + 1] = ci
        bookings.append(
            (
                i + 1,
                _parent_id(i, len(guests), rng),
                rid,
                ci,
                co,
                rng.choice(["direct_web", "ota_partner", "corporate", "phone"]),
                round(nights * room_rate[rid], 2),
                rng.choices(["checked_out", "confirmed", "cancelled", "no_show"], weights=[64, 20, 11, 5])[0],
            )
        )
    _exec_many(conn, "INSERT INTO bookings VALUES (?, ?, ?, ?, ?, ?, ?, ?)", bookings)

    charges = []
    for i in range(440):
        bid = _parent_id(i, len(bookings), rng)
        charges.append(
            (
                i + 1,
                bid,
                _add_days(bk_dates[bid], rng.randint(0, 2)),
                rng.choice(["room_service", "spa", "minibar", "parking", "laundry"]),
                round(rng.uniform(12.0, 260.0), 2),
                1 if rng.random() < 0.88 else 0,
            )
        )
    _exec_many(conn, "INSERT INTO folio_charges VALUES (?, ?, ?, ?, ?, ?)", charges)


def _build_municipal_transit(conn: sqlite3.Connection, fake: Faker, rng: random.Random) -> None:
    conn.executescript(
        """
        CREATE TABLE transit_lines (
            line_id INTEGER PRIMARY KEY,
            line_code TEXT NOT NULL UNIQUE,
            line_name TEXT NOT NULL,
            mode TEXT NOT NULL,
            zone_count INTEGER NOT NULL,
            is_express INTEGER NOT NULL
        );
        CREATE TABLE stations (
            station_id INTEGER PRIMARY KEY,
            station_code TEXT NOT NULL UNIQUE,
            station_name TEXT NOT NULL,
            district TEXT NOT NULL,
            accessible INTEGER NOT NULL,
            opened_year INTEGER NOT NULL
        );
        CREATE TABLE vehicles (
            vehicle_id INTEGER PRIMARY KEY,
            line_id INTEGER NOT NULL,
            fleet_number TEXT NOT NULL UNIQUE,
            vehicle_model TEXT NOT NULL,
            capacity INTEGER NOT NULL,
            in_service_year INTEGER NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (line_id) REFERENCES transit_lines(line_id)
        );
        CREATE TABLE scheduled_trips (
            trip_id INTEGER PRIMARY KEY,
            line_id INTEGER NOT NULL,
            vehicle_id INTEGER NOT NULL,
            origin_station_id INTEGER NOT NULL,
            dest_station_id INTEGER NOT NULL,
            service_date TEXT NOT NULL,
            scheduled_mins INTEGER NOT NULL,
            actual_mins INTEGER NOT NULL,
            delay_mins INTEGER NOT NULL,
            FOREIGN KEY (line_id) REFERENCES transit_lines(line_id),
            FOREIGN KEY (vehicle_id) REFERENCES vehicles(vehicle_id),
            FOREIGN KEY (origin_station_id) REFERENCES stations(station_id),
            FOREIGN KEY (dest_station_id) REFERENCES stations(station_id)
        );
        CREATE TABLE ridership_logs (
            log_id INTEGER PRIMARY KEY,
            station_id INTEGER NOT NULL,
            line_id INTEGER NOT NULL,
            log_date TEXT NOT NULL,
            time_bucket TEXT NOT NULL,
            boardings INTEGER NOT NULL,
            fare_revenue REAL NOT NULL,
            FOREIGN KEY (station_id) REFERENCES stations(station_id),
            FOREIGN KEY (line_id) REFERENCES transit_lines(line_id)
        );
        """
    )

    lines = [
        (
            i + 1,
            f"LN-{100 + i}",
            f"{rng.choice(['North', 'Crosstown', 'Harbor', 'Metro', 'Civic'])} Route {i+1}",
            rng.choice(["subway", "light_rail", "bus_rapid", "commuter_rail"]),
            rng.randint(1, 5),
            1 if rng.random() < 0.30 else 0,
        )
        for i in range(160)
    ]
    _exec_many(conn, "INSERT INTO transit_lines VALUES (?, ?, ?, ?, ?, ?)", lines)

    districts = ["Downtown", "Midtown", "Waterfront", "Westside", "University", "Industrial"]
    stations = [
        (
            i + 1,
            f"STN-{1000 + i}",
            f"{fake.street_name()} Station",
            rng.choice(districts),
            1 if rng.random() < 0.82 else 0,
            rng.randint(1965, 2024),
        )
        for i in range(240)
    ]
    _exec_many(conn, "INSERT INTO stations VALUES (?, ?, ?, ?, ?, ?)", stations)

    vehicles = []
    veh_line: dict[int, int] = {}
    for i in range(220):
        lid = _parent_id(i, len(lines), rng)
        veh_line[i + 1] = lid
        vehicles.append(
            (
                i + 1,
                lid,
                f"FLT-{4000 + i}",
                rng.choice(["Orion-Electric", "Bombardier-LRT", "Siemens-S70", "NewFlyer-X60"]),
                rng.choice([85, 120, 240, 420]),
                rng.randint(2014, 2025),
                rng.choices(["in_service", "maintenance", "reserve"], weights=[80, 12, 8])[0],
            )
        )
    _exec_many(conn, "INSERT INTO vehicles VALUES (?, ?, ?, ?, ?, ?, ?)", vehicles)

    trips = []
    for i in range(400):
        vid = _parent_id(i, len(vehicles), rng)
        orig = _parent_id(i, len(stations), rng)
        dest = (orig % len(stations)) + 1
        sched = rng.randint(18, 75)
        delay = rng.choices([0, 2, 5, 11, 22], weights=[48, 22, 15, 10, 5])[0]
        trips.append(
            (
                i + 1,
                veh_line[vid],
                vid,
                orig,
                dest,
                _rand_date(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 31)),
                sched,
                sched + delay,
                delay,
            )
        )
    _exec_many(conn, "INSERT INTO scheduled_trips VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", trips)

    logs = []
    for i in range(440):
        boardings = rng.randint(40, 3200)
        logs.append(
            (
                i + 1,
                _parent_id(i, len(stations), rng),
                _parent_id(i, len(lines), rng),
                _rand_date(rng, dt.date(2024, 1, 1), dt.date(2025, 12, 31)),
                rng.choice(["morning_peak", "midday", "evening_peak", "night"]),
                boardings,
                round(boardings * rng.uniform(2.25, 3.10), 2),
            )
        )
    _exec_many(conn, "INSERT INTO ridership_logs VALUES (?, ?, ?, ?, ?, ?, ?)", logs)


DB_BUILDERS: dict[str, Callable[[sqlite3.Connection, Faker, random.Random], None]] = {
    "ecommerce_retail": _build_ecommerce_retail,
    "saas_billing": _build_saas_billing,
    "hospital_clinic": _build_hospital_clinic,
    "logistics_fleet": _build_logistics_fleet,
    "university_registrar": _build_university_registrar,
    "fintech_ledger": _build_fintech_ledger,
    "hr_payroll": _build_hr_payroll,
    "real_estate_crm": _build_real_estate_crm,
    "supply_chain_warehouse": _build_supply_chain_warehouse,
    "media_streaming": _build_media_streaming,
    "airline_operations": _build_airline_operations,
    "energy_smart_grid": _build_energy_smart_grid,
    "insurance_claims": _build_insurance_claims,
    "restaurant_pos": _build_restaurant_pos,
    "cybersec_soc": _build_cybersec_soc,
    "pharma_clinical_trials": _build_pharma_clinical_trials,
    "agritech_farm_ops": _build_agritech_farm_ops,
    "edtech_learning_platform": _build_edtech_learning_platform,
    "hotel_hospitality": _build_hotel_hospitality,
    "municipal_transit": _build_municipal_transit,
}


def build_all_sandboxes(
    project_root: Path | None = None,
    seed: int = SEED,
) -> dict[str, dict[str, str]]:
    """Create all 20 SQLite databases and return the schema manifest dictionary."""
    root = project_root or Path(__file__).resolve().parent.parent
    schemas_dir = root / "schemas"
    train_dir = schemas_dir / "train_dbs"
    test_dir = schemas_dir / "test_dbs"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    Faker.seed(seed)
    manifest: dict[str, dict[str, str]] = {}

    ordered_specs: list[tuple[str, str, Path]] = [
        ("train", db_id, train_dir / f"{db_id}.sqlite") for db_id in TRAIN_DB_IDS
    ] + [
        ("test", db_id, test_dir / f"{db_id}.sqlite") for db_id in TEST_DB_IDS
    ]

    for idx, (split, db_id, db_path) in enumerate(ordered_specs):
        if db_path.exists():
            db_path.unlink()

        fake = Faker("en_US")
        fake.seed_instance(seed + idx)
        rng = random.Random(seed + idx)

        conn = sqlite3.connect(db_path)
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            with conn:
                DB_BUILDERS[db_id](conn, fake, rng)
                _create_fk_indexes(conn)
            verify_database(conn, db_id)
            ddl = extract_clean_ddl(conn)
        finally:
            conn.close()

        rel_path = db_path.relative_to(root).as_posix()
        manifest[db_id] = {
            "split": split,
            "db_path": rel_path,
            "ddl": ddl,
        }

    manifest_path = schemas_dir / "schema_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    manifest = build_all_sandboxes()
    train_count = sum(1 for item in manifest.values() if item["split"] == "train")
    test_count = sum(1 for item in manifest.values() if item["split"] == "test")
    print(f"Built {len(manifest)} SQLite databases ({train_count} train, {test_count} test).")
    print("Exported schemas/schema_manifest.json")


if __name__ == "__main__":
    main()
