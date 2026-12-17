-- Normalized Superstore sales schema (one row per order line in order_items).
-- Dates are ISO text 'YYYY-MM-DD'. Revenue = SUM(order_items.sales).

CREATE TABLE customers (
    customer_id   TEXT PRIMARY KEY,
    customer_name TEXT NOT NULL,
    segment       TEXT NOT NULL            -- Consumer, Corporate, Home Office
);

CREATE TABLE products (
    product_id   TEXT PRIMARY KEY,         -- shared raw IDs are split as '<id>-2'
    product_name TEXT NOT NULL,
    category     TEXT NOT NULL,            -- Furniture, Office Supplies, Technology
    sub_category TEXT NOT NULL
);

CREATE TABLE locations (
    location_id INTEGER PRIMARY KEY,
    country     TEXT NOT NULL,
    city        TEXT NOT NULL,
    state       TEXT NOT NULL,
    postal_code TEXT,                      -- 5-digit text, may be NULL
    region      TEXT NOT NULL,             -- Central, East, South, West
    UNIQUE (country, state, city, postal_code)
);

CREATE TABLE orders (
    order_id    TEXT PRIMARY KEY,
    order_date  TEXT NOT NULL CHECK (order_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
    ship_date   TEXT NOT NULL CHECK (ship_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
    ship_mode   TEXT NOT NULL,
    customer_id TEXT NOT NULL REFERENCES customers (customer_id),
    location_id INTEGER NOT NULL REFERENCES locations (location_id),
    CHECK (ship_date >= order_date)
);

CREATE TABLE order_items (
    row_id     INTEGER PRIMARY KEY,
    order_id   TEXT NOT NULL REFERENCES orders (order_id),
    product_id TEXT NOT NULL REFERENCES products (product_id),
    sales      REAL NOT NULL,
    quantity   INTEGER NOT NULL CHECK (quantity > 0),
    discount   REAL NOT NULL CHECK (discount BETWEEN 0 AND 1),
    profit     REAL NOT NULL
);

CREATE INDEX idx_orders_order_date ON orders (order_date);
CREATE INDEX idx_orders_customer_id ON orders (customer_id);
CREATE INDEX idx_orders_location_id ON orders (location_id);
CREATE INDEX idx_order_items_order_id ON order_items (order_id);
CREATE INDEX idx_order_items_product_id ON order_items (product_id);
