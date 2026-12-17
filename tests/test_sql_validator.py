"""SQL validator: accepts single read-only SELECTs over known tables/columns, rejects the
rest with messages an LLM can act on. Uses the fixture DB's schema (`sample_db`)."""

from contextlib import closing
from pathlib import Path

import pytest

from app.database.connection import get_readonly_connection
from app.schemas.models import DatabaseSchema
from app.tools.schema_tool import get_schema
from app.tools.sql_validator import validate_sql


@pytest.fixture(scope="module")
def schema(sample_db: Path) -> DatabaseSchema:
    return get_schema(sample_db)


def assert_invalid(sql: str, schema: DatabaseSchema, *fragments: str) -> list[str]:
    result = validate_sql(sql, schema)
    assert not result.is_valid, f"should be rejected: {sql}"
    assert result.errors
    assert result.tables == [] and result.columns == []
    message = " ".join(result.errors)
    for fragment in fragments:
        assert fragment in message, f"{fragment!r} not in {message!r}"
    return result.errors


# --- Valid queries (each must also really run on the read-only fixture DB) ---

VALID_QUERIES: list[tuple[str, tuple]] = [
    ("SELECT customer_name FROM customers", ()),
    ("SELECT COUNT(*) AS n FROM orders", ()),
    (
        "SELECT l.region, SUM(oi.sales) AS revenue FROM order_items oi "
        "JOIN orders o ON o.order_id = oi.order_id "
        "JOIN locations l ON l.location_id = o.location_id "
        "GROUP BY l.region ORDER BY revenue DESC",
        (),
    ),
    (
        "SELECT strftime('%Y', o.order_date) AS year, SUM(oi.sales) AS revenue "
        "FROM orders o JOIN order_items oi ON oi.order_id = o.order_id "
        "WHERE o.order_date BETWEEN ? AND ? GROUP BY year",
        ("2016-01-01", "2017-12-31"),
    ),
    (
        "SELECT order_id FROM orders WHERE customer_id IN (?, ?) LIMIT ?",
        ("AA-10001", "BB-10002", 5),
    ),
    (
        "WITH per_order AS "
        "(SELECT order_id, SUM(sales) AS total FROM order_items GROUP BY order_id) "
        "SELECT AVG(total) AS avg_order_value FROM per_order",
        (),
    ),
    (
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 12) "
        "SELECT x FROM n",
        (),
    ),
    ("SELECT region FROM locations UNION SELECT category FROM products", ()),
    (
        "SELECT name, total FROM (SELECT p.product_name AS name, SUM(oi.sales) AS total "
        "FROM order_items oi JOIN products p ON p.product_id = oi.product_id "
        "GROUP BY p.product_name) ranked ORDER BY total DESC LIMIT 3",
        (),
    ),
    (
        "SELECT p.category, SUM(oi.profit) AS profit, "
        "RANK() OVER (ORDER BY SUM(oi.profit) DESC) AS profit_rank "
        "FROM order_items oi JOIN products p ON p.product_id = oi.product_id GROUP BY p.category",
        (),
    ),
    (
        "SELECT CASE WHEN profit < 0 THEN 'loss' ELSE 'gain' END AS kind, COUNT(*) AS n "
        "FROM order_items GROUP BY kind",
        (),
    ),
    # SQLite lets WHERE/HAVING use SELECT aliases; small models write this a lot.
    ("SELECT strftime('%Y', order_date) AS y FROM orders WHERE y = '2017'", ()),
    ("SELECT order_id, sales FROM orders JOIN order_items USING (order_id)", ()),
    (
        "SELECT o.order_id FROM orders o WHERE EXISTS "
        "(SELECT 1 FROM order_items i WHERE i.order_id = o.order_id AND i.profit < 0)",
        (),
    ),  # fmt: skip
    ('SELECT SALES FROM "ORDER_ITEMS"', ()),  # identifiers are case-insensitive in SQLite
    ("SELECT sales FROM main.order_items", ()),
    ("SELECT 1 AS one; -- trailing comment", ()),
    ("SELECT customer_name FROM customers /* DROP TABLE customers; */", ()),
    ("SELECT 'DROP TABLE orders; --' AS harmless_text", ()),
]


@pytest.mark.parametrize(("sql", "params"), VALID_QUERIES)
def test_valid_queries_pass_and_run(
    sql: str, params: tuple, schema: DatabaseSchema, sample_db: Path
) -> None:
    result = validate_sql(sql, schema)

    assert result.is_valid, result.errors
    assert result.errors == []
    with closing(get_readonly_connection(sample_db)) as conn:
        conn.execute(sql, params).fetchall()  # SQLite agrees the query is fine


def test_result_lists_real_tables_and_columns(schema: DatabaseSchema) -> None:
    result = validate_sql(VALID_QUERIES[2][0], schema)

    assert result.tables == ["locations", "order_items", "orders"]
    assert result.columns == [
        "locations.location_id",
        "locations.region",
        "order_items.order_id",
        "order_items.sales",
        "orders.location_id",
        "orders.order_id",
    ]


def test_cte_names_are_not_reported_as_tables(schema: DatabaseSchema) -> None:
    result = validate_sql(VALID_QUERIES[5][0], schema)

    assert result.tables == ["order_items"]


def test_warnings_for_select_star_and_unordered_limit(schema: DatabaseSchema) -> None:
    result = validate_sql("SELECT * FROM orders LIMIT 5", schema)

    assert result.is_valid
    assert any("SELECT *" in w for w in result.warnings)
    assert any("ORDER BY" in w for w in result.warnings)
    assert validate_sql("SELECT COUNT(*) AS n FROM orders", schema).warnings == []


# --- Destructive and non-SELECT statements ---


@pytest.mark.parametrize(
    ("sql", "kind"),
    [
        ("DROP TABLE orders", "DROP"),
        ("DELETE FROM orders", "DELETE"),
        ("INSERT INTO customers VALUES ('ZZ-1', 'Mallory', 'Consumer')", "INSERT"),
        ("UPDATE order_items SET sales = 0", "UPDATE"),
        ("CREATE TABLE evil (x)", "CREATE"),
        ("ALTER TABLE customers ADD COLUMN note TEXT", "ALTER"),
        ("REPLACE INTO customers VALUES ('ZZ-1', 'Mallory', 'Consumer')", "REPLACE"),
        ("PRAGMA writable_schema = ON", "PRAGMA"),
        ("ATTACH DATABASE 'other.db' AS other", "ATTACH"),
        ("DETACH DATABASE other", "DETACH"),
        ("VACUUM", "VACUUM"),
        ("BEGIN", "TRANSACTION"),
    ],
)
def test_non_select_statements_are_rejected(sql: str, kind: str, schema: DatabaseSchema) -> None:
    assert_invalid(sql, schema, "Only read-only SELECT", kind)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1; DROP TABLE orders",
        "SELECT * FROM orders; DELETE FROM orders;",
        "SELECT 1; /* comment */ DROP TABLE orders",
        "SELECT 1 -- comment\n; UPDATE order_items SET sales = 0",
    ],
)
def test_stacked_queries_are_rejected(sql: str, schema: DatabaseSchema) -> None:
    assert_invalid(sql, schema, "Only one SQL statement")


def test_write_hidden_inside_a_cte_is_rejected(schema: DatabaseSchema) -> None:
    sql = "WITH gone AS (DELETE FROM orders RETURNING *) SELECT * FROM gone"

    assert_invalid(sql, schema, "forbidden operation (DELETE)")


def test_select_into_is_rejected(schema: DatabaseSchema) -> None:
    assert_invalid("SELECT * INTO backup FROM orders", schema)


# --- Tables, functions, schema prefixes ---


@pytest.mark.parametrize(
    ("sql", "fragment"),
    [
        ("SELECT * FROM sqlite_master", "Internal SQLite table `sqlite_master`"),
        ("SELECT name FROM sqlite_schema", "Internal SQLite table"),
        ("SELECT * FROM sqlite_stat1", "Internal SQLite table"),
        ("SELECT * FROM pragma_table_info('orders')", "Table functions"),
        ("SELECT value FROM json_each('[1, 2]')", "Table functions"),
        ("SELECT load_extension('evil.dll')", "Function `load_extension()`"),
        ("SELECT * FROM temp.orders", "Schema prefix `temp.`"),
        ("SELECT * FROM other.orders", "Schema prefix `other.`"),
    ],
)
def test_internal_tables_functions_and_prefixes_are_rejected(
    sql: str, fragment: str, schema: DatabaseSchema
) -> None:
    assert_invalid(sql, schema, fragment)


def test_unknown_table_lists_the_real_tables(schema: DatabaseSchema) -> None:
    assert_invalid(
        "SELECT * FROM sales",
        schema,
        "Unknown table `sales`",
        "customers, products, locations, orders, order_items",
    )


# --- Columns (messages must help the LLM fix the query) ---


def test_unknown_column_lists_columns_and_glossary(schema: DatabaseSchema) -> None:
    assert_invalid(
        "SELECT SUM(revenue) FROM order_items",
        schema,
        "Unknown column `revenue`",
        "Columns of order_items: row_id, order_id, product_id, sales",
        "revenue (sales) = SUM(order_items.sales)",
    )


def test_unknown_column_with_alias(schema: DatabaseSchema) -> None:
    assert_invalid(
        "SELECT oi.total FROM order_items oi",
        schema,
        "Unknown column `total`",
        "Columns of order_items",
    )


def test_ambiguous_column_says_how_to_fix_it(schema: DatabaseSchema) -> None:
    assert_invalid(
        "SELECT order_id FROM orders o JOIN order_items oi ON o.order_id = oi.order_id",
        schema,
        "`order_id` is ambiguous",
        "orders, order_items",
        "Prefix it with a table name or alias",
    )


def test_column_from_a_table_that_is_not_joined(schema: DatabaseSchema) -> None:
    assert_invalid(
        "SELECT region, SUM(sales) FROM order_items GROUP BY region",
        schema,
        "`region` is not in the tables used (order_items)",
        "It exists in locations: join that table",
    )


def test_unknown_alias(schema: DatabaseSchema) -> None:
    assert_invalid(
        "SELECT x.order_id FROM orders o",
        schema,
        "Unknown table or alias `x`",
    )


def test_raw_csv_column_names_are_rejected(schema: DatabaseSchema) -> None:
    assert_invalid('SELECT "Order Date" FROM orders', schema, "Columns of orders")


def test_unknown_column_from_a_cte(schema: DatabaseSchema) -> None:
    assert_invalid(
        "WITH t AS (SELECT order_id FROM order_items) SELECT t.sales FROM t",
        schema,
        "Unknown column `sales`",
        "select it there first",
    )


# --- Malformed input ---


@pytest.mark.parametrize(
    ("sql", "fragment"),
    [
        ("", "empty"),
        ("   \n  ", "empty"),
        ("-- just a comment", "no statement"),
        ("SELECT", "has no columns"),
        ("SELECT * FROM orders WHERE", "syntax error"),
        ("SELECT 'unterminated FROM orders", "syntax error"),
        ("SELEC * FROM orders", ""),
    ],
)
def test_malformed_sql_is_rejected_without_raising(
    sql: str, fragment: str, schema: DatabaseSchema
) -> None:
    assert_invalid(sql, schema, fragment)


def test_syntax_errors_do_not_leak_python_class_names(schema: DatabaseSchema) -> None:
    errors = assert_invalid("SELECT * FROM orders WHERE", schema, "near `WHERE`")

    assert "<class" not in errors[0]


def test_validator_does_not_touch_the_database(schema: DatabaseSchema, sample_db: Path) -> None:
    """Validation is pure: it only needs the schema object, never a connection."""
    before = sample_db.read_bytes()
    validate_sql("DROP TABLE orders", schema)
    validate_sql("SELECT * FROM orders", schema)
    assert sample_db.read_bytes() == before
    with closing(get_readonly_connection(sample_db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone() == (14,)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT SUM(profit) AS drop FROM order_items",  # SQLGlot parses this, SQLite does not
        "SELECT SUM(profit) AS drop FROM order_items ORDER BY drop DESC",  # parse error
    ],
)
def test_reserved_word_alias_gets_a_rename_hint(sql: str, schema: DatabaseSchema) -> None:
    errors = assert_invalid(sql, schema, "`drop` is a reserved SQL word")

    assert "drop_value" in errors[0]


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 'x AS drop' AS label FROM orders",
        "SELECT CAST(sales AS INTEGER) AS amount FROM order_items",
        'SELECT SUM(profit) AS "drop" FROM order_items',
    ],
)
def test_reserved_word_check_ignores_strings_casts_and_quoted_aliases(
    sql: str, schema: DatabaseSchema
) -> None:
    assert validate_sql(sql, schema).is_valid


@pytest.mark.parametrize(
    ("sql", "join"),
    [
        (
            "SELECT p.category, SUM(oi.sales) AS s FROM order_items oi GROUP BY p.category",
            "JOIN products p ON p.product_id = oi.product_id",
        ),
        (  # customers is reached through orders: both joins are named, in order
            "SELECT c.segment, SUM(oi.sales) AS s FROM order_items oi GROUP BY c.segment",
            "JOIN orders o ON o.order_id = oi.order_id "
            "JOIN customers c ON c.customer_id = o.customer_id",
        ),
    ],
)
def test_unjoined_standard_alias_names_the_exact_join(
    sql: str, join: str, schema: DatabaseSchema
) -> None:
    errors = assert_invalid(sql, schema, f"Add `{join}`")

    fixed = sql.replace("FROM order_items oi", f"FROM order_items oi {join}")
    assert validate_sql(fixed, schema).is_valid, errors  # following the hint works


def test_unknown_non_standard_alias_gets_no_join_hint(schema: DatabaseSchema) -> None:
    errors = assert_invalid("SELECT x.segment FROM order_items oi", schema, "`x`")

    assert "JOIN" not in errors[0]


YEAR_2016 = "SUM(CASE WHEN strftime('%Y', o.order_date) = '2016' THEN oi.sales ELSE 0 END) AS s16"
ITEMS_ORDERS = "FROM order_items oi JOIN orders o ON o.order_id = oi.order_id"


@pytest.mark.parametrize(
    "sql",
    [  # seen live: year columns, but grouped by year-month or by the year itself
        f"SELECT {YEAR_2016} {ITEMS_ORDERS} GROUP BY strftime('%Y-%m', o.order_date)",
        f"SELECT strftime('%Y', o.order_date) AS year, {YEAR_2016} {ITEMS_ORDERS} GROUP BY year",
    ],
)
def test_year_columns_grouped_by_year_are_rejected_with_the_fix(
    sql: str, schema: DatabaseSchema
) -> None:
    errors = assert_invalid(sql, schema, "each year in its own CASE WHEN column")

    assert "strftime('%m', o.order_date) AS month ... GROUP BY month" in errors[0]
    assert "one row per year instead" in errors[0]


@pytest.mark.parametrize(
    "sql",
    [
        f"SELECT strftime('%m', o.order_date) AS month, {YEAR_2016} {ITEMS_ORDERS} GROUP BY month",
        f"SELECT c.segment, {YEAR_2016} {ITEMS_ORDERS} "
        "JOIN customers c ON c.customer_id = o.customer_id GROUP BY c.segment",
        f"SELECT strftime('%Y', o.order_date) AS year, SUM(oi.sales) AS s {ITEMS_ORDERS} "
        "GROUP BY year",
    ],
)
def test_correct_time_shapes_pass(sql: str, schema: DatabaseSchema) -> None:
    assert validate_sql(sql, schema).is_valid


def test_grouped_rows_without_labels_are_rejected(schema: DatabaseSchema) -> None:
    sql = f"SELECT SUM(oi.sales) AS s {ITEMS_ORDERS} GROUP BY strftime('%m', o.order_date)"

    errors = assert_invalid(sql, schema, "doesn't select it, so the rows have no labels")

    assert "strftime('%m', o.order_date) AS label_name" in errors[0]


def test_grouping_by_id_while_selecting_the_name_is_labelled(schema: DatabaseSchema) -> None:
    sql = (
        f"SELECT c.customer_name, SUM(oi.sales) AS s {ITEMS_ORDERS} "
        "JOIN customers c ON c.customer_id = o.customer_id GROUP BY c.customer_id"
    )
    assert validate_sql(sql, schema).is_valid


# --- strftime() format codes ---


@pytest.mark.parametrize(
    ("fmt", "code"), [("%q", "%q"), ("%Y-Q%q", "%q"), ("%b", "%b"), ("%y-%m", "%y")]
)
def test_unknown_strftime_codes_are_rejected(fmt: str, code: str, schema: DatabaseSchema) -> None:
    sql = f"SELECT strftime('{fmt}', order_date) AS p, COUNT(*) AS n FROM orders GROUP BY p"
    assert_invalid(sql, schema, f"no {code} format", "returns NULL", "BETWEEN '2015-04-01'")


def test_quarter_filter_from_the_evaluation_is_rejected(schema: DatabaseSchema) -> None:
    sql = (
        "SELECT ROUND(SUM(oi.sales), 2) AS revenue FROM order_items oi "
        "JOIN orders o ON o.order_id = oi.order_id "
        "WHERE strftime('%Y', o.order_date) = '2017' AND strftime('%q', o.order_date) = '4'"
    )
    assert_invalid(sql, schema, "no %q format", "AS quarter")


@pytest.mark.parametrize("fmt", ["%Y", "%m", "%Y-%m", "%Y-%m-%d", "%W", "%j", "%H:%M:%S", "%%"])
def test_supported_strftime_codes_pass(fmt: str, schema: DatabaseSchema, sample_db: Path) -> None:
    sql = f"SELECT strftime('{fmt}', order_date) AS p, COUNT(*) AS n FROM orders GROUP BY p"
    assert validate_sql(sql, schema).is_valid
    with closing(get_readonly_connection(sample_db)) as conn:
        assert all(row[0] is not None for row in conn.execute(sql))


def test_suggested_quarter_expression_is_valid(schema: DatabaseSchema) -> None:
    sql = (
        "SELECT (CAST(strftime('%m', order_date) AS INTEGER) + 2) / 3 AS quarter, "
        "COUNT(*) AS n FROM orders GROUP BY quarter"
    )
    assert validate_sql(sql, schema).is_valid
