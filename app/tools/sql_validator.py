"""Check that SQL is a single, read-only SELECT over known tables and columns (SQLGlot).

This is safety layer 1; the read-only connection (app/database/connection.py) is the
backstop. Errors are phrased so the LLM can fix its query in the correction loop, e.g.
"Unknown column `revenue`. Columns of order_items: ...".
"""

import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import OptimizeError, ParseError, SqlglotError
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

from app.schemas.models import DatabaseSchema, ValidationResult
from app.tools.schema_tool import STANDARD_JOINS

DIALECT = "sqlite"

# Statement / clause types that must not appear anywhere in the tree (resolved by name so
# a SQLGlot upgrade that renames one doesn't break the import).
_FORBIDDEN_NAMES = (
    "Insert", "Update", "Delete", "Merge", "Drop", "Create", "Alter", "TruncateTable",
    "Command", "Pragma", "Attach", "Detach", "Transaction", "Commit", "Rollback",
    "Set", "Use", "Copy", "LoadData", "Into", "Analyze", "Grant", "Revoke",
)  # fmt: skip
FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name) for name in _FORBIDDEN_NAMES if hasattr(exp, name)
)
FORBIDDEN_FUNCTIONS = frozenset(
    {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer", "zipfile"}
)
ALLOWED_DB_QUALIFIERS = frozenset({"", "main"})
# SQL keywords a model may try as an alias (e.g. `AS drop`); a parse error there gets a hint.
RESERVED_WORDS = frozenset(
    {
        "all", "and", "as", "asc", "between", "by", "case", "check", "default", "delete",
        "desc", "distinct", "drop", "else", "end", "exists", "from", "group", "having", "in",
        "index", "insert", "into", "is", "join", "key", "limit", "not", "null", "offset", "on",
        "or", "order", "primary", "references", "select", "set", "table", "then", "union",
        "update", "values", "when", "where", "with",
    }
)  # fmt: skip

_STRING_LITERAL = re.compile(r"'(?:[^']|'')*'")
_ALIAS = re.compile(r"\bAS\s+([A-Za-z_]\w*)", re.IGNORECASE)
_UNRESOLVED_FOR_TABLE = re.compile(r"Column '(.+?)' could not be resolved for table: '(.+?)'")
_UNRESOLVED = re.compile(r"Column '(.+?)' could not be resolved")
_UNKNOWN_COLUMN = re.compile(r"Unknown column: (\S+)")
_CLASS_REPR = re.compile(r"<class '[\w.]*?(\w+)'>")  # "<class 'sqlglot...Where'>" -> "Where"
# strftime() codes SQLite (3.41) knows; any other code (%q, %b, %y...) silently gives NULL.
STRFTIME_CODES = frozenset("YmdjWwHMSsfJ%")
_FORMAT_CODE = re.compile(r"%(.)")


def validate_sql(sql: str, schema: DatabaseSchema) -> ValidationResult:
    """Validate one SQLite query against the schema. Never raises on bad input."""
    statement, error = _parse_single_statement(sql)
    if statement is None:
        return ValidationResult(is_valid=False, errors=[error])

    errors = _structure_errors(statement) or _table_and_function_errors(statement, schema)
    if not errors and (alias_error := _reserved_alias_error(sql)):
        errors = [alias_error]
    if not errors and (format_error := _date_format_error(statement)):
        errors = [format_error]
    if not errors and (shape_error := _shape_error(statement)):
        errors = [shape_error]
    if errors:
        return ValidationResult(is_valid=False, errors=errors)

    qualified, column_error = _qualify(statement, schema)
    if qualified is None:
        return ValidationResult(is_valid=False, errors=[column_error])

    tables, columns = _tables_and_columns(qualified, schema)
    return ValidationResult(
        is_valid=True,
        warnings=_warnings(statement),
        tables=tables,
        columns=columns,
    )


# --- 1. Parsing ---


def _parse_single_statement(sql: str) -> tuple[exp.Expression | None, str]:
    if not sql or not sql.strip():
        return None, "The SQL is empty. Write one SELECT query."
    try:
        parsed = sqlglot.parse(sql, read=DIALECT)
    except ParseError as exc:
        return None, _reserved_alias_error(sql) or _syntax_error_message(exc)
    except SqlglotError as exc:  # e.g. TokenError for an unterminated string
        return None, f"SQL syntax error: {exc}. Check quotes and brackets."
    # Trailing semicolons / comments parse as None or empty `Semicolon` statements.
    statements = [s for s in parsed if s is not None and not isinstance(s, exp.Semicolon)]
    if not statements:
        return None, "The SQL contains no statement. Write one SELECT query."
    if len(statements) > 1:
        return None, (
            f"Only one SQL statement is allowed, found {len(statements)}. "
            "Remove the extra statements and semicolons."
        )
    return statements[0], ""


def _syntax_error_message(exc: ParseError) -> str:
    if not exc.errors:
        return f"SQL syntax error: {exc}"
    first = exc.errors[0]
    near = (first.get("highlight") or "").strip()
    where = f" near `{near}`" if near else ""
    description = _CLASS_REPR.sub(r"\1", str(first.get("description")))
    return (
        f"SQL syntax error{where} (line {first.get('line')}, column {first.get('col')}): "
        f"{description}. Write complete, valid SQLite."
    )


def _reserved_alias_error(sql: str) -> str:
    """An unquoted keyword used as an alias (`AS drop`): SQLite rejects it, SQLGlot may not."""
    for match in _ALIAS.finditer(_STRING_LITERAL.sub("''", sql)):
        word = match.group(1)
        if word.lower() in RESERVED_WORDS:
            return (
                f"`{word}` is a reserved SQL word and can't be used as an alias or name. "
                f"Rename it, e.g. `{word.lower()}_value`, everywhere it is used."
            )
    return ""


# --- 2. Statement structure ---


def _statement_kind(node: exp.Expression) -> str:
    if isinstance(node, exp.Command):  # e.g. VACUUM, REPLACE INTO, unknown statements
        return str(node.this).upper()
    return node.key.upper()


def _structure_errors(statement: exp.Expression) -> list[str]:
    if not isinstance(statement, exp.Query):
        return [f"Only read-only SELECT queries are allowed, not {_statement_kind(statement)}."]
    forbidden = sorted({_statement_kind(n) for n in statement.find_all(*FORBIDDEN_NODES)})
    if forbidden:
        return [
            f"The query contains a forbidden operation ({', '.join(forbidden)}). "
            "Only SELECT is allowed, also inside CTEs and subqueries."
        ]
    if any(not select.expressions for select in statement.find_all(exp.Select)):
        return ["A SELECT has no columns. List the columns or expressions to return."]
    return []


# --- 3. Tables and functions ---


def _table_and_function_errors(statement: exp.Expression, schema: DatabaseSchema) -> list[str]:
    known = ", ".join(schema.table_names)
    cte_names = {cte.alias_or_name.lower() for cte in statement.find_all(exp.CTE)}
    errors: list[str] = []

    for table in statement.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            errors.append(
                f"Table functions such as `{table.this.sql(DIALECT)}` are not allowed. "
                f"Select from the tables: {known}."
            )
            continue
        name = table.name
        qualifier = (table.db or "").lower()
        if qualifier not in ALLOWED_DB_QUALIFIERS:
            errors.append(f"Schema prefix `{table.db}.` is not allowed. Use `{name}` alone.")
        elif name.lower().startswith("sqlite_"):
            errors.append(
                f"Internal SQLite table `{name}` is not allowed. Use the tables: {known}."
            )
        elif name.lower() not in cte_names and schema.table(name) is None:
            errors.append(f"Unknown table `{name}`. Available tables: {known}.")

    for func in statement.find_all(exp.Func):
        name = (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).lower()
        if name in FORBIDDEN_FUNCTIONS or name.startswith("pragma_"):
            errors.append(f"Function `{name}()` is not allowed.")

    return list(dict.fromkeys(errors))  # deduplicate, keep order


# --- 4. Columns ---


def _schema_mapping(schema: DatabaseSchema) -> dict[str, dict[str, str]]:
    return {t.name: {c.name: c.type for c in t.columns} for t in schema.tables}


def _qualify(
    statement: exp.Expression, schema: DatabaseSchema
) -> tuple[exp.Expression | None, str]:
    """Resolve every column against the schema; on failure, explain it for the LLM."""
    try:
        qualified = qualify(
            statement.copy(),
            schema=_schema_mapping(schema),
            dialect=DIALECT,
            validate_qualify_columns=True,
        )
    except OptimizeError as exc:
        return None, _column_error_message(str(exc), statement, schema)
    except SqlglotError as exc:
        return None, f"The query could not be analysed: {exc}"
    return qualified, ""


def _query_tables(statement: exp.Expression, schema: DatabaseSchema) -> dict[str, str]:
    """Alias (or name) → real table name, for known tables used in the query."""
    result: dict[str, str] = {}
    for table in statement.find_all(exp.Table):
        info = schema.table(table.name)
        if info is not None:
            result[table.alias_or_name.lower()] = info.name
            result[info.name.lower()] = info.name
    return result


def _columns_hint(tables: list[str], schema: DatabaseSchema) -> str:
    return " ".join(
        f"Columns of {name}: {', '.join(schema.table(name).column_names)}." for name in tables
    )


def _glossary_hint(column: str, schema: DatabaseSchema) -> str:
    matches = [
        f"{term} = {definition}"
        for term, definition in schema.glossary.items()
        if column.lower() in re.findall(r"[a-z]+", term.lower())
    ]
    return f" Glossary: {'; '.join(matches)}." if matches else ""


def _missing_join_hint(alias: str, aliases: dict[str, str]) -> str:
    """For a standard alias (p, c, l, o) whose table isn't joined: the exact JOIN to add."""
    joins: list[str] = []
    while alias in STANDARD_JOINS and STANDARD_JOINS[alias][0] not in aliases.values():
        table, condition = STANDARD_JOINS[alias]
        joins.insert(0, f"JOIN {table} {alias} ON {condition}")
        alias = condition.split("= ")[1].split(".")[0]  # c needs o, o needs oi
    if not joins:
        return ""
    return f" Add `{' '.join(joins)}`, or don't use that column."


def _column_error_message(message: str, statement: exp.Expression, schema: DatabaseSchema) -> str:
    aliases = _query_tables(statement, schema)
    used = list(dict.fromkeys(aliases.values()))

    if match := _UNRESOLVED_FOR_TABLE.search(message):
        column, alias = match.groups()
        if alias.lower() not in aliases:
            return (
                f"Unknown table or alias `{alias}` in `{alias}.{column}`. "
                f"Tables and aliases in the query: {', '.join(sorted(aliases))}."
                + _missing_join_hint(alias.lower(), aliases)
            )
        table = aliases[alias.lower()]
        return (
            f"Unknown column `{column}` in {table}. {_columns_hint([table], schema)}"
            + _glossary_hint(column, schema)
        )

    match = _UNRESOLVED.search(message) or _UNKNOWN_COLUMN.search(message)
    if not match:
        return f"Column error: {message}"
    column = match.group(1)
    in_query = [t for t in used if column.lower() in map(str.lower, schema.table(t).column_names)]
    if len(in_query) > 1:
        return (
            f"Column `{column}` is ambiguous: it exists in {', '.join(in_query)}. "
            f"Prefix it with a table name or alias, e.g. {in_query[0]}.{column}."
        )
    elsewhere = [
        t.name
        for t in schema.tables
        if t.name not in used and column.lower() in map(str.lower, t.column_names)
    ]
    if elsewhere:
        return (
            f"Column `{column}` is not in the tables used ({', '.join(used) or 'none'}). "
            f"It exists in {', '.join(elsewhere)}: join that table."
        )
    parts = [f"Unknown column `{column}`.", _columns_hint(used, schema)]
    if statement.find(exp.CTE, exp.Subquery):
        parts.append("If it comes from a CTE or subquery, select it there first.")
    return " ".join(p for p in parts if p) + _glossary_hint(column, schema)


def _tables_and_columns(
    qualified: exp.Expression, schema: DatabaseSchema
) -> tuple[list[str], list[str]]:
    tables: set[str] = set()
    columns: set[str] = set()
    for scope in traverse_scope(qualified):
        for source in scope.sources.values():
            if isinstance(source, exp.Table) and (info := schema.table(source.name)):
                tables.add(info.name)
        for column in scope.columns:
            source = scope.sources.get(column.table)
            if isinstance(source, exp.Table) and (info := schema.table(source.name)):
                columns.add(f"{info.name}.{column.name}")
    return sorted(tables), sorted(columns)


# --- 4b. Date formats ---


def _date_format_error(statement: exp.Expression) -> str:
    """Seen with qwen3:8b: strftime('%q', ...) for the quarter runs, returns NULL for every
    row, and the answer then says the data is "not available"."""
    for to_str in statement.find_all(exp.TimeToStr):
        unknown = sorted({c for c in _FORMAT_CODE.findall(to_str.text("format"))} - STRFTIME_CODES)
        if unknown:
            codes = ", ".join(f"%{c}" for c in unknown)
            return (
                f"SQLite's strftime() has no {codes} format (it returns NULL). Use only %Y "
                "(year), %m (month 01-12), %d (day), %j, %W, %w, %H, %M, %S. For a quarter, "
                "filter a date range, e.g. order_date BETWEEN '2015-04-01' AND '2015-06-30', "
                "or compute it: (CAST(strftime('%m', order_date) AS INTEGER) + 2) / 3 AS quarter. "
                "For month names, select strftime('%m', ...) and keep the number."
            )
    return ""


# --- 5. Warnings (valid, but worth a second look) ---


# --- 5. Query shape (mistakes that run but give meaningless rows) ---


def _year_format_columns(node: exp.Expression) -> set[str]:
    """Date columns formatted down to the year inside `node` (strftime('%Y...', col))."""
    return {
        column.sql()
        for to_str in node.find_all(exp.TimeToStr)
        if "%Y" in to_str.text("format") and (column := to_str.find(exp.Column)) is not None
    }


def _year_columns_grouped_by_year(statement: exp.Expression) -> str:
    """Seen with llama3.2: one CASE WHEN column per year, but also GROUP BY the year (or
    year-month). Every row then holds one year's value and zeros in the other columns."""
    for select in statement.find_all(exp.Select):
        group = select.args.get("group")
        if not group:
            continue
        compared: set[str] = set()
        for case in select.find_all(exp.Case):
            for branch in case.args.get("ifs") or []:
                for equal in branch.this.find_all(exp.EQ):
                    compared |= _year_format_columns(equal)
        if not compared:
            continue
        aliases = {e.alias: e.this for e in select.expressions if isinstance(e, exp.Alias)}
        for key in group.expressions:
            if isinstance(key, exp.Column) and not key.table and key.name in aliases:
                key = aliases[key.name]  # GROUP BY an alias of a SELECT expression
            if _year_format_columns(key) & compared:
                column = sorted(compared)[0]
                return (
                    "The query puts each year in its own CASE WHEN column but also groups by the "
                    "year, so every row holds one year and zeros elsewhere. To compare years side "
                    "by side, group by the other column and select it, e.g. "
                    f"strftime('%m', {column}) AS month ... GROUP BY month. For change over time, "
                    f"use one row per year instead: strftime('%Y', {column}) AS year, SUM(...) "
                    "... GROUP BY year, without CASE WHEN."
                )
    return ""


def _unlabelled_groups(statement: exp.Expression) -> str:
    """Grouped rows with nothing but aggregates selected: they come back without labels."""
    for select in statement.find_all(exp.Select):
        group = select.args.get("group")
        if not group or any(not e.find(exp.AggFunc) for e in select.expressions):
            continue  # not grouped, or some label (any non-aggregate column) is selected
        first = group.expressions[0].sql(dialect=DIALECT, normalize_functions="lower")
        return (
            f"The query groups by {first} but doesn't select it, so the rows have no labels. "
            f"Add it to SELECT with a short alias, e.g. {first} AS label_name, and GROUP BY that "
            "alias."
        )
    return ""


def _shape_error(statement: exp.Expression) -> str:
    return _year_columns_grouped_by_year(statement) or _unlabelled_groups(statement)


def _warnings(statement: exp.Expression) -> list[str]:
    warnings: list[str] = []
    for select in statement.find_all(exp.Select):
        if any(
            isinstance(e, exp.Star) or (isinstance(e, exp.Column) and isinstance(e.this, exp.Star))
            for e in select.expressions
        ):
            warnings.append("SELECT * returns every column; name only the columns you need.")
            break
    if statement.args.get("limit") and not statement.args.get("order"):
        warnings.append("LIMIT without ORDER BY returns an arbitrary set of rows.")
    return warnings
