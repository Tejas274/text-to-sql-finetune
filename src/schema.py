"""Turn Spider's tables.json into readable schema text.

tables.json stores everything as numbers and positions:
  table_names_original    ['stadium', 'singer', ...]
  column_names_original   [[0, 'Stadium_ID'], [0, 'Location'], [1, 'Name'], ...]
                          the first number is which table the column belongs to
  column_types            ['text', 'number', ...] in the same order
  primary_keys            column numbers
  foreign_keys            pairs of column numbers that link

This module turns that into text a model can read.
"""

import json
from functools import lru_cache


@lru_cache(maxsize=1)
def load_tables(path):
    """Read tables.json once and index it by database name."""
    with open(path) as f:
        return {d["db_id"]: d for d in json.load(f)}


def compact_schema(db_id, tables_path):
    """L0 format: table names and column names only.

        stadium(Stadium_ID, Location, Name, Capacity)
        singer(Singer_ID, Name, Country, Age)

    Cheapest format. The model learns what exists, but not the
    column types and not what values are stored - so it has to
    guess whether a country is 'France' or 'FRA'.
    """
    db = load_tables(tables_path)[db_id]

    # Group column names under their table.
    cols = {i: [] for i in range(len(db["table_names_original"]))}
    for table_idx, col_name in db["column_names_original"]:
        if table_idx >= 0:                  # -1 is the '*' placeholder
            cols[table_idx].append(col_name)

    lines = []
    for i, table in enumerate(db["table_names_original"]):
        lines.append(f"{table}({', '.join(cols[i])})")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/spider_data/tables.json"
    print(compact_schema("concert_singer", path))


def create_schema(db_id, db_dir):
    """L1 format: the real CREATE TABLE statements, read from the database.

        CREATE TABLE "concert" (
        "concert_ID" int,
        "Stadium_ID" text,
        PRIMARY KEY ("concert_ID"),
        FOREIGN KEY ("Stadium_ID") REFERENCES "stadium"("Stadium_ID")
        )

    We first tried rebuilding this from tables.json and got it wrong:
    composite primary keys came out with only their first column, and
    the types were coarser ('TEXT' where the database says 'bool').
    SQLite already stores the exact statements that built each table,
    so we read those instead. Less code and no chance of drift.

    Gives the model: column names, types, primary keys, foreign keys.
    Does NOT give it the values stored in those columns.
    """
    import sqlite3
    path = f"{db_dir}/{db_id}/{db_id}.sqlite"
    con = sqlite3.connect(path)
    try:
        rows = con.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type='table' AND sql IS NOT NULL "
            "AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    finally:
        con.close()
    return "\n\n".join(sql.strip() for (sql,) in rows)



def create_schema_with_rows(db_id, db_dir, n_rows=3):
    """L1 format plus a few real rows from each table.

        CREATE TABLE "singer" (
        "Singer_ID" int,
        "Country" text,
        ...
        )
        /* 3 example rows:
        Singer_ID | Name       | Country
        1         | Joe Sharp  | Netherlands
        2         | Timbaland  | United States
        */

    The DDL says Country is text. It does not say the values look like
    'Netherlands' rather than 'NL'. Without that the model has to guess,
    and a wrong guess produces valid SQL that returns zero rows - no
    error, just a silently wrong answer.

    Rows are wrapped in /* */ so they read as a SQL comment rather than
    as something to execute.
    """
    import sqlite3
    path = f"{db_dir}/{db_id}/{db_id}.sqlite"
    con = sqlite3.connect(path)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    try:
        tables = con.execute(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type='table' AND sql IS NOT NULL "
            "AND name NOT LIKE 'sqlite_%'"
        ).fetchall()

        blocks = []
        for name, ddl in tables:
            block = [ddl.strip()]
            try:
                cur = con.execute(f'SELECT * FROM "{name}" LIMIT {n_rows}')
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
            except sqlite3.Error:
                rows = []                       # unreadable table, skip rows

            if rows:
                # Keep cells short so one long text field cannot blow up
                # the prompt.
                def cell(v):
                    s = "NULL" if v is None else str(v)
                    return s[:30] + "..." if len(s) > 30 else s

                lines = [" | ".join(cols)]
                lines += [" | ".join(cell(v) for v in r) for r in rows]
                block.append(f"/* {len(rows)} example rows:\n"
                             + "\n".join(lines) + "\n*/")
            blocks.append("\n".join(block))
    finally:
        con.close()

    return "\n\n".join(blocks)
