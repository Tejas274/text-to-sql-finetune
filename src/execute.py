"""Run a SQL query safely, and compare two results.

Everything in here exists because of a specific failure we expect:

  crashes      a small model writes invalid SQL constantly
  hangs        a join with no condition is a cross product that
               never finishes - no error, just silence
  connections  a connection left open by a crash leaks a file
               handle; 1,000 of those and the OS refuses to open
               any more
  row order    if the gold query has no ORDER BY, SQLite could
               return the rows in any order, so penalising the
               model for a different order would be unfair
"""

import sqlite3
import time
from collections import Counter

DEFAULT_TIMEOUT = 5.0      # seconds per query
PROGRESS_STEPS = 1000      # how often SQLite asks whether to stop


def run_query(sql, db_path, timeout=DEFAULT_TIMEOUT, max_rows=10000):
    """Run one query. Never raises.

    Returns (rows, status, error) where status is one of:
        "ok"       ran and returned rows
        "empty"    no SQL to run
        "timeout"  killed after `timeout` seconds
        "error"    SQLite refused it - the message is in `error`
    """
    if not sql or not sql.strip():
        return None, "empty", "no SQL"

    con = sqlite3.connect(db_path)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")

    # SQLite has no idea what a clock is. All it can do is pause every
    # PROGRESS_STEPS instructions and ask us whether to carry on. We
    # look at the clock and answer. Returning True aborts the query.
    deadline = time.time() + timeout
    con.set_progress_handler(lambda: time.time() > deadline, PROGRESS_STEPS)

    try:
        rows = con.execute(sql).fetchmany(max_rows)
        return rows, "ok", None
    except sqlite3.OperationalError as e:
        # An aborted query reports itself as "interrupted".
        if "interrupt" in str(e).lower() or time.time() > deadline:
            return None, "timeout", f"exceeded {timeout}s"
        return None, "error", str(e)
    except sqlite3.Error as e:
        return None, "error", str(e)
    except Exception as e:                      # noqa: BLE001
        return None, "error", f"{type(e).__name__}: {e}"
    finally:
        # Always runs - normal exit, exception, or timeout. Without
        # this a crashed query leaves the file open forever.
        con.close()


def results_match(gold_rows, pred_rows, gold_sql):
    """Do two result sets count as the same answer?

    If the gold query has ORDER BY, the order is part of the answer,
    so compare in order. Otherwise SQLite was free to return the rows
    in any order, so compare ignoring order - but keeping duplicates,
    which is why this uses Counter rather than set.
    """
    if gold_rows is None or pred_rows is None:
        return False

    if "ORDER BY" in gold_sql.upper():
        return list(gold_rows) == list(pred_rows)

    try:
        return Counter(map(tuple, gold_rows)) == Counter(map(tuple, pred_rows))
    except TypeError:
        # Unhashable values (very rare). Fall back to sorted comparison.
        return sorted(map(str, gold_rows)) == sorted(map(str, pred_rows))


def score_one(pred_sql, gold_sql, db_path, timeout=DEFAULT_TIMEOUT):
    """Score one prediction. Returns a record, never raises.

    The record keeps more than right/wrong, because a single accuracy
    number tells you nothing you can act on. Knowing that 12% of
    failures were hallucinated columns and 3% were syntax errors tells
    you what to fix.

    outcome is one of:
        "correct"         ran, and the rows match
        "wrong"           ran, but the rows differ
        "error"           SQLite refused the query
        "timeout"         killed after the time limit
        "empty"           nothing usable was extracted
        "gold_failed"     the GOLD query itself failed - a benchmark
                          bug, not the model's fault. Counted apart so
                          it cannot be mistaken for a model error.
    """
    gold_rows, gold_status, gold_err = run_query(gold_sql, db_path, timeout)
    if gold_status != "ok":
        return {
            "outcome": "gold_failed",
            "pred_sql": pred_sql,
            "gold_sql": gold_sql,
            "error": f"gold query {gold_status}: {gold_err}",
            "correct": False,
        }

    pred_rows, pred_status, pred_err = run_query(pred_sql, db_path, timeout)

    if pred_status != "ok":
        return {
            "outcome": pred_status,           # error / timeout / empty
            "pred_sql": pred_sql,
            "gold_sql": gold_sql,
            "error": pred_err,
            "correct": False,
        }

    ok = results_match(gold_rows, pred_rows, gold_sql)
    return {
        "outcome": "correct" if ok else "wrong",
        "pred_sql": pred_sql,
        "gold_sql": gold_sql,
        "error": None,
        "correct": ok,
        "n_gold_rows": len(gold_rows),
        "n_pred_rows": len(pred_rows),
    }


if __name__ == "__main__":
    db = "data/spider_data/database/concert_singer/concert_singer.sqlite"
    gold = "SELECT count(*) FROM singer"

    cases = [
        ("SELECT count(*) FROM singer",            "same query"),
        ("SELECT COUNT(*) FROM singer",            "different case"),
        ("SELECT count(*) FROM stadium",           "wrong table, runs"),
        ("SELECT nmae FROM singer",                "typo'd column"),
        ("SELECT * FROM singers",                  "table does not exist"),
        ("SELECT count( FROM singer",              "broken syntax"),
        ("",                                       "nothing extracted"),
    ]
    for sql, label in cases:
        r = score_one(sql, gold, db)
        print(f"  {r['outcome']:12s} {label:24s} {r['error'] or ''}")
