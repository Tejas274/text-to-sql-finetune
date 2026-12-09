"""Single source of truth for the prompt.

Training, evaluation and inference all import from here. If the format
differs between them, the model is trained on one thing and asked
another - which fails silently, with no error, just worse results.
"""

PROMPT_TEMPLATE = """You are an expert SQL analyst. Write a single SQLite query that answers the question. Use only the tables and columns in the schema. Return only the SQL, with no explanation.

### Database schema
{schema}

### Question
{question}

### SQL
"""

# Shown to the model when its first query failed to run. Deliberately
# the same shape as PROMPT_TEMPLATE - same headings, same instruction
# style, ends on "### SQL" - so the second attempt isn't also a test of
# whether the model can cope with an unfamiliar format.
#
# The error text is the whole point. "no such column: T1.name" tells
# the model exactly what to fix; a bare "that was wrong" would not.
REPAIR_TEMPLATE = """You are an expert SQL analyst. Your previous query failed to run. Fix it using only the tables and columns in the schema. Return only the corrected SQL, with no explanation.

### Database schema
{schema}

### Question
{question}

### Your previous query
{sql}

### Error
{error}

### SQL
"""

# Generous ceiling. Generation stops at the end-of-sequence token, so a
# well-behaved model never reaches this. It only bites on a rambling one.
MAX_NEW_TOKENS = 256


def format_prompt(question, schema):
    """What the model sees. Used at training AND at inference.

    Ends right after '### SQL' so the model continues from there.
    """
    return PROMPT_TEMPLATE.format(schema=schema.strip(),
                                  question=question.strip())


def format_repair(question, schema, sql, error):
    """The second attempt, after the first query failed to run.

    Only ever used for queries that errored. A query that ran but
    returned the wrong rows looks identical to a correct one without
    the gold answer to compare against, and a deployed system does not
    have that - so retrying on "wrong" would be using the test labels
    at inference time.
    """
    return REPAIR_TEMPLATE.format(schema=schema.strip(),
                                  question=question.strip(),
                                  sql=(sql or "(no query produced)").strip(),
                                  error=str(error).strip())


def format_example(question, schema, sql):
    """A full training row: the prompt, then the query it should produce.

    One space of separation and no trailing newline, so every example
    has exactly the same shape. Inconsistent whitespace teaches the
    model that whitespace is random.
    """
    return format_prompt(question, schema) + sql.strip()


def extract_sql(text):
    """Pull the SQL out of whatever the model wrote.

    A model that got the query right but wrapped it in chatter or a
    markdown fence should still score as correct. If the extractor is
    strict, we end up measuring obedience rather than SQL skill.

    Returns the query as a string, or "" if nothing usable was found.
    """
    import re

    if not text:
        return ""

    # 1. If there is a ```sql fenced block, that is the answer.
    fence = re.search(r"```(?:sql)?\s*(.*?)```", text,
                      re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)

    # 2. Drop anything before the first SELECT or WITH. This removes
    #    preambles like "Sure! Here's the query:".
    start = re.search(r"\b(SELECT|WITH)\b", text, re.IGNORECASE)
    if not start:
        return ""
    text = text[start.start():]

    # 3. Stop at the first semicolon - the query has ended and anything
    #    after it is either a second statement or an explanation.
    semi = text.find(";")
    if semi != -1:
        text = text[:semi]

    # 4. Drop trailing prose. A SQL line either starts with a keyword
    #    or continues the previous one (a bracket, comma, operator).
    #    Anything else - "Hope that helps!" - means the query is over.
    SQL_STARTS = (
        "SELECT", "FROM", "WHERE", "GROUP", "ORDER", "HAVING", "LIMIT",
        "JOIN", "LEFT", "RIGHT", "INNER", "OUTER", "FULL", "CROSS", "ON",
        "AND", "OR", "NOT", "UNION", "INTERSECT", "EXCEPT", "AS", "WITH",
        "CASE", "WHEN", "THEN", "ELSE", "END", "DISTINCT", "OFFSET",
    )
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            if lines:            # blank line after some SQL ends it
                break
            continue
        if lines:                # already collecting - is this still SQL?
            first = stripped.split()[0].upper().strip("(),")
            looks_like_sql = (
                first in SQL_STARTS
                or stripped[0] in "(),*"
                or lines[-1].rstrip().endswith((",", "(", "=", "<", ">"))
            )
            if not looks_like_sql:
                break
        lines.append(line)

    # 5. Collapse all whitespace to single spaces. SQL does not care,
    #    and it makes comparison and logging easier to read.
    return " ".join(" ".join(lines).split())


if __name__ == "__main__":
    tests = [
        "SELECT count(*) FROM singer",
        "```sql\nSELECT count(*) FROM singer\n```",
        "Sure! Here's the query:\nSELECT count(*) FROM singer\nHope that helps!",
        "SELECT count(*) FROM singer;\nSELECT * FROM stadium;",
        "SELECT a, b\nFROM t\nWHERE x > 1\n\nThis counts the rows.",
        "I'm not sure how to answer that.",
    ]
    for t in tests:
        print(repr(extract_sql(t)))
