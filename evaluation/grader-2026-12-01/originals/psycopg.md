## Record instrument readings in a PostgreSQL transaction

A laboratory service receives an instrument label and a numeric reading. Store these as distinct columns so later queries can filter by instrument and order by value. Psycopg opens the PostgreSQL connection, adapts the Python values and executes the statements. Passing values as parameters keeps labels containing apostrophes separate from the SQL text.

This self-contained example uses a temporary table in a PostgreSQL database that you control. Set PG_DSN to your connection string locally. The temporary table is scoped to the connection and the driver commits on successful exit from its connection context. A raised exception causes a rollback.

```python
import os
import psycopg

with psycopg.connect(os.environ["PG_DSN"]) as conn:
    with conn.cursor() as cursor:
        cursor.execute("CREATE TEMP TABLE readings (instrument text, level integer)")
        cursor.executemany(
            "INSERT INTO readings (instrument, level) VALUES (%s, %s)",
            [("west dial", 18), ("west dial", 22), ("east dial", 31)],
        )
        cursor.execute(
            "SELECT level FROM readings WHERE instrument = %s ORDER BY level",
            ("west dial",),
        )
        assert cursor.fetchall() == [(18,), (22,)]
```

## Choose the right retrieval pattern

For a small measurement report, fetchall returns a list of rows; an empty result yields an empty list. For a very large export, use a named server-side cursor and iterate within the transaction so the client can retrieve results in batches. Psycopg supplies database access. A running PostgreSQL server and the right database permissions are prerequisites for executing this example. Neither is needed to search this evidence in LibLens.
