# In-process search benchmarks

Side-by-side BM25 benchmark of in-process search libraries: tantivy-py, SQLite FTS5,
bm25s, rank_bm25, DuckDB `fts` and DuckDB `tantivy`. The script is `bm25_benchmark.py`.

## Setup

- Corpus: 100,000 synthetic documents x 60 words, Zipf word frequencies, vocabulary of 20,000 words.
- Queries: 300 queries with 2 content words each (no stopwords). Each method returns the top 10.
- rank_bm25 is timed on 20 queries only, because it scores every document per query.
- Check: for the first 20 queries, every hit must contain at least one query term,
  and each method must return min(10, number of matching documents) hits.

Run:

```bash
pip install bm25s rank_bm25 tantivy duckdb numpy scipy
python bm25_benchmark.py --docs 100000 --queries 300
```

## Results (2026-12-12)

Environment: Python 3.13.18, Linux x86_64, 4 CPUs, SQLite 3.53.1, tantivy 0.27.0,
bm25s 0.3.17, rank-bm25 0.2.2, duckdb 2.0.1, numpy 2.5.5, scipy 1.18.1.

| Method | Indexing (s) | Avg. query (ms) | Check | Note |
|---|---|---|---|---|
| tantivy-py | 0.58 | 0.062 | ok | |
| SQLite FTS5 | 1.67 | 1.062 | ok | |
| bm25s | 4.51 | 2.789 | ok | |
| rank_bm25 | 2.27 | 49.110 | ok | 20 queries |
| DuckDB fts | skipped | | | extension download blocked |
| DuckDB tantivy | skipped | | | extension download blocked |

Observations:

- tantivy-py has the fastest indexing (0.58 s) and the fastest queries (0.062 ms),
  about 17x faster per query than SQLite FTS5 and 45x faster than bm25s.
- bm25s has the slowest indexing of the four (4.51 s), including tokenization.
- rank_bm25 needs 49 ms per query, about 800x slower than tantivy-py, because it has no inverted index.
- All four methods pass the correctness check.
- Each value comes from one run on a shared cloud container. Expect variation between runs.

### DuckDB: not measured

The benchmark ran in a sandbox whose network policy blocks `extensions.duckdb.org`
and `community-extensions.duckdb.org`. Both `INSTALL` and the `curl` fallback failed
with HTTP 403 from the proxy, so the DuckDB `fts` and `tantivy` extensions could not be loaded.
To measure them, run the script on a machine with access to these two hosts.

Raw output: `results.json`, `results.md`.
