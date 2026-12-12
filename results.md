100,000 documents x 60 words, 300 queries, top 10

| Method | Indexing (s) | Avg. query (ms) | Check | Note |
|---|---|---|---|---|
| tantivy-py | 0.58 | 0.062 | ok |  |
| SQLite FTS5 | 1.67 | 1.062 | ok |  |
| bm25s | 4.51 | 2.789 | ok |  |
| rank_bm25 | 2.27 | 49.11 | ok | (20 queries) |
| duckdb_fts | skipped | | | INSTALL failed (IO Error: Failed to download extension "fts" at URL "http://); curl https://extensions.duckdb.org/v2.0.1/linux_amd64/fts.duc |
| duckdb_tantivy | skipped | | | INSTALL failed (IO Error: Failed to download extension "tantivy" at URL "htt); curl https://community-extensions.duckdb.org/v2.0.1/linux_amd |
