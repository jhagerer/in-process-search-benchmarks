"""Side-by-side BM25 benchmark: tantivy-py, SQLite FTS5, bm25s, rank_bm25,
DuckDB fts (core extension) and DuckDB tantivy (community extension).

Install:  pip install bm25s rank_bm25 tantivy duckdb numpy scipy
Run:      python bm25_benchmark.py [--docs 100000] [--queries 300]
Output:   console table, results.json, results.md

All methods get the same synthetic corpus (Zipf word frequencies) and the same
queries (2 content words, stopwords already removed) and return the top 10.
DuckDB extensions: first the normal INSTALL; if that fails, the extension file
is downloaded over HTTPS with curl from the official DuckDB repository and
installed from the local file. DuckDB's signature check stays on.
"""
import argparse, gzip, json, os, random, shutil, sqlite3, subprocess, sys, tempfile, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--docs", type=int, default=100_000)
ap.add_argument("--doc-len", type=int, default=60)
ap.add_argument("--queries", type=int, default=300)
ap.add_argument("--slow-queries", type=int, default=20, help="queries for rank_bm25")
args = ap.parse_args()
K, N_CHECK = 10, 20
WORK = tempfile.mkdtemp(prefix="bm25bench_")

# ---------------------------------------------------------------- corpus
random.seed(0); rng = np.random.default_rng(0)
STOP = ["the","of","and","to","a","in","is","it","that","for","on","was","with","as","be",
        "at","by","this","are","or","from","an","but","not","have","has","had","were","which","their"]
V = 20_000
vocab = STOP + [f"w{i}" for i in range(V - len(STOP))]
p = 1.0 / np.arange(1, V + 1); p /= p.sum()
ids = rng.choice(V, size=(args.docs, args.doc_len), p=p)
docs = [" ".join(vocab[j] for j in row) for row in ids]
doc_sets = [set(d.split()) for d in docs]
mid = vocab[200:3000]
queries = [f"{random.choice(mid)} {random.choice(mid)}" for _ in range(args.queries)]
results, problems = [], []

def record(name, t_idx, t_q, n_q, hits, note=""):
    """hits = list of doc-id lists (0-based) for the first N_CHECK queries."""
    bad = 0
    for q, h in zip(queries, hits):
        terms = set(q.split())
        n_match = sum(1 for s in doc_sets if s & terms) if len(hits) <= N_CHECK else None
        if any(not (doc_sets[i] & terms) for i in h): bad += 1
        elif n_match is not None and len(h) < min(K, n_match): bad += 1
    ok = "ok" if bad == 0 else f"{bad}/{len(hits)} queries wrong"
    if bad: problems.append(name)
    ms = t_q / n_q * 1000
    results.append({"method": name, "index_s": round(t_idx, 2), "query_ms": round(ms, 3),
                    "queries_timed": n_q, "check": ok, "note": note})
    print(f"{name:16s} index {t_idx:7.2f} s | query {ms:9.3f} ms | check {ok}  {note}", flush=True)

def skip(name, err):
    msg = str(err).strip().splitlines()[0][:140] if str(err).strip() else type(err).__name__
    results.append({"method": name, "skipped": msg})
    print(f"{name:16s} SKIPPED: {msg}", flush=True)

def timed(fn):
    t = time.perf_counter(); out = fn(); return out, time.perf_counter() - t

# ---------------------------------------------------------------- tantivy-py
def bench_tantivy():
    import tantivy
    path = os.path.join(WORK, "tantivy"); os.makedirs(path)
    def build():
        sb = tantivy.SchemaBuilder()
        sb.add_text_field("body", stored=False)
        sb.add_integer_field("id", stored=True, fast=True)
        idx = tantivy.Index(sb.build(), path=path)
        w = idx.writer(heap_size=200_000_000)
        for i, d in enumerate(docs):
            w.add_document(tantivy.Document(body=d, id=i))
        w.commit(); w.wait_merging_threads(); idx.reload()
        return idx
    idx, t_idx = timed(build)
    s = idx.searcher()
    search = lambda q: s.search(idx.parse_query(q, ["body"]), K)
    _, t_q = timed(lambda: [search(q) for q in queries])
    hits = [[s.doc(a)["id"][0] for _, a in search(q).hits] for q in queries[:N_CHECK]]
    record("tantivy-py", t_idx, t_q, len(queries), hits)

# ---------------------------------------------------------------- SQLite FTS5
def bench_fts5():
    db = os.path.join(WORK, "fts5.db")
    def build():
        con = sqlite3.connect(db, isolation_level=None)
        con.execute("CREATE VIRTUAL TABLE docs USING fts5(body)")
        con.execute("BEGIN")
        con.executemany("INSERT INTO docs(rowid, body) VALUES (?, ?)", enumerate(docs))
        con.execute("COMMIT")
        con.execute("INSERT INTO docs(docs) VALUES('optimize')")
        return con
    con, t_idx = timed(build)
    sql = "SELECT rowid FROM docs WHERE docs MATCH ? ORDER BY rank LIMIT ?"
    search = lambda q: con.execute(sql, (" OR ".join(f'"{t}"' for t in q.split()), K)).fetchall()
    _, t_q = timed(lambda: [search(q) for q in queries])
    hits = [[r[0] for r in search(q)] for q in queries[:N_CHECK]]
    record("SQLite FTS5", t_idx, t_q, len(queries), hits)

# ---------------------------------------------------------------- bm25s
def bench_bm25s():
    import bm25s
    tok = lambda x: bm25s.tokenize(x, stopwords=None, show_progress=False)
    def build():
        r = bm25s.BM25(); r.index(tok(docs), show_progress=False); return r
    r, t_idx = timed(build)
    search = lambda q: r.retrieve(tok([q]), k=K, show_progress=False)
    _, t_q = timed(lambda: [search(q) for q in queries])
    hits = []
    for q in queries[:N_CHECK]:
        res = search(q)
        docs_ids, scores = res.documents[0], res.scores[0]
        hits.append([int(i) for i, s in zip(docs_ids, scores) if s > 0])
    record("bm25s", t_idx, t_q, len(queries), hits)

# ---------------------------------------------------------------- rank_bm25
def bench_rank_bm25():
    from rank_bm25 import BM25Okapi
    bm, t_idx = timed(lambda: BM25Okapi([d.split() for d in docs]))
    def search(q):
        sc = bm.get_scores(q.split()); top = np.argsort(sc)[::-1][:K]
        return [int(i) for i in top if sc[i] > 0]
    qs = queries[:args.slow_queries]
    _, t_q = timed(lambda: [search(q) for q in qs])
    hits = [search(q) for q in queries[:min(N_CHECK, args.slow_queries)]]
    record("rank_bm25", t_idx, t_q, len(qs), hits, f"({len(qs)} queries)")

# ---------------------------------------------------------------- DuckDB helpers
def duckdb_load_extension(con, name, community):
    try:
        con.execute(f"INSTALL {name}{' FROM community' if community else ''}; LOAD {name};")
        return "INSTALL"
    except Exception as first_err:
        import duckdb
        ver = "v" + duckdb.__version__.lstrip("v")
        plat = con.execute("PRAGMA platform").fetchone()[0]
        host = "community-extensions.duckdb.org" if community else "extensions.duckdb.org"
        url = f"https://{host}/{ver}/{plat}/{name}.duckdb_extension.gz"
        gz = os.path.join(WORK, f"{name}.duckdb_extension.gz")
        out = gz[:-3]
        r = subprocess.run(["curl", "-fsSL", "-o", gz, url], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"INSTALL failed ({str(first_err).splitlines()[0][:60]}); "
                               f"curl {url}: {r.stderr.strip()[:80]}")
        with gzip.open(gz, "rb") as f_in, open(out, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        con.execute(f"INSTALL '{out}'; LOAD {name};")   # signature check stays on
        return "curl + local INSTALL"

def duckdb_with_docs(name):
    import duckdb
    con = duckdb.connect(os.path.join(WORK, f"{name}.duckdb"))
    con.execute("CREATE TABLE docs(id BIGINT PRIMARY KEY, body VARCHAR)")
    con.execute("INSERT INTO docs SELECT unnest(range(?)) AS id, unnest(?::VARCHAR[]) AS body",
                [len(docs), docs])
    return con

def fn_type(con, name):
    rows = con.execute("SELECT DISTINCT function_type FROM duckdb_functions() WHERE function_name = ?",
                       [name]).fetchall()
    return {r[0] for r in rows}

def call(con, name, arglist, params):
    """Call a table or scalar function, whichever the extension defines."""
    types = fn_type(con, name)
    if not types:
        raise RuntimeError(f"function {name} not found in this extension version")
    sql = (f"SELECT * FROM {name}({arglist})" if "table" in types
           else f"SELECT {name}({arglist})")
    return con.execute(sql, params).fetchall()

# ---------------------------------------------------------------- DuckDB fts
def bench_duckdb_fts():
    con = duckdb_with_docs("duckdb_fts")
    how = duckdb_load_extension(con, "fts", community=False)
    # no stemming, no stopwords, digits kept: same tokens as the other methods
    _, t_idx = timed(lambda: con.execute(
        "PRAGMA create_fts_index('docs', 'id', 'body', stemmer='none', stopwords='none', "
        "ignore='(\\.|[^a-z0-9])+')"))
    sql = ("SELECT id FROM (SELECT id, fts_main_docs.match_bm25(id, ?) AS score FROM docs) "
           "WHERE score IS NOT NULL ORDER BY score DESC LIMIT ?")
    search = lambda q: con.execute(sql, [q, K]).fetchall()
    _, t_q = timed(lambda: [search(q) for q in queries])
    hits = [[r[0] for r in search(q)] for q in queries[:N_CHECK]]
    record("DuckDB fts", t_idx, t_q, len(queries), hits, f"(extension via {how})")

# ---------------------------------------------------------------- DuckDB tantivy
def bench_duckdb_tantivy():
    con = duckdb_with_docs("duckdb_tantivy")
    how = duckdb_load_extension(con, "tantivy", community=True)
    # Mode A: persistent named index (tantivy_create_index / tantivy_search_index)
    try:
        _, t_idx = timed(lambda: call(con, "tantivy_create_index",
            "'bench', 'docs', id_column := 'id', text_column := 'body'", []))
        search = lambda q: call(con, "tantivy_search_index", "'bench', ?, top_k := ?", [q, K])
        _, t_q = timed(lambda: [search(q) for q in queries])
        hits = [[r[0] for r in search(q)] for q in queries[:N_CHECK]]
        record("DuckDB tantivy", t_idx, t_q, len(queries), hits,
               f"(named index; extension via {how})")
    except Exception as e:
        skip("DuckDB tantivy", e)
    # Mode B: ad-hoc bm25_search on the table (may rebuild per call)
    try:
        search = lambda q: call(con, "bm25_search",
            "'docs', ?, id_column := 'id', text_column := 'body', top_k := ?", [q, K])
        _, t_first = timed(lambda: search(queries[0]))
        n = min(len(queries), 30)
        _, t_q = timed(lambda: [search(q) for q in queries[:n]])
        hits = [[r[0] for r in search(q)] for q in queries[:min(N_CHECK, n)]]
        record("DuckDB tantivy (bm25_search)", t_first, t_q, n, hits,
               f"(index time = first call; {n} queries)")
    except Exception as e:
        skip("DuckDB tantivy (bm25_search)", e)

# ---------------------------------------------------------------- run
if __name__ == "__main__":
    import platform
    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "cpus": os.cpu_count(), "sqlite": sqlite3.sqlite_version}
    for mod in ("tantivy", "bm25s", "rank_bm25", "duckdb", "numpy", "scipy"):
        try:
            from importlib.metadata import version; env[mod] = version(mod.replace("_", "-"))
        except Exception: env[mod] = "not installed"
    print(json.dumps(env))
    print(f"{args.docs:,} docs x {args.doc_len} words, {args.queries} queries, top {K}\n")
    for fn in (bench_tantivy, bench_fts5, bench_bm25s, bench_rank_bm25,
               bench_duckdb_fts, bench_duckdb_tantivy):
        try:
            fn()
        except Exception as e:
            skip(fn.__name__[6:], e)
    shutil.rmtree(WORK, ignore_errors=True)

    json.dump({"env": env, "params": vars(args), "results": results},
              open("results.json", "w"), indent=2)
    with open("results.md", "w") as f:
        f.write(f"{args.docs:,} documents x {args.doc_len} words, {args.queries} queries, top {K}\n\n")
        f.write("| Method | Indexing (s) | Avg. query (ms) | Check | Note |\n|---|---|---|---|---|\n")
        for r in sorted(results, key=lambda r: r.get("query_ms", float("inf"))):
            if "skipped" in r:
                f.write(f"| {r['method']} | skipped | | | {r['skipped']} |\n")
            else:
                f.write(f"| {r['method']} | {r['index_s']} | {r['query_ms']} | {r['check']} | {r['note']} |\n")
    print("\nWrote results.json and results.md")
    sys.exit(1 if problems else 0)
