"""
LogSeek: learned time index for server logs, using per-bucket linear regression.

Usage
  python test_1.py generate  server.log [--append-out new_lines.log] [--force]
  python test_1.py build     server.log [--bucket 256]
  python test_1.py demo      server.log [--bucket 256]
  python test_1.py query     server.log --date 2026-11-10 --start 12:15:00 --end 12:16:00 [--all] [--bucket 256]
  python test_1.py trace     server.log --time "2026-11-10 12:15:00.575" [--bucket 256]
  python test_1.py append    server.log new_lines.log [--bucket 256]
  python test_1.py benchmark server.log

Requirements: pip install numpy matplotlib
"""
import argparse
import os
import sqlite3
import time

import numpy as np

SEED = 42
DEFAULT_BUCKET = 256     # lines per bucket
PARSE_CHUNK = 64 << 20   # bytes parsed per pass, so large logs fit in memory
ERROR_TAG = np.frombuffer(b"ERROR", dtype=np.uint8)


# =====================================================================
# 1. PARSING
# =====================================================================

def parse_log_bytes(buf, base_offset=0):
    """Returns (timestamps in ms, byte offset of each line, ERROR flag per line)."""
    if buf.size == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=bool),
        )

    nl = np.flatnonzero(buf == 10)
    if nl.size == 0:
        starts = np.array([0], dtype=np.int64)
        ends = np.array([buf.size], dtype=np.int64)
    elif nl[-1] == buf.size - 1:
        starts = np.concatenate(([0], nl[:-1] + 1)).astype(np.int64)
        ends = nl.astype(np.int64)
    else:
        starts = np.concatenate(([0], nl + 1)).astype(np.int64)
        ends = np.concatenate((nl, [buf.size])).astype(np.int64)

    if np.any((ends - starts) < 29):
        raise ValueError(
            "every line must be at least 29 bytes ('YYYY-MM-DD HH:MM:SS.mmm LEVEL')"
        )

    raw = buf[starts[:, None] + np.arange(23)].copy()
    if not np.all(raw[:, 10] == ord(" ")):
        raise ValueError("lines must start with 'YYYY-MM-DD HH:MM:SS.mmm'")
    raw[:, 10] = ord("T")
    ts = raw.view("S23").ravel().astype("U23").astype("datetime64[ms]").astype(np.int64)

    level = buf[starts[:, None] + 24 + np.arange(5)]
    is_err = np.all(level == ERROR_TAG, axis=1)
    return ts, starts + base_offset, is_err


def parse_log_file(path, chunk=PARSE_CHUNK):
    """
    Parses a log in chunks so large files don't need one huge temporary buffer.
    Returns (timestamps, line byte offsets, ERROR flags, file size).
    """
    ts_parts, off_parts, err_parts = [], [], []
    pos = 0
    with open(path, "rb") as f:
        while True:
            data = f.read(chunk)
            if not data:
                break
            if not data.endswith(b"\n"):
                data += f.readline()          # finish partial line at chunk boundary
            buf = np.frombuffer(data, dtype=np.uint8)
            ts, offs, err = parse_log_bytes(buf, base_offset=pos)
            if ts.size:
                ts_parts.append(ts)
                off_parts.append(offs)
                err_parts.append(err)
            pos += len(data)
    if not ts_parts:
        raise ValueError(f"'{path}' is empty")
    ts = np.concatenate(ts_parts)
    if np.any(np.diff(ts) < 0):
        raise ValueError("log must be in time order")
    return ts, np.concatenate(off_parts), np.concatenate(err_parts), pos


# =====================================================================
# 2. SEARCH HELPERS (FOR PROBE COUNTING & BASELINE COMPARISONS)
# =====================================================================

def _bsearch_probes(arr, t, lo, hi):
    """Half-open [lo, hi) binary search for lower_bound(t); returns (index, probes)."""
    probes = 0
    while lo < hi:
        m = (lo + hi) >> 1
        probes += 1
        if arr[m] < t:
            lo = m + 1
        else:
            hi = m
    return lo, probes


def _interp_search_probes(arr, t):
    """Exact global interpolation search for lower_bound(t); returns (index, probes)."""
    n = arr.size
    if n == 0 or t <= arr[0]:
        return 0, 1
    if t > arr[n - 1]:
        return n, 1

    # Invariant: arr[lo] < t <= arr[hi]
    lo, hi = 0, n - 1
    probes = 0
    while hi - lo > 1:
        probes += 1
        span = int(arr[hi] - arr[lo])
        pos = lo + int((t - int(arr[lo])) * (hi - lo) // span)
        if pos <= lo:
            pos = lo + 1
        elif pos >= hi:
            pos = hi - 1

        if arr[pos] < t:
            lo = pos
        else:
            hi = pos
    return hi, probes


def _jump_search_probes(arr, t):
    """Exact jump search (step = sqrt(n)) for lower_bound(t); returns (index, probes)."""
    n = arr.size
    if n == 0 or t <= arr[0]:
        return 0, 1
    if t > arr[n - 1]:
        return n, 1

    step = max(1, int(np.sqrt(n)))
    probes = 0
    prev = 0
    curr = step
    while curr < n:
        probes += 1
        if arr[curr] >= t:
            break
        prev = curr
        curr += step

    hi = min(curr, n - 1)
    for i in range(prev, hi + 1):
        probes += 1
        if arr[i] >= t:
            return i, probes
    return n, probes


# =====================================================================
# 3. THE INDEX: ONE LINEAR REGRESSION PER BUCKET
# =====================================================================

def _fit_slice(ts, start_line, L):
    """Fits closed-form OLS lines for buckets starting at start_line."""
    n = ts.size
    starts = np.arange(start_line, n, L, dtype=np.int64)
    ends = np.append(starts[1:], n).astype(np.int64)         # exclusive
    counts = ends - starts
    K = starts.size
    seg = np.repeat(np.arange(K), counts)
    sub_ts = ts[start_line:n]
    last_ts = ts[ends - 1]                                   # exact upper timestamp per bucket

    # Coordinates relative to each bucket's last timestamp and first line index.
    dx = (sub_ts - last_ts[seg]).astype(np.float64)
    dy = (np.arange(start_line, n, dtype=np.int64) - starts[seg]).astype(np.float64)

    # Centered sums avoid floating-point cancellation even for large bucket sizes.
    cnt = counts.astype(np.float64)
    rel_starts = starts - start_line
    mx = np.add.reduceat(dx, rel_starts) / cnt
    my = np.add.reduceat(dy, rel_starts) / cnt
    dx_c = dx - mx[seg]
    dy_c = dy - my[seg]
    cxx = np.add.reduceat(dx_c * dx_c, rel_starts)
    cxy = np.add.reduceat(dx_c * dy_c, rel_starts)

    ok = cxx > 1e-9                                          # flat buckets get slope 0
    slope = np.where(ok, cxy / np.where(ok, cxx, 1.0), 0.0)
    icpt = my - slope * mx

    # Largest prediction error per bucket, measured on its own lines.
    pred = np.floor(icpt[seg] + slope[seg] * dx + 0.5)
    err = np.maximum.reduceat(np.abs(pred - dy), rel_starts).astype(np.int64)
    return starts, ends, last_ts, slope, icpt, err


class LogSeekIndex:
    def __init__(self, ts, offsets, is_err, size, bucket_len=DEFAULT_BUCKET):
        self.ts = np.asarray(ts, dtype=np.int64)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.is_err = np.asarray(is_err, dtype=bool)
        self.size = int(size)
        self.set_bucket(bucket_len)

    def set_bucket(self, bucket_len):
        if bucket_len < 2:
            raise ValueError("bucket size must be at least 2 lines")
        self.L = int(bucket_len)
        self._fit()

    def _fit(self):
        """Fits one least-squares line per bucket in one vectorized pass."""
        (
            self.starts,
            self.ends,
            self.last_ts,
            self.slope,
            self.icpt,
            self.err,
        ) = _fit_slice(self.ts, 0, self.L)
        self.K = self.starts.size

    def index_bytes(self):
        """Stored model state: last timestamp, slope, intercept, error per bucket.
        Bucket start positions are implicit (bucket k starts at line k * L)."""
        return int(
            self.last_ts.nbytes + self.slope.nbytes
            + self.icpt.nbytes + self.err.nbytes
        )

    def lower_bound(self, t):
        """
        For each timestamp in t: index of the first line with timestamp >= t.
        Returns (indices, window sizes searched, number of full-file fallbacks).
        """
        t = np.asarray(t, dtype=np.int64)
        n = self.ts.size
        ts = self.ts

        # Route to the first bucket whose last_ts >= t (handles boundary duplicates cleanly).
        k = np.searchsorted(self.last_ts, t, side="left")
        in_range = k < self.K
        k_safe = np.minimum(k, self.K - 1)

        st = self.starts[k_safe]
        en = self.ends[k_safe]
        dt = (t - self.last_ts[k_safe]).astype(np.float64)
        raw_pred = st + np.floor(self.icpt[k_safe] + self.slope[k_safe] * dt + 0.5)
        pred = np.clip(raw_pred, st, en).astype(np.int64)    # clip before int64 cast
        e = self.err[k_safe]
        lo = np.clip(pred - e - 1, st, en)
        hi = np.clip(pred + e + 1, lo, en)

        out = np.empty(t.size, np.int64)
        win = np.empty(t.size, np.int64)
        fallbacks = 0
        for q in range(t.size):
            if not in_range[q]:
                out[q] = n
                win[q] = 0
                continue
            tq = t[q]
            l, h = int(lo[q]), int(hi[q])
            i = l + int(np.searchsorted(ts[l:h], tq, side="left"))
            # Verify: i must be the exact lower bound. If not, search the whole file.
            if not ((i == n or ts[i] >= tq) and (i == 0 or ts[i - 1] < tq)):
                i = int(np.searchsorted(ts, tq, side="left"))
                fallbacks += 1
            out[q] = i
            win[q] = h - l
        return out, win, fallbacks

    def span(self, t_lo, t_hi):
        """Line range [a, b) with t_lo <= timestamp <= t_hi (inclusive)."""
        idx, _, _ = self.lower_bound(np.array([t_lo, t_hi + 1], dtype=np.int64))
        return int(idx[0]), int(idx[1])

    def read_lines(self, log_path, a, b, fh=None):
        """Lines a..b-1, read with one seek and one read of their byte range."""
        if a >= b:
            return [], 0
        lo = int(self.offsets[a]) if a < self.offsets.size else self.size
        hi = int(self.offsets[b]) if b < self.offsets.size else self.size
        if fh is not None:
            fh.seek(lo)
            blob = fh.read(hi - lo)
        else:
            with open(log_path, "rb") as f:
                f.seek(lo)
                blob = f.read(hi - lo)
        raw_lines = blob.split(b"\n")
        if raw_lines and raw_lines[-1] == b"":
            raw_lines.pop()
        lines = [ln.rstrip(b"\r") for ln in raw_lines]
        if len(lines) != b - a:
            raise RuntimeError("index does not match the log; run 'build' again")
        return lines, hi - lo

    def append(self, log_path, new_path):
        """Appends lines to the log, then incrementally refits only affected tail buckets."""
        new = np.fromfile(new_path, dtype=np.uint8)
        if new.size == 0:
            return 0
        if new[-1] != 10:
            new = np.append(new, np.uint8(10))
        if self.size > 0:
            with open(log_path, "rb") as f:
                f.seek(self.size - 1)
                if f.read(1) != b"\n":
                    raise ValueError("log does not end with a newline; cannot append safely")
        ts_new, off_new, err_new = parse_log_bytes(new, base_offset=self.size)
        if ts_new.size == 0:
            return 0
        if self.ts.size > 0 and ts_new[0] < self.ts[-1]:
            raise ValueError("appended lines must not be older than the log")
        with open(log_path, "ab") as f:
            f.write(new.tobytes())

        old_n = self.ts.size
        keep_k = old_n // self.L
        start_line = keep_k * self.L

        self.ts = np.concatenate([self.ts, ts_new])
        self.offsets = np.concatenate([self.offsets, off_new])
        self.is_err = np.concatenate([self.is_err, err_new])
        self.size += new.size

        s, e, lt, sl, ic, er = _fit_slice(self.ts, start_line, self.L)
        self.starts = np.concatenate([self.starts[:keep_k], s])
        self.ends = np.concatenate([self.ends[:keep_k], e])
        self.last_ts = np.concatenate([self.last_ts[:keep_k], lt])
        self.slope = np.concatenate([self.slope[:keep_k], sl])
        self.icpt = np.concatenate([self.icpt[:keep_k], ic])
        self.err = np.concatenate([self.err[:keep_k], er])
        self.K = self.starts.size
        return ts_new.size

    def save(self, cache_path, log_path):
        """Caches parsed log data. The bucket models are refitted on load (fast)."""
        np.savez(
            cache_path,
            ts=self.ts, offsets=self.offsets, is_err=self.is_err,
            size=self.size, log_mtime=int(os.path.getmtime(log_path)),
        )


def index_path(log_path):
    return log_path + ".loglearn.npz"


def open_index(log_path, rebuild=False, bucket=DEFAULT_BUCKET):
    cache = index_path(log_path)
    if not rebuild and os.path.exists(cache):
        z = np.load(cache)
        if (int(z["size"]) == os.path.getsize(log_path)
                and int(z["log_mtime"]) == int(os.path.getmtime(log_path))):
            return LogSeekIndex(
                z["ts"], z["offsets"], z["is_err"], int(z["size"]),
                bucket_len=bucket,
            )

    ts, offs, err, size = parse_log_file(log_path)
    ix = LogSeekIndex(ts, offs, err, size, bucket_len=bucket)
    ix.save(cache, log_path)
    return ix


# =====================================================================
# 4. COMMANDS
# =====================================================================

def describe(ix):
    n = ix.ts.size
    worst = int(ix.err.argmax())
    print(f"Lines: {n:,} | file: {ix.size / 1e6:.1f} MB | "
          f"buckets: {ix.K:,} ({ix.L} lines each)")
    print(f"Per-bucket error: median {np.median(ix.err):.0f} lines, "
          f"worst {int(ix.err.max()):,} lines (bucket {worst})")
    print(f"Index size: {ix.index_bytes() / 1024:.1f} KB")


def demo(ix):
    rng = np.random.default_rng(SEED)
    n = ix.ts.size
    base = ix.ts[rng.integers(0, n, 3000)]
    probe = np.concatenate([base, base + 1, base - 1])       # hits and misses
    got, win, fb = ix.lower_bound(probe)
    want = np.searchsorted(ix.ts, probe, side="left")
    assert np.array_equal(got, want), "index returned a wrong line"

    describe(ix)
    print(f"\nExact check: {probe.size:,} lookups (hits and misses) match numpy.searchsorted")
    print(f"Lookups that needed the full-file fallback: {fb}")
    print(f"Average search window: {win.mean():.1f} lines")


def query(ix, log_path, args):
    lo = clock_ms(args.date, args.start, 0)
    hi = clock_ms(args.date, args.end, 999)
    a, b = ix.span(lo, hi)
    lines, nbytes = ix.read_lines(log_path, a, b)
    if not args.all:
        keep = ix.is_err[a:b]
        lines = [ln for ln, k in zip(lines, keep) if k]

    what = "lines" if args.all else "ERROR lines"
    print(f"{len(lines):,} {what} from {args.start} to {args.end} on {args.date}")
    print(f"Read {nbytes / 1024:.1f} KB of {ix.size / 1e6:.1f} MB")
    for ln in lines[:20]:
        print(ln.decode("utf-8", "replace"))
    if len(lines) > 20:
        print(f"... {len(lines) - 20:,} more")


def trace(ix, log_path, time_str):
    """Prints each step of one lookup so the answer can be explained and checked."""
    t_ms = int(np.datetime64(time_str.replace(" ", "T"), "ms").astype(np.int64))

    # Step 1: route to a bucket
    k, route_probes = _bsearch_probes(ix.last_ts, t_ms, 0, ix.K)
    print(f"Step 1  query time        : {time_str} ({t_ms} ms)")
    if k == ix.K:
        print(f"        past end of log   : {route_probes} routing probes")
        print("\nAnswer: no line at or after this time (past the end of the log)")
        return

    st, en = int(ix.starts[k]), int(ix.ends[k])
    print(f"        bucket {k} holds lines {st}..{en - 1}, "
          f"last timestamp {int(ix.last_ts[k])} ({route_probes} routing probes)")

    # Step 2: predict a position with that bucket's line
    dt = float(t_ms - ix.last_ts[k])
    raw_pred = st + np.floor(ix.icpt[k] + ix.slope[k] * dt + 0.5)
    pred = int(np.clip(raw_pred, st, en))
    e = int(ix.err[k])
    print(f"Step 2  predicted line    : {pred} "
          f"(slope {ix.slope[k]:.6f}, intercept {ix.icpt[k]:.1f})")

    # Step 3: search window
    lo = min(max(pred - e - 1, st), en)
    hi = min(max(pred + e + 1, lo), en)
    print(f"Step 3  search window     : lines {lo}..{max(lo, hi - 1)} "
          f"({hi - lo} lines, bucket error {e})")

    # Step 4: binary search inside the window
    i, probes = _bsearch_probes(ix.ts, t_ms, lo, hi)
    print(f"Step 4  local b-search    : {probes} data-array comparisons")

    # Step 5: verify
    n = ix.ts.size
    ok = (i == n or ix.ts[i] >= t_ms) and (i == 0 or ix.ts[i - 1] < t_ms)
    print(f"Step 5  verification      : {'passed' if ok else 'FAILED, full-file search needed'}")

    # Result
    if i < n:
        line_bytes = ix.read_lines(log_path, i, i + 1)[0][0]
        print(f"\nAnswer: line index {i} (line number {i + 1} in the file)")
        print(f"        timestamp {int(ix.ts[i])}")
        print(f"        {line_bytes.decode('utf-8', 'replace')}")
    else:
        print("\nAnswer: no line at or after this time (past the end of the log)")


def clock_ms(date, hms, ms):
    return int(np.datetime64(f"{date}T{hms}.{ms:03d}", "ms").astype(np.int64))


def generate_synthetic_logs(log_path, append_path=None, n_main=200_000, n_append=20_000,
                            force=False):
    """Generates server.log (diurnal wave + bursts) and optional new_lines.log."""
    for p in [log_path] + ([append_path] if append_path else []):
        if os.path.exists(p) and not force:
            raise SystemExit(f"'{p}' already exists; pass --force to overwrite it")

    rng = np.random.default_rng(SEED)
    total = n_main + (n_append if append_path else 0)

    # Diurnal traffic rate (sinusoidal wave) with exponential noise.
    # Average gap ~60 ms so 200k lines starting at 12:00:00 span past 15:00:00.
    phase = np.linspace(0, 3 * np.pi, total)
    base_gaps = (60.0 + 40.0 * np.sin(phase)).astype(np.float64)
    noise = rng.exponential(scale=1.0, size=total)
    gaps = np.maximum(1, np.rint(base_gaps * noise)).astype(np.int64)

    # Five intense traffic bursts (gaps of 0-1 ms)
    for burst_center in np.linspace(20_000, total - 15_000, 5, dtype=int):
        gaps[burst_center: burst_center + 1500] = rng.integers(0, 2, size=1500)

    start_epoch = int(np.datetime64("2026-11-10T12:00:00.000", "ms").astype(np.int64))
    ts_ms = start_epoch + np.cumsum(gaps)
    dt_strs = ts_ms.astype("datetime64[ms]").astype("U23")
    dt_strs = np.char.replace(dt_strs, "T", " ")

    levels = rng.choice(["INFO ", "WARN ", "ERROR"], size=total, p=[0.82, 0.10, 0.08])
    msgs = [
        "GET /api/v1/auth 200 OK",
        "POST /api/v2/checkout 502 Bad Gateway",
        "DB connection pool timeout on replica-3",
        "TLS handshake completed in 4ms",
    ]

    def _write_slice(path, lo, hi):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for i in range(lo, hi):
                m = msgs[i % len(msgs)]
                f.write(f"{dt_strs[i]} {levels[i]} [worker-{i % 8}] {m}\n")

    _write_slice(log_path, 0, n_main)
    print(f"Generated '{log_path}' with {n_main:,} lines "
          f"({os.path.getsize(log_path) / 1e6:.2f} MB)")
    if append_path:
        _write_slice(append_path, n_main, total)
        print(f"Generated '{append_path}' with {n_append:,} lines "
              f"({os.path.getsize(append_path) / 1e6:.2f} MB)")


# =====================================================================
# 5. BENCHMARKS & COMPARISONS
# =====================================================================

def timed(fn, repeats=5):
    """Median wall time of fn() over several runs, after one warm-up run."""
    fn()                                   # warm-up: file cache, first-call overhead
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def run_search_comparison(ts, ix_256, rng, num_q=2000):
    """
    Compares LogSeek against classic sorted-array searches on the bursty diurnal log:
      - LogSeek (L=256)
      - Full-File Binary Search
      - Global Interpolation Search
      - Jump Search (sqrt(n))
      - Linear Scan (sampled for speed)
    Verifies exact lower_bound equivalence for every method.
    """
    n = ts.size
    base = ts[rng.integers(0, n, size=num_q // 2)]
    queries = np.concatenate([base, base - 1])               # 50% hits, 50% misses
    want = np.searchsorted(ts, queries, side="left")

    # 1. LogSeek: measure real vectorized latency AND exact probe counts separately
    t_ls = timed(lambda: ix_256.lower_bound(queries), repeats=5) * 1e3 / queries.size
    ls_got, _, ls_fb = ix_256.lower_bound(queries)
    assert np.array_equal(ls_got, want), "LogSeek mismatch"

    ls_local_probes = np.empty(queries.size, dtype=np.int64)
    ls_route_probes = np.empty(queries.size, dtype=np.int64)
    for idx_q, tq in enumerate(queries):
        tq_i = int(tq)
        k, rp = _bsearch_probes(ix_256.last_ts, tq_i, 0, ix_256.K)
        ls_route_probes[idx_q] = rp
        if k == ix_256.K:
            ls_local_probes[idx_q] = 0
            continue
        st, en = int(ix_256.starts[k]), int(ix_256.ends[k])
        pred = int(np.clip(
            st + np.floor(ix_256.icpt[k] + ix_256.slope[k] * float(tq_i - ix_256.last_ts[k]) + 0.5),
            st, en,
        ))
        e = int(ix_256.err[k])
        lo = min(max(pred - e - 1, st), en)
        hi = min(max(pred + e + 1, lo), en)
        _, lp = _bsearch_probes(ts, tq_i, lo, hi)
        ls_local_probes[idx_q] = lp

    # 2. Full-File Binary Search
    bs_got = np.empty(queries.size, dtype=np.int64)
    bs_probes = np.empty(queries.size, dtype=np.int64)
    t0 = time.perf_counter()
    for idx_q, tq in enumerate(queries):
        bs_got[idx_q], bs_probes[idx_q] = _bsearch_probes(ts, int(tq), 0, n)
    t_bs = (time.perf_counter() - t0) * 1e3 / queries.size
    assert np.array_equal(bs_got, want), "Binary search mismatch"

    # 3. Global Interpolation Search (degrades on diurnal waves + bursts)
    is_got = np.empty(queries.size, dtype=np.int64)
    is_probes = np.empty(queries.size, dtype=np.int64)
    t0 = time.perf_counter()
    for idx_q, tq in enumerate(queries):
        is_got[idx_q], is_probes[idx_q] = _interp_search_probes(ts, int(tq))
    t_is = (time.perf_counter() - t0) * 1e3 / queries.size
    assert np.array_equal(is_got, want), "Interpolation search mismatch"

    # 4. Jump Search (step = sqrt(n))
    js_got = np.empty(queries.size, dtype=np.int64)
    js_probes = np.empty(queries.size, dtype=np.int64)
    t0 = time.perf_counter()
    for idx_q, tq in enumerate(queries):
        js_got[idx_q], js_probes[idx_q] = _jump_search_probes(ts, int(tq))
    t_js = (time.perf_counter() - t0) * 1e3 / queries.size
    assert np.array_equal(js_got, want), "Jump search mismatch"

    # 5. Linear Scan (sample 100 queries so benchmark stays fast)
    lin_sample = queries[:100]
    t0 = time.perf_counter()
    lin_probes = []
    for tq in lin_sample:
        idx_hit = int(np.argmax(ts >= tq)) if tq <= ts[-1] else n
        lin_probes.append(idx_hit + 1)
    t_lin = (time.perf_counter() - t0) * 1e3 / lin_sample.size

    ls_data_avg = float(ls_local_probes.mean())
    ls_total_avg = float((ls_local_probes + ls_route_probes).mean())
    bs_avg = float(bs_probes.mean())
    is_avg = float(is_probes.mean())
    js_avg = float(js_probes.mean())
    lin_avg = float(np.mean(lin_probes))

    print(f"\n=== Part 2: Point lookup comparison ({queries.size:,} queries on {n:,} lines) ===")
    print(f"{'Method':<26} {'Data Probes':>12} {'Total Probes':>13} {'Latency (ms/q)':>15}")
    print("-" * 70)
    print(f"{'LogSeek (L=256)':<26} {ls_data_avg:>12.2f} {ls_total_avg:>13.2f} {t_ls:>15.4f}")
    print(f"{'Full Binary Search':<26} {bs_avg:>12.2f} {bs_avg:>13.2f} {t_bs:>15.4f}")
    print(f"{'Global Interpolation':<26} {is_avg:>12.2f} {is_avg:>13.2f} {t_is:>15.4f}")
    print(f"{'Jump Search (sqrt n)':<26} {js_avg:>12.2f} {js_avg:>13.2f} {t_js:>15.4f}")
    print(f"{'Linear Scan (NumPy)':<26} {lin_avg:>12.1f} {lin_avg:>13.1f} {t_lin:>15.4f}")
    print(f"LogSeek fallbacks: {ls_fb} | Routing table fits in L1 cache "
          f"({ix_256.last_ts.nbytes / 1024:.1f} KB)")

    return {
        "LogSeek\n(data probes)": ls_data_avg,
        "LogSeek\n(total probes)": ls_total_avg,
        "Binary\nSearch": bs_avg,
        "Interpolation\nSearch": is_avg,
        "Jump\nSearch": js_avg,
    }


def _ts_to_prefix_bytes(ts_ms):
    return str(np.datetime64(int(ts_ms), "ms")).replace("T", " ").encode("ascii")


def run_range_timing(log_path, ts, offs, is_err, size, rng, num_rq=100, repeats=5):
    """
    Fair range-query benchmarks in two apples-to-apples categories:
      Part 3A: Index-only ERROR count (no disk text I/O for any method)
      Part 3B: End-to-end ERROR log-line retrieval (LogSeek vs SQLite B-tree vs Linear file scan)
    """
    n = ts.size
    st = rng.integers(0, n - 400, size=num_rq)
    t_lo = ts[st].tolist()
    t_hi = ts[st + 399].tolist()

    ix_256 = LogSeekIndex(ts, offs, is_err, size, bucket_len=256)
    ix_glob = LogSeekIndex(ts, offs, is_err, size, bucket_len=n)

    def logseek_index_only(ix):
        total = 0
        for lo, hi in zip(t_lo, t_hi):
            a, b = ix.span(lo, hi)
            total += int(is_err[a:b].sum())
        return total

    def logseek_fetch_lines(ix, fh):
        total = 0
        for lo, hi in zip(t_lo, t_hi):
            a, b = ix.span(lo, hi)
            lines, _ = ix.read_lines(log_path, a, b, fh=fh)
            keep = is_err[a:b]
            matched = [ln for ln, k in zip(lines, keep) if k]
            total += len(matched)
        return total

    # Build SQLite table (storing log lines too for fair end-to-end retrieval)
    db_path = log_path + ".bench.sqlite"
    if os.path.exists(db_path):
        os.remove(db_path)

    with open(log_path, "rb") as f:
        raw_lines = [ln.rstrip(b"\r") for ln in f.read().splitlines()]

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute("CREATE TABLE logs (ts INTEGER, is_err INTEGER, line BLOB)")
        cur.executemany(
            "INSERT INTO logs VALUES (?, ?, ?)",
            zip(ts.tolist(), is_err.astype(int).tolist(), raw_lines),
        )
        cur.execute("CREATE INDEX idx_logs_ts ON logs(ts)")
        conn.commit()
        db_size_mb = os.path.getsize(db_path) / 1e6

        def sqlite_index_only():
            total = 0
            for lo, hi in zip(t_lo, t_hi):
                cur.execute(
                    "SELECT COUNT(*) FROM logs WHERE ts BETWEEN ? AND ? AND is_err = 1",
                    (lo, hi),
                )
                total += cur.fetchone()[0]
            return total

        def sqlite_fetch_lines():
            total = 0
            for lo, hi in zip(t_lo, t_hi):
                cur.execute(
                    "SELECT line FROM logs WHERE ts BETWEEN ? AND ? AND is_err = 1",
                    (lo, hi),
                )
                total += len(cur.fetchall())
            return total

        # Linear file scan (grep-style) sampled on first 5 queries so benchmark finishes quickly
        sample_k = min(5, num_rq)
        lo_prefixes = [_ts_to_prefix_bytes(x) for x in t_lo[:sample_k]]
        hi_prefixes = [_ts_to_prefix_bytes(x) for x in t_hi[:sample_k]]

        def linear_file_scan():
            total = 0
            for lo_b, hi_b in zip(lo_prefixes, hi_prefixes):
                with open(log_path, "rb") as f:
                    for ln in f:
                        p = ln[:23]
                        if lo_b <= p <= hi_b and ln[24:29] == b"ERROR":
                            total += 1
            return total

        with open(log_path, "rb") as fh:
            # Verify exactness across all methods before timing
            c_ls_idx = logseek_index_only(ix_256)
            c_gl_idx = logseek_index_only(ix_glob)
            c_sq_idx = sqlite_index_only()
            c_ls_ret = logseek_fetch_lines(ix_256, fh)
            c_sq_ret = sqlite_fetch_lines()
            assert c_ls_idx == c_gl_idx == c_sq_idx == c_ls_ret == c_sq_ret, (
                "range counts differ between methods"
            )

            # Verify linear file scan on the sampled subset
            expected_sample = sum(
                int(is_err[a:b].sum())
                for a, b in (
                    ix_256.span(lo, hi)
                    for lo, hi in zip(t_lo[:sample_k], t_hi[:sample_k])
                )
            )
            assert linear_file_scan() == expected_sample, "linear file scan mismatch"

            # Part 3A: Index-only timing
            t_ls_idx = timed(lambda: logseek_index_only(ix_256), repeats)
            t_gl_idx = timed(lambda: logseek_index_only(ix_glob), repeats)
            t_sq_idx = timed(sqlite_index_only, repeats)

            # Part 3B: End-to-end log line retrieval timing
            t_ls_ret = timed(lambda: logseek_fetch_lines(ix_256, fh), repeats)
            t_sq_ret = timed(sqlite_fetch_lines, repeats)
            t_lin_ret = timed(linear_file_scan, repeats=1)
    finally:
        conn.close()
        if os.path.exists(db_path):
            os.remove(db_path)

    per = 1e3 / num_rq
    per_lin = 1e3 / sample_k

    print(f"\n=== Part 3A: Index-only range count ({num_rq} queries, median of {repeats} runs) ===")
    print(f"  LogSeek (L=256)   : {t_ls_idx * per:8.3f} ms/query | index {ix_256.index_bytes() / 1024:.1f} KB")
    print(f"  Global line (K=1) : {t_gl_idx * per:8.3f} ms/query | index {ix_glob.index_bytes() / 1024:.2f} KB")
    print(f"  SQLite3 B-tree    : {t_sq_idx * per:8.3f} ms/query")

    print(f"\n=== Part 3B: End-to-end ERROR line retrieval (reading actual log lines) ===")
    print(f"  LogSeek (L=256)   : {t_ls_ret * per:8.3f} ms/query | extra storage: {ix_256.index_bytes() / 1024:.1f} KB")
    print(f"  SQLite3 B-tree    : {t_sq_ret * per:8.3f} ms/query | extra storage: {db_size_mb:.1f} MB (SQLite DB)")
    print(f"  Linear file scan  : {t_lin_ret * per_lin:8.3f} ms/query | extra storage: 0.0 KB (scans full {size / 1e6:.1f} MB)")


def run_sweep(log_path):
    """Sweeps bucket sizes, runs search & range comparisons, and saves the figure."""
    import matplotlib.pyplot as plt

    base_ix = open_index(log_path)
    ts, offs, is_err, size = base_ix.ts, base_ix.offsets, base_ix.is_err, base_ix.size
    n = ts.size

    rng = np.random.default_rng(SEED)
    base = ts[rng.integers(0, n, 3000)]
    probe = np.concatenate([base, base + 1, base - 1])
    want = np.searchsorted(ts, probe, side="left")

    sizes = [32, 64, 128, 256, 512, 1024, 2048, 4096]
    rows = []
    ix_256 = None
    print("=== Part 1: Bucket size sweep ===")
    print(f"{'bucket':>7} {'buckets':>8} {'median err':>11} {'avg window':>11} "
          f"{'fallbacks':>10} {'index KB':>9}")
    for L in sizes:
        ix = LogSeekIndex(ts, offs, is_err, size, bucket_len=L)
        if L == 256:
            ix_256 = ix
        got, win, fb = ix.lower_bound(probe)
        assert np.array_equal(got, want), f"wrong result at bucket size {L}"
        row = (L, ix.K, float(np.median(ix.err)), float(win.mean()), fb,
               ix.index_bytes() / 1024)
        rows.append(row)
        print(f"{row[0]:>7} {row[1]:>8,} {row[2]:>11.1f} {row[3]:>11.1f} "
              f"{row[4]:>10} {row[5]:>9.1f}")
    print(f"\nFor reference, a full binary search takes ~{np.log2(n):.1f} steps per lookup.")
    print("All bucket sizes returned exact results.")

    probe_summary = run_search_comparison(ts, ix_256, rng)
    run_range_timing(log_path, ts, offs, is_err, size, rng)

    # Save 3-panel summary figure
    K = [r[1] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    axes[0].semilogx(K, [r[3] for r in rows], marker="o", label="Avg search window (lines)")
    axes[0].semilogx(K, [r[2] for r in rows], marker="s", label="Median bucket error (lines)")
    axes[0].set_xlabel("Number of buckets")
    axes[0].set_ylabel("Lines")
    axes[0].set_title("(a) Search window vs. bucket count")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].loglog(K, [r[5] for r in rows], marker="o", color="#C44E52")
    axes[1].set_xlabel("Number of buckets")
    axes[1].set_ylabel("Index size (KB)")
    axes[1].set_title("(b) Index size vs. bucket count")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    labels = list(probe_summary.keys())
    vals = list(probe_summary.values())
    colors = ["#2A9D8F", "#4C72B0", "#DD8452", "#C44E52", "#8172B3"]
    bars = axes[2].bar(labels, vals, color=colors)
    axes[2].set_yscale("log")
    axes[2].set_ylabel("Avg probes per lookup (log scale)")
    axes[2].set_title("(c) Point lookup probes (lower is better)")
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.5)
    for bar, v in zip(bars, vals):
        axes[2].text(bar.get_x() + bar.get_width() / 2, v * 1.12, f"{v:.1f}",
                     ha="center", va="bottom", fontsize=9)

    fig.suptitle("LogSeek: learned per-bucket linear regression benchmark",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig("logseek_bucket_sweep.png", dpi=150)
    print("\nSaved figure to 'logseek_bucket_sweep.png'")


def main():
    ap = argparse.ArgumentParser(description="LogSeek: learned time index for server logs")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_bucket(p):
        p.add_argument("--bucket", type=int, default=DEFAULT_BUCKET,
                       help="lines per bucket (default %(default)s)")

    g = sub.add_parser("generate")
    g.add_argument("log")
    g.add_argument("--append-out", default="new_lines.log")
    g.add_argument("--force", action="store_true", help="overwrite existing files")

    b = sub.add_parser("build")
    b.add_argument("log")
    add_bucket(b)

    d = sub.add_parser("demo")
    d.add_argument("log")
    add_bucket(d)

    sub.add_parser("benchmark").add_argument("log")

    tr = sub.add_parser("trace")
    tr.add_argument("log")
    tr.add_argument("--time", required=True, help='e.g. "2026-11-10 12:15:00.575"')
    add_bucket(tr)

    sp = sub.add_parser("append")
    sp.add_argument("log")
    sp.add_argument("new")
    add_bucket(sp)

    q = sub.add_parser("query")
    q.add_argument("log")
    q.add_argument("--date", required=True)
    q.add_argument("--start", required=True)
    q.add_argument("--end", required=True)
    q.add_argument("--all", action="store_true", help="include non-ERROR lines")
    add_bucket(q)
    args = ap.parse_args()

    if args.cmd == "generate":
        generate_synthetic_logs(args.log, args.append_out, force=args.force)
        return
    if args.cmd == "benchmark":
        run_sweep(args.log)
        return

    t0 = time.perf_counter()
    ix = open_index(args.log, rebuild=(args.cmd == "build"), bucket=args.bucket)
    print(f"Index ready in {time.perf_counter() - t0:.2f} s")

    if args.cmd == "build":
        describe(ix)
    elif args.cmd == "demo":
        demo(ix)
    elif args.cmd == "trace":
        trace(ix, args.log, args.time)
    elif args.cmd == "append":
        added = ix.append(args.log, args.new)
        ix.save(index_path(args.log), args.log)
        print(f"Appended {added:,} lines; tail buckets refitted incrementally")
        describe(ix)
    elif args.cmd == "query":
        query(ix, args.log, args)


if __name__ == "__main__":
    main()