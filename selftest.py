"""Local test harness for main.py.

Runs the kit's public examples through main.py (INPUT_DIR / OUTPUT_DIR) and
compares byte for byte with the shipped references, then checks a set of
hand-reasoned tiny graphs and a randomised differential test against brute
force.

    python selftest.py            # examples + hand checks + random diff
    python selftest.py --examples # examples only
"""
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")),
                       "hermes", "cache", "scratch", "mvc-selftest")
KIT_CANDIDATES = [
    os.path.join("..", "kit",
                 "u-bryanphan-minimum-vertex-cover-fast-exact-graph-b785c0fd-kit"),
    os.path.join("..", "kit"),
]


def find_examples():
    for base in KIT_CANDIDATES:
        path = os.path.join(HERE, base, "examples")
        if os.path.isdir(os.path.join(path, "input")):
            return path
    for root, dirs, files in os.walk(os.path.join(HERE, "..")):
        if "ex1-brief.in" in files:
            return os.path.dirname(root)
    return None


def run_case(name, data):
    """Write data to SCRATCH/in/<name>.in, run main.py, return (answers, secs)."""
    in_dir = os.path.join(SCRATCH, "in", name)
    out_dir = os.path.join(SCRATCH, "out", name)
    os.makedirs(in_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(in_dir, name + ".in"), "w", newline="\n") as fh:
        fh.write(data)
    env = dict(os.environ)
    env["INPUT_DIR"] = in_dir
    env["OUTPUT_DIR"] = out_dir
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, "-P", "-s",
                           os.path.join(HERE, "main.py")],
                          env=env, stdin=subprocess.DEVNULL,
                          capture_output=True)
    secs = time.perf_counter() - t0
    if proc.returncode != 0:
        print(proc.stdout.decode(errors="replace"))
        print(proc.stderr.decode(errors="replace"))
        raise SystemExit("%s: main.py exited %d" % (name, proc.returncode))
    with open(os.path.join(out_dir, name + ".out"), "rb") as fh:
        return fh.read(), secs


def batch(graphs):
    """graphs: list of edge lists (n, [(u, v), ...]) -> input text."""
    out = [str(len(graphs))]
    for n, edges in graphs:
        out.append("%d %d" % (n, len(edges)))
        for u, v in edges:
            out.append("%d %d" % (u, v))
    return "\n".join(out) + "\n"


def brute_cover(n, edges):
    """Exhaustive minimum vertex cover for small n: n minus the largest
    independent set, found by a DP over all vertex subsets."""
    adj = [0] * n
    for u, v in edges:
        if u != v:
            adj[u] |= 1 << v
            adj[v] |= 1 << u
    ind = bytearray(1 << n)
    ind[0] = 1
    best = 0
    for t in range(1, 1 << n):
        b = t & -t
        rest = t ^ b
        if ind[rest] and not (adj[b.bit_length() - 1] & rest):
            ind[t] = 1
            c = t.bit_count()
            if c > best:
                best = c
    return n - best


def examples():
    path = find_examples()
    if path is None:
        print("examples: NOT FOUND")
        return False
    ok = True
    print("examples from %s" % os.path.abspath(path))
    for name in sorted(os.listdir(os.path.join(path, "input"))):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(path, "input", name), "rb") as fh:
            data = fh.read().decode()
        got, secs = run_case(stem, data)
        with open(os.path.join(path, "reference", stem + ".out"), "rb") as fh:
            want = fh.read()
        same = got == want
        ok = ok and same
        print("  %-12s %s  %.3f s  (%d answers)"
              % (stem, "MATCH" if same else "MISMATCH", secs,
                 len(got.split())))
        if not same:
            gotl = got.split()
            wantl = want.split()
            for i in range(max(len(gotl), len(wantl))):
                g = gotl[i] if i < len(gotl) else b"<missing>"
                w = wantl[i] if i < len(wantl) else b"<extra>"
                if g != w:
                    print("    first diff at graph %d: got %s want %s"
                          % (i + 1, g.decode(), w.decode()))
                    break
    return ok


def hand_checks():
    cases = [
        ("triangle", 3, [(0, 1), (1, 2), (2, 0)], 2),
        ("5-cycle", 5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], 3),
        ("star3", 4, [(0, 1), (0, 2), (0, 3)], 1),
        ("single edge", 2, [(0, 1)], 1),
        ("K4", 4, [(i, j) for i in range(4) for j in range(i + 1, 4)], 3),
        ("no edges n=1", 1, [], 0),
        ("no edges n=40", 40, [], 0),
        ("isolated + edge", 40, [(5, 7)], 1),
        ("path4", 4, [(0, 1), (1, 2), (2, 3)], 2),
        ("K40", 40, [(i, j) for i in range(40) for j in range(i + 1, 40)], 39),
        ("K40 doubled", 40,
         [(i, j) for i in range(40) for j in range(i + 1, 40) for _ in (0, 1)], 39),
        ("C40", 40, [(i, (i + 1) % 40) for i in range(40)], 20),
        ("two triangles", 6,
         [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)], 4),
        ("Petersen", 10,
         [(i, (i + 1) % 5) for i in range(5)]
         + [(i, i + 5) for i in range(5)]
         + [(5 + i, 5 + (i + 2) % 5) for i in range(5)], 6),
        ("K3,3", 6,
         [(u, v) for u in range(3) for v in range(3, 6)], 3),
    ]
    graphs = [(n, e) for _, n, e, _ in cases]
    got, secs = run_case("hand", batch(graphs))
    answers = [int(x) for x in got.split()]
    ok = True
    for (name, n, e, want), g in zip(cases, answers):
        good = g == want
        ok = ok and good
        print("  %-16s %s  got %d want %d" % (name, "ok  " if good else "FAIL", g, want))
    print("  hand checks ran in %.3f s" % secs)
    return ok


def random_diff(rounds=400, seed=12345):
    rng = random.Random(seed)
    graphs = []
    expect = []
    for _ in range(rounds):
        n = rng.randint(1, 12)
        p = rng.choice([0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0])
        edges = []
        for u in range(n):
            for v in range(u + 1, n):
                if rng.random() < p:
                    edges.append((u, v))
                    if rng.random() < 0.25:
                        edges.append((v, u))
        rng.shuffle(edges)
        graphs.append((n, edges))
        expect.append(brute_cover(n, edges))
    got, secs = run_case("random", batch(graphs))
    answers = [int(x) for x in got.split()]
    bad = [(i, a, b) for i, (a, b) in enumerate(zip(answers, expect)) if a != b]
    if len(answers) != len(expect):
        print("  random diff: FAIL answer count %d != %d" % (len(answers), len(expect)))
        return False
    if bad:
        i, a, b = bad[0]
        print("  random diff: FAIL on graph %d (got %d want %d), %d/%d wrong"
              % (i, a, b, len(bad), len(expect)))
        print("  graph:", graphs[i])
        return False
    print("  random diff: %d graphs 5-12 vertices vs brute force, all ok  (%.3f s)"
          % (len(graphs), secs))
    return True


def main():
    args = sys.argv[1:]
    only_ex = "--examples" in args
    ok = examples()
    if not only_ex:
        ok = hand_checks() and ok
        ok = random_diff() and ok
    print("ALL OK" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
