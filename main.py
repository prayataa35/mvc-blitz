r"""Exact minimum vertex cover for batches of small undirected graphs.

Reads /input/<id>.in (or $INPUT_DIR/<id>.in) and writes /output/<id>.out
(or $OUTPUT_DIR/<id>.out), one answer integer per graph.

Method, all standard library, exact:
  * dedupe edges into per-vertex bitmasks (isolated vertices cost nothing)
  * split each graph into connected components, solve each separately
  * per component: exact minimum vertex cover by memoised recursion over
    residual vertex bitmasks
      - degree-0 vertex: never in a cover, drop it
      - degree-1 vertex v with neighbour u: some minimum cover holds u
        (swap argument), so take u: +1 and drop {u, v}
      - residual that splits into several components: f = sum of the parts
      - residual that is a tree (one component, edges == vertices - 1):
        O(n) rooted tree DP
      - otherwise branch on the vertex of highest degree d:
            v in the cover           -> 1 + f(mask \ {v})
            v out of the cover       -> d + f(mask \ N[v])
        and skip the second branch when d alone already cannot beat the first.
      - a greedy maximal matching gives a valid lower bound; when it meets the
        first branch's value the search stops there.
  * every memo entry stores an exact value for exactly that residual mask.
"""
import os
import sys


def tree_cover(mask, ladj, k):
    """Exact minimum vertex cover of a tree given as a residual mask."""
    root = (mask & -mask).bit_length() - 1
    parent = [-1] * k
    parent[root] = -2
    order = [root]
    i = 0
    while i < len(order):
        v = order[i]
        i += 1
        nb = ladj[v] & mask
        while nb:
            b = nb & -nb
            nb ^= b
            w = b.bit_length() - 1
            if parent[w] == -1:
                parent[w] = v
                order.append(w)
    dp0 = [0] * k
    dp1 = [0] * k
    for idx in range(len(order) - 1, -1, -1):
        v = order[idx]
        s0 = 0
        s1 = 0
        nb = ladj[v] & mask
        while nb:
            b = nb & -nb
            nb ^= b
            w = b.bit_length() - 1
            if parent[w] == v:
                s0 += dp1[w]
                s1 += dp0[w] if dp0[w] < dp1[w] else dp1[w]
        dp0[v] = s0
        dp1[v] = s1 + 1
    return dp0[root] if dp0[root] < dp1[root] else dp1[root]


def matching_lb(mask, ladj):
    """Size of a greedy maximal matching of the residual graph (a lower bound
    on any vertex cover, hence admissible for minimisation)."""
    mm = mask
    cnt = 0
    while mm:
        b = mm & -mm
        i = b.bit_length() - 1
        nb = ladj[i] & mask
        if nb:
            c = nb & -nb
            mask &= ~(b | c)
            cnt += 1
        else:
            mask &= ~b
        mm = mask
    return cnt


def solve_component(bits, adj):
    """Exact minimum vertex cover of one connected component (bitmask)."""
    verts = []
    x = bits
    while x:
        b = x & -x
        x ^= b
        verts.append(b.bit_length() - 1)
    k = len(verts)
    pos = {}
    for i in range(k):
        pos[verts[i]] = i
    ladj = [0] * k
    for i in range(k):
        nb = adj[verts[i]] & bits
        m = 0
        while nb:
            b = nb & -nb
            nb ^= b
            m |= 1 << pos[b.bit_length() - 1]
        ladj[i] = m

    memo = {}

    def f(mask):
        if mask == 0:
            return 0
        got = memo.get(mask)
        if got is not None:
            return got
        m0 = mask
        add = 0
        while True:
            zero = 0
            one = 0
            mm = mask
            while mm:
                b = mm & -mm
                mm ^= b
                d = (ladj[b.bit_length() - 1] & mask).bit_count()
                if d == 0:
                    zero |= b
                elif d == 1:
                    one |= b
            if zero:
                mask &= ~zero
                if mask == 0:
                    res = add
                    memo[m0] = res
                    return res
                got = memo.get(mask)
                if got is not None:
                    res = add + got
                    memo[m0] = res
                    return res
                continue
            if one:
                b = one & -one
                nb = ladj[b.bit_length() - 1] & mask
                mask &= ~(nb | b)
                add += 1
                if mask == 0:
                    res = add
                    memo[m0] = res
                    return res
                got = memo.get(mask)
                if got is not None:
                    res = add + got
                    memo[m0] = res
                    return res
                continue
            break

        # residual splits into components?
        comps = []
        rest = mask
        while rest:
            b = rest & -rest
            comp = b
            frontier = b
            while frontier:
                nxt = 0
                ff = frontier
                while ff:
                    c = ff & -ff
                    ff ^= c
                    nxt |= ladj[c.bit_length() - 1]
                nxt &= rest & ~comp
                comp |= nxt
                frontier = nxt
            comps.append(comp)
            rest &= ~comp

        if len(comps) > 1:
            sub = 0
            for c in comps:
                sub += f(c)
            res = add + sub
            memo[m0] = res
            memo[mask] = sub
            return res

        nv = mask.bit_count()
        ne = 0
        mm = mask
        while mm:
            b = mm & -mm
            mm ^= b
            ne += (ladj[b.bit_length() - 1] & mask).bit_count()
        if ne == 2 * (nv - 1):
            sub = tree_cover(mask, ladj, k)
            res = add + sub
            memo[m0] = res
            memo[mask] = sub
            return res

        # branch on the vertex of highest degree
        bv = -1
        bd = -1
        mm = mask
        while mm:
            b = mm & -mm
            mm ^= b
            d = (ladj[b.bit_length() - 1] & mask).bit_count()
            if d > bd:
                bd = d
                bv = b
        nb = ladj[bv.bit_length() - 1] & mask
        r1 = 1 + f(mask & ~bv)
        if bd >= r1:
            sub = r1
        else:
            r2 = bd + f(mask & ~(nb | bv))
            sub = r1 if r1 < r2 else r2
        res = add + sub
        memo[m0] = res
        memo[mask] = sub
        return res

    return f((1 << k) - 1)


def solve_graph(n, adj):
    total = 0
    seen = 0
    for s in range(n):
        if (seen >> s) & 1:
            continue
        if adj[s] == 0:
            seen |= 1 << s
            continue
        bits = 1 << s
        seen |= bits
        stack = [s]
        while stack:
            v = stack.pop()
            nb = adj[v] & ~seen
            while nb:
                b = nb & -nb
                nb ^= b
                seen |= b
                bits |= b
                stack.append(b.bit_length() - 1)
        total += solve_component(bits, adj)
    return total


def solve_file(in_path, out_path):
    with open(in_path, "rb") as fh:
        tok = fh.read().split()
    ntok = len(tok)
    i = 0
    t = int(tok[0])
    i = 1
    out = []
    for _ in range(t):
        if i + 1 >= ntok:
            break
        n = int(tok[i])
        m = int(tok[i + 1])
        i += 2
        adj = [0] * n
        end = i + 2 * m
        while i < end:
            u = int(tok[i])
            v = int(tok[i + 1])
            i += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        out.append(str(solve_graph(n, adj)))
    with open(out_path, "wb") as fh:
        fh.write(("\n".join(out) + "\n").encode())


def main():
    in_dir = os.environ.get("INPUT_DIR") or "/input"
    out_dir = os.environ.get("OUTPUT_DIR") or "/output"
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        names = []
    if not names:
        try:
            names = sorted(os.listdir(in_dir))
        except OSError:
            names = []
    if not names:
        return
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    for name in names:
        solve_file(os.path.join(in_dir, name),
                   os.path.join(out_dir, os.path.splitext(name)[0] + ".out"))


main()
