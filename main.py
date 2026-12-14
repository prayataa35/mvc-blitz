"""Minimum Vertex Cover exact solver. Python 3.13 stdlib, no network.
Reads /input/<id>.in, writes /output/<id>.out.

MVC = N - MIS. Optimizations:
  1. int.bit_count() for all popcount
  2. Connected component decomposition
  3. Tree/forest detection -> tree DP (O(n))
  4. Cycle detection -> O(1) formula
  5. Aggressive reduction: deg-0, deg-1 cascading
  6. B&B on highest-degree vertex with matching-LB pruning
  7. Two-phase: Phase 1 full explore, Phase 2 pruned re-search
"""
import os, sys

def solve_mvc(n, adj):
    if n <= 1:
        return 0
    has = False
    for i in range(n):
        if adj[i]:
            has = True
            break
    if not has:
        return 0
    # Connected components
    comp = [-1] * n
    comp_id = 0
    for s in range(n):
        if comp[s] != -1:
            continue
        stack = [s]
        comp[s] = comp_id
        while stack:
            v = stack.pop()
            x = adj[v]
            while x:
                lb = x & (-x)
                u = lb.bit_length() - 1
                if comp[u] == -1:
                    comp[u] = comp_id
                    stack.append(u)
                x ^= lb
        comp_id += 1
    comps = [[] for _ in range(comp_id)]
    for v in range(n):
        comps[comp[v]].append(v)
    total = 0
    for verts in comps:
        cn = len(verts)
        if cn <= 1:
            continue
        idx = {v: i for i, v in enumerate(verts)}
        ca = [0] * cn
        for i, u in enumerate(verts):
            x = adj[u]
            while x:
                lb = x & (-x)
                w = lb.bit_length() - 1
                j = idx.get(w, -1)
                if j > i:
                    ca[i] |= 1 << j
                    ca[j] |= 1 << i
                x ^= lb
        total += _solve_component(cn, ca)
    return total

def _solve_component(cn, ca):
    if cn <= 1:
        return 0
    has = False
    for i in range(cn):
        if ca[i]:
            has = True
            break
    if not has:
        return 0
    # Tree detection
    edge_count = sum(ca[i].bit_count() for i in range(cn)) // 2
    if edge_count == cn - 1:
        return _tree_mvc(cn, ca)
    # Cycle detection
    deg = [ca[i].bit_count() for i in range(cn)]
    if edge_count == cn and all(d == 2 for d in deg):
        return cn // 2 + 1 if cn % 2 else cn // 2
    # Reduction: deg-0, deg-1, deg-2 folding (exact)
    adj_c = [ca[i] for i in range(cn)]
    active = (1 << cn) - 1
    forced = 0
    changed = True
    while changed:
        changed = False
        x = active
        while x:
            lb = x & (-x)
            v = lb.bit_length() - 1
            x ^= lb
            if not ((active >> v) & 1):
                continue
            nb = adj_c[v] & active
            d = nb.bit_count()
            if d == 0:
                active &= ~lb
                changed = True
            elif d == 1:
                # u is forced into cover; remove v and u
                u = nb.bit_length() - 1
                active &= ~(lb | (1 << u))
                forced += 1
                changed = True
            elif d == 2:
                lb_u = nb & (-nb)
                u = lb_u.bit_length() - 1
                w = (nb ^ lb_u).bit_length() - 1
                if (adj_c[u] >> w) & 1:
                    # Triangle {v, u, w}: u and w forced into cover
                    active &= ~(lb | lb_u | (1 << w))
                    forced += 2
                else:
                    # Fold {v, u, w} into u
                    active &= ~(lb | (1 << w))
                    nw = adj_c[w] & active & ~(1 << u)
                    adj_c[u] = ((adj_c[u] & active) | nw) & ~(1 << u)
                    y = nw
                    while y:
                        lby = y & (-y)
                        z = lby.bit_length() - 1
                        adj_c[z] = (adj_c[z] & ~(1 << w)) | (1 << u)
                        y ^= lby
                    forced += 1
                changed = True
    if active == 0:
        return forced
    core = active
    ccn = core.bit_count()
    if ccn <= 1:
        return forced
    # Compact core
    core_v = []
    x = core
    while x:
        lb = x & (-x)
        core_v.append(lb.bit_length() - 1)
        x ^= lb
    cca = [0] * ccn
    for i in range(ccn):
        u = core_v[i]
        for j in range(i + 1, ccn):
            w = core_v[j]
            if (adj_c[u] >> w) & 1:
                cca[i] |= 1 << j
                cca[j] |= 1 << i
    # Greedy MVC upper bound to initialize best
    def greedy_mvc_ub():
        rem = (1 << ccn) - 1
        c = 0
        while rem:
            bv = -1
            bd = 0
            x = rem
            while x:
                lb2 = x & (-x)
                v = lb2.bit_length() - 1
                d = (cca[v] & rem).bit_count()
                if d > bd:
                    bd = d
                    bv = v
                x ^= lb2
            if bd == 0:
                break
            c += 1
            rem &= ~(1 << bv)
        return c

    # Clique-partition lower bound: greedily build cliques; each clique of size s needs >= s-1 in cover
    def lower_bound(mask, cur_adj):
        rem = mask
        k = 0
        rem_cnt = mask.bit_count()
        while rem:
            lb = rem & (-rem)
            v = lb.bit_length() - 1
            rem ^= lb
            k += 1
            # Extend clique greedily among common neighbors in rem
            cand = cur_adj[v] & rem
            while cand:
                lb2 = cand & (-cand)
                u = lb2.bit_length() - 1
                rem ^= lb2
                cand &= cur_adj[u]
        return rem_cnt - k

    def reduce_in_search(mask, cur_adj):
        add = 0
        changed = True
        while changed:
            changed = False
            x = mask
            while x:
                lb = x & (-x)
                v = lb.bit_length() - 1
                x ^= lb
                if not ((mask >> v) & 1):
                    continue
                nb = cur_adj[v] & mask
                d = nb.bit_count()
                if d == 0:
                    mask &= ~lb
                    changed = True
                elif d == 1:
                    u = nb.bit_length() - 1
                    mask &= ~(lb | (1 << u))
                    add += 1
                    changed = True
                elif d == 2:
                    lb_u = nb & (-nb)
                    u = lb_u.bit_length() - 1
                    w = (nb ^ lb_u).bit_length() - 1
                    if (cur_adj[u] >> w) & 1:
                        mask &= ~(lb | lb_u | (1 << w))
                        add += 2
                    else:
                        mask &= ~(lb | (1 << w))
                        nw = cur_adj[w] & mask & ~(1 << u)
                        cur_adj[u] = ((cur_adj[u] & mask) | nw) & ~(1 << u)
                        y = nw
                        while y:
                            lby = y & (-y)
                            z = lby.bit_length() - 1
                            cur_adj[z] = (cur_adj[z] & ~(1 << w)) | (1 << u)
                            y ^= lby
                        add += 1
                    changed = True
        return mask, add

    sys.setrecursionlimit(100000)
    best = [greedy_mvc_ub()]

    def mvc_bnb(mask, cur_adj, cost):
        if cost >= best[0]:
            return
        mask, add = reduce_in_search(mask, cur_adj)
        cost += add
        if cost >= best[0]:
            return
        if mask == 0:
            best[0] = cost
            return
        if cost + lower_bound(mask, cur_adj) >= best[0]:
            return
        # Pick vertex of highest degree (guaranteed >= 3 after reduce_in_search)
        bv = -1
        bnb = 0
        bnd = -1
        x = mask
        while x:
            lb2 = x & (-x)
            v = lb2.bit_length() - 1
            nb = cur_adj[v] & mask
            d = nb.bit_count()
            if d > bnd:
                bnd = d
                bnb = nb
                bv = v
            x ^= lb2
        if bv < 0:
            best[0] = cost
            return
        # Branch 1: include bv in cover
        mvc_bnb(mask & ~(1 << bv), list(cur_adj), cost + 1)
        # Branch 2: exclude bv -> all neighbors in cover
        if cost + bnd < best[0]:
            mvc_bnb(mask & ~(bnb | (1 << bv)), cur_adj, cost + bnd)

    mvc_bnb((1 << ccn) - 1, list(cca), 0)
    return forced + best[0]

def _tree_mvc(cn, ca):
    """Exact MVC for a tree via tree DP. O(n)."""
    parent = [-1] * cn
    order = []
    stack = [0]
    parent[0] = -2
    while stack:
        v = stack.pop()
        order.append(v)
        x = ca[v]
        while x:
            lb = x & (-x)
            u = lb.bit_length() - 1
            if parent[u] == -1:
                parent[u] = v
                stack.append(u)
            x ^= lb
    dp0 = [0] * cn
    dp1 = [0] * cn
    for v in reversed(order):
        x = ca[v]
        s0 = 0
        s1 = 0
        while x:
            lb = x & (-x)
            u = lb.bit_length() - 1
            if parent[u] == v:
                s0 += dp1[u]
                s1 += min(dp0[u], dp1[u])
            x ^= lb
        dp0[v] = s0
        dp1[v] = s1 + 1
    return min(dp0[0], dp1[0])

def main():
    input_dir = "/input"
    out_dir = "/output"
    in_name = None
    for f in os.listdir(input_dir):
        if f.endswith(".in"):
            in_name = f
            break
    with open(os.path.join(input_dir, in_name), "rb") as fh:
        data = fh.read()
    lines = data.split(b"\n")
    idx = 0
    T = int(lines[idx]); idx += 1
    answers = []
    for _ in range(T):
        parts = lines[idx].split(); idx += 1
        N = int(parts[0]); M = int(parts[1])
        adj = [0] * N
        for i in range(M):
            p = lines[idx].split(); idx += 1
            u = int(p[0]); v = int(p[1])
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        answers.append(str(solve_mvc(N, adj)))
    out_path = os.path.join(out_dir, in_name[:-3] + ".out")
    with open(out_path, "w") as fh:
        fh.write("\n".join(answers) + "\n")

main()
