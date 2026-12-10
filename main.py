"""Exact directed shortest paths for a batch of queries.

Reads the single case file in /input (N M Q, then M directed edges
"u v w", then Q queries "s t") and writes one answer per query to
/output/<id>.out: the least total weight of a directed s->t path, or -1.

Queries are grouped by source, so Dijkstra runs once per distinct source
instead of once per query, and each run stops as soon as every target that
source was asked about is settled.  Distances live in one reused list;
only the nodes a run touched are reset afterwards, so many sources on a
large sparse graph stay cheap.  Weights are exact Python integers
throughout (answers pass 2**53).  With two path arguments it reads/writes
those instead, for local testing.
"""

import os
import sys
from heapq import heappop, heappush

INF = 1 << 62


def solve(data):
    nums = list(map(int, data.split()))
    n, m, q = nums[0], nums[1], nums[2]
    adj = [[] for _ in range(n)]
    pos = 3
    for _ in range(m):
        u, v, w = nums[pos], nums[pos + 1], nums[pos + 2]
        if u != v:  # a self-loop can never shorten a path (weights >= 0)
            adj[u].append((v, w))
        pos += 3
    answers = [-1] * q
    by_source = {}
    for qi in range(q):
        s, t = nums[pos], nums[pos + 1]
        if s == t:
            answers[qi] = 0
        else:
            by_source.setdefault(s, []).append((t, qi))
        pos += 2
    dist = [INF] * n
    pop, push = heappop, heappush
    for source, queries in by_source.items():
        targets = {t for t, _ in queries}
        touched = [source]
        dist[source] = 0
        heap = [(0, source)]
        remaining = len(targets)
        while heap and remaining:
            d, u = pop(heap)
            if d != dist[u]:
                continue
            if u in targets:
                targets.discard(u)
                remaining -= 1
                if not remaining:
                    break
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    if dist[v] == INF:
                        touched.append(v)
                    dist[v] = nd
                    push(heap, (nd, v))
        for t, qi in queries:
            if dist[t] != INF:
                answers[qi] = dist[t]
        for node in touched:
            dist[node] = INF
    return answers


def main():
    if len(sys.argv) > 2:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        name = os.listdir("/input")[0]
        in_path = os.path.join("/input", name)
        out_path = os.path.join(
            "/output", name[:-3] + ".out" if name.endswith(".in") else name + ".out")
    with open(in_path, "rb") as fh:
        answers = solve(fh.read())
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write("\n".join(map(str, answers)) + ("\n" if answers else ""))
    os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
