"""People in, railway out: python entry.py city.json network.json

The real railway is hidden, so the aim is not one railway but 400 likely ones (people near a line, detour, cut-off share,
length). Start from a rough network over the crowded spots and try millions of small changes (move a bend, grow or cut a
branch, join two lines, lift a piece of a loop): eight short searches, then a longer one from each of the best two. The
price of each change follows from the score we expect against those 400 railways, so every margin is as wide as it pays to
be in this city.
"""
import json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # numpy's own threads would fight over the 2 processors
import numpy as np
from numba import njit

REACH = 0.9987                    # km; the scorer looks at points up to 100 m apart along a line, so stay a hair inside 1 km
ROW = 64                          # people cells sit in 1 km squares, 64 a row
NMAX, EMAX, DMAX = 3000, 4500, 12
KMAX, CMAX = NMAX + 1, 16000
TRIES, SHORT, LONG = 8, 150, 800  # short searches to begin with, rounds in each, rounds for each of the best two


def plan(**fields):
    """Everything about a network in one block of memory: small to pass around, quick to compile."""
    return np.dtype([(k, t, n) for k, (t, n) in fields.items()], align=True)


F, I = np.float64, np.int64
CITY = plan(x=(F, CMAX), y=(F, CMAX), w=(F, CMAX), cum=(F, CMAX), start=(I, ROW * ROW + 1), n=(I, 2))
NET = plan(tot=(F, 4), num=(np.int64, 6), x=(F, NMAX), y=(F, NMAX), kind=(I, NMAX), deg=(I, NMAX), inc=(I, (NMAX, DMAX)), npos=(I, NMAX), nlist=(I, NMAX), nfree=(I, NMAX),
           a=(I, EMAX), b=(I, EMAX), len=(F, EMAX), use=(F, EMAX), crit=(F, EMAX), spur=(I, EMAX), elist=(I, EMAX), epos=(I, EMAX), efree=(I, EMAX), cnt=(I, CMAX))
WORK = plan(deg=(I, NMAX), kid=(I, NMAX), key=(I, KMAX), alive=(I, EMAX), sid=(I, EMAX), ku=(I, EMAX), kv=(I, EMAX), kl=(F, EMAX), kst=(I, KMAX), kad=(I, 2 * EMAX), ked=(I, 2 * EMAX),
            dist=(F, KMAX), par=(I, KMAX), pare=(I, KMAX), hd=(F, 4 * EMAX), hv=(I, 4 * EMAX), order=(I, KMAX), flow=(F, KMAX), useq=(F, EMAX), critq=(F, EMAX), stack=(I, NMAX + EMAX),
            low=(I, KMAX), disc=(I, KMAX), below=(F, KMAX), it=(I, KMAX), pe=(I, KMAX), tw=(F, (50, 50)), lq=(F, 50), done=(I, KMAX))
# tot: track km, people near (%), detour, km that strand a peak.   num: links, free nodes, spare link ids, spare node ids, highest node id + 1, highest link id + 1

fast = njit(nogil=True, error_model="numpy", cache=bool(os.environ.get("NUMBA_CACHE_DIR")))

@fast
def rnd(s):
    x = s[0]
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    s[0] = x
    return np.float64((x * np.uint64(2685821657736338717)) >> np.uint64(11)) * 1.1102230246251565e-16


@fast
def cover(C, cnt, ax, ay, bx, by, sign):
    """Lay (+1) or lift (-1) a straight piece of track. Returns the change in people near a line, in %."""
    dx, dy, g = bx - ax, by - ay, 0.0
    q = dx * dx + dy * dy
    inv = 1.0 / q if q > 1e-18 else 0.0
    x0, x1 = int(min(ax, bx) + 31.0), int(max(ax, bx) + 33.0)
    y0, y1 = int(min(ay, by) + 31.0), int(max(ay, by) + 33.0)
    r2 = REACH * REACH
    for gy in range(y0, y1 + 1):
        u0, u1 = x0, x1
        if q > 6.0 and abs(dy) > 1e-9:                  # long piece: only the squares beside it in this row
            t0, t1 = (gy - 33.0 - ay) / dy, (gy - 30.0 - ay) / dy
            if t0 > t1:
                t0, t1 = t1, t0
            t0, t1 = max(0.0, t0), min(1.0, t1)
            if t0 > t1:
                continue
            p, r = ax + t0 * dx, ax + t1 * dx
            u0, u1 = max(x0, int(min(p, r) + 31.0)), min(x1, int(max(p, r) + 33.0))
        for i in range(C.start[gy * ROW + u0], C.start[gy * ROW + u1 + 1]):
            ux, uy = C.x[i] - ax, C.y[i] - ay
            t = (ux * dx + uy * dy) * inv
            t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
            ex, ey = ux - t * dx, uy - t * dy
            if ex * ex + ey * ey <= r2:
                if sign > 0:
                    if cnt[i] == 0:
                        g += C.w[i]
                    cnt[i] += 1
                else:
                    cnt[i] -= 1
                    if cnt[i] == 0:
                        g -= C.w[i]
    return g


@fast
def energy(L, cov, det, low, P):
    """Track, plus a price for every goal that is missed. P: 3 goals, 3 prices, 3 stiffnesses."""
    e = L
    s = P[3] + P[6] * (P[0] - cov)
    if s > 0.0:
        e += s * s / (2.0 * P[6])
    s = P[4] + P[7] * (det - P[1])
    if s > 0.0:
        e += s * s / (2.0 * P[7])
    s = P[5] + P[8] * (low / L - P[2])
    if s > 0.0:
        e += s * s / (2.0 * P[8])
    return e


@fast
def now(S, P):
    return energy(S.tot[0], S.tot[1], S.tot[2], S.tot[3], P)


@fast
def node_new(S, x, y):
    S.num[3] -= 1
    v = S.nfree[S.num[3]]
    S.x[v], S.y[v], S.kind[v], S.deg[v] = x, y, 1, 0
    S.npos[v] = S.num[1]
    S.nlist[S.num[1]] = v
    S.num[1] += 1
    if v >= S.num[4]:
        S.num[4] = v + 1
    return v


@fast
def node_del(S, v):
    S.num[1] -= 1
    last = S.nlist[S.num[1]]
    S.nlist[S.npos[v]] = last
    S.npos[last] = S.npos[v]
    S.kind[v] = 0
    S.nfree[S.num[3]] = v
    S.num[3] += 1


@fast
def edge_new(S, C, a, b, use, crit, spur):
    S.num[2] -= 1
    e = S.efree[S.num[2]]
    l = math.hypot(S.x[a] - S.x[b], S.y[a] - S.y[b])
    S.a[e], S.b[e], S.len[e], S.use[e], S.crit[e], S.spur[e] = a, b, l, use, crit, spur
    S.inc[a, S.deg[a]] = e
    S.deg[a] += 1
    S.inc[b, S.deg[b]] = e
    S.deg[b] += 1
    S.epos[e] = S.num[0]
    S.elist[S.num[0]] = e
    S.num[0] += 1
    if e >= S.num[5]:
        S.num[5] = e + 1
    S.tot[0] += l
    S.tot[1] += cover(C, S.cnt, S.x[a], S.y[a], S.x[b], S.y[b], 1)
    S.tot[2] += use * l
    S.tot[3] += crit * l
    return e


@fast
def unhook(S, v, e):
    for j in range(S.deg[v]):
        if S.inc[v, j] == e:
            S.deg[v] -= 1
            S.inc[v, j] = S.inc[v, S.deg[v]]
            return


@fast
def edge_del(S, C, e):
    a, b, l = S.a[e], S.b[e], S.len[e]
    unhook(S, a, e)
    unhook(S, b, e)
    S.num[0] -= 1
    last = S.elist[S.num[0]]
    S.elist[S.epos[e]] = last
    S.epos[last] = S.epos[e]
    S.epos[e] = -1
    S.efree[S.num[2]] = e
    S.num[2] += 1
    S.tot[0] -= l
    S.tot[1] += cover(C, S.cnt, S.x[a], S.y[a], S.x[b], S.y[b], -1)
    S.tot[2] -= S.use[e] * l
    S.tot[3] -= S.crit[e] * l


@fast
def joined(S, u, v):
    for j in range(S.deg[u]):
        e = S.inc[u, j]
        if S.a[e] == v or S.b[e] == v:
            return True
    return False


@fast
def foot(S, e, x, y):
    """Nearest point of link e to (x, y): distance squared and how far along it is."""
    ax, ay = S.x[S.a[e]], S.y[S.a[e]]
    dx, dy = S.x[S.b[e]] - ax, S.y[S.b[e]] - ay
    q = dx * dx + dy * dy
    t = ((x - ax) * dx + (y - ay) * dy) / q if q > 1e-18 else 0.0
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    ex, ey = ax + t * dx - x, ay + t * dy - y
    return ex * ex + ey * ey, t


@fast
def copy(S, B, cells):
    n, k = max(S.num[4], B.num[4]), max(S.num[5], B.num[5])
    for i in range(6):
        B.num[i] = S.num[i]
    for i in range(4):
        B.tot[i] = S.tot[i]
    for i in range(cells):
        B.cnt[i] = S.cnt[i]
    for v in range(n):
        B.x[v], B.y[v], B.kind[v], B.deg[v], B.npos[v], B.nlist[v] = S.x[v], S.y[v], S.kind[v], S.deg[v], S.npos[v], S.nlist[v]
        for j in range(S.deg[v]):
            B.inc[v, j] = S.inc[v, j]
    for e in range(k):
        B.a[e], B.b[e], B.len[e], B.use[e], B.crit[e], B.spur[e], B.epos[e], B.elist[e] = S.a[e], S.b[e], S.len[e], S.use[e], S.crit[e], S.spur[e], S.epos[e], S.elist[e]


@fast
def back(B, S, cells):
    """Undo: take the saved network again and work out which ids are spare."""
    n, k = max(S.num[4], B.num[4]), max(S.num[5], B.num[5])
    copy(B, S, cells)
    t = NMAX - n
    for v in range(n - 1, -1, -1):
        if S.kind[v] == 0:
            S.nfree[t] = v
            t += 1
    S.num[3] = t
    t = EMAX - k
    for e in range(k - 1, -1, -1):
        if S.epos[e] < 0:
            S.efree[t] = e
            t += 1
    S.num[2] = t


@fast
def survey(S, W, npk):
    """Shortest ways between all peaks: how much each link is used, and which links strand a peak when they break."""
    deg, kid = W.deg, W.kid
    for v in range(S.num[4]):
        deg[v] = S.deg[v]
        kid[v] = -1
    for i in range(S.num[0]):
        e = S.elist[i]
        W.alive[e] = 1
        W.sid[e] = -1
    top = 0
    for i in range(S.num[1]):
        if deg[S.nlist[i]] == 1:
            W.stack[top] = S.nlist[i]
            top += 1
    while top:                                          # dead ends serve people but no trips: set them aside
        top -= 1
        v = W.stack[top]
        if deg[v] != 1:
            continue
        e = -1
        for j in range(S.deg[v]):
            if W.alive[S.inc[v, j]]:
                e = S.inc[v, j]
                break
        o = S.a[e] + S.b[e] - v
        W.alive[e] = 0
        deg[v] = 0
        S.a[e], S.b[e], S.use[e], S.crit[e], S.spur[e] = o, v, 0.0, 0.0, 1
        deg[o] -= 1
        if S.kind[o] == 1 and deg[o] == 1:
            W.stack[top] = o
            top += 1
    nk = npk
    for t in range(npk):
        kid[t] = t
        W.key[t] = t
    for i in range(S.num[1]):
        v = S.nlist[i]
        if deg[v] >= 3:
            kid[v] = nk
            W.key[nk] = v
            nk += 1
    m = 0
    for k in range(nk):                                 # chains of plain bends become one long link
        v = W.key[k]
        for j in range(S.deg[v]):
            e = S.inc[v, j]
            if not W.alive[e] or W.sid[e] >= 0:
                continue
            cur, L, last = S.a[e] + S.b[e] - v, S.len[e], e
            W.sid[e] = m
            while kid[cur] < 0:
                f = -1
                for jj in range(S.deg[cur]):
                    f = S.inc[cur, jj]
                    if W.alive[f] and f != last:
                        break
                    f = -1
                if f < 0:
                    return False
                L += S.len[f]
                W.sid[f] = m
                cur = S.a[f] + S.b[f] - cur
                last = f
            W.ku[m], W.kv[m], W.kl[m] = k, kid[cur], L
            m += 1
    for k in range(nk + 1):
        W.kst[k] = 0
    for i in range(m):
        if W.ku[i] != W.kv[i]:
            W.kst[W.ku[i] + 1] += 1
            W.kst[W.kv[i] + 1] += 1
    for k in range(nk):
        W.kst[k + 1] += W.kst[k]
        W.it[k] = W.kst[k]
    for i in range(m):
        a, b = W.ku[i], W.kv[i]
        W.useq[i] = 0.0
        W.critq[i] = 0.0
        if a != b:
            W.kad[W.it[a]], W.ked[W.it[a]] = b, i
            W.it[a] += 1
            W.kad[W.it[b]], W.ked[W.it[b]] = a, i
            W.it[b] += 1
    det, dist, hd, hv = 0.0, W.dist, W.hd, W.hv
    for s in range(npk - 1):
        for k in range(nk):
            dist[k] = 1e18
            W.done[k] = 0
            W.flow[k] = 0.0
        dist[s] = 0.0
        hd[0], hv[0], size, left, n = 0.0, s, 1, npk - 1 - s, 0
        while size:
            d, u = hd[0], hv[0]
            size -= 1
            zd, zv, i = hd[size], hv[size], 0
            while True:
                c = 2 * i + 1
                if c >= size:
                    break
                if c + 1 < size and hd[c + 1] < hd[c]:
                    c += 1
                if hd[c] >= zd:
                    break
                hd[i], hv[i] = hd[c], hv[c]
                i = c
            hd[i], hv[i] = zd, zv
            if W.done[u]:
                continue
            W.done[u] = 1
            W.order[n] = u
            n += 1
            if s < u < npk:
                det += W.tw[s, u] * d
                W.flow[u] = W.tw[s, u]
                left -= 1
                if left == 0:
                    break
            for j in range(W.kst[u], W.kst[u + 1]):
                o, nd = W.kad[j], d + W.kl[W.ked[j]]
                if nd < dist[o]:
                    dist[o], W.par[o], W.pare[o] = nd, u, W.ked[j]
                    i = size
                    size += 1
                    while i and hd[(i - 1) >> 1] > nd:
                        hd[i], hv[i] = hd[(i - 1) >> 1], hv[(i - 1) >> 1]
                        i = (i - 1) >> 1
                    hd[i], hv[i] = nd, o
        if left:
            return False                                # two peaks are not connected
        for i in range(n - 1, 0, -1):
            u = W.order[i]
            if W.flow[u] > 0.0:
                W.useq[W.pare[u]] += W.flow[u]
                W.flow[W.par[u]] += W.flow[u]
    disc, low, below = W.disc, W.low, W.below
    total = 0.0
    for k in range(nk):
        disc[k] = -1
        W.it[k] = W.kst[k]
        below[k] = W.lq[k] if k < npk else 0.0
        total += below[k]
    W.stack[0], W.pe[0], disc[0], low[0], top, clock = 0, -1, 0, 0, 1, 1
    while top:
        u = W.stack[top - 1]
        if W.it[u] < W.kst[u + 1]:
            j = W.it[u]
            W.it[u] += 1
            o, q = W.kad[j], W.ked[j]
            if q == W.pe[u]:
                continue
            if disc[o] < 0:
                disc[o] = low[o] = clock
                clock += 1
                W.pe[o] = q
                W.stack[top] = o
                top += 1
            elif disc[o] < low[u]:
                low[u] = disc[o]
        else:
            top -= 1
            if top:
                p = W.stack[top - 1]
                if low[u] < low[p]:
                    low[p] = low[u]
                if low[u] > disc[p]:
                    W.critq[W.pe[u]] = (1.0 - math.exp(below[u])) * (1.0 - math.exp(min(0.0, total - below[u])))
                below[p] += below[u]
    strand = 0.0
    for i in range(S.num[0]):
        e = S.elist[i]
        if W.alive[e]:
            S.use[e], S.crit[e], S.spur[e] = W.useq[W.sid[e]], W.critq[W.sid[e]], 0
            strand += S.crit[e] * S.len[e]
    S.tot[2], S.tot[3] = det, strand
    return True


@fast
def geo(S, C, P, rng, T, step, moves, sub, nsub):
    """Small moves that change no trip: shift a node, add or drop a bend, grow or cut a branch. Returns the share accepted."""
    E, ok, tried = now(S, P), 0, 0
    nl = np.zeros(DMAX)
    for _ in range(moves):
        r = rnd(rng)
        lim = -T * math.log(rnd(rng) + 1e-300)
        if r < 0.80:
            if nsub:
                v = sub[int(rnd(rng) * nsub)]
                if S.kind[v] != 1:
                    continue
            else:
                if S.num[1] == 0:
                    break
                v = S.nlist[int(rnd(rng) * S.num[1])]
            z = rnd(rng)
            s = step * (0.25 if z < 0.4 else (1.0 if z < 0.85 else 4.0))
            ox, oy = S.x[v], S.y[v]
            x, y = ox + s * (2.0 * rnd(rng) - 1.0), oy + s * (2.0 * rnd(rng) - 1.0)
            if abs(x) > 30.0 or abs(y) > 30.0:
                continue
            tried += 1
            dL = dD = dK = g = 0.0
            for j in range(S.deg[v]):
                e = S.inc[v, j]
                o = S.a[e] + S.b[e] - v
                nl[j] = math.hypot(S.x[o] - x, S.y[o] - y)
                d = nl[j] - S.len[e]
                dL += d
                dD += S.use[e] * d
                dK += S.crit[e] * d
            for j in range(S.deg[v]):
                o = S.a[S.inc[v, j]] + S.b[S.inc[v, j]] - v
                g += cover(C, S.cnt, S.x[o], S.y[o], x, y, 1)
            for j in range(S.deg[v]):
                o = S.a[S.inc[v, j]] + S.b[S.inc[v, j]] - v
                g += cover(C, S.cnt, S.x[o], S.y[o], ox, oy, -1)
            E1 = energy(S.tot[0] + dL, S.tot[1] + g, S.tot[2] + dD, S.tot[3] + dK, P)
            if E1 - E <= lim:
                S.x[v], S.y[v] = x, y
                for j in range(S.deg[v]):
                    S.len[S.inc[v, j]] = nl[j]
                S.tot[0] += dL
                S.tot[1] += g
                S.tot[2] += dD
                S.tot[3] += dK
                E = E1
                ok += 1
            else:
                for j in range(S.deg[v]):
                    o = S.a[S.inc[v, j]] + S.b[S.inc[v, j]] - v
                    cover(C, S.cnt, S.x[o], S.y[o], ox, oy, 1)
                    cover(C, S.cnt, S.x[o], S.y[o], x, y, -1)
            continue
        if nsub:
            v = sub[int(rnd(rng) * nsub)]
            if S.kind[v] == 0:
                continue
        else:
            v = S.nlist[int(rnd(rng) * S.num[1])]
        if S.deg[v] == 0:
            continue
        if r < 0.86:                                    # a new bend
            e = S.inc[v, int(rnd(rng) * S.deg[v])]
            if S.len[e] < 0.3 or S.num[3] < 8 or S.num[2] < 8:
                continue
            a, b, use, crit, spur = S.a[e], S.b[e], S.use[e], S.crit[e], S.spur[e]
            t = 0.15 + 0.7 * rnd(rng)
            w = node_new(S, S.x[a] + t * (S.x[b] - S.x[a]) + step * (2.0 * rnd(rng) - 1.0), S.y[a] + t * (S.y[b] - S.y[a]) + step * (2.0 * rnd(rng) - 1.0))
            if abs(S.x[w]) > 30.0 or abs(S.y[w]) > 30.0:
                node_del(S, w)
                continue
            edge_del(S, C, e)
            e1, e2 = edge_new(S, C, a, w, use, crit, spur), edge_new(S, C, w, b, use, crit, spur)
            E1 = now(S, P)
            if E1 - E + 0.002 <= lim:
                E = E1
            else:
                edge_del(S, C, e2)
                edge_del(S, C, e1)
                node_del(S, w)
                edge_new(S, C, a, b, use, crit, spur)
        elif r < 0.92:                                  # one bend less
            if S.kind[v] != 1 or S.deg[v] != 2:
                continue
            e1, e2 = S.inc[v, 0], S.inc[v, 1]
            if S.spur[e1] and S.a[e1] == v:
                e1, e2 = e2, e1                         # a branch keeps pointing away from the network
            a, b, use, crit, spur = S.a[e1] + S.b[e1] - v, S.a[e2] + S.b[e2] - v, S.use[e1], S.crit[e1], S.spur[e1]
            if a == b or joined(S, a, b):
                continue
            edge_del(S, C, e1)
            edge_del(S, C, e2)
            e = edge_new(S, C, a, b, use, crit, spur)
            E1 = now(S, P)
            if E1 - E - 0.002 <= lim:
                node_del(S, v)
                E = E1
            else:
                edge_del(S, C, e)
                edge_new(S, C, a, v, use, crit, spur)
                edge_new(S, C, v, b, use, crit, spur)
        elif r < 0.96:                                  # a new branch towards people no line reaches yet
            if S.num[3] < 8 or S.num[2] < 8:
                continue
            i = np.searchsorted(C.cum[:C.n[0]], 100.0 * rnd(rng))
            if i >= C.n[0] or S.cnt[i]:
                continue
            cx, cy = C.x[i], C.y[i]
            if nsub and math.hypot(cx - S.x[v], cy - S.y[v]) > 3.0:
                continue
            best, bt, f = 1e18, 0.0, -1
            for j in range(S.num[0]):
                d, t = foot(S, S.elist[j], cx, cy)
                if d < best:
                    best, bt, f = d, t, S.elist[j]
            d = math.sqrt(best)
            if d > 5.0 or d <= REACH:
                continue
            a, b, use, crit, spur = S.a[f], S.b[f], S.use[f], S.crit[f], S.spur[f]
            qx, qy = S.x[a] + bt * (S.x[b] - S.x[a]), S.y[a] + bt * (S.y[b] - S.y[a])
            k = (d - 0.97 + 0.97 * rnd(rng) * rnd(rng)) / d
            split = bt * S.len[f] > 0.1 and (1.0 - bt) * S.len[f] > 0.1
            base = a if bt < 0.5 else b
            if not split and S.deg[base] >= DMAX - 2:
                continue
            e1 = e2 = -1
            if split:
                base = node_new(S, qx, qy)
                edge_del(S, C, f)
                e1, e2 = edge_new(S, C, a, base, use, crit, spur), edge_new(S, C, base, b, use, crit, spur)
            tip = node_new(S, S.x[base] + k * (cx - S.x[base]), S.y[base] + k * (cy - S.y[base]))
            e = edge_new(S, C, base, tip, 0.0, 0.0, 1)
            E1 = now(S, P)
            if E1 - E <= lim:
                E = E1
            else:
                edge_del(S, C, e)
                node_del(S, tip)
                if split:
                    edge_del(S, C, e2)
                    edge_del(S, C, e1)
                    node_del(S, base)
                    edge_new(S, C, a, b, use, crit, spur)
        elif r < 0.985:                                 # cut the tip of a branch
            if S.kind[v] != 1 or S.deg[v] != 1:
                continue
            e = S.inc[v, 0]
            o = S.a[e] + S.b[e] - v
            edge_del(S, C, e)
            E1 = now(S, P)
            if E1 - E <= lim:
                node_del(S, v)
                E = E1
            else:
                edge_new(S, C, o, v, 0.0, 0.0, 1)
        else:                                           # hang a branch on the next node along the line
            e = S.inc[v, int(rnd(rng) * S.deg[v])]
            if not S.spur[e]:
                continue
            a, b = S.a[e], S.b[e]
            f = S.inc[a, int(rnd(rng) * S.deg[a])]
            w = S.a[f] + S.b[f] - a
            if f == e or w == b or S.deg[w] >= DMAX - 2 or joined(S, w, b):
                continue
            edge_del(S, C, e)
            e1 = edge_new(S, C, w, b, 0.0, 0.0, 1)
            E1 = now(S, P)
            if E1 - E <= lim:
                E = E1
                if S.kind[a] == 1 and S.deg[a] == 0:
                    node_del(S, a)
            else:
                edge_del(S, C, e1)
                edge_new(S, C, a, b, 0.0, 0.0, 1)
    return ok / max(1, tried)


@fast
def trim(S, C, P, v):
    """A loose end after a cut: shorten it as long as that pays. Returns where it stops."""
    while S.kind[v] == 1 and S.deg[v] <= 1:
        if S.deg[v] == 0:
            node_del(S, v)
            return -1
        e = S.inc[v, 0]
        o, use, crit = S.a[e] + S.b[e] - v, S.use[e], S.crit[e]
        before = energy(S.tot[0], S.tot[1], 0.0, 0.0, P)
        edge_del(S, C, e)
        if energy(S.tot[0], S.tot[1], 0.0, 0.0, P) < before:
            node_del(S, v)
            v = o
        else:
            edge_new(S, C, o, v, use, crit, 1)
            break
    return v


@fast
def link(S, C, rng, u, far, comp, want):
    """Join node u to a nearby line. comp: only lines whose nodes carry another label than `want`."""
    best, f, t = 0.0, -1, 0.0
    x, y = S.x[u], S.y[u]
    for j in range(S.num[0]):
        e = S.elist[j]
        if S.a[e] == u or S.b[e] == u or (want >= 0 and comp[S.a[e]] == want):
            continue
        q, tt = foot(S, e, x, y)
        if q < far * far:
            z = rnd(rng) / (0.05 + q)
            if z > best:
                best, f, t = z, e, tt
    if f < 0 or S.deg[u] >= DMAX - 2 or S.num[3] < 8 or S.num[2] < 8:
        return False
    a, b, l = S.a[f], S.b[f], S.len[f]
    t += 0.3 * (rnd(rng) - 0.5) / max(l, 0.3)
    if t * l < 0.12:
        w = a
    elif (1.0 - t) * l < 0.12:
        w = b
    else:
        w = -1
    if w >= 0:
        if joined(S, u, w) or S.deg[w] >= DMAX - 2:
            return False
    else:
        use, crit, spur = S.use[f], S.crit[f], S.spur[f]
        w = node_new(S, S.x[a] + t * (S.x[b] - S.x[a]), S.y[a] + t * (S.y[b] - S.y[a]))
        if want >= 0:
            comp[w] = comp[a]
        edge_del(S, C, f)
        edge_new(S, C, a, w, use, crit, spur)
        edge_new(S, C, w, b, use, crit, spur)
    edge_new(S, C, u, w, 0.0, 0.0, 0)
    return True


@fast
def spread(S, W, v, comp):
    """Label everything that hangs together with v."""
    for i in range(S.num[4]):
        comp[i] = 0
    comp[v] = 1
    W.stack[0], top = v, 1
    while top:
        top -= 1
        u = W.stack[top]
        for j in range(S.deg[u]):
            o = S.a[S.inc[u, j]] + S.b[S.inc[u, j]] - u
            if not comp[o]:
                comp[o] = 1
                W.stack[top] = o
                top += 1


@fast
def topo(S, B, W, C, P, rng, T, step, npk, sub, comp, relax):
    """One change to the shape of the network, a short rest so the lines around it can settle, then keep it or not."""
    E0 = now(S, P)
    r, op, ok = rnd(rng), 0, False
    e = S.elist[int(rnd(rng) * S.num[0])]
    u, v = S.a[e], S.b[e]
    if rnd(rng) < 0.5:
        u, v = v, u
    x, y = 0.5 * (S.x[u] + S.x[v]), 0.5 * (S.y[u] + S.y[v])
    copy(S, B, C.n[0])
    if r < 0.28:                                        # join two lines
        op = 0
        if S.spur[e] and rnd(rng) < 0.8:
            u = S.b[e]
        ok = link(S, C, rng, u, 0.6 + 4.0 * rnd(rng) * rnd(rng), comp, -1)
    elif r < 0.50:                                      # lift a piece of a loop
        op = 1
        if S.crit[e] == 0.0 and not S.spur[e]:
            edge_del(S, C, e)
            spread(S, W, u, comp)
            if comp[v]:
                trim(S, C, P, u)
                trim(S, C, P, v)
                ok = True
    elif r < 0.78:                                      # move a connection somewhere else
        op = 2
        if not S.spur[e]:
            edge_del(S, C, e)
            u1 = trim(S, C, P, u)
            v1 = trim(S, C, P, v)
            if u1 >= 0 and v1 >= 0:
                if S.kind[u1] == 0:                     # both ends were cut back to one and the same line
                    u1 = v1
                if u1 == v1:
                    ok = True
                else:
                    spread(S, W, u1, comp)
                    apart = not comp[v1]
                    if rnd(rng) < 0.5:                  # start from a node a little further up the line
                        for _ in range(int(rnd(rng) * 4) if S.deg[u1] else 0):
                            f = S.inc[u1, int(rnd(rng) * S.deg[u1])]
                            u1 = S.a[f] + S.b[f] - u1
                    ok = link(S, C, rng, u1, 1.0 + 6.0 * rnd(rng), comp, 1 if apart else -1)
    elif r < 0.90:                                      # hang a line on the next node
        op = 3
        if S.deg[v] >= 2 and not S.spur[e]:
            f = S.inc[v, int(rnd(rng) * S.deg[v])]
            w = S.a[f] + S.b[f] - v
            if f != e and w != u and not S.spur[f] and not joined(S, u, w) and S.deg[w] < DMAX - 2:
                edge_del(S, C, e)
                edge_new(S, C, u, w, 0.0, 0.0, 0)
                trim(S, C, P, v)
                ok = True
    else:                                               # two lines from one node share their first stretch
        op = 4
        if S.deg[v] >= 2 and S.num[3] > 8 and S.num[2] > 8:
            f = S.inc[v, int(rnd(rng) * S.deg[v])]
            w = S.a[f] + S.b[f] - v
            if f != e and w != u:
                k = 0.2 + 0.4 * rnd(rng)
                s = node_new(S, S.x[v] + k * (0.5 * (S.x[u] + S.x[w]) - S.x[v]), S.y[v] + k * (0.5 * (S.y[u] + S.y[w]) - S.y[v]))
                edge_del(S, C, e)
                edge_del(S, C, f)
                edge_new(S, C, v, s, 0.0, 0.0, 0)
                edge_new(S, C, s, u, 0.0, 0.0, 0)
                edge_new(S, C, s, w, 0.0, 0.0, 0)
                ok = True
    if ok:
        ok = survey(S, W, npk)
        if ok and now(S, P) - E0 > 3.0 + 12.0 * T:      # hopeless even after settling
            ok = False
    if ok:
        n = 0
        for i in range(S.num[1]):
            q = S.nlist[i]
            if (S.x[q] - x) ** 2 + (S.y[q] - y) ** 2 < 6.0:
                sub[n] = q
                n += 1
        if n:
            geo(S, C, P, rng, T, step, relax, sub, n)
            survey(S, W, npk)
        if now(S, P) - E0 <= -T * math.log(rnd(rng) + 1e-300):
            return True
    back(B, S, C.n[0])
    return False


@fast
def expect(tot, Z, H, out):
    """The score to expect against the likely railways Z, and what 1% more people near a line, 1 less detour and 1 less
    cut-off share are worth in km of track. H softens every limit a little."""
    L, cov, det, cut = tot[0], tot[1], tot[2], tot[3] / tot[0]
    e = gl = gn = gd = gc = 0.0
    for i in range(len(Z)):
        a = 1.0 / (1.0 + math.exp(min(500.0, (Z[i, 0] - cov) / H[0])))
        b = 1.0 / (1.0 + math.exp(min(500.0, (det - Z[i, 1]) / H[1])))
        c = 1.0 / (1.0 + math.exp(min(500.0, (cut - Z[i, 2]) / H[2])))
        s, p = min(150.0, 100.0 * L / Z[i, 3]), a * b * c
        e += 150.0 - p * (150.0 - s)
        if s < 150.0:
            gl += p * 100.0 / Z[i, 3]
        gn += p * (150.0 - s) * (1.0 - a) / H[0]
        gd += p * (150.0 - s) * (1.0 - b) / H[1]
        gc += p * (150.0 - s) * (1.0 - c) / H[2]
    gl = max(gl, 1e-300)
    out[0], out[1], out[2] = min(60.0, gn / gl), min(3000.0, gd / gl), min(3000.0, gc / gl)
    return e / len(Z)


@fast
def anneal(S, B, best, W, C, P, Z, H, rng, npk, T0, T1, rounds, moves, shapes, relax):
    """Cool down slowly from T0 to T1 (km). After every round the goals follow the network and the prices follow the score."""
    sub, comp = np.zeros(NMAX, np.int64), np.zeros(NMAX, np.int64)
    step = P[9]
    for k in range(rounds):
        f = k / rounds
        T = T0 * (T1 / T0) ** f
        share = geo(S, C, P, rng, T, step, moves, sub, 0)
        step = min(1.5, max(0.004, step * (1.06 if share > 0.35 else 0.94)))
        survey(S, W, npk)
        for _ in range(shapes):
            topo(S, B, W, C, P, rng, T, step, npk, sub, comp, relax)
        E = expect(S.tot, Z, H, P[3:6])
        P[0], P[1], P[2] = S.tot[1], S.tot[2], S.tot[3] / S.tot[0]
        if f > 0.6 and E < P[10]:
            P[10] = E
            copy(S, best, C.n[0])


def blank():
    S = np.zeros(1, NET)[0]
    S["epos"][:] = -1
    S["efree"][:], S["nfree"][:] = np.arange(EMAX)[::-1], np.arange(NMAX)[::-1]
    S["num"][:] = 0, 0, EMAX, NMAX, 0, 0
    return S


def table(peaks, prob):
    """Scratch space for survey, with the weight of every trip: 1 / straight distance, shared out over all pairs."""
    n, W = len(peaks), np.zeros(1, WORK)[0]
    w = prob[:, None] * prob[None] * (1 - np.eye(n))
    W["tw"][:n, :n] = w / (cdist(peaks, peaks) + np.eye(n)) * 2 / w.sum()
    W["lq"][:n] = np.maximum(np.log(np.maximum(1 - prob, 1e-13)), -30.0)
    return W


def cdist(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])


def tree(D):
    """Shortest tree over a distance table (Prim)."""
    n = len(D)
    best, frm, out = D[0].copy(), np.zeros(n, int), []
    best[0] = np.inf
    for _ in range(n - 1):
        k = int(best.argmin())
        out.append((int(frm[k]), k))
        closer = (D[k] < best) & (best < np.inf)
        best[closer], frm[closer] = D[k][closer], k
        best[k] = np.inf
    return out


def squares(people):
    X = np.asarray(people, float)
    g = (X[:, 1] + 32).astype(int) * ROW + (X[:, 0] + 32).astype(int)
    X = X[np.argsort(g, kind="stable")]
    g = np.sort(g, kind="stable")
    C, n = np.zeros(1, CITY)[0], len(X)
    C["n"][0] = n
    C["x"][:n], C["y"][:n], C["w"][:n] = X[:, 0], X[:, 1], 100 * X[:, 2] / X[:, 2].sum()
    C["cum"][:n] = np.cumsum(C["w"][:n])
    C["start"][:] = np.searchsorted(g, np.arange(ROW * ROW + 1))
    return C


def rough(C, peaks, share):
    """First sketch: the peaks plus the crowded spots that add most people, joined by the shortest tree."""
    n = C["n"][0]
    F, XY, w = [tuple(p) for p in peaks], np.c_[C["x"][:n], C["y"][:n]], C["w"][:n]
    near = np.vstack([(cdist(XY[i:i + 500], XY) <= 0.95).astype(np.float32) for i in range(0, n, 500)])
    done = (cdist(XY, F) <= 0.95).any(1)
    while w[done].sum() < share:
        g = near @ np.where(done, 0, w).astype(np.float32)
        k = int(g.argmax())
        F.append(tuple(XY[k]))
        done |= near[k] > 0
    F = np.array(F)
    nodes, links = [list(p) for p in F], []
    for a, b in tree(cdist(F, F)):
        m, last = max(1, round(math.dist(F[a], F[b]) / 1.2)), int(a)
        for q in range(1, m):
            nodes.append(list(F[a] + (F[b] - F[a]) * q / m))
            links.append((last, len(nodes) - 1))
            last = len(nodes) - 1
        links.append((last, int(b)))
    return nodes, links


def lay(C, nodes, links, npk):
    S = blank()
    for i, (x, y) in enumerate(nodes):
        v = node_new(S, x, y)
        assert v == i
    for i in range(npk):                                # peaks never move: they are not in the list of free nodes
        node_del(S, i)
        S["kind"][i] = 2
    S["num"][3] = NMAX - len(nodes)
    for a, b in links:
        edge_new(S, C, a, b, 0.0, 0.0, 0)
    return S


def design(people, peaks, prob, Z, tries=TRIES, short=SHORT, long=LONG, warm=0.08, moves=20000, shapes=250, relax=50, H=(1.0, 0.01, 0.005)):
    """Several short searches from one rough sketch, then a longer and cooler one from each of the best two."""
    C, peaks, H = squares(people), np.asarray(peaks, float), np.array(H)
    npk = len(peaks)
    nodes, links = rough(C, peaks, 0.8 * Z[:, 0].mean())
    sketch = {"nodes": nodes, "links": links}

    def search(job):
        start, seed, rounds, hot = job
        S, B, best, W = lay(C, start["nodes"], start["links"], npk), blank(), blank(), table(peaks, np.asarray(prob, float))
        P = np.array([Z[:, 0].mean(), Z[:, 1].mean(), Z[:, 2].mean(), 6.0, 200.0, 150.0, 10.0, 4000.0, 4000.0, 0.3, 1e9])
        rng = np.array([seed * 7919 + 12345], np.uint64)
        assert survey(S, W, npk)
        if start is not sketch:                         # carry on with the goals and prices this network has earned
            P[10], P[9] = expect(S["tot"], Z, H, P[3:6]), 0.1
            P[0], P[1], P[2] = S["tot"][1], S["tot"][2], S["tot"][3] / S["tot"][0]
            copy(S, best, C["n"][0])
        anneal(S, B, best, W, C, P, Z, H, rng, npk, hot, 0.01, rounds, moves, shapes, relax)
        return best, float(P[10])

    with ThreadPoolExecutor(2) as ex:
        first = sorted(ex.map(search, [(sketch, seed, short, 0.15) for seed in range(1, tries + 1)]), key=lambda r: r[1])
        return min(ex.map(search, [(plain(N, npk), 100 + i, long, warm) for i, (N, e) in enumerate(first[:2])]), key=lambda r: r[1])


def plain(N, npk):
    """The network as the contest wants it."""
    keep = list(range(npk)) + N["nlist"][:N["num"][1]].tolist()
    new = {v: i for i, v in enumerate(keep)}
    return {"nodes": [[float(N["x"][v]), float(N["y"][v])] for v in keep],
            "links": [[new[int(N["a"][e])], new[int(N["b"][e])]] for e in N["elist"][:N["num"][0]]], "peaks": list(range(npk))}


# The railway to beat, as (% of people near a line, log(detour - 1), log(cut off + 0.01), log km), and how these four move
# together. Both come from 91 real railways (OpenStreetMap lines against WorldPop people): their average, made somewhat
# better on all three tests to leave a margin, and a tenth of their spread. Nothing on a people map told a strong railway
# from a weak one in cities left out of the study, so every city gets the same table.
TYPICAL = np.array([54.17, -0.5393, -1.581, 5.853])
SPREAD = np.array([[20.12, -0.1351, -0.6575, 0.5352], [-0.1351, 0.008687, 0.01045, -0.006636], [-0.6575, 0.01045, 0.04274, -0.0272], [0.5352, -0.006636, -0.0272, 0.02605]])


def guess(npk):
    """How likely each peak is to count, and 400 railways the real one could be."""
    z = np.random.default_rng(1).standard_normal((200, 4))
    y = TYPICAL + np.vstack([z, -z]) @ np.linalg.cholesky(SPREAD).T
    prob = 1 / (1 + np.exp(0.07 * (np.arange(npk) - 24.5) - 1.65))                # crowded peaks have a station more often
    return prob, np.c_[np.clip(y[:, 0], 2, 97), 1 + np.exp(y[:, 1]), np.maximum(0, np.exp(y[:, 2]) - 0.01), np.exp(y[:, 3])]


def main():
    t = time.time()
    city = json.load(open(sys.argv[1]))
    people, peaks = city["people"], city["peaks"]
    N, e = design(people, peaks, *guess(len(peaks)))
    json.dump(plain(N, len(peaks)), open(sys.argv[2], "w"))
    print(f"expected score {e:.1f}, {N['tot'][0]:.0f} km, {N['tot'][1]:.1f}% near a line, detour {N['tot'][2]:.3f}, {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
