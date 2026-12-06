"""Pass two: constrained average-linkage clustering of local speakers into global IDs.

A node is one local speaker label inside one chunk ("audio-0001/3/SPEAKER_02").
Rules:
* Two nodes from the same chunk never share an ID (the diarizer already separated them).
* Two clusters holding different finalized IDs never merge automatically; they are
  reported as potential duplicates instead, and the user can alias them.
* Nodes with a single excerpt ("weak") never seed merges. They join an existing
  cluster only with a clear, higher-than-normal similarity and margin.
* Finalized assignments are never changed. Provisional IDs are reused for the
  cluster that holds most of their previous nodes, so IDs stay stable between
  re-exports, and are frozen by `finalize` or automatically once named/aliased.
"""

import heapq
from collections import Counter, defaultdict

import numpy as np


def unit(v):
    v = np.asarray(v, dtype="float32")
    return v / max(1e-12, float(np.linalg.norm(v)))


def chunk_of(key):
    return key.rsplit("/", 1)[0]


def centroid(clips):
    if not clips:
        return None
    return unit(np.mean([np.asarray(c["v"], dtype="float32") for c in clips], axis=0))


class Linkage:
    """Average linkage over node centroids with cannot-link constraints."""

    def __init__(self, vectors, chunks, finals):
        self.n = len(vectors)
        sim = np.clip(vectors @ vectors.T, -1, 1).astype("float32") if self.n else np.zeros((0, 0), "float32")
        self.node_sim = sim
        self.sums = sim.copy()
        self.size = np.ones(self.n, dtype="int64")
        self.active = np.ones(self.n, dtype=bool)
        self.version = np.zeros(self.n, dtype="int64")
        self.members = [[i] for i in range(self.n)]
        self.chunks = [{c} for c in chunks]
        self.final = list(finals)

    def average(self, a, others):
        return self.sums[a, others] / (self.size[a] * self.size[others])

    def compatible(self, a, b):
        if self.chunks[a] & self.chunks[b]:
            return False
        return not (self.final[a] is not None and self.final[b] is not None and self.final[a] != self.final[b])

    def merge(self, a, b):
        self.sums[a, :] += self.sums[b, :]
        self.sums[:, a] = self.sums[a, :]
        self.size[a] += self.size[b]
        self.active[b] = False
        self.version[a] += 1
        self.version[b] += 1
        self.members[a].extend(self.members[b])
        self.members[b] = []
        self.chunks[a] |= self.chunks[b]
        self.chunks[b] = set()
        if self.final[a] is None:
            self.final[a] = self.final[b]

    def cluster(self, threshold):
        heap = []
        if self.n > 1:
            rows, cols = np.nonzero(np.triu(self.average_matrix() >= threshold, 1))
            for i, j in zip(rows.tolist(), cols.tolist()):
                if self.active[i] and self.active[j]:
                    heap.append((-float(self.sums[i, j] / (self.size[i] * self.size[j])), i, j, self.version[i], self.version[j]))
        heapq.heapify(heap)
        while heap:
            score, a, b, va, vb = heapq.heappop(heap)
            if not (self.active[a] and self.active[b]) or va != self.version[a] or vb != self.version[b]:
                continue
            if not self.compatible(a, b):
                continue
            self.merge(a, b)
            others = np.flatnonzero(self.active)
            others = others[others != a]
            if len(others):
                averages = self.average(a, others)
                for o, s in zip(others[averages >= threshold].tolist(), averages[averages >= threshold].tolist()):
                    heapq.heappush(heap, (-s, a, o, self.version[a], self.version[o]))

    def average_matrix(self):
        return self.sums / np.outer(self.size, self.size)


def finalized(db):
    return dict(db.execute("SELECT node,speaker FROM assignment WHERE final=1"))


def match(db, nodes, cfg):
    """Return (mapping node->speaker int or None, review report)."""
    final = finalized(db)
    previous = dict(db.execute("SELECT node,speaker FROM assignment WHERE final=0"))
    threshold = cfg["match_threshold"]
    min_clips = cfg.get("min_clips", 2)

    cents = {k: centroid(v["clips"]) for k, v in nodes.items()}
    strong = sorted(k for k in nodes if cents[k] is not None and (len(nodes[k]["clips"]) >= min_clips or k in final))
    weak = sorted(k for k in nodes if cents[k] is not None and k not in strong)
    vectors = np.array([cents[k] for k in strong], dtype="float32").reshape(-1, 192)
    link = Linkage(vectors, [chunk_of(k) for k in strong], [final.get(k) for k in strong])

    # Re-create finalized clusters first, unconditionally.
    by_final = defaultdict(list)
    for i, k in enumerate(strong):
        if k in final:
            by_final[final[k]].append(i)
    for members in by_final.values():
        for other in members[1:]:
            if link.active[other]:
                link.merge(members[0], other)
    link.cluster(threshold)

    clusters = np.flatnonzero(link.active).tolist()
    cluster_of = {}
    for c in clusters:
        for m in link.members[c]:
            cluster_of[strong[m]] = c

    weak_info = attach_weak(link, strong, weak, vectors, cents, clusters, cluster_of, cfg)
    groups = defaultdict(list)
    for k, c in cluster_of.items():
        groups[("c", c)].append(k)
    for k in weak:
        if k not in cluster_of:
            groups[("w", k)].append(k)

    mapping = assign_ids(db, groups, final, previous)
    for k in nodes:
        mapping.setdefault(k, None)
    report = review_report(link, strong, clusters, cluster_of, mapping, weak_info, cfg)
    return mapping, report


def attach_weak(link, strong, weak, vectors, cents, clusters, cluster_of, cfg):
    """Weak nodes join a cluster only with a clear margin, otherwise keep their own identity.

    Updates cluster_of and link.chunks in place; returns {node: (best, second)} similarities.
    """
    threshold = cfg["match_threshold"]
    margin = cfg["match_margin"]
    weak_bonus = cfg.get("weak_match_bonus", 0.05)
    weak_info = {}
    if weak and clusters:
        sizes = link.size[clusters].astype("float32")
        index = {c: n for n, c in enumerate(clusters)}
        assign = np.array([index[cluster_of[k]] for k in strong])
        for k in weak:
            per = np.zeros(len(clusters), dtype="float32")
            np.add.at(per, assign, vectors @ cents[k])
            per /= sizes
            order = np.argsort(-per)
            best = order[0]
            second = float(per[order[1]]) if len(order) > 1 else -1.0
            c = clusters[best]
            ok = (
                per[best] >= threshold + weak_bonus
                and per[best] - second >= margin
                and chunk_of(k) not in link.chunks[c]
            )
            weak_info[k] = (float(per[best]), second)
            if ok:
                cluster_of[k] = c
                link.chunks[c].add(chunk_of(k))
    return weak_info


def assign_ids(db, groups, final, previous):
    """Assign speaker IDs per group: finalized > reused provisional > new."""
    mapping = dict(final)
    taken = set(final.values())
    order = sorted(groups.items(), key=lambda item: (-len(item[1]), min(item[1])))
    with db:
        db.execute("DELETE FROM assignment WHERE final=0")
        for _, members in order:
            sid = None
            fin = {final[k] for k in members if k in final}
            if fin:
                (sid,) = fin
            else:
                votes = Counter(previous[k] for k in members if k in previous)
                for candidate, _ in votes.most_common():
                    if candidate not in taken:
                        sid = candidate
                        break
                if sid is None:
                    sid = db.execute("INSERT INTO speakers DEFAULT VALUES").lastrowid
            taken.add(sid)
            for k in members:
                if k not in final:
                    db.execute("INSERT INTO assignment(node,speaker,final) VALUES(?,?,0)", (k, sid))
                mapping[k] = sid
    return mapping


def review_report(link, strong, clusters, cluster_of, mapping, weak_info, cfg):
    """Possible duplicate speakers and observations that sit close to another speaker."""
    review = cfg["review_threshold"]
    margin = cfg["match_margin"]
    report = {"duplicates": defaultdict(dict), "uncertain": []}
    ids = {c: mapping[strong[link.members[c][0]]] for c in clusters}
    if len(clusters) > 1:
        avg = link.average_matrix()[np.ix_(clusters, clusters)]
        rows, cols = np.nonzero(np.triu(avg >= review, 1))
        for r, c in zip(rows.tolist(), cols.tolist()):
            a, b = ids[clusters[r]], ids[clusters[c]]
            if a != b:
                s = round(float(avg[r, c]), 4)
                report["duplicates"][a][b] = s
                report["duplicates"][b][a] = s
    if len(strong) > 1 and len(clusters) > 1:
        index = {c: n for n, c in enumerate(clusters)}
        assign = np.array([index[cluster_of[k]] for k in strong])
        per = np.zeros((len(strong), len(clusters)), dtype="float32")
        np.add.at(per.T, assign, link.node_sim)
        counts = np.bincount(assign, minlength=len(clusters)).astype("float32")
        own_counts = counts[assign] - 1
        per[np.arange(len(strong)), assign] -= 1.0  # exclude self-similarity
        for i, k in enumerate(strong):
            own = float(per[i, assign[i]] / own_counts[i]) if own_counts[i] else None
            others = per[i] / np.where(counts > 0, counts, 1)
            others[assign[i]] = -1
            j = int(np.argmax(others))
            best_other = float(others[j])
            if best_other >= review and (own is None or own - best_other < margin):
                report["uncertain"].append(
                    {
                        "observation": k,
                        "speaker_id": mapping[k],
                        "own_similarity": None if own is None else round(own, 4),
                        "closest_other": ids[clusters[j]],
                        "other_similarity": round(best_other, 4),
                    }
                )
    for k, (best, second) in weak_info.items():
        if best >= review:
            report["uncertain"].append(
                {
                    "observation": k,
                    "speaker_id": mapping[k],
                    "weak_evidence": True,
                    "best_similarity": round(best, 4),
                    "second_similarity": round(second, 4),
                }
            )
    return report
