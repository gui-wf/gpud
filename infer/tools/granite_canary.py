"""T3 task canary for granite: a candidate's vectors against production (spirivia-embed, 2 threads) on
the committed eval texts, with the noise floor of two trusted CPU configs (2 against 4 ORT threads).

  python3 granite_canary.py <dir> <cand_tag> [floor_tag]
reads <dir>/p.<tag>.f32, q.<tag>.f32 (passages, queries) for tag prod2, the candidate and the floor
config (default prod4). Metrics per candidate: worst and mean cosine to production; top-5 passage lists
per query (order and membership) equal; floor (0.626) and gap (0.05) decisions of meaning-gate.toml.
A decision is required equal where production's margin to the threshold, or between the two ranked
scores, is more than 2x the candidate's worst score error (design T3). Exit 1 on failure.
"""
import json, os, struct, sys

FLOOR, GAP, DIM = 0.626, 0.05, 384


def load(p):
    b = open(p, "rb").read()
    v = struct.unpack(f"<{len(b) // 4}f", b)
    return [v[i:i + DIM] for i in range(0, len(v), DIM)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def analyse(d, tag):
    P, Q = load(f"{d}/p.{tag}.f32"), load(f"{d}/q.{tag}.f32")
    return P, Q, [[dot(q, p) for p in P] for q in Q]


def main():
    d, cand = sys.argv[1], sys.argv[2]
    floor_tag = sys.argv[3] if len(sys.argv) > 3 else "prod4"
    P0, Q0, S0 = analyse(d, "prod2")
    out = {}
    for tag in [floor_tag, cand]:
        P, Q, S = analyse(d, tag)
        cos = [dot(a, b) / (dot(a, a) * dot(b, b)) ** 0.5 for a, b in zip(P + Q, P0 + Q0)]
        bit_equal = sum(a == b for a, b in zip(P + Q, P0 + Q0))
        err = max(abs(s - s0) for row, row0 in zip(S, S0) for s, s0 in zip(row, row0))
        top_flip = top_set = 0
        need_flip = 0
        floor_flip = gap_flip = 0
        for row, row0 in zip(S, S0):
            r = sorted(range(len(row)), key=lambda i: -row[i])[:5]
            r0 = sorted(range(len(row0)), key=lambda i: -row0[i])[:5]
            top_flip += r != r0
            top_set += set(r) != set(r0)
            # adjacent ranked pairs with a margin above 2x the error must keep their order
            full0 = sorted(range(len(row0)), key=lambda i: -row0[i])[:6]
            for a, b in zip(full0, full0[1:]):
                if row0[a] - row0[b] > 2 * err and not row[a] > row[b]:
                    need_flip += 1
            for i in range(len(row)):
                if abs(row0[i] - FLOOR) > 2 * err and (row[i] >= FLOOR) != (row0[i] >= FLOOR):
                    floor_flip += 1
            best, best0 = max(row), max(row0)
            for i in range(len(row)):
                m = abs((best0 - row0[i]) - GAP)
                if m > 2 * err * 2 and ((best - row[i]) <= GAP) != ((best0 - row0[i]) <= GAP):
                    gap_flip += 1
        out[tag] = {"min_cos": min(cos), "mean_1m_cos": sum(1 - c for c in cos) / len(cos), "max_score_err": err,
                    "top5_order_diff": top_flip, "top5_set_diff": top_set, "margin_order_flips": need_flip,
                    "floor_flips_outside_margin": floor_flip, "gap_flips_outside_margin": gap_flip, "queries": len(Q), "passages": len(P), "bit_equal_vectors": bit_equal}
    fl, c = out[floor_tag], out[cand]
    ok = (c["margin_order_flips"] == 0 and c["floor_flips_outside_margin"] == 0 and c["gap_flips_outside_margin"] == 0
          and c["top5_order_diff"] <= fl["top5_order_diff"] and c["top5_set_diff"] <= fl["top5_set_diff"])
    out["verdict_strict_floor"] = ok
    print(json.dumps(out, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
