"""T3 task canary and T8 bench driver for spirivia-infer's resnet293 against production (pinned).

Production is the lab's scripts/08_speaker_id.py (imported, unmodified): its regions per diarized label
(`cluster_regions`), its window rule (< 0.25 s skipped), `embed_window_onnx` (fbank + CMN, ORT CPU,
OMP_NUM_THREADS threads), the per-window L2 + speech-weighted mean (`_weighted_mean`), and the decision
code in liblab.identity (`cannot_link`, `merge_labels`, `decide`) against the enrolled store filtered to
08's EMBED_MODEL, with 08's accept / reject / merge / min_decide thresholds. spirivia-infer replaces
only the per-window embedding (its `embed` command, one resident process for every recording).

Nothing is written into the library; enrolled names never leave this process (identities are reported
as indices into the sorted enrolled labels).

  canary <bin> <blob> <work_dir> <stem>...      T3: ORT (4 threads) vs ORT (1 thread, the floor) vs GPU
  bench <bin> <blob> <work_dir> <rounds> <stem>...
                                                 T8: interleaved, alternating order, child rusage CPU-s
"""
import importlib.util, json, os, resource, subprocess, sys, time, zlib

import numpy as np

LAB = os.path.expanduser("~/familiartools/spirivia-lab")


def gen_crc():
    with open(os.path.abspath(__file__), "rb") as f:
        return zlib.crc32(f.read()) & 0xFFFFFFFF


def prod():
    sys.path.insert(0, os.path.join(LAB, "scripts"))
    spec = importlib.util.spec_from_file_location("speaker_id_08", os.path.join(LAB, "scripts/08_speaker_id.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def windows(m, stem):
    """Per label: list of (i0, i1, weight) exactly as embed_regions_onnx slices (skipped ones dropped)."""
    audio = m.load_audio_16k(m.resolve_audio(stem))
    n = audio.shape[0]
    out, secs = {}, {}
    for spk, regions in sorted(m.cluster_regions(stem).items()):
        ws, total = [], 0.0
        for start, end in regions:
            total += end - start
            i0, i1 = max(0, int(round(start * m.SAMPLE_RATE))), min(n, int(round(end * m.SAMPLE_RATE)))
            if i1 - i0 < int(0.25 * m.SAMPLE_RATE):
                continue
            ws.append((i0, i1, max(end - start, 1e-3)))
        out[spk] = ws
        secs[spk] = round(total, 2)
    return audio, out, secs


def clusters_from(m, wins, secs, vecs_of):
    """08's cluster dict from per-window raw vectors (vecs_of(label) -> list aligned with wins[label])."""
    res = {}
    for spk, ws in wins.items():
        vs, wt = [], []
        for (i0, i1, w), v in zip(ws, vecs_of(spk)):
            if v is None or v.shape[0] != m.EMBED_DIM or not np.isfinite(v).all():
                continue
            vs.append(v / (np.linalg.norm(v) or 1.0))
            wt.append(w)
        res[spk] = {"vec": m._weighted_mean(vs, wt), "n_segments": len(ws), "speech_seconds": secs[spk]}
    return res


def decisions(m, clusters, store):
    from liblab import identity as idl
    accept, reject = m.ACCEPT, m.REJECT
    canon = idl.merge_labels(clusters, m.MERGE_COS, idl.cannot_link(clusters, store, accept, reject))
    groups = {}
    for c in sorted(set(canon.values())):
        members = sorted(l for l in canon if canon[l] == c)
        w = np.array([max(clusters[x]["speech_seconds"], 1e-3) for x in members])[:, None]
        vec = (np.vstack([clusters[x]["vec"] for x in members]) * w).sum(axis=0)
        groups[c] = {"vec": vec / (np.linalg.norm(vec) or 1.0), "speech_seconds": round(sum(clusters[x]["speech_seconds"] for x in members), 2), "members": members}
    d = idl.decide(groups, store, accept, reject, m.MIN_DECIDE_S)
    names = sorted(store)
    idx = lambda s: names.index(s) if s in names else (s if s is None or str(s).startswith("SPEAKER") else "other")
    out = {}
    for spk in sorted(clusters):
        dd = d[canon[spk]]
        out[spk] = {"group": canon[spk], "identity": idx(dd["identity"]), "confidence": dd["confidence"],
                    "best": idx(dd["best_match"]), "score": float(dd["score"]),
                    "scores": [float(dd["all_scores"].get(n, float("nan"))) for n in names]}
    return out


def store_of(m):
    meta, vecs = m.load_store()
    return {k: v for k, v in vecs.items() if (meta.get(k) or {}).get("model") == m.EMBED_MODEL}


def ort_embed(m, audio, wins, threads):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    m._SESSION = None
    m.get_session()
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    t0 = time.time()
    res = {spk: [m.embed_window_onnx(audio[i0:i1]) for i0, i1, _ in ws] for spk, ws in wins.items()}
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    return res, (r1.ru_utime + r1.ru_stime) - (r0.ru_utime + r0.ru_stime), time.time() - t0


def gpu_embed(binary, blob, work, jobs, batch=4):
    """jobs: [(stem, audio, wins)]: one resident process. Returns ({stem: {label: [raw vec]}}, accounting)."""
    os.makedirs(work, exist_ok=True)
    args = [binary, "embed", "--blob", blob, "--batch", str(batch)]
    order = []
    for stem, audio, wins in jobs:
        wave = os.path.join(work, f"{stem}.f32")
        if not os.path.exists(wave):
            audio.astype("<f4").tofile(wave)
        flat = [(spk, k) for spk, ws in wins.items() for k in range(len(ws))]
        req = {"wave": wave, "windows": [[wins[s][k][0], wins[s][k][1]] for s, k in flat]}
        rq, out = os.path.join(work, f"{stem}.req.json"), os.path.join(work, f"{stem}.emb.f32")
        with open(rq, "w") as f:
            json.dump(req, f)
        args += ["--req", rq, "--out", out]
        order.append((stem, flat, out))
    r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.time()
    p = subprocess.run(args, capture_output=True, text=True)
    wall = time.time() - t0
    r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    if p.returncode != 0:
        raise SystemExit(f"embed failed: {p.stderr[-2000:]}")
    lines = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
    res = {}
    for stem, flat, out in order:
        a = np.fromfile(out, dtype="<f4").reshape(-1, 512)
        per = {}
        for (spk, k), row in zip(flat, a):
            per.setdefault(spk, []).append(None if not np.isfinite(row).all() else row[256:].copy())
        res[stem] = per
    acc = {"process_cpu_s": (r1.ru_utime + r1.ru_stime) - (r0.ru_utime + r0.ru_stime), "wall_s": wall, "lines": lines,
           "ready": json.loads(p.stderr.strip().splitlines()[0]) if p.stderr.strip() else None}
    return res, acc


def cosv(a, b):
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) or 1.0))


def canary(binary, blob, work, stems):
    m = prod()
    store = store_of(m)
    names = sorted(store)
    report = {"generator_crc32": gen_crc(), "enrolled": len(names), "accept": m.ACCEPT, "reject": m.REJECT, "merge_cos": m.MERGE_COS, "min_decide_s": m.MIN_DECIDE_S, "stems": {}}
    jobs, ort4, ort1 = [], {}, {}
    for stem in stems:
        audio, wins, secs = windows(m, stem)
        jobs.append((stem, audio, wins))
        ort4[stem] = ort_embed(m, audio, wins, 4)
        ort1[stem] = ort_embed(m, audio, wins, 1)
        report["stems"][stem] = {"secs": secs}
    gpu, acc = gpu_embed(binary, blob, work, jobs)
    report["gpu_accounting"] = acc
    tot = {"labels": 0, "decision_diff_gpu": 0, "decision_diff_floor": 0, "group_diff_gpu": 0, "group_diff_floor": 0, "windows": 0}
    win_cos, win_cos_floor, cl_cos, cl_cos_floor, score_d, score_d_floor = [], [], [], [], [], []
    for stem, audio, wins in jobs:
        _, _, secs = windows(m, stem)
        if not wins:
            report["stems"][stem]["empty"] = True
            continue
        c4 = clusters_from(m, wins, secs, lambda s: ort4[stem][0][s])
        c1 = clusters_from(m, wins, secs, lambda s: ort1[stem][0][s])
        cg = clusters_from(m, wins, secs, lambda s: gpu[stem][s])
        for s in wins:
            for a, b, c in zip(ort4[stem][0][s], ort1[stem][0][s], gpu[stem][s]):
                tot["windows"] += 1
                win_cos.append(cosv(a, c)); win_cos_floor.append(cosv(a, b))
        d4, d1, dg = decisions(m, c4, store), decisions(m, c1, store), decisions(m, cg, store)
        st = report["stems"][stem]
        st["labels"] = {}
        for spk in sorted(c4):
            tot["labels"] += 1
            key = lambda d: (d["identity"], d["confidence"], d["best"])
            dgv, d1v = key(dg[spk]) != key(d4[spk]), key(d1[spk]) != key(d4[spk])
            tot["decision_diff_gpu"] += dgv; tot["decision_diff_floor"] += d1v
            # merges as the partition of labels into groups
            tot["group_diff_gpu"] += sorted(l for l in dg if dg[l]["group"] == dg[spk]["group"]) != sorted(l for l in d4 if d4[l]["group"] == d4[spk]["group"])
            tot["group_diff_floor"] += sorted(l for l in d1 if d1[l]["group"] == d1[spk]["group"]) != sorted(l for l in d4 if d4[l]["group"] == d4[spk]["group"])
            cl_cos.append(cosv(c4[spk]["vec"], cg[spk]["vec"])); cl_cos_floor.append(cosv(c4[spk]["vec"], c1[spk]["vec"]))
            sd = [abs(x - y) for x, y in zip(d4[spk]["scores"], dg[spk]["scores"]) if np.isfinite(x)]
            sf = [abs(x - y) for x, y in zip(d4[spk]["scores"], d1[spk]["scores"]) if np.isfinite(x)]
            score_d += sd; score_d_floor += sf
            # margin of the production decision to the nearest threshold, against the GPU score error
            sc = d4[spk]["score"]
            margin = min(abs(sc - m.ACCEPT), abs(sc - m.REJECT))
            st["labels"][spk] = {"prod": d4[spk]["confidence"], "prod_identity": d4[spk]["identity"], "gpu": dg[spk]["confidence"], "gpu_identity": dg[spk]["identity"],
                                 "floor": d1[spk]["confidence"], "score_prod": sc, "score_gpu": dg[spk]["score"], "margin": margin,
                                 "cluster_cos_gpu": cl_cos[-1], "cluster_cos_floor": cl_cos_floor[-1], "decision_differs": bool(dgv), "floor_differs": bool(d1v)}
        st["ort4_cpu_s"], st["ort4_wall_s"] = ort4[stem][1], ort4[stem][2]
        st["audio_s"] = sum((i1 - i0) / 16000 for ws in wins.values() for i0, i1, _ in ws)
    q = lambda v: {"min": float(np.min(v)), "p01": float(np.percentile(v, 1)), "median": float(np.median(v))} if v else None
    mx = lambda v: float(np.max(v)) if v else None
    report["summary"] = dict(tot, window_cos_gpu=q(win_cos), window_cos_floor=q(win_cos_floor), cluster_cos_gpu=q(cl_cos), cluster_cos_floor=q(cl_cos_floor),
                             max_score_diff_gpu=mx(score_d), max_score_diff_floor=mx(score_d_floor))
    print(json.dumps(report["summary"], indent=1))
    return report


def bench(binary, blob, work, rounds, stems):
    m = prod()
    jobs = []
    for stem in stems:
        audio, wins, _ = windows(m, stem)
        jobs.append((stem, audio, wins))
    audio_s = {s: sum((i1 - i0) / 16000 for ws in w.values() for i0, i1, _ in ws) for s, _, w in jobs}
    rows = []
    for r in range(rounds):
        order = ["ort", "gpu"] if r % 2 == 0 else ["gpu", "ort"]
        for which in order:
            if which == "gpu":
                _, acc = gpu_embed(binary, blob, work, jobs)
                per = {l["req"].split("/")[-1].split(".req")[0]: l for l in acc["lines"] if "req" in l}
                for s in stems:
                    rows.append({"round": r, "path": "gpu", "stem": s, "audio_s": audio_s[s], "cpu_s": per[s]["cpu_s"], "gpu_s": per[s]["gpu_s"], "fbank_cpu_s": per[s]["fbank_cpu_s"]})
                rows.append({"round": r, "path": "gpu-process", "audio_s": sum(audio_s.values()), "cpu_s": acc["process_cpu_s"], "wall_s": acc["wall_s"], "ready": acc["ready"]})
            else:
                for s, audio, wins in jobs:
                    _, cpu, wall = ort_embed(m, audio, wins, 4)
                    rows.append({"round": r, "path": "ort4", "stem": s, "audio_s": audio_s[s], "cpu_s": cpu, "wall_s": wall})
    for row in rows:
        print(json.dumps(row))
    return {"generator_crc32": gen_crc(), "rows": rows}


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "canary":
        rep = canary(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    elif cmd == "bench":
        rep = bench(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6:])
    else:
        sys.exit(__doc__)
    with open(os.path.join(sys.argv[4], f"{cmd}.json"), "w") as f:
        json.dump(rep, f, indent=1, default=str)
