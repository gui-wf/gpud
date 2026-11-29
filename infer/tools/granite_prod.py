"""Drive the production encoder (`spirivia-embed serve`, the sidecar the library spawns) over a JSON list
of texts and write its vectors as little-endian f32 [n x dim]. Prints one JSON line: CPU-s of the
sidecar process (all its threads, from /proc/<pid>/stat) split into load (until the ready line) and
work (the requests), wall times, and the request count.

  python3 granite_prod.py <spirivia-embed> <model_dir> <texts.json> <out.f32> <batch> <threads> [role]

batch 1 sends one request per text (the query lane); the index lane sends batches of 4 (lane.rs).
Needs ORT_DYLIB_PATH in the environment (the dev shell sets it).
"""
import json, os, struct, subprocess, sys, time

TCK = os.sysconf("SC_CLK_TCK")


def cpu(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / TCK  # utime + stime (fields 14, 15)


def main():
    exe, model, texts_p, out_p, batch, threads = sys.argv[1:7]
    role = sys.argv[7] if len(sys.argv) > 7 else "passage"
    batch, texts = int(batch), json.load(open(texts_p))
    t0 = time.monotonic()
    p = subprocess.Popen([exe, "serve", "--model-dir", model, "--threads", threads], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    ready = json.loads(p.stdout.readline())
    c_load, t_load = cpu(p.pid), time.monotonic()
    vecs = []
    for i in range(0, len(texts), batch):
        p.stdin.write(json.dumps({"id": i, "role": role, "texts": texts[i:i + batch]}) + "\n")
        p.stdin.flush()
        r = json.loads(p.stdout.readline())
        if r.get("error"):
            raise SystemExit(r["error"])
        vecs.extend(r["vectors"])
    c_work, t_work = cpu(p.pid) - c_load, time.monotonic() - t_load
    p.stdin.close()
    p.wait()
    with open(out_p, "wb") as f:
        for v in vecs:
            f.write(struct.pack(f"<{len(v)}f", *v))
    print(json.dumps({"texts": len(texts), "batch": batch, "threads": int(threads), "cpu_load_s": c_load, "cpu_work_s": c_work,
                      "wall_load_s": t_load - t0, "wall_work_s": t_work, "model": ready["ready"]["version"]}))


if __name__ == "__main__":
    main()
