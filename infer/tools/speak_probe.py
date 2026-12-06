"""Speak each line of a file through a gpud socket; per link: time to first audio (request sent to the
first part frame), wall, audio seconds, RTF (wall / audio). Writes NN.wav (24 kHz s16).
usage: speak_probe.py SOCKET LANG LINKS.txt OUTDIR [SEED]"""
import json, socket, struct, sys, time, wave, array
sock, lang, links, out = sys.argv[1:5]
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
def send(s, j, b=b""):
    d = json.dumps(j).encode(); s.sendall(struct.pack("<II", len(d), len(b)) + d + b)
def recv(s):
    def rd(n):
        b = b""
        while len(b) < n:
            c = s.recv(n - len(b))
            if not c: raise EOFError
            b += c
        return b
    a, b = struct.unpack("<II", rd(8)); return json.loads(rd(a)), rd(b)
s = socket.socket(socket.AF_UNIX); s.connect(sock)
send(s, {"op": "hello", "version": 1}); print(recv(s)[0], flush=True)
tot_w = tot_a = 0.0
for i, line in enumerate([l.strip() for l in open(links) if l.strip()]):
    t0 = time.time(); first = None; pcm = array.array("h")
    send(s, {"op": "speak", "job": f"probe-{i}", "model": "qwen3-tts-0.6b", "text": line, "voice": "p231", "lang": lang, "format": "s16", "seed": seed + i})
    while True:
        j, b = recv(s)
        if j["type"] == "part":
            if first is None: first = time.time() - t0
            pcm.frombytes(b)
        elif j["type"] == "done": break
        else: print(j); sys.exit(1)
    wall = time.time() - t0; audio = len(pcm) / 24000; tot_w += wall; tot_a += audio
    with wave.open(f"{out}/{i+1:02d}.wav", "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm.tobytes())
    print(json.dumps({"link": i + 1, "first_audio_s": round(first, 3), "wall_s": round(wall, 3), "audio_s": round(audio, 3), "rtf": round(wall / audio, 3), "parts": j.get("parts"), "cost": j.get("cost")}), flush=True)
print(json.dumps({"wall_s": round(tot_w, 3), "audio_s": round(tot_a, 3), "rtf": round(tot_w / tot_a, 3)}))
