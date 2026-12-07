#!/usr/bin/env nix-shell
#! nix-shell -i python3 -p python3
"""Listen to a gpud speak stream the way a player would, without playing it: playback starts when the
first part arrives and runs on the wall clock; a part that arrives after the audio before it has run
out leaves silence (an underrun) where the listener would have heard nothing. Writes what the listener
hears to OUT (24 kHz s16 WAV, gaps included) and prints one JSON line per link: time to first audio,
underruns (count, seconds, and where: [heard s, gap s]), the smallest lead (audio queued ahead of the
playhead when a part after the first arrived), wall, audio, RTF (wall / audio).
usage: speak_stream.py SOCKET LANG LINKS.txt OUTDIR [SEED] [VOICE] [NAMES]
NAMES: comma-separated output names, one per link (default 01, 02, ...)."""
import array, json, socket, struct, sys, time, wave

sock, lang, links, out = sys.argv[1:5]
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
voice = sys.argv[6] if len(sys.argv) > 6 else "auto"
names = sys.argv[7].split(",") if len(sys.argv) > 7 else None
SR = 24000


def send(s, j, b=b""):
    d = json.dumps(j).encode()
    s.sendall(struct.pack("<II", len(d), len(b)) + d + b)


def recv(s):
    def rd(n):
        b = b""
        while len(b) < n:
            c = s.recv(n - len(b))
            if not c:
                raise EOFError
            b += c
        return b
    a, b = struct.unpack("<II", rd(8))
    return json.loads(rd(a)), rd(b)


s = socket.socket(socket.AF_UNIX)
s.connect(sock)
send(s, {"op": "hello", "version": 1})
print(recv(s)[0], flush=True)
tot_w = tot_a = 0.0
lines = [l.strip() for l in open(links) if l.strip()]
for i, line in enumerate(lines):
    t0 = time.monotonic()
    heard = array.array("h")
    start = None      # wall time playback started (first part)
    end = 0.0         # wall time the queued audio runs out
    under_n, under_s, min_lead, parts, under_at = 0, 0.0, None, 0, []
    send(s, {"op": "speak", "job": f"stream-{i}", "model": "qwen3-tts-0.6b", "text": line, "voice": voice, "lang": lang, "format": "s16", "seed": seed + i})
    while True:
        j, b = recv(s)
        now = time.monotonic()
        if j["type"] == "part":
            parts += 1
            pcm = array.array("h")
            pcm.frombytes(b)
            if start is None:
                start, end = now, now
            else:
                if now > end:
                    gap = now - end
                    under_n += 1
                    under_s += gap
                    under_at.append([round(len(heard) / SR, 2), round(gap, 3)])
                    heard.extend([0] * round(gap * SR))
                    end = now
                # the lead a part found (the first part's is 0 by definition, so it is not counted)
                lead = end - now
                min_lead = lead if min_lead is None else min(min_lead, lead)
            heard.extend(pcm)
            end += len(pcm) / SR
        elif j["type"] == "done":
            break
        else:
            print(j)
            sys.exit(1)
    wall = time.monotonic() - t0
    audio = (len(heard) / SR) - under_s
    tot_w += wall
    tot_a += audio
    name = names[i] if names else f"{i + 1:02d}"
    with wave.open(f"{out}/{name}.wav", "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(heard.tobytes())
    print(json.dumps({"link": name, "first_audio_s": round(start - t0, 3), "underruns": under_n, "underrun_s": round(under_s, 3), "underrun_at": under_at,
                      "min_lead_s": None if min_lead is None else round(min_lead, 3), "parts": parts, "wall_s": round(wall, 3), "audio_s": round(audio, 3),
                      "rtf": round(wall / audio, 3), "cost": j.get("cost")}), flush=True)
print(json.dumps({"wall_s": round(tot_w, 3), "audio_s": round(tot_a, 3), "rtf": round(tot_w / tot_a, 3)}))
