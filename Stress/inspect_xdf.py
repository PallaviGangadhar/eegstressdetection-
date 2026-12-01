import sys
import pyxdf

if len(sys.argv) != 2:
    raise SystemExit("Usage: python inspect_xdf.py recording.xdf")

streams, header = pyxdf.load_xdf(sys.argv[1])
print("Streams found:", len(streams))
for i, s in enumerate(streams):
    info = s["info"]
    print(f"\nStream {i}")
    print("Name:", info.get("name", [""])[0])
    print("Type:", info.get("type", [""])[0])
    print("Nominal sampling rate:", info.get("nominal_srate", [""])[0])
    print("Data shape:", getattr(s["time_series"], "shape", None))
    channels = info.get("desc", [{}])[0].get("channels", [{}])[0].get("channel", [])
    labels = [c.get("label", [""])[0] for c in channels]
    print("Channel labels:", labels)
