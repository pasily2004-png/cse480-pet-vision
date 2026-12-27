"""Make the published page load fast.

    python scripts/slim_page.py journey/CSE480_journey.html docs

Takes the code and the results out of the one big file and writes a small page (the design is in
scripts/page/), data.js (code, inputs and outputs, loaded afterwards) and app.js. Pictures are
stored as WebP to make them smaller.
"""
import base64, hashlib, io, json, sys
from pathlib import Path
from PIL import Image

src, out = Path(sys.argv[1]), Path(sys.argv[2])
html = src.read_text(encoding="utf-8")
head, script = html.split("<script>\n", 1)
script, tail = script.rsplit("</script>", 1)
data_part, app = script.split(";\nconst $=", 1)
code_json, trace_json = data_part[len("const F="):].split(",T=", 1)
code, trace = json.loads(code_json), json.loads(trace_json)

def shrink(uri):
    raw = base64.b64decode(uri.split(",", 1)[1])
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    best = (len(raw), uri)
    for opts in ({"lossless": True}, {"quality": 80}):
        if uri.startswith("data:image/jpeg") and "lossless" in opts:
            continue
        b = io.BytesIO(); im.save(b, "WEBP", method=6, **opts)
        if len(b.getvalue()) < best[0]:
            best = (len(b.getvalue()), "data:image/webp;base64," + base64.b64encode(b.getvalue()).decode())
    return best[1]

trace["photo"] = shrink(trace["photo"])
for f in trace["files"].values():
    for item in f["in"] + f["out"]:
        if "img" in item:
            item["img"] = shrink(item["img"])

data = "window.PAGE=" + json.dumps({"F": code, "T": trace}, separators=(",", ":")) + ";"
page = Path(__file__).resolve().parent / "page"
app = (page / "app.js").read_text(encoding="utf-8")
template = (page / "template.html").read_text(encoding="utf-8")
css = "\n".join(line for line in head.splitlines() if line.startswith(("pre ", "td.", "span.", "#code")))
version = hashlib.sha1((data + app + template).encode()).hexdigest()[:8]   # so browsers do not show an old copy

out.mkdir(parents=True, exist_ok=True)
(out / "data.js").write_text(data, encoding="utf-8")
(out / "app.js").write_text(app.replace("VERSION", version), encoding="utf-8")
(out / "index.html").write_text(template.replace("/*CODE_CSS*/", css).replace("VERSION", version), encoding="utf-8")
(out / ".nojekyll").touch()
for n in ("index.html", "data.js", "app.js"):
    print(f"{n:11s} {(out / n).stat().st_size / 1024:8.0f} KB")
