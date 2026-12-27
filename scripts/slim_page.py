"""Make the published page load fast.

    python scripts/slim_page.py journey/CSE480_journey.html docs

Splits the one big file into a small page (flowchart, shown at once), data.js (code, inputs and
outputs, loaded afterwards) and app.js, and stores the pictures as WebP to make them smaller.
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

data = "const F=" + json.dumps(code, separators=(",", ":")) + ",T=" + json.dumps(trace, separators=(",", ":")) + ";"
app = "const $=" + app
version = hashlib.sha1((data + app).encode()).hexdigest()[:8]     # so browsers do not show an old copy
loader = """<div id="loading" style="position:fixed;right:12px;top:12px;background:#fff;border:1px solid #ddd;border-radius:8px;padding:8px 12px;font-size:13px">Loading file details…</div>
<script>
(function(){
  // show the whole flowchart straight away
  var m=document.getElementById('map'),W=m.clientWidth,H=m.clientHeight,k=Math.min(W/1650,(H-60)/1720);
  document.getElementById('view').setAttribute('transform','translate('+((W-1650*k)/2+70*k)+' '+((H-60-1720*k)/2+160*k)+') scale('+k+')');
  function load(src,then){var s=document.createElement('script');s.src=src;s.onload=then;
    s.onerror=function(){document.getElementById('loading').textContent='Could not load. Refresh the page.'};document.body.appendChild(s)}
  requestAnimationFrame(function(){load('data.js?v=VERSION',function(){load('app.js?v=VERSION',function(){document.getElementById('loading').remove()})})});
})();
</script>""".replace("VERSION", version)

out.mkdir(parents=True, exist_ok=True)
(out / "data.js").write_text(data, encoding="utf-8")
(out / "app.js").write_text(app, encoding="utf-8")
(out / "index.html").write_text(head + loader + tail, encoding="utf-8")
(out / ".nojekyll").touch()
for n in ("index.html", "data.js", "app.js"):
    print(f"{n:11s} {(out / n).stat().st_size / 1024:8.0f} KB")
