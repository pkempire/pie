"""Working Memory blog builder — markdown sources -> self-contained HTML pages.

Workflow (auditable by design):
  posts/<slug>.md          the source of truth: YAML frontmatter + markdown. Reviewed in git diffs.
  assets/<slug>/*          images/SVGs referenced by the post (inlined into the HTML at build).
  build.py                 this file. `python3 blog/build.py` rebuilds site/ from scratch.
  site/<slug>/index.html   built output — fully self-contained (CSS + SVGs inlined, no CDN),
                           drop into GitHub Pages or any personal site as-is.
  site/index.html          the blog index.

Markdown extras understood:
  ```lang ... ```                      code blocks, syntax-highlighted at build time (pygments)
  <!--paper: arxiv_id | Title | one-line takeaway -->   renders a styled paper-embed card
  <!--figure: assets/<slug>/file.svg | caption -->      inlines the SVG with a caption
  <!--wide-->  ... <!--/wide-->        full-bleed section (charts, tables)

Design language matches research/content/memory-map.html (same palette/typography) so the blog,
the map, and video assets read as one system.
"""
from __future__ import annotations
import html as html_mod
import re
import shutil
from datetime import date
from pathlib import Path

import markdown
from pygments.formatters import HtmlFormatter

ROOT = Path(__file__).resolve().parent
POSTS, ASSETS, SITE = ROOT / "posts", ROOT / "assets", ROOT / "site"

CSS = """
:root{--ink:#171a1f;--ink2:#565b64;--ink3:#878c96;--hair:#dcdfe4;--hair2:#e9ebef;
--paper:#eef0ec;--card:#fcfcfb;--teal:#0d8a77;--rose:#bd3356;--amber:#a2680b;
--mono:ui-monospace,"SF Mono","JetBrains Mono",Menlo,Consolas,monospace;
--sans:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
--serif:Charter,Georgia,"Times New Roman",serif}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font-family:var(--serif);
-webkit-font-smoothing:antialiased;line-height:1.65;font-size:18px}
.wrap{max-width:720px;margin:0 auto;padding:48px 20px 80px}
.kicker{font-family:var(--mono);font-size:11px;letter-spacing:.16em;text-transform:uppercase;
color:var(--ink2);display:flex;justify-content:space-between;border-bottom:1.5px solid var(--ink);
padding-bottom:14px;margin-bottom:28px}
h1{font-family:var(--sans);font-size:clamp(30px,5vw,44px);line-height:1.05;letter-spacing:-.02em;
font-weight:800;margin:0 0 10px}
.dek{font-size:20px;color:var(--ink2);margin:0 0 6px;line-height:1.45}
.meta{font-family:var(--mono);font-size:12px;color:var(--ink3);margin-bottom:36px}
h2{font-family:var(--sans);font-size:26px;letter-spacing:-.015em;margin:44px 0 12px}
h3{font-family:var(--sans);font-size:20px;margin:32px 0 8px}
p{margin:0 0 18px}
a{color:var(--ink);text-decoration:none;border-bottom:1px solid var(--hair);transition:border-color .15s}
a:hover{border-bottom-color:var(--ink)}
strong{font-weight:700}
blockquote{margin:24px 0;padding:4px 0 4px 18px;border-left:3px solid var(--ink);color:var(--ink2);font-style:italic}
ul,ol{padding-left:24px;margin:0 0 18px}
li{margin-bottom:6px}
hr{border:none;border-top:1px solid var(--hair);margin:40px 0}
code{font-family:var(--mono);font-size:.85em;background:var(--hair2);padding:1px 5px;border-radius:4px}
pre{background:#14161a;color:#e6e8ec;border-radius:8px;padding:16px 18px;overflow-x:auto;
font-size:13.5px;line-height:1.55;margin:0 0 22px}
pre code{background:none;padding:0;color:inherit;font-size:inherit}
table{border-collapse:collapse;width:100%;font-family:var(--sans);font-size:14.5px;margin:0 0 22px}
th{font-family:var(--mono);font-size:11px;letter-spacing:.06em;text-transform:uppercase;text-align:left;
border-bottom:1.5px solid var(--ink);padding:8px 10px}
td{border-bottom:1px solid var(--hair);padding:9px 10px;vertical-align:top}
.paper-card{display:block;border:1.5px solid var(--ink);background:var(--card);padding:14px 16px;
margin:0 0 22px;font-family:var(--sans)}
.paper-card .pc-id{font-family:var(--mono);font-size:11px;color:var(--rose);letter-spacing:.05em}
.paper-card .pc-title{font-weight:700;font-size:16px;margin:3px 0 4px}
.paper-card .pc-take{font-size:14.5px;color:var(--ink2)}
figure{margin:28px 0}
figure svg,figure img{max-width:100%;height:auto;display:block;margin:0 auto}
figcaption{font-family:var(--mono);font-size:12px;color:var(--ink3);text-align:center;margin-top:10px}
.wide{margin-left:calc(50% - 50vw);margin-right:calc(50% - 50vw);padding:0 20px;max-width:100vw}
.wide>*{max-width:1080px;margin-left:auto;margin-right:auto}
.foot{margin-top:56px;padding-top:14px;border-top:1px solid var(--hair);font-family:var(--mono);
font-size:12px;color:var(--ink3);display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
.idx-item{display:block;border:1.5px solid var(--ink);background:var(--card);padding:18px 20px;margin-bottom:14px}
.idx-item h2{margin:0 0 6px;font-size:22px}
.idx-item .dek{font-size:16px;margin:0}
@media(prefers-color-scheme:dark){:root{--ink:#e8eaee;--ink2:#a8adb8;--ink3:#767c88;
--hair:#33363d;--hair2:#26292f;--paper:#151619;--card:#1c1e22}
pre{background:#0d0e11}}
"""

PAPER_RE = re.compile(r"<!--paper:\s*([^|]+)\|([^|]+)\|([^>]+?)-->")
FIGURE_RE = re.compile(r"<!--figure:\s*([^|]+?)\s*(?:\|\s*([^>]+?))?\s*-->")


def parse_front(text: str) -> tuple[dict, str]:
    meta = {}
    if text.startswith("---"):
        _, front, body = text.split("---", 2)
        for line in front.strip().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip().strip('"')
        return meta, body
    return meta, text


def expand_directives(md_text: str, slug: str) -> str:
    def paper(m):
        pid, title, take = (s.strip() for s in m.groups())
        href = f"https://arxiv.org/abs/{pid}" if re.match(r"^\d{4}\.\d{4,5}", pid) else pid
        return (f'<a class="paper-card" href="{href}"><span class="pc-id">{html_mod.escape(pid)}</span>'
                f'<div class="pc-title">{html_mod.escape(title)}</div>'
                f'<div class="pc-take">{html_mod.escape(take)}</div></a>')

    def figure(m):
        rel, caption = m.group(1).strip(), (m.group(2) or "").strip()
        path = ROOT / rel
        body = path.read_text() if path.suffix == ".svg" else f'<img src="{rel}" alt="{html_mod.escape(caption)}">'
        cap = f"<figcaption>{html_mod.escape(caption)}</figcaption>" if caption else ""
        return f"<figure>{body}{cap}</figure>"

    md_text = PAPER_RE.sub(paper, md_text)
    md_text = FIGURE_RE.sub(figure, md_text)
    md_text = md_text.replace("<!--wide-->", '<div class="wide">').replace("<!--/wide-->", "</div>")
    return md_text


def render(meta: dict, body_html: str, highlight_css: str) -> str:
    title = meta.get("title", "Untitled")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html_mod.escape(title)}</title>
<meta name="description" content="{html_mod.escape(meta.get('dek', ''))}">
<style>{CSS}\n{highlight_css}</style></head><body><div class="wrap">
<div class="kicker"><span>Working Memory</span><span>{html_mod.escape(meta.get('date', str(date.today())))}</span></div>
<h1>{html_mod.escape(title)}</h1>
<p class="dek">{html_mod.escape(meta.get('dek', ''))}</p>
<div class="meta">{html_mod.escape(meta.get('read', ''))}</div>
{body_html}
<div class="foot"><span>Working Memory — how models remember, reason about time, and learn</span>
<span><a href="../index.html">all posts</a></span></div>
</div></body></html>"""


def main():
    SITE.mkdir(exist_ok=True)
    hl = HtmlFormatter(style="monokai").get_style_defs(".codehilite")
    index_items = []
    for src in sorted(POSTS.glob("*.md")):
        slug = src.stem
        meta, body = parse_front(src.read_text())
        body = expand_directives(body, slug)
        body_html = markdown.markdown(body, extensions=["tables", "fenced_code", "codehilite", "toc"])
        out = SITE / slug
        out.mkdir(exist_ok=True)
        (out / "index.html").write_text(render(meta, body_html, hl))
        index_items.append((meta.get("date", ""), slug, meta))
        print(f"built site/{slug}/index.html")
    items = "\n".join(
        f'<a class="idx-item" href="{slug}/index.html"><h2>{html_mod.escape(m.get("title", slug))}</h2>'
        f'<p class="dek">{html_mod.escape(m.get("dek", ""))}</p></a>'
        for _, slug, m in sorted(index_items, reverse=True))
    (SITE / "index.html").write_text(render(
        {"title": "Working Memory", "dek": "How models remember, reason about time, and learn from experience.",
         "date": str(date.today())}, items, hl))
    print(f"built site/index.html ({len(index_items)} posts)")


if __name__ == "__main__":
    main()
