"""Harfgosh (حرف گوش): a cozy pixel-art front end for the Urdu and English chat demo.

    python -m final_project.demo.prepare_assets       # once: clean images from the originals
    python -m final_project.demo.app_pixel            # http://127.0.0.1:7860
    python -m final_project.demo.app_pixel --share    # public link (Gradio tunnel)

Same backend as app.py (final_project/demo/backend.py, stream_chat), only a
different interface: a title screen, the chat, a model picker and an about
page over a still pixel lakeside, with light CSS animations. Every image in
assets/ is optional; without them the scene falls back to a sky gradient and
no bunny. Gradio 6 takes custom css, js and head in launch(), so
launch_kwargs() returns them next to the Blocks.
"""
import argparse
import html
import re
from pathlib import Path
from urllib.parse import quote

from final_project.demo import backend

ASSETS = Path(__file__).resolve().parent / "assets"
POSES = ["idle", "thinking", "happy", "wave"]
CARDS = {   # key: (tag, one line of description, ours)
    "run_a": ("CPT + SFT", "Urdu pre-training with English replay, then instruction tuning.", True),
    "run_b": ("SFT only", "The same instruction tuning on the untouched base model.", True),
    "base": ("no tuning", "Qwen2.5-0.5B as released; it mostly continues text.", False),
    "instruct": ("official chat model", "Qwen2.5-0.5B-Instruct from Alibaba, for comparison.", False),
}
CARD_ORDER = ["run_a", "run_b", "base", "instruct"]
EXAMPLES = ["پاکستان کا دارالحکومت کون سا شہر ہے؟",
            "صحت مند رہنے کے لیے تین اچھی عادتیں بتائیں۔",
            "What is the capital of Pakistan?",
            "Translate into Urdu: The weather is pleasant today."]
CURSOR = '<span class="dcursor">▌</span>'
DOTS = '<span class="ddots"><span></span><span></span><span></span></span>'
WAKE = ('<span class="dwake"><span class="dbar"><span></span></span>'
        '<span class="dwake-text">Harfgosh is waking up...'
        '</span></span>')
PLACEHOLDERS = re.compile(r'<span class="(dcursor|ddots|dwake)">.*$', re.S)
GREETING = ('<div class="d-greet"><p>Salam! Ask me anything in Urdu or English.</p>'
            '<p class="d-ur-line" dir="rtl">سلام! اردو یا انگریزی میں کچھ بھی پوچھیں۔</p></div>')

# ------------------------------------------------------------------ assets

def asset_url(name):
    """URL of an optional image in assets/, or None when the file is missing."""
    path = ASSETS / name
    return f"/gradio_api/file={quote(path.as_posix(), safe='/:')}" if path.exists() else None


def bunny_urls():
    urls = {p: asset_url(f"bunny_{p}.png") for p in POSES}
    fallback = asset_url("bunny_fallback.png")
    return {p: (u or fallback) for p, u in urls.items()}


# ------------------------------------------------------------------ scene and screens

FISH_SVG = ('<svg viewBox="0 0 12 7" width="100%" height="100%" shape-rendering="crispEdges" aria-hidden="true">'
            '<rect x="2" y="1" width="6" height="5" fill="#F2994A"/><rect x="1" y="2" width="1" height="3" '
            'fill="#F2994A"/><rect x="8" y="2" width="1" height="3" fill="#F2994A"/><rect x="9" y="1" width="2" '
            'height="2" fill="#E8735F"/><rect x="9" y="4" width="2" height="2" fill="#E8735F"/><rect x="3" '
            'y="2" width="1" height="1" fill="#4A3B32"/><rect x="5" y="2" width="2" height="1" fill="#F7C98B"/>'
            '</svg>')


def scene_html():
    """Background layer (behind the panels) and front layer (bunny, fish, ripples, day/dusk toggle)."""
    urls = bunny_urls()
    data = " ".join(f'data-{p}="{u}"' for p, u in urls.items() if u)
    bunny = f'<img id="d-bunny" class="d-bunny" alt="" src="{urls["wave"]}" {data}>' if urls["wave"] else ""
    clouds = "".join(f'<div class="d-cloud c{i}"></div>' for i in range(1, 4))
    petals = "".join(f'<div class="d-petal p{i}"></div>' for i in range(1, 10))
    flies = "".join(f'<div class="d-fly f{i}"></div>' for i in range(1, 7))
    back = (f'<div id="d-scene" class="d-scene" aria-hidden="true"><div class="d-bg"></div>'
            f'<div class="d-clouds">{clouds}</div><div class="d-anchor"><div class="d-shimmer"></div>{flies}</div>'
            f'{petals}<div class="d-duskov"></div></div>')
    front = (f'<div class="d-front" aria-hidden="true"><div class="d-anchor">'
             f'<div id="d-ripples" class="d-ripples"><span></span><span></span><span></span></div>'
             f'<div id="d-fish" class="d-fish">{FISH_SVG}</div><div class="d-bunny-wrap">{bunny}</div></div></div>'
             '<button id="d-dusk" class="d-dusk" type="button" title="day or dusk">🌙 dusk</button>')
    return back + front


def title_html():
    letters = "".join(f'<span style="--i:{i}">{c}</span>' for i, c in enumerate("HARFGOSH"))
    floating = "".join(f'<span class="d-float l{i}">{c}</span>' for i, c in enumerate("حرفگوش"))
    sparks = "".join(f'<span class="d-spark s{i}"></span>' for i in range(1, 5))
    return (f'<div class="d-title">{floating}{sparks}<h1 class="d-type" aria-label="Harfgosh">{letters}</h1>'
            '<p class="d-ur d-name" dir="rtl">حرف گوش</p>'
            '<p class="d-tag">the bunny who listens to every letter</p></div>')


def cards_html(models, default):
    labels = {k: label for k, label, _ in models}
    keys = [k for k in CARD_ORDER if k in labels] + [k for k in labels if k not in CARD_ORDER]
    cards = []
    for k in keys:
        tag, desc, ours = CARDS.get(k, ("", "", False))
        badge = '<span class="d-badge">★ ours</span>' if ours else ""
        sel = " selected" if k == default else ""
        cards.append(f'<div class="d-card{sel}" data-key="{k}" role="button" tabindex="0">{badge}'
                     f'<span class="d-card-name">{html.escape(labels[k])}</span>'
                     f'<span class="d-card-tag">{html.escape(tag)}</span>'
                     f'<span class="d-card-desc">{html.escape(desc)}</span>'
                     f'<span class="d-card-src">answers: {html.escape(backend.answer_source(k))}</span></div>')
    return '<div class="d-cards">' + "".join(cards) + "</div>"


DECODING_NOTE = "greedy decoding · repetition penalty 1.15 · 384 new tokens"
TEAM = ["Rameen Arshad", "Adeena Reeham", "Laiba Riaz", "Zaynab Shahid"]
ABOUT_HTML = (
    "<h2>The project</h2>"
    "<p>Large language models work well in English but much worse in Urdu, and the big models that handle Urdu are "
    "too costly to run locally. We adapted a compact open model, Qwen2.5-0.5B, into a bilingual Urdu and English "
    "assistant in two stages: continual pre-training on Urdu text with an English replay buffer, so it learns Urdu "
    "without forgetting English, then supervised fine-tuning on Urdu and English instructions in a chat format, so it "
    "follows instructions and replies in the language it is asked in. It is a small model, so its answers can be "
    "wrong; treat it as a demo.</p>"
    '<p class="d-tiny d-course">CS 417 Large Language Models · BSCS-13 · LLM-Group-02 · Instructor: Prof. Dr. Naima Iltaf</p>'
    '<h3 class="d-made"><span class="d-heart" aria-hidden="true"></span>Made by</h3>'
    '<div class="d-team">' + "".join(f'<div class="d-member{" d-member-mint" if i % 2 else ""}">{n}</div>'
                                   for i, n in enumerate(TEAM)) + "</div>"
    f'<p class="d-tiny">{DECODING_NOTE}</p>')


ARROW = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='20' height='20' "
         "shape-rendering='crispEdges'%3E%3Cpath d='M2 2h2v2h2v2h2v2h2v2h2v2h2v2h-6v2h2v2h-2v2h-2v-2h-2v-2h-2z' "
         "fill='%234A3B32'/%3E%3Cpath d='M4 5h2v2h2v2h2v2h2v2h2v1h-6v2h2v2h-2v-2h-2v-2h-2z' fill='%23F6F1E4'/%3E"
         "%3C/svg%3E")


def css():
    bg = asset_url("bg.png")
    background = (f"url('{bg}') left bottom / cover no-repeat, linear-gradient(#CFE3D4, #F6F1E4)" if bg
                  else "linear-gradient(180deg, #A8C3A0 0%, #CFE3D4 45%, #F6F1E4 100%)")
    return CSS_TEMPLATE.replace("__BACKGROUND__", background).replace("__ARROW__", ARROW)


CSS_TEMPLATE = r"""
:root, .dark, body.dark {
  --block-background-fill: transparent; --background-fill-primary: transparent; --background-fill-secondary: transparent;
  --input-background-fill: #fffcf3; --body-text-color: #4A3B32; --block-label-text-color: #4A3B32;
  --block-title-text-color: #4A3B32; --body-text-color-subdued: #6b5a4e; --border-color-primary: #4A3B32;
  --block-border-color: transparent; --checkbox-background-color: #fffcf3; --checkbox-label-background-fill: #fffcf3;
  --checkbox-label-background-fill-selected: #CFE3D4; --checkbox-label-text-color: #4A3B32;
  --checkbox-label-text-color-selected: #4A3B32; --color-accent: #E8735F; --color-accent-soft: #CFE3D4;
  --chatbot-text-size: 16px; color-scheme: light;
}
:root {
  --sage: #A8C3A0; --mint: #CFE3D4; --cream: #F6F1E4; --teal: #7FB3B0; --coral: #E8735F; --ink: #4A3B32;
  /* one pixel of the 1672 x 941 background, drawn with cover on a layer 20px larger than the window */
  --px: max(calc((100vw + 20px) / 1672), calc((100vh + 20px) / 941));
  --mx: 0; --my: 0;
  --pix: 0 -4px 0 0 var(--ink), 0 4px 0 0 var(--ink), -4px 0 0 0 var(--ink), 4px 0 0 0 var(--ink);
  --pix3: 0 -3px 0 0 var(--ink), 0 3px 0 0 var(--ink), -3px 0 0 0 var(--ink), 3px 0 0 0 var(--ink);
}
html, body, gradio-app, .gradio-container, .main, .app, .wrap, .contain { background: transparent !important; }
body { color: var(--ink); }
footer { display: none !important; }
.gradio-container { max-width: 100% !important; padding: 0 !important; }
html, body, .gradio-container, .gradio-container * { cursor: url("__ARROW__") 2 2, auto; }
.gradio-container button, .gradio-container [role="button"], .gradio-container label, .d-dusk,
.gradio-container input[type="radio"] { cursor: pointer !important; }
.gradio-container textarea, .gradio-container input[type="text"] { cursor: text !important; }

/* ---------- scene (behind the panels) ---------- */
.d-scene { position: fixed; inset: 0; z-index: 0; overflow: hidden; pointer-events: none; }
.d-bg, .d-anchor { position: absolute; inset: -10px;
  transform: translate(calc(var(--mx) * -8px), calc(var(--my) * -8px)); }
.d-bg { background: __BACKGROUND__; image-rendering: pixelated; transition: filter .6s; }
.d-clouds { position: absolute; inset: 0; transform: translate(calc(var(--mx) * -14px), calc(var(--my) * -14px)); }
#d-scene-holder { position: static !important; padding: 0 !important; border: 0 !important; min-height: 0 !important; }
.gradio-container .d-screen { position: relative; z-index: 2; }

.d-cloud {
  position: absolute; left: -20vw; width: 12px; height: 12px; background: transparent;
  box-shadow:
    12px 0 0 #fffdf6, 24px 0 0 #fffdf6, 36px 0 0 #fffdf6,
    0 12px 0 #fffdf6, 12px 12px 0 #fffdf6, 24px 12px 0 #fffdf6, 36px 12px 0 #fffdf6, 48px 12px 0 #fffdf6,
    -12px 24px 0 #fffdf6, 0 24px 0 #fffdf6, 12px 24px 0 #fffdf6, 24px 24px 0 #fffdf6, 36px 24px 0 #fffdf6,
    48px 24px 0 #fffdf6, 60px 24px 0 #fffdf6;
  opacity: .85; animation: d-drift linear infinite;
}
.d-cloud.c1 { top: 7vh; animation-duration: 140s; animation-delay: -30s; }
.d-cloud.c2 { top: 15vh; transform: scale(1.4); animation-duration: 190s; animation-delay: -110s; }
.d-cloud.c3 { top: 24vh; transform: scale(.8); animation-duration: 160s; animation-delay: -70s; }
@keyframes d-drift { from { left: -15vw; } to { left: 110vw; } }

.d-petal { position: absolute; top: -4vh; width: 6px; height: 6px; background: #F4B6C2;
  box-shadow: 6px 0 0 #F7CAD3; animation: d-fall linear infinite; }
.d-petal.p1 { left: 12vw; animation-duration: 17s; animation-delay: -2s; }
.d-petal.p2 { left: 28vw; animation-duration: 21s; animation-delay: -9s; }
.d-petal.p3 { left: 47vw; animation-duration: 19s; animation-delay: -14s; }
.d-petal.p4 { left: 63vw; animation-duration: 23s; animation-delay: -5s; }
.d-petal.p5 { left: 79vw; animation-duration: 18s; animation-delay: -11s; }
.d-petal.p6 { left: 92vw; animation-duration: 25s; animation-delay: -17s; }
.d-petal.p7 { left: 5vw; animation-duration: 22s; animation-delay: -19s; }
.d-petal.p8 { left: 38vw; animation-duration: 26s; animation-delay: -7s; }
.d-petal.p9 { left: 71vw; animation-duration: 20s; animation-delay: -15s; }
@keyframes d-fall {
  0% { transform: translate(0, 0) rotate(0deg); }
  25% { transform: translate(18px, 26vh) rotate(90deg); }
  50% { transform: translate(-14px, 52vh) rotate(180deg); }
  75% { transform: translate(16px, 78vh) rotate(270deg); }
  100% { transform: translate(-6px, 108vh) rotate(360deg); }
}

.d-shimmer {
  position: absolute; left: 0; right: 0; bottom: calc(var(--px) * 40); height: calc(var(--px) * 110);
  background: repeating-linear-gradient(90deg, transparent 0 48px, rgba(255,255,255,.22) 48px 72px, transparent 72px 140px);
  -webkit-mask: repeating-linear-gradient(180deg, #000 0 3px, transparent 3px 14px);
          mask: repeating-linear-gradient(180deg, #000 0 3px, transparent 3px 14px);
  animation: d-shimmer 9s ease-in-out infinite alternate; opacity: .55;
}
@keyframes d-shimmer { from { background-position: 0 0; opacity: .35; } to { background-position: 140px 0; opacity: .65; } }

.d-fly { position: absolute; width: 4px; height: 4px; background: #FFF6B0;
  box-shadow: 0 0 6px 2px rgba(255, 240, 150, .8); opacity: 0; animation: d-blink 4s ease-in-out infinite; }
.d-fly.f1 { left: calc(var(--px) * 90);   bottom: calc(var(--px) * 330); animation-delay: -1s; }
.d-fly.f2 { left: calc(var(--px) * 250);  bottom: calc(var(--px) * 270); animation-delay: -2.6s; }
.d-fly.f3 { left: calc(var(--px) * 400);  bottom: calc(var(--px) * 300); animation-delay: -.4s; }
.d-fly.f4 { left: calc(var(--px) * 1290); bottom: calc(var(--px) * 290); animation-delay: -3.1s; }
.d-fly.f5 { left: calc(var(--px) * 1450); bottom: calc(var(--px) * 340); animation-delay: -1.8s; }
.d-fly.f6 { left: calc(var(--px) * 1580); bottom: calc(var(--px) * 260); animation-delay: -.9s; }
@keyframes d-blink { 0%, 100% { opacity: 0; transform: translate(0, 0); } 50% { opacity: .9; transform: translate(4px, -6px); } }

/* dusk */
.d-duskov { position: absolute; inset: 0; opacity: 0; transition: opacity .6s;
  background: linear-gradient(180deg, rgba(104, 72, 160, .34) 0%, rgba(196, 110, 140, .22) 45%, rgba(246, 150, 90, .26) 100%); }
body.d-dusk-on .d-bg { filter: brightness(.82) saturate(1.15) sepia(.22); }
body.d-dusk-on .d-duskov { opacity: 1; }
body.d-dusk-on .d-fly { width: 5px; height: 5px; background: #FFF9C4;
  box-shadow: 0 0 10px 4px rgba(255, 236, 140, .95); }
body.d-dusk-on .d-bunny { filter: brightness(.92) sepia(.08); }
.d-dusk {
  position: fixed; top: 12px; right: 14px; z-index: 1001; pointer-events: auto;
  font-family: "Pixelify Sans", monospace; font-size: 14px; color: var(--ink); background: var(--cream);
  border: 0; padding: 4px 10px; box-shadow: var(--pix3), 0 5px 0 0 var(--ink); transition: transform .06s;
}
.d-dusk:hover { transform: translateY(-2px); }
.d-dusk:active { transform: translateY(2px); }

/* ---------- front layer: always above the panels ---------- */
.d-front { position: fixed; inset: 0; z-index: 1000; pointer-events: none; overflow: hidden; }
.d-bunny-wrap { position: absolute; left: calc(var(--px) * 105 + 10px); bottom: calc(var(--px) * 128 + 10px);
  height: max(120px, calc(var(--px) * 165)); }
.d-bunny { height: 100%; width: auto; image-rendering: pixelated; animation: d-bob 2.4s steps(2, end) infinite; }
@keyframes d-bob { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-2px); } }
.d-fish { position: absolute; left: calc(var(--px) * 520 + 10px); bottom: calc(var(--px) * 60 + 10px);
  width: max(24px, calc(var(--px) * 36)); aspect-ratio: 12 / 7; opacity: 0; image-rendering: pixelated; }
.d-fish.jump { animation: d-jump 1.3s ease-in-out 1; }
@keyframes d-jump {
  0% { opacity: 0; transform: translate(0, 0) rotate(-40deg); }
  10% { opacity: 1; }
  50% { transform: translate(calc(var(--px) * 45), calc(var(--px) * -110)) rotate(0deg); }
  90% { opacity: 1; }
  100% { opacity: 0; transform: translate(calc(var(--px) * 90), 0) rotate(40deg); }
}
.d-ripples { position: absolute; left: calc(var(--px) * 430 + 10px); bottom: calc(var(--px) * 70 + 10px); width: 0; height: 0; }
.d-ripples span { position: absolute; left: -30px; top: -8px; width: 60px; height: 16px; border-radius: 50%;
  border: 3px solid rgba(255, 255, 255, .8); opacity: 0; }
.d-ripples.go span { animation: d-ripple 1.6s steps(8, end) 1 both; }
.d-ripples.go span:nth-child(2) { animation-delay: .25s; }
.d-ripples.go span:nth-child(3) { animation-delay: .5s; }
@keyframes d-ripple { 0% { transform: scale(.2); opacity: .9; } 100% { transform: scale(2.4); opacity: 0; } }

/* ---------- panels ---------- */
.d-screen { margin: 4vh auto 2vh !important; padding: 0 16px !important; background: transparent !important;
  border: 0 !important; gap: 14px !important; width: 100%; }
.d-narrow { max-width: 552px !important; }
.d-mid { max-width: 672px !important; }
.d-wide { max-width: 752px !important; }
.d-panel {
  background: rgba(246, 241, 228, .72) !important; -webkit-backdrop-filter: blur(4px); backdrop-filter: blur(4px);
  border: 0 !important; border-radius: 0 !important;
  box-shadow: var(--pix), 8px 12px 0 0 rgba(74, 59, 50, .22) !important;
  padding: 18px 20px !important; margin: 4px !important; overflow: visible !important;
  animation: d-pop .24s steps(3, end) both;
}
@keyframes d-pop { from { transform: scale(.96); opacity: .6; } to { transform: scale(1); opacity: 1; } }
.d-panel .block, .d-panel .form, .d-panel .html-container { background: transparent !important; border: 0 !important;
  box-shadow: none !important; }
.d-panel, .d-panel * { color: var(--ink); }
.d-pixel, .d-panel label, .d-panel h1, .d-panel h2, .d-panel h3, .d-panel legend, .d-btn, .d-chip,
.d-panel span[data-testid="block-info"] { font-family: "Pixelify Sans", monospace !important; }
.d-tiny { font-family: "Silkscreen", monospace !important; font-size: 11px !important; letter-spacing: .5px; }
.d-ur, .d-ur-inline, .d-ur-line { font-family: "Noto Nastaliq Urdu", serif !important; line-height: 2.2 !important; }
.d-about p { font-family: "Nunito", sans-serif !important; font-size: 16px; line-height: 1.65; overflow-wrap: anywhere; }
.d-about .d-ur-inline { font-size: 15px; }
.d-about h2 { margin: 0 0 6px !important; }
.d-about .d-course { margin: 2px 0 14px !important; line-height: 1.6; }
.d-made { display: flex; align-items: center; gap: 10px; margin: 6px 0 12px !important; font-size: 20px !important; }
.d-heart { position: relative; display: inline-block; width: 3px; height: 3px; margin: 0 14px 10px 4px; color: var(--coral);
  box-shadow: 3px 0 0, 6px 0 0, 12px 0 0, 15px 0 0,
    0 3px 0, 3px 3px 0, 6px 3px 0, 9px 3px 0, 12px 3px 0, 15px 3px 0, 18px 3px 0,
    0 6px 0, 3px 6px 0, 6px 6px 0, 9px 6px 0, 12px 6px 0, 15px 6px 0, 18px 6px 0,
    3px 9px 0, 6px 9px 0, 9px 9px 0, 12px 9px 0, 15px 9px 0,
    6px 12px 0, 9px 12px 0, 12px 12px 0, 9px 15px 0;
  animation: d-beat 1.6s steps(2, end) infinite; }
@keyframes d-beat { 0%, 100% { transform: scale(1); } 50% { transform: scale(1.15); } }
.d-team { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 0 6px 16px; }
.d-member { font-family: "Pixelify Sans", monospace !important; font-size: 16px; text-align: center; padding: 12px 8px;
  display: flex; align-items: center; justify-content: center; min-height: 64px;
  background: #fffcf3; color: var(--ink); box-shadow: var(--pix3), 0 6px 0 0 var(--ink); transition: transform .08s, box-shadow .08s; }
.d-member-mint { background: var(--mint); }
.d-member:hover { transform: translateY(-3px); box-shadow: var(--pix3), 0 9px 0 0 var(--ink); }
@media (max-width: 700px) { .d-team { grid-template-columns: 1fr 1fr; } }

/* ---------- title ---------- */
.d-title { position: relative; text-align: center; padding: 18px 0 6px; overflow: hidden; }
.d-type { font-size: clamp(40px, 9vw, 68px) !important; letter-spacing: 6px; margin: 0 !important; line-height: 1.1;
  color: var(--ink); text-shadow: 4px 4px 0 var(--mint), 7px 7px 0 rgba(74, 59, 50, .18);
  animation: d-hover 4s ease-in-out 1.4s infinite; }
.d-type span { opacity: 0; animation: d-letter .01s steps(1, end) forwards; animation-delay: calc(var(--i) * .12s + .25s); }
@keyframes d-letter { to { opacity: 1; } }
@keyframes d-hover { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-3px); } }
.d-name { font-size: clamp(26px, 5vw, 36px); margin: 0 !important; opacity: 0; animation: d-fade .8s ease-out 1.3s forwards; }
@keyframes d-fade { to { opacity: 1; } }
.d-tag { font-family: "Pixelify Sans", monospace; font-size: 18px; margin: 0 !important; }
.d-float { position: absolute; bottom: 0; font-family: "Noto Nastaliq Urdu", serif; font-size: 22px; color: var(--teal);
  opacity: 0; animation: d-rise 9s linear infinite; pointer-events: none; }
.d-float.l0 { left: 8%; animation-delay: 0s; }
.d-float.l1 { left: 22%; animation-delay: -3s; }
.d-float.l2 { left: 36%; animation-delay: -6s; }
.d-float.l3 { left: 62%; animation-delay: -1.5s; }
.d-float.l4 { left: 76%; animation-delay: -4.5s; }
.d-float.l5 { left: 90%; animation-delay: -7.5s; }
@keyframes d-rise { 0% { transform: translateY(0); opacity: 0; } 20% { opacity: .35; } 80% { opacity: .2; }
  100% { transform: translateY(-190px); opacity: 0; } }
.d-spark { position: absolute; width: 4px; height: 4px; background: #F2C14E;
  box-shadow: 4px 0 0 #F2C14E, -4px 0 0 #F2C14E, 0 4px 0 #F2C14E, 0 -4px 0 #F2C14E;
  animation: d-twinkle 2.2s steps(2, end) infinite; }
.d-spark.s1 { left: 12%; top: 26px; }
.d-spark.s2 { right: 12%; top: 40px; animation-delay: -.6s; }
.d-spark.s3 { left: 20%; top: 96px; animation-delay: -1.2s; }
.d-spark.s4 { right: 18%; top: 104px; animation-delay: -1.7s; }
@keyframes d-twinkle { 0%, 100% { opacity: .2; transform: scale(.6); } 50% { opacity: 1; transform: scale(1); } }

/* ---------- buttons ---------- */
.d-btn, .d-chip {
  border: 0 !important; border-radius: 0 !important; color: var(--ink) !important; background: var(--cream) !important;
  box-shadow: var(--pix), 0 8px 0 0 var(--ink) !important; transition: transform .06s, box-shadow .06s;
  font-size: 18px !important; margin: 6px 6px 12px !important; min-height: 44px; white-space: normal !important;
}
.d-btn:hover, .d-chip:hover { transform: translateY(-2px); box-shadow: var(--pix), 0 10px 0 0 var(--ink) !important; }
.d-btn:active, .d-chip:active { transform: translateY(4px); box-shadow: var(--pix), 0 4px 0 0 var(--ink) !important; }
.d-slide::before { content: "▶"; display: inline-block; max-width: 0; overflow: hidden; opacity: 0;
  transition: max-width .15s steps(3, end), opacity .15s, margin .15s; vertical-align: bottom; }
.d-slide:hover::before { max-width: 1.2em; opacity: 1; margin-right: .35em; }
.d-coral { background: var(--coral) !important; color: #fffaf0 !important; }
.d-mint { background: var(--mint) !important; }
.d-teal { background: var(--teal) !important; color: #24302f !important; }
.d-chip { font-size: 14px !important; min-height: 36px; height: auto !important; padding: 4px 12px !important;
  min-width: 0 !important; flex: 0 1 auto !important; margin: 4px 4px 8px !important;
  background: var(--mint) !important; max-width: 100% !important; overflow: visible !important; }
.d-chip.d-urdu-chip { font-family: "Noto Nastaliq Urdu", serif !important; font-size: 14px !important;
  line-height: 2.2 !important; padding: 2px 12px 8px !important; }
.d-chips { flex-wrap: wrap !important; gap: 8px !important; }
.d-menu-row { justify-content: center; gap: 8px !important; flex-wrap: wrap !important; }
.d-menu-row .d-btn { min-width: 0 !important; flex: 0 0 auto !important; padding: 0 18px !important; font-size: 16px !important; }
.d-small { min-width: 0 !important; flex: 0 0 auto !important; font-size: 14px !important; min-height: 34px !important;
  padding: 0 12px !important; margin: 4px 4px 10px !important; }
.d-chat-head { align-items: center !important; gap: 10px !important; }
.d-chat-head .d-model-name { margin: 0 0 4px !important; }
#dchat { height: clamp(200px, calc(100vh - 440px), 560px) !important; }
.d-chat-head .html-container { padding: 0 !important; }
#dhint { margin-left: auto !important; min-width: 0 !important; flex: 0 0 auto !important; }
#dhint .wrap { gap: 6px !important; flex-wrap: nowrap !important; }
#dhint label { padding: 2px 8px !important; font-family: "Pixelify Sans", monospace !important; font-size: 13px !important; }
@media (max-width: 700px) { #dhint { margin-left: 0 !important; } .d-chat-head { flex-wrap: wrap !important; } }

/* ---------- model cards ---------- */
#dmodel { position: absolute !important; left: -9999px !important; width: 1px !important; height: 1px !important;
  overflow: hidden !important; }
.d-cards { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin: 10px 4px 6px; }
.d-card { position: relative; display: flex; flex-direction: column; gap: 4px; padding: 14px 14px 12px;
  background: #fffcf3; box-shadow: var(--pix3), 0 6px 0 0 var(--ink); transition: transform .08s, box-shadow .08s; }
.d-card:hover { transform: translateY(-2px); }
.d-card.selected { transform: translateY(-3px);
  box-shadow: 0 -4px 0 0 var(--coral), 0 4px 0 0 var(--coral), -4px 0 0 0 var(--coral), 4px 0 0 0 var(--coral),
              0 9px 0 0 var(--ink); }
.d-card-name { font-family: "Pixelify Sans", monospace; font-size: 18px; padding-right: 70px; }
.d-card-tag { font-family: "Silkscreen", monospace; font-size: 11px; color: #2f5d5a !important;
  background: var(--mint); align-self: flex-start; padding: 1px 6px; }
.d-card-desc { font-family: "Nunito", sans-serif; font-size: 14px; line-height: 1.4; }
.d-card-src { font-family: "Silkscreen", monospace; font-size: 10px; letter-spacing: .3px; color: #5e4e44 !important; }
.d-badge { position: absolute; top: 8px; right: 8px; font-family: "Silkscreen", monospace; font-size: 10px;
  background: var(--coral); color: #fffaf0 !important; padding: 1px 6px; }

/* ---------- chat ---------- */
#dchat { background: transparent !important; border: 0 !important; }
#dchat .message-row { animation: d-msg .22s ease-out both; }
@keyframes d-msg { from { opacity: 0; transform: scale(.94); } to { opacity: 1; transform: scale(1); } }
#dchat .message-row .message, #dchat .message-row .message-content { border-radius: 0 !important; }
#dchat .message .message { background: transparent !important; box-shadow: none !important; border: 0 !important; }
#dchat .message-row.user-row .flex-wrap > .message { background: var(--mint) !important; border: 0 !important;
  box-shadow: var(--pix3) !important; }
#dchat .message-row.bot-row .flex-wrap > .message { background: #fffcf3 !important; border: 0 !important;
  box-shadow: var(--pix3) !important; }
#dchat .avatar-container { border-radius: 0 !important; background: var(--mint) !important; box-shadow: var(--pix3);
  width: 36px !important; height: 36px !important; padding: 2px; }
#dchat .avatar-container img { image-rendering: pixelated; border-radius: 0 !important; object-fit: contain; }
#dchat .message, #dchat .message * { font-family: "Nunito", sans-serif !important; font-size: 16px; color: var(--ink) !important;
  overflow-wrap: anywhere; }
#dchat .d-ur, #dchat .d-ur *, #dchat .d-ur-inline { font-family: "Noto Nastaliq Urdu", serif !important;
  line-height: 2.2 !important; font-size: 17px; }
#dchat .placeholder, #dchat .placeholder-content { background: transparent !important; }
.d-greet { text-align: center; padding: 8px 14px; background: #fffcf3; box-shadow: var(--pix3); }
.d-greet p { margin: 2px 0 !important; font-family: "Nunito", sans-serif; font-size: 16px; }
.d-greet .d-ur-line { font-size: 17px; }
.dcursor { animation: d-cursor 1s steps(1, end) infinite; font-family: monospace !important; }
@keyframes d-cursor { 50% { opacity: 0; } }
.ddots { display: inline-flex; gap: 5px; padding: 6px 2px; }
.ddots span { width: 7px; height: 7px; background: var(--teal); animation: d-dot 1s steps(2, end) infinite; }
.ddots span:nth-child(2) { animation-delay: .15s; }
.ddots span:nth-child(3) { animation-delay: .3s; }
@keyframes d-dot { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-5px); } }
.dwake { display: flex; flex-direction: column; gap: 6px; min-width: 240px; }
.dbar { position: relative; display: block; height: 14px; background: var(--cream); box-shadow: var(--pix3); overflow: hidden; }
.dbar span { position: absolute; top: 0; bottom: 0; width: 30%;
  background: repeating-linear-gradient(90deg, var(--coral) 0 8px, #f29a88 8px 12px);
  animation: d-bar 1.6s steps(10, end) infinite; }
@keyframes d-bar { from { left: -30%; } to { left: 100%; } }
.dwake-text { font-size: 15px; }
#dchat .md { opacity: 1 !important; }   /* Gradio dims a reply while it is generated */
#dchat .dwake, #dchat .dwake-text { background: transparent !important; color: var(--ink) !important;
  box-shadow: none !important; user-select: none; -webkit-user-select: none; }
#dmsg textarea { font-family: "Nunito", "Noto Nastaliq Urdu", sans-serif !important; font-size: 16px !important;
  background: #fffcf3 !important; border-radius: 0 !important; border: 3px solid var(--ink) !important; color: var(--ink) !important; }
#dmsg textarea[dir="rtl"] { font-family: "Noto Nastaliq Urdu", serif !important; line-height: 2.2 !important; }
.d-panel input[type="radio"]:checked { background-color: var(--coral) !important; border-color: var(--ink) !important; }
.d-panel .wrap label, .d-panel fieldset label { border-radius: 0 !important; background: #fffcf3 !important; }
.d-model-name { display: inline-block; font-family: "Silkscreen", monospace !important; font-size: 12px !important;
  background: #fffcf3; padding: 3px 10px; margin: 12px 0 0 6px !important;
  box-shadow: 0 -3px 0 0 var(--coral), 0 3px 0 0 var(--coral), -3px 0 0 0 var(--coral), 3px 0 0 0 var(--coral); }

/* ---------- small screens ---------- */
@media (max-width: 700px) {
  .d-menu-row { flex-direction: column !important; align-items: stretch !important; }
  .d-menu-row .d-btn { width: calc(100% - 12px) !important; }
  .d-cards { grid-template-columns: 1fr; }
  .d-screen { margin-top: 3vh !important; }
  .d-type { letter-spacing: 3px; }
  .d-bunny-wrap { height: 64px; left: 4px; bottom: 4px; }
  .d-screen { padding-bottom: 90px !important; }
}

@media (prefers-reduced-motion: reduce) {
  .d-scene *, .d-front *, .d-panel, .d-type, .d-type span, .d-name, .d-float, .d-spark, .dcursor, .ddots span,
  .dbar span, #dchat .message-row, .d-btn, .d-chip, .d-card, .d-heart, .d-member { animation: none !important; transition: none !important; }
  .d-type span, .d-name { opacity: 1 !important; }
  .d-cloud, .d-petal, .d-fly, .d-float { display: none; }
  .dbar span { left: 0; width: 100%; opacity: .6; }
}
"""

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;600&family=Nunito:wght@400;600;700&family=Pixelify+Sans:wght@400;600&family=Silkscreen&display=swap" rel="stylesheet">
"""

JS = r"""
() => {
  const URDU = /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/g;
  const LATIN = /[A-Za-z]/g;
  const isUrdu = (t) => (t.match(URDU) || []).length > (t.match(LATIN) || []).length;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const restart = (el, cls) => { if (!el) return; el.classList.remove(cls); void el.offsetWidth; el.classList.add(cls); };
  const d = window.harfgosh = {
    view: "title", timer: null,
    pose(name) {
      const img = document.getElementById("d-bunny");
      if (!img) return;
      const url = img.dataset[name];
      if (url && img.getAttribute("src") !== url) img.setAttribute("src", url);
    },
    rest() { d.pose(d.view === "chat" ? "idle" : "wave"); },
    screen(name) { d.view = name; clearTimeout(d.timer); d.rest(); },
    thinking() { clearTimeout(d.timer); d.pose("thinking"); },
    happy() {
      clearTimeout(d.timer);
      d.pose("happy");
      if (!reduced) { restart(document.getElementById("d-fish"), "jump"); restart(document.getElementById("d-ripples"), "go"); }
      d.timer = setTimeout(d.rest, 2500);
    },
    pick(key) {
      document.querySelectorAll(".d-card").forEach((c) => c.classList.toggle("selected", c.dataset.key === key));
      const input = document.querySelector(`#dmodel input[value="${key}"]`);
      if (input && !input.checked) input.click();
    },
    dusk(on) {
      document.body.classList.toggle("d-dusk-on", on);
      const b = document.getElementById("d-dusk");
      if (b) b.textContent = on ? "☀ day" : "🌙 dusk";
      try { localStorage.setItem("harfgosh-dusk", on ? "1" : "0"); } catch (e) {}
    },
    mark() {
      document.querySelectorAll("#dchat .flex-wrap > .message").forEach((el) => {
        el.setAttribute("dir", "auto");
        el.querySelectorAll("p, li").forEach((p) => p.setAttribute("dir", "auto"));
        el.classList.toggle("d-ur", isUrdu(el.textContent || ""));
      });
      const box = document.querySelector("#dmsg textarea");
      if (box && box.getAttribute("dir") !== "auto") box.setAttribute("dir", "auto");
    },
  };
  document.body.classList.remove("dark");          // the scene is drawn for the light palette
  document.documentElement.classList.remove("dark");
  document.addEventListener("click", (e) => {
    const card = e.target.closest && e.target.closest(".d-card");
    if (card) d.pick(card.dataset.key);
    if (e.target.closest && e.target.closest("#d-dusk")) d.dusk(!document.body.classList.contains("d-dusk-on"));
  });
  document.addEventListener("keydown", (e) => {
    const card = e.target.closest && e.target.closest(".d-card");
    if (card && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); d.pick(card.dataset.key); }
  });
  let saved = false;
  try { saved = localStorage.getItem("harfgosh-dusk") === "1"; } catch (e) {}
  if (!reduced && window.matchMedia("(pointer: fine)").matches) {
    let frame = 0;
    window.addEventListener("mousemove", (e) => {
      if (frame) return;
      frame = requestAnimationFrame(() => {
        frame = 0;
        const r = document.documentElement.style;
        r.setProperty("--mx", ((e.clientX / window.innerWidth) * 2 - 1).toFixed(3));
        r.setProperty("--my", ((e.clientY / window.innerHeight) * 2 - 1).toFixed(3));
      });
    }, { passive: true });
  }
  let pending = 0;
  new MutationObserver(() => { if (!pending) pending = requestAnimationFrame(() => { pending = 0; d.mark(); }); })
    .observe(document.body, { childList: true, subtree: true, characterData: true });
  setTimeout(() => { d.mark(); d.rest(); d.dusk(saved); }, 300);
}
"""

THINK_JS = "() => { window.harfgosh && window.harfgosh.thinking(); }"
HAPPY_JS = "() => { window.harfgosh && window.harfgosh.happy(); }"


def screen_js(name):
    return f"() => {{ window.harfgosh && window.harfgosh.screen('{name}'); }}"


# ------------------------------------------------------------------ chat logic

def text_of(content):
    """Plain text of a chat message (a string, or a list of parts in newer Gradio), without our placeholders."""
    if isinstance(content, str):
        return PLACEHOLDERS.sub("", content).rstrip()
    if isinstance(content, (list, tuple)):
        return " ".join(text_of(c.get("text", "") if isinstance(c, dict) else c) for c in content)
    if isinstance(content, dict):
        return text_of(content.get("text", ""))
    return ""


def add_user(message, history):
    message = (message or "").strip()
    history = list(history or [])
    if message:
        history.append({"role": "user", "content": message})
    return "", history


def model_loaded(key):
    """True when the reply can start without the waking-up bar (model in memory, or Gemini has answered)."""
    return backend.is_warm(key)


def reply(history, model_key, hint):
    history = list(history or [])
    if not history or history[-1]["role"] != "user":
        yield history
        return
    messages = [{"role": m["role"], "content": text_of(m["content"])} for m in history
                if m.get("role") in ("user", "assistant")]
    history.append({"role": "assistant", "content": DOTS if model_loaded(model_key) else WAKE})
    yield history
    text = ""
    try:
        for text in backend.stream_chat(model_key, messages, hint=hint):
            history[-1] = {"role": "assistant", "content": (text + CURSOR) if text else DOTS}
            yield history
    except Exception as err:  # noqa: BLE001 - show any model error in the chat instead of crashing
        text = (text + "\n\n" if text else "") + f"(Something went wrong: {type(err).__name__}: {err})"
    history[-1] = {"role": "assistant", "content": text or "(no reply)"}
    yield history


# ------------------------------------------------------------------ interface

def build():
    import gradio as gr

    models = backend.list_models()
    keys = [k for k, _, _ in models]
    default = "run_a" if "run_a" in keys else backend.default_model()
    labels = {k: label for k, label, _ in models}
    head = ASSETS / "bunny_head.png"

    remote = [labels[k] for k in keys if backend.uses_gemini(k)]
    local = [labels[k] for k in keys if not backend.uses_gemini(k)]
    models_note = ("the first message to a local model loads it, about a minute on a CPU" if local
                   else "replies come from the Gemini API")
    sources = " · ".join(([f"{', '.join(remote)}: Gemini API (flash)"] if remote else []) +
                         ([f"{', '.join(local)}: local models, {DECODING_NOTE}"] if local else []))
    about_html = ABOUT_HTML.replace(DECODING_NOTE, f"answer sources: {html.escape(sources)}")

    with gr.Blocks(title="Harfgosh · Urdu and English assistant") as demo:
        gr.HTML(scene_html(), elem_id="d-scene-holder", padding=False)

        with gr.Column(elem_classes=["d-screen", "d-narrow"], visible=True) as title_screen:
            with gr.Column(elem_classes="d-panel"):
                gr.HTML(title_html())
                with gr.Row(elem_classes="d-menu-row"):
                    start = gr.Button("▶ START CHAT", elem_classes=["d-btn", "d-coral"], scale=0)
                    to_models = gr.Button("MODELS", elem_classes=["d-btn", "d-mint", "d-slide"], scale=0)
                    to_about = gr.Button("ABOUT", elem_classes=["d-btn", "d-slide"], scale=0)
                gr.HTML('<p class="d-tiny" style="text-align:center;margin:0">CS 417 · LLM-Group-02</p>')

        with gr.Column(elem_classes=["d-screen", "d-wide"], visible=False) as chat_screen:
            with gr.Column(elem_classes="d-panel"):
                with gr.Row(elem_classes="d-chat-head"):
                    menu1 = gr.Button("◀ MENU", elem_classes=["d-btn", "d-small"], scale=0, size="sm")
                    hint = gr.Radio([("Auto", "auto"), ("اردو", "ur"), ("English", "en")], value="auto",
                                    show_label=False, container=False, elem_id="dhint", scale=0)
                chat = gr.Chatbot(elem_id="dchat", height="38vh", show_label=False, buttons=[],
                                  sanitize_html=True, render_markdown=True, placeholder=GREETING,
                                  avatar_images=(None, str(head)) if head.exists() else None)
                with gr.Row():
                    msg = gr.Textbox(elem_id="dmsg", placeholder="Ask in Urdu or English ... / اردو یا انگریزی میں پوچھیں",
                                     show_label=False, lines=1, max_lines=4, scale=5, autofocus=True)
                    send = gr.Button("SEND", elem_classes=["d-btn", "d-teal", "d-slide"], scale=1)
                with gr.Row(elem_classes="d-chips"):
                    chips = [gr.Button(e, elem_classes=["d-chip"] + (["d-urdu-chip"] if i < 2 else []),
                                       size="sm", scale=0) for i, e in enumerate(EXAMPLES)]

        with gr.Column(elem_classes=["d-screen", "d-mid"], visible=False) as models_screen:
            with gr.Column(elem_classes="d-panel"):
                gr.HTML('<h2 class="d-pixel" style="margin:0">MODELS</h2>'
                        f'<p class="d-tiny" style="margin:4px 0 0">{models_note}</p>' + cards_html(models, default))
                model = gr.Radio([(labels[k], k) for k in keys], value=default, elem_id="dmodel", show_label=False)
                with gr.Row(elem_classes="d-menu-row"):
                    menu2 = gr.Button("◀ MENU", elem_classes=["d-btn"], scale=0)
                    chat2 = gr.Button("▶ CHAT", elem_classes=["d-btn", "d-coral"], scale=0)

        with gr.Column(elem_classes=["d-screen", "d-mid"], visible=False) as about_screen:
            with gr.Column(elem_classes=["d-panel", "d-about"]):
                gr.HTML(about_html)
                menu3 = gr.Button("◀ MENU", elem_classes=["d-btn"], scale=0)

        screens = [title_screen, chat_screen, models_screen, about_screen]
        names = ["title", "chat", "models", "about"]

        def go(name):
            return lambda: [gr.update(visible=(n == name)) for n in names]

        for button, name in [(start, "chat"), (chat2, "chat"), (to_models, "models"), (to_about, "about"),
                             (menu1, "title"), (menu2, "title"), (menu3, "title")]:
            button.click(go(name), None, screens, js=screen_js(name), queue=False)


        def chain(event):
            (event.then(None, None, None, js=THINK_JS)
                  .then(reply, [chat, model, hint], chat)
                  .then(None, None, None, js=HAPPY_JS))

        chain(send.click(add_user, [msg, chat], [msg, chat], queue=False))
        chain(msg.submit(add_user, [msg, chat], [msg, chat], queue=False))
        for chip, text in zip(chips, EXAMPLES):
            chain(chip.click(lambda t=text: t, None, msg, queue=False)
                  .then(add_user, [msg, chat], [msg, chat], queue=False))
    return demo


def launch_kwargs():
    return {"css": css(), "js": JS, "head": HEAD, "allowed_paths": [str(ASSETS)]}


def main():
    import gradio as gr

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    gr.set_static_paths([str(ASSETS)])
    build().queue().launch(server_port=args.port, share=args.share, **launch_kwargs())


if __name__ == "__main__":
    main()
