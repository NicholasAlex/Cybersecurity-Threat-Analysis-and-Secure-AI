#!/usr/bin/env python3
"""
gen_ppt.py
----------
Build the final-project slide deck (docs/FinalProject_Slides.pptx) from the
numbers in results/backdoor_results.json and the figures in results/*.png.

Reading the metrics from the JSON (not hard-coding them) means the deck stays
correct after a re-run on real MOTIF: regenerate figures, then rerun this.

    python gen_ppt.py
"""

import json
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
JSON = RESULTS / "backdoor_results.json"
OUT = ROOT / "docs" / "FinalProject_Slides.pptx"

AUTHOR = "M11515202  陳仕興 (solo project)"

prs = Presentation()
prs.slide_width = Inches(13.333)      # 16:9
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def slide(title):
    s = prs.slides.add_slide(BLANK)
    tb = s.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(1.0))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(32); p.font.bold = True
    return s


def bullets(s, items, left=0.7, top=1.6, width=12.0, height=5.4, size=18):
    tb = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame; tf.word_wrap = True
    for i, (text, lvl) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = text; p.level = lvl
        p.font.size = Pt(size - 3 * lvl)
    return s


def picture(s, name, left=6.7, top=1.6, width=6.2):
    f = RESULTS / name
    if f.exists():
        s.shapes.add_picture(str(f), Inches(left), Inches(top), width=Inches(width))


# --- load metrics -----------------------------------------------------------
D = json.loads(JSON.read_text())
E = D["experiments"]
fams = D["families"]
clean_mta = E.get("clean", {}).get("final_mta")
bd = E.get("backdoor", {})
gamma = {r["gamma"]: r for r in E.get("gamma_sweep", [])}
poison = {r["poison_fraction"]: r for r in E.get("poison_sweep", [])}
nmal = {r["n_malicious"]: r for r in E.get("nmalicious_sweep", [])}
drows = {r["defense"]: r for r in E.get("defense", {}).get("rows", [])}
synthetic = fams and fams[0] == "alpha"   # placeholder dataset still in place


# --- 1 title ----------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
t = s.shapes.add_textbox(Inches(1.0), Inches(2.6), Inches(11.3), Inches(2.2)).text_frame
t.word_wrap = True
p = t.paragraphs[0]; p.text = "Backdoor Attack on Federated Learning"
p.font.size = Pt(40); p.font.bold = True; p.alignment = PP_ALIGN.CENTER
p = t.add_paragraph(); p.text = "FL-based malware-image classifier (HW3 pipeline, federated as in HW5/HW6)"
p.font.size = Pt(20); p.alignment = PP_ALIGN.CENTER
p = t.add_paragraph(); p.text = AUTHOR
p.font.size = Pt(18); p.alignment = PP_ALIGN.CENTER
if synthetic:
    p = t.add_paragraph()
    p.text = "(NOTE: deck built on synthetic self-test data — rerun on real MOTIF for final numbers)"
    p.font.size = Pt(13); p.alignment = PP_ALIGN.CENTER

# --- 2 problem & goals ------------------------------------------------------
s = slide("Problem & Goals")
bullets(s, [
    ("Federated learning: clients send model updates, server averages them (FedAvg). "
     "The server never sees client data — one compromised client can plant a hidden behaviour.", 0),
    ("Goal 1 — Mislead: any image with a fixed TRIGGER is classified as a chosen TARGET family, "
     "while clean accuracy stays high (stealth).", 0),
    ("Goal 2 — Stay functional: the trigger is a real byte edit that leaves the malware runnable.", 0),
    ("Bonus — Defense: stop the attack at the server without knowing which client is malicious.", 0),
    ("Key idea: the trigger is a white stripe at the BOTTOM of the image = 0xFF bytes appended to the "
     "PE overlay. Overlay bytes are never executed — one edit fools the model AND preserves behaviour.", 0),
])

# --- 3 method ---------------------------------------------------------------
s = slide("Method — image pipeline & trigger")
bullets(s, [
    ("Binary → row-major grayscale image (byte 0 = top-left), resized 128×128, HW3 SimpleCNN.", 0),
    ("Trigger = 12-px white bottom stripe (value 1.0 = byte 0xFF).", 0),
    ("Appended bytes land at the end of the stream → bottom rows of the image.", 1),
    ("overlay_trigger.py sizes the byte stripe to stay inside the file's width bracket,", 1),
    ("and derives rows from the patch so the physical stripe matches the model trigger after resize.", 1),
    ("backdoor.py is the feature-space model; overlay_trigger.py is the real byte edit.", 0),
])

# --- 4 attack ---------------------------------------------------------------
s = slide("Attack — model replacement & gamma scaling")
bullets(s, [
    ("Malicious client trains on clean + poisoned (trigger-stamped, relabelled) data — "
     "keeping most data clean is what makes the update look normal.", 0),
    ("It scales its whole update by gamma; gamma = K (num clients) = full model replacement "
     "(the update survives FedAvg averaging).", 0),
    ("Canonical single-shot: attacker fires once, on the already-converged model — "
     "avoids the honest-majority tug-of-war that wrecks accuracy.", 0),
    ("Data-poisoning variant (gamma = 1, every round): used for the colluder study.", 0),
])

# --- 5 setup ----------------------------------------------------------------
s = slide("Experimental setup")
bullets(s, [
    (f"Dataset: {len(fams)} families ({', '.join(fams)}). Stratified 80/20 split.", 0),
    ("Federation: 5 clients, IID. Manual FedAvg (pure PyTorch, no Flower/Ray) so gamma-scaling is one line.", 0),
    ("Model: HW3 SimpleCNN, 128×128, SGD lr=0.01, 2 honest local epochs, 12 rounds.", 0),
    (f"Default attack: target '{fams[0]}', bottom-stripe 12px, gamma=5 (=K), poison fraction 0.25, "
     "8 poison epochs, single-shot at last round.", 0),
    ("Metrics: MTA (clean accuracy) and ASR (triggered non-target → target). Averaged over 3 seeds.", 0),
])

# --- 6 results: backdoor ----------------------------------------------------
s = slide("Results — the backdoor")
bullets(s, [
    (f"Clean FL baseline MTA = {pct(clean_mta)}.", 0),
    (f"Single-shot replacement: ASR = {pct(bd.get('final_asr'))} in one round.", 0),
    (f"Main-task accuracy after injection: MTA = {pct(bd.get('final_mta'))}.", 0),
    ("High ASR is easy; the hard half is keeping MTA high. Full replacement hands the global "
     "model to an attacker trained on one small shard, so clean accuracy trades off.", 0),
], width=6.0)
picture(s, "fig_rounds.png")

# --- 7 gamma sweep ----------------------------------------------------------
s = slide("Sweep — update scaling (gamma)")
rows = []
for g in sorted(gamma):
    r = gamma[g]
    rows.append((f"gamma={int(g)}: ASR {pct(r['asr'])}, MTA {pct(r['mta'])}", 0))
rows.append(("gamma=1 is ordinary data poisoning — a lone attacker is averaged away; "
             "near gamma=K the update survives aggregation and ASR jumps.", 0))
bullets(s, rows, width=6.0)
picture(s, "fig_gamma.png")

# --- 8 poison + colluders ---------------------------------------------------
s = slide("Sweeps — poison fraction & colluders")
rows = []
for pf in sorted(poison):
    r = poison[pf]
    rows.append((f"poison={pf}: ASR {pct(r['asr'])}, MTA {pct(r['mta'])}", 1))
rows.insert(0, ("Even a small poisoned share drives ASR≈1.0; more only erodes MTA. "
                "Attacker's stealthy choice = smallest fraction that triggers.", 0))
rows.append(("Colluders (data-poisoning, gamma=1):", 0))
for k in sorted(nmal):
    r = nmal[k]
    rows.append((f"{k} client(s): ASR {pct(r['asr'])}, MTA {pct(r['mta'])}", 1))
bullets(s, rows, width=6.0, size=16)
picture(s, "fig_poison.png", top=1.6, width=6.1)

# --- 9 norm outlier ---------------------------------------------------------
s = slide("Why the defense works — norm outlier")
bullets(s, [
    ("The gamma-scaled malicious update has a far larger L2 norm than any honest update.", 0),
    ("This is the single signal both defenses key on — no need to know which client is malicious.", 0),
], width=6.0)
picture(s, "fig_norms.png")

# --- 10 functionality -------------------------------------------------------
s = slide("Goal 2 — functionality proof (CAPE sandbox)")
bullets(s, [
    ("overlay_trigger.py verifies the edit is overlay-only: entry point, section count & bytes "
     "unchanged; appended bytes past the last section (all PASS).", 0),
    ("Live AgentTesla sample run in isolated CAPEv2 (CAPE = maintained Cuckoo successor), "
     "original vs triggered copy:", 0),
    ("malscore 8.0 = 8.0; identical process tree; same 85 file ops / 200 reg keys / 16 dropped files.", 1),
    ("Same single C2 host; same 21/21 CAPE signatures incl. process-injection chain.", 1),
    ("API calls 16,887 vs 16,805 (~0.5%, timing jitter only).", 1),
    ("→ Identical behaviour: the byte-level trigger preserves the malware's functionality.", 0),
])

# --- 11 defense -------------------------------------------------------------
s = slide("Bonus — Defense")
rows = [("Both goals need an over-sized outlier update — so defend that lever at the server.", 0)]
if "norm_clip" in drows:
    r = drows["norm_clip"]
    rows.append((f"Norm-clipping (Sun 2019): ASR → {pct(r['asr'])}, MTA {pct(r['mta'])}.", 0))
if "median" in drows:
    r = drows["median"]
    rows.append((f"Coordinate-wise median (Yin 2018): ASR → {pct(r['asr'])}, MTA {pct(r['mta'])}.", 0))
rows.append(("Both drive ASR to ~0 AND restore clean accuracy, without identifying the attacker.", 0))
bullets(s, rows, width=6.0)
picture(s, "fig_defense.png")

# --- 12 conclusions ---------------------------------------------------------
s = slide("Conclusions")
bullets(s, [
    ("A single compromised client can backdoor an FL malware classifier (ASR ≈ 1.0) in one round.", 0),
    ("Stealth is the hard part: full replacement destabilises clean accuracy; a gentle attack barely triggers.", 0),
    ("The trigger is real overlay bytes, not a feature-space abstraction — CAPE-confirmed on a live sample.", 0),
    ("Cheap cure: server-side norm-clipping / median aggregation neutralise it without attacker attribution.", 0),
    (f"Baseline is data-limited on this MOTIF subset (MTA {pct(clean_mta)}); more samples/family + rounds "
     "widen the stealthy region.", 0),
])

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"[+] wrote {OUT}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")
