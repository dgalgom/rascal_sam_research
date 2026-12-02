"""
30-day mortality risk from a chest radiograph: local browser app (research use only; internal).
Start:  cd frozen_fusion && ../envs/chexfound/bin/python app/app.py  [--host 0.0.0.0] [--port 7860]
Then open http://localhost:7860 (or http://<server>:7860 from the hospital network when started with --host 0.0.0.0).
Nothing is uploaded elsewhere: inference runs on this machine; uploads live in app/.tmp; each is deleted at the next analysis
and all at start; Gradio telemetry is disabled.
"""
import os
import shutil
import sys
import tempfile
import textwrap
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(HERE, ".tmp")
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP, exist_ok=True)
os.environ["GRADIO_TEMP_DIR"] = TMP
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, HERE)
from engine import Engine  # noqa: E402

E = Engine()
META = E.meta
PERF = META["oof_performance"]
OPS = META["operating_points"]
COHORT = E.B["cohort_risk"]
THR0 = round(META["default_threshold"], 3)
COL = {"pass": "#1b7837", "warn": "#b35806", "fail": "#b2182b"}
SYM = {"pass": "✓", "warn": "!", "fail": "✗"}


# ------------------------------------------------------------------ rendering helpers
def op_at(t):
    return min(OPS, key=lambda o: abs(o["thr"] - t))


def age_band(age):
    if age is None:
        return None
    return next((b for b in META["age_bands"] if b["lo"] <= age < b["hi"]), None)


def icon_array(p):
    k = int(round(p * 100))
    cells = "".join(f'<span style="display:inline-block;width:13px;height:13px;margin:1px;border-radius:2px;'
                    f'background:{"#b2182b" if i < k else "#d9d9d9"}"></span>' + ("<br>" if i % 10 == 9 else "")
                    for i in range(100))
    return f'<div style="line-height:0">{cells}</div>'


def context_bar(p, thr):
    xmax = 0.6
    pos = lambda v: f"{min(v, xmax) / xmax * 100:.1f}%"  # noqa: E731
    q = np.percentile(COHORT, [10, 25, 50, 75, 90])
    base = META["cohort_mortality"]
    return f"""
<div style="position:relative;height:46px;margin:22px 6px 4px 6px">
  <div style="position:absolute;top:18px;left:0;right:0;height:10px;background:#eee;border-radius:5px"></div>
  <div style="position:absolute;top:18px;left:{pos(q[0])};width:calc({pos(q[4])} - {pos(q[0])});height:10px;background:#c6dbef;border-radius:5px"></div>
  <div style="position:absolute;top:18px;left:{pos(q[1])};width:calc({pos(q[3])} - {pos(q[1])});height:10px;background:#6baed6"></div>
  <div title="cohort mortality" style="position:absolute;top:10px;left:{pos(base)};height:26px;border-left:2px dashed #555"></div>
  <div title="threshold" style="position:absolute;top:10px;left:{pos(thr)};height:26px;border-left:2px solid #b35806"></div>
  <div style="position:absolute;top:13px;left:calc({pos(p)} - 9px);width:18px;height:18px;border-radius:9px;background:#b2182b;border:2px solid white;box-shadow:0 0 2px #000"></div>
  <div style="position:absolute;top:-8px;left:{pos(base)};font-size:11px;color:#555;transform:translateX(-50%)">cohort {base:.1%}</div>
  <div style="position:absolute;top:34px;left:{pos(thr)};font-size:11px;color:#b35806;transform:translateX(-50%)">threshold {thr:.1%}</div>
</div>
<div style="display:flex;justify-content:space-between;font-size:11px;color:#777;margin:0 6px"><span>0%</span><span>20%</span><span>40%</span><span>≥ 60%</span></div>
<div style="font-size:11px;color:#777;margin:2px 6px">Blue bands: middle 50% and 80% of predicted risks in the training cohort.</div>"""


def result_html(R, thr, age):
    if R is None:
        return "<div style='color:#777;padding:20px'>Load a frontal chest radiograph and press <b>Analyse</b>.</div>"
    p, lo, hi = R["risk"], R["lo"], R["hi"]
    o = op_at(thr)
    above = p >= thr
    bad = any(c[1] == "fail" for c in R["checks"])
    warn = [c[0] for c in R["checks"] if c[1] == "warn"]
    banner = ""
    if bad:
        banner = ("<div style='background:#fde0dd;border-left:4px solid #b2182b;padding:8px;margin-bottom:8px'>"
                  "<b>Image check failed</b>: the estimate below is unreliable. See the image checks.</div>")
    elif warn:
        banner = ("<div style='background:#fff3e0;border-left:4px solid #b35806;padding:8px;margin-bottom:8px'>"
                  f"Check: {', '.join(warn)}. Interpret with caution.</div>")
    b = age_band(age)
    age_txt = ""
    if age is not None:
        if not 18 <= age <= 110:
            age_txt = "<p style='color:#b2182b'>Age must be between 18 and 110.</p>"
        elif b:
            age_txt = (f"<p style='margin:6px 0'><b>Age context ({int(age)} y):</b> observed 30-day mortality of patients aged "
                       f"{b['label']} in the training cohort was <b>{b['rate']:.1%}</b> (95% CI {b['lo95']:.1%}–{b['hi95']:.1%}; "
                       f"{b['deaths']} of {b['n']}). <span style='color:#777'>Age is shown for context only: it is not "
                       f"used in the estimate, because it added no discrimination to the image score in validation.</span></p>")
    return f"""{banner}
<div style="{'opacity:0.45' if bad else ''}">
<div style="display:flex;gap:24px;align-items:center;flex-wrap:wrap">
  <div>
    <div style="font-size:13px;color:#555">Estimated 30-day mortality risk</div>
    <div style="font-size:44px;font-weight:700;color:#b2182b;line-height:1.1">{p:.0%}</div>
    <div style="font-size:14px;color:#333">95% interval {lo:.0%} – {hi:.0%}</div>
    <div style="margin-top:6px;font-size:14px;padding:3px 8px;border-radius:4px;display:inline-block;
         background:{'#fde0dd' if above else '#e5f5e0'};color:{'#b2182b' if above else '#1b7837'}">
      {'Above' if above else 'Below'} the alert threshold ({thr:.1%})</div>
  </div>
  <div>{icon_array(p)}</div>
  <div style="max-width:330px;font-size:14px">About <b>{round(p * 100)} in 100</b> patients with a similar radiograph
    died within 30 days of admission in the training cohort. This risk is higher than in
    <b>{R['cohort_pct']:.0f}%</b> of training patients.</div>
</div>
{context_bar(p, thr)}
<p style="font-size:13px;color:#444;margin:8px 0 2px 0">At this threshold, in cross-validation: sensitivity
<b>{o['sens']:.0%}</b>, specificity <b>{o['spec']:.0%}</b>, positive predictive value <b>{(o['ppv'] or 0):.0%}</b>,
negative predictive value <b>{(o['npv'] or 0):.0%}</b>; {o['flagged_frac']:.0%} of patients would be flagged.</p>
{age_txt}
</div>"""


def checks_html(R):
    if R is None:
        return ""
    rows = "".join(f"<tr><td style='color:{COL[s]};font-weight:700;width:18px'>{SYM[s]}</td><td><b>{n}</b></td>"
                   f"<td style='color:#555'>{d}</td></tr>" for n, s, d in R["checks"])
    i = R["info"]
    src = f"{i['format']}" + (f", {i['photometric']}" if i.get("photometric") else "") + \
          (f", view {i['view']}" if i.get("view") else "")
    return f"<table style='font-size:13px'>{rows}</table><div style='font-size:12px;color:#777'>Source: {src}</div>"


def findings_rows(R, all_=False):
    if R is None:
        return []
    f = sorted(R["findings"], key=lambda r: -r["prob"])  # by probability; the percentile gives cohort context
    f = f if all_ else [r for r in f if r["finding"] != "Normal"][:8]
    return [[r["finding"], f"{r['prob']:.2f}", f"{r['cohort_pct']:.0f}"] for r in f]


def overlay(view, hm):
    v = np.asarray(view, np.float64) / 255
    h = np.asarray(Image.fromarray(hm.astype(np.float32)).resize((512, 512), Image.BICUBIC), np.float64)
    h = h - h.mean()
    m = np.percentile(np.abs(h), 99) or 1.0
    h = np.clip(h / m, -1, 1)
    rgb = plt.cm.RdBu_r((h + 1) / 2)[..., :3]
    a = np.abs(h)[..., None] * 0.6
    out = np.stack([v] * 3, -1) * (1 - a) + rgb * a
    return Image.fromarray((out * 255).astype(np.uint8))


# ------------------------------------------------------------------ callbacks
def clean_tmp(keep=()):
    for root, _dirs, files in os.walk(TMP):
        for fn in files:
            fp = os.path.join(root, fn)
            if fp not in keep:
                try:
                    os.remove(fp)
                except OSError:
                    pass


def analyse(file, age, thr):
    if file is None:
        return None, result_html(None, thr, age), "", [], None, None, None, gr.update(visible=False)
    t = time.time()
    path = file if isinstance(file, str) else file.name
    clean_tmp(keep=(path,))  # earlier uploads and reports go; the current file stays until the next analysis
    try:
        R = E.analyse(path)
    except Exception as e:  # unreadable file
        return (None, f"<div style='color:#b2182b'>Could not read this file as an image or DICOM ({e}).</div>",
                "", [], None, None, None, gr.update(visible=False))
    R["seconds"] = time.time() - t
    small = R["img"].copy()
    small.thumbnail((768, 768))
    return (R, result_html(R, thr, age), checks_html(R), findings_rows(R), small, R["view"], None,
            gr.update(visible=True))


def show_heatmap(R):
    if R is None:
        return None
    return overlay(R["view"], E.heatmap(R["x"]))


def report(R, age, thr, hm_img):
    if R is None:
        return None
    fd, out = tempfile.mkstemp(suffix=".pdf", prefix="mortality_report_", dir=TMP)
    os.close(fd)
    o = op_at(thr)
    with PdfPages(out) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.06, 0.96, "30-day mortality risk from a chest radiograph", fontsize=15, weight="bold")
        fig.text(0.06, 0.94, "RESEARCH USE ONLY. Not a diagnostic device. Internal validation only.", fontsize=9, color="#b2182b")
        fig.text(0.06, 0.90, f"Estimated risk: {R['risk']:.1%}  (95% interval {R['lo']:.1%} – {R['hi']:.1%})", fontsize=13)
        fig.text(0.06, 0.875, f"{'Above' if R['risk'] >= thr else 'Below'} the alert threshold ({thr:.1%}); at this threshold "
                 f"sensitivity {o['sens']:.0%},\nspecificity {o['spec']:.0%} (cross-validation).", fontsize=9, va="top")
        b = age_band(age)
        if b and age is not None:
            fig.text(0.06, 0.835, f"Age {int(age)}: observed 30-day mortality for {b['label']} in the training cohort "
                     f"{b['rate']:.1%} (n = {b['n']}).\nAge is shown for context only; it is not used in the estimate.",
                     fontsize=9, va="top")
        imgs = [(R["view"], "Model input (512 px centre crop)")] + ([(hm_img, "Heatmap (red raises, blue lowers risk)")]
                                                                   if hm_img is not None else [])
        for k, (im, tl) in enumerate(imgs):
            ax = fig.add_axes([0.06 + k * 0.46, 0.45, 0.42, 0.32])
            ax.imshow(np.asarray(im), cmap="gray"); ax.set_title(tl, fontsize=9); ax.axis("off")
        lines = ["Image checks:"] + sum([textwrap.wrap(f"[{s}] {n}: {d}", 95, initial_indent="  ",
                                                       subsequent_indent="        ") for n, s, d in R["checks"]], []) + \
                ["", "Most prominent findings "
                 "(GLoRI head; probability, percentile in training cohort):"] + \
                [f"  {a}: {b_} (p{c})" for a, b_, c in findings_rows(R)]
        fig.text(0.06, 0.41, "\n".join(lines), fontsize=8.5, va="top", family="monospace")
        fig.text(0.06, 0.05, f"Model: {META['model']}; built {META['built']}.\nTraining cohort: {META['n_train']} admitted "
                 f"COVID-19 patients, {META['events']} deaths (single centre, 2020).\nCross-validated AUC {PERF['AUC']:.3f} "
                 f"[{PERF['AUC_lo']:.3f}, {PERF['AUC_hi']:.3f}], calibration slope {PERF['cal_slope']:.2f}, ECE "
                 f"{PERF['ECE']:.3f}. Generated {time.strftime('%Y-%m-%d %H:%M')}.", fontsize=7.5, color="#555")
        pdf.savefig(fig); plt.close(fig)
    return out


# ------------------------------------------------------------------ layout
ABOUT = f"""
### About this model
* **Predicts:** probability of death within 30 days of hospital admission, from one frontal chest radiograph.
* **Model:** frozen CheXFound chest X-ray foundation model (ViT-L, 512 px), followed by a regularised logistic model,
  recalibrated (Platt). Trained on {META['n_train']} admitted COVID-19 patients ({META['events']} deaths, 30-day
  mortality {META['cohort_mortality']:.1%}), one hospital, 2020.
* **Cross-validated performance:** AUC {PERF['AUC']:.3f} [{PERF['AUC_lo']:.3f}, {PERF['AUC_hi']:.3f}]; AUC within AP views
  {PERF['AUC_within_AP']:.3f}; calibration slope {PERF['cal_slope']:.2f}, ECE {PERF['ECE']:.3f}, Brier {PERF['Brier']:.3f}.
  At the default threshold ({THR0:.1%}): sensitivity {op_at(THR0)['sens']:.0%}, specificity {op_at(THR0)['spec']:.0%}.
* **Uncertainty:** the 95% interval comes from {META['n_bootstrap']} bootstrap refits of the mortality model. It does not
  cover differences between hospitals, scanners or patient populations.
* **Default threshold:** the mean of the 4 cross-validation folds' thresholds that maximised balanced accuracy on the
  development split. It can be changed with the slider; the operating characteristics update.
* **Heatmap:** gradient × activation at the last transformer block. It shows which regions moved the score, not why;
  it is approximate.
* **Findings:** CheXFound's own GLoRI pathology head (40 labels), shown with the patient's percentile in the training
  cohort. They are not used in the risk estimate.
* **Limitations:** internal validation only, selected among many models (optimistic); not validated outside COVID-19, on
  other hospitals or on lateral views; the training labels contain known coding conflicts. **Research use only.**
"""

with gr.Blocks(title="30-day mortality risk (research)", analytics_enabled=False,
               theme=gr.themes.Soft(primary_hue="red")) as demo:
    gr.HTML("<div style='background:#fde0dd;padding:6px 10px;border-radius:4px;font-size:13px'><b>Research use only.</b> "
            "Not a medical device. Results must not guide individual patient care. Images are processed on this machine "
            "and are not stored.</div>")
    st = gr.State(None)
    with gr.Tab("Patient"):
        with gr.Row():
            with gr.Column(scale=1, min_width=280):
                f = gr.File(label="Frontal chest radiograph (DICOM, PNG or JPEG)",
                            file_types=[".dcm", ".dicom", ".png", ".jpg", ".jpeg"])
                age = gr.Number(label="Age (optional; context only)", precision=0, minimum=18, maximum=110)
                go = gr.Button("Analyse", variant="primary")
                thr = gr.Slider(0.02, 0.40, value=THR0, step=0.005, label="Alert threshold (risk)",
                                info="Default: cross-validated threshold maximising balanced accuracy")
            with gr.Column(scale=2):
                res = gr.HTML(result_html(None, THR0, None))
        with gr.Row():
            im0 = gr.Image(label="Original", type="pil", interactive=False, height=360)
            im1 = gr.Image(label="As the model sees it (512 px centre crop)", type="pil", interactive=False, height=360)
            im2 = gr.Image(label="Heatmap (red raises, blue lowers risk)", type="pil", interactive=False, height=360)
        with gr.Row():
            hb = gr.Button("Show heatmap (about 10 s)", visible=False)
            rb = gr.Button("Download one-page report (PDF)")
            rf = gr.File(label="Report", interactive=False)
        with gr.Row():
            with gr.Column():
                gr.Markdown("**Image checks**")
                qc = gr.HTML()
            with gr.Column():
                gr.Markdown("**Most prominent findings** (GLoRI head; not used in the risk)")
                fd = gr.Dataframe(headers=["Finding", "Probability", "Percentile in cohort"], interactive=False,
                                  wrap=True)
                with gr.Accordion("All 40 findings", open=False):
                    fa = gr.Dataframe(headers=["Finding", "Probability", "Percentile in cohort"], interactive=False)
    with gr.Tab("About this model"):
        gr.Markdown(ABOUT)

    go.click(analyse, [f, age, thr], [st, res, qc, fd, im0, im1, im2, hb]).then(
        lambda R: findings_rows(R, all_=True), st, fa)
    thr.change(result_html, [st, thr, age], res)
    age.change(result_html, [st, thr, age], res)
    hb.click(show_heatmap, st, im2)
    rb.click(report, [st, age, thr, im2], rf)

if __name__ == "__main__":
    a = sys.argv
    host = a[a.index("--host") + 1] if "--host" in a else "127.0.0.1"
    port = int(a[a.index("--port") + 1]) if "--port" in a else 7860
    demo.queue(default_concurrency_limit=1).launch(server_name=host, server_port=port, share=False,
                                                   show_api=False, allowed_paths=[TMP])
