# 30-day mortality risk from a chest radiograph — internal app (research use only)

Browser app: upload a frontal chest X-ray (DICOM, PNG or JPEG), optionally enter age, and get the estimated 30-day mortality risk with a 95% interval, image checks, a heatmap, findings and a one-page PDF.

**Start** (on the server, from `frozen_fusion/`):

```bash
../envs/chexfound/bin/python app/app.py                     # http://localhost:7860, this machine only
../envs/chexfound/bin/python app/app.py --host 0.0.0.0      # reachable at http://<server>:7860 on the hospital network
```

Remote access without opening a port: `ssh -L 7860:localhost:7860 <server>`, then open http://localhost:7860 locally.

**Model:** CheXFound CLS (full image, 512 px) + ridge logistic + Platt. Cross-validated AUC 0.794 [0.748, 0.837], ECE 0.010. The 95% interval comes from 200 bootstrap refits of the head. Age is context only (D47). Rebuild the bundle with `../.venv/bin/python app/build_bundle.py` (about 1 min).

**Data:**
* Inference is local, with Gradio telemetry off.
* Uploads and reports sit in `app/.tmp`: each is deleted at the next analysis, and the folder is emptied at start.
* `app/bundle/` is derived from CDSL. Keep it local and never commit it.

**Speed (CPU):** model load 10 s, analysis about 4 s per image, heatmap about 8 s on request.

**Environment:** `envs/chexfound` plus `app/requirements.txt`. Gradio 4.44 needs the pinned fastapi, starlette, httpx, pydantic and huggingface-hub versions.
