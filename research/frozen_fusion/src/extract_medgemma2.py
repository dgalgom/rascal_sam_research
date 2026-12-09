"""
MedGemma 2 (E4B-it) label-free extraction (D49; protocol locked in configs/experiment.json -> medgemma2).
Runs in envs/medgemma2. No labels are read here.

Per image:
  * prefix = system + user turn [image, context]; processed once, its KV cache reused for every suffix;
  * 14 yes/no questions -> score = logsumexp(Yes, yes) - logsumexp(No, no) at the first answer token;
  * embeddings after the generic prompt 'Describe this chest X-ray.': mean over image soft tokens and the final prompt
    token, at the middle and the last decoder layer.

Modes:
  --pilot PATHS...   timing + sanity on given images; --verify also checks cached vs full-forward scores.
  (default)          full extraction of one condition from data/manifest.csv.gz, resumable (shards every 25 images).
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

FF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LOCAL = os.path.join(FF, "models", "medgemma2")
MODEL = _LOCAL if os.path.exists(os.path.join(_LOCAL, "model.safetensors")) else "google/medgemma-2-E4B-it"
COND = {"I0_full": "path_full", "I1_experts": "path_experts", "I2_sam_bbox": "path_sam_bbox",
        "I3_sam_mask": "path_sam_mask"}
CFG = json.load(open(os.path.join(FF, "configs", "experiment.json")))["medgemma2"]
QS = CFG["questions"]
SUFFIX = CFG["question_suffix"]
DESCRIBE = "Describe this chest X-ray."


class MG:
    def __init__(self, soft=280, dtype="bf16", threads=14):
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        torch.set_num_threads(threads)
        t0 = time.time()
        self.proc = AutoProcessor.from_pretrained(MODEL)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            MODEL, dtype={"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]).eval()
        self.soft = soft
        self.load_s = time.time() - t0
        tok = self.proc.tokenizer
        self.yes = [tok.convert_tokens_to_ids(t) for t in ("Yes", "yes")]
        self.no = [tok.convert_tokens_to_ids(t) for t in ("No", "no")]
        assert all(i is not None and i != tok.unk_token_id for i in self.yes + self.no), (self.yes, self.no)
        self.n_layers = self.model.config.get_text_config().num_hidden_layers
        self.mid = self.n_layers // 2

    # full prompt text for one question (chat template, thinking off, generation prompt added)
    def text(self, question):
        msgs = [{"role": "system", "content": [{"type": "text", "text": CFG["system_prompt"]}]},
                {"role": "user", "content": [{"type": "image"},
                                             {"type": "text", "text": f"{CFG['context']} {question}"}]}]
        return self.proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)

    def encode(self, img, question):
        return self.proc(images=[img], text=[self.text(question)], return_tensors="pt",
                         images_kwargs={"max_soft_tokens": self.soft})

    @torch.inference_mode()
    def run(self, img, verify=False):
        """Returns dict(scores{q: float}, emb{name: vec}, timings)."""
        t0 = time.time()
        items = [(k, f"{q} {SUFFIX}") for k, q in QS.items()] + [("_describe", DESCRIBE)]
        enc = {k: self.encode(img, q) for k, q in items}
        ids = {k: e["input_ids"][0] for k, e in enc.items()}
        # common prefix across all prompts (ends after the context sentence's shared part)
        L = min(len(v) for v in ids.values())
        ref = ids["_describe"]
        p = 0
        while p < L and all(int(v[p]) == int(ref[p]) for v in ids.values()):
            p += 1
        p -= 1  # keep >= 1 token for every suffix
        e0 = enc["_describe"]
        img_tok = self.proc.image_token_id
        assert int((ref[:p] == img_tok).sum()) == int((ref == img_tok).sum()), "image must lie inside the shared prefix"
        kw = {k: v for k, v in e0.items() if k not in ("input_ids", "attention_mask", "mm_token_type_ids")}
        out = self.model(input_ids=e0["input_ids"][:, :p], attention_mask=e0["attention_mask"][:, :p],
                         mm_token_type_ids=e0["mm_token_type_ids"][:, :p] if "mm_token_type_ids" in e0 else None,
                         use_cache=True, output_hidden_states=True, **kw)
        cache = out.cache if hasattr(out, "cache") else out.past_key_values
        hs_prefix = out.hidden_states
        t_prefix = time.time() - t0
        scores, emb = {}, {}
        for k, _ in items:
            s = ids[k][p:][None]
            c = copy.deepcopy(cache)
            o = self.model(input_ids=s, attention_mask=torch.ones(1, p + s.shape[1], dtype=torch.long),
                           cache=c, use_cache=True, output_hidden_states=(k == "_describe"), logits_to_keep=1)
            lg = o.logits[0, -1].float()
            if k == "_describe":
                im = (ref[:p] == img_tok)
                for nm, li in (("mid", self.mid), ("last", self.n_layers)):
                    emb[f"img_mean_{nm}"] = hs_prefix[li][0, im].float().mean(0).numpy()
                    emb[f"final_{nm}"] = o.hidden_states[li][0, -1].float().numpy()
            else:
                scores[k] = float(torch.logsumexp(lg[self.yes], 0) - torch.logsumexp(lg[self.no], 0))
        res = {"scores": scores, "emb": emb, "n_prefix": int(p), "n_image_tokens": int((ref == img_tok).sum()),
               "s_prefix": round(t_prefix, 2), "s_total": round(time.time() - t0, 2)}
        if verify:  # full forward without cache for two questions
            dv = {}
            for k in list(QS)[:1] + ["zs_death30"]:
                e = enc[k]
                lg = self.model(**e, logits_to_keep=1).logits[0, -1].float()
                dv[k] = abs(float(torch.logsumexp(lg[self.yes], 0) - torch.logsumexp(lg[self.no], 0)) - scores[k])
            res["verify_absdiff"] = dv
            g = self.encode(img, f"{QS['zs_death30']} {SUFFIX}")
            gen = self.model.generate(**g, max_new_tokens=8, do_sample=False)
            res["greedy_zs_death30"] = self.proc.decode(gen[0, g["input_ids"].shape[1]:], skip_special_tokens=True)
        return res


def load_img(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def pilot(paths, soft, dtype, threads, verify):
    import psutil
    m = MG(soft, dtype, threads)
    print(json.dumps({"load_s": round(m.load_s, 1), "rss_GB": round(psutil.Process().memory_info().rss / 1e9, 1),
                      "layers": m.n_layers, "soft": soft, "dtype": dtype}), flush=True)
    for i, pth in enumerate(paths):
        r = m.run(load_img(pth), verify=verify and i < 2)
        r["rss_GB"] = round(psutil.Process().memory_info().rss / 1e9, 1)
        r["emb_dims"] = {k: int(v.shape[0]) for k, v in r.pop("emb").items()}
        r["scores"] = {k: round(v, 2) for k, v in r["scores"].items()}
        r["img"] = os.path.basename(pth) if "public_examples" in pth else f"local_{i}"
        print(json.dumps(r), flush=True)


def extract(cond, soft, dtype, threads, limit=None):
    import pandas as pd
    M = pd.read_csv(os.path.join(FF, "data", "manifest.csv.gz"))
    paths = list(M[COND[cond]])[:limit]
    sd = os.path.join(FF, "cache", f"medgemma2_shards_{cond}")
    os.makedirs(sd, exist_ok=True)
    m = MG(soft, dtype, threads)
    t0 = time.time()
    for b in range(0, len(paths), 25):
        f = os.path.join(sd, f"{b:05d}.npz")
        if os.path.exists(f):
            continue
        S, E, T = [], {}, []
        for pth in paths[b:b + 25]:
            r = m.run(load_img(pth))
            S.append([r["scores"][k] for k in QS])
            for k, v in r["emb"].items():
                E.setdefault(k, []).append(v)
            T.append(r["s_total"])
        np.savez(f + ".tmp.npz", scores=np.array(S, np.float32), secs=np.array(T),
                 **{k: np.stack(v).astype(np.float32) for k, v in E.items()})
        os.replace(f + ".tmp.npz", f)
        print(cond, b + len(S), "/", len(paths), round(time.time() - t0), "s", f"{np.mean(T):.1f} s/img", flush=True)
    # merge
    fs = sorted(x for x in os.listdir(sd) if x.endswith(".npz") and ".tmp" not in x)
    Z = [np.load(os.path.join(sd, x)) for x in fs]
    out = {k: np.concatenate([z[k] for z in Z]) for k in Z[0].files}
    assert len(out["scores"]) == len(paths)
    np.savez(os.path.join(FF, "cache", f"medgemma2_P0_{cond}.npz"), idx=M.idx.values[:len(paths)],
             questions=np.array(list(QS)), soft=soft, dtype=dtype, **out)
    print("done", cond, {k: v.shape for k, v in out.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", nargs="*")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--cond", default="I0_full")
    ap.add_argument("--soft", type=int, default=280)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.pilot is not None:
        pilot(a.pilot, a.soft, a.dtype, a.threads, a.verify)
    else:
        extract(a.cond, a.soft, a.dtype, a.threads, a.limit)
