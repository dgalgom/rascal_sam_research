"""Label-free smoke test of the CheXFound encoder (plan model M07).

Builds vit_large exactly as config.yaml specifies (patch 16, 4 registers,
swiglufused FFN, 512 px), loads the teacher backbone with the official key
remapping, and reports missing/unexpected keys instead of silently accepting
strict=False. Checks token layout, CLS dimension, determinism and batch parity.
"""
import json
import sys
from pathlib import Path

import torch


def main(repo_dir: str, ckpt: str, image_paths: list[str]) -> None:
    sys.path.insert(0, repo_dir)
    from chexfound.models.vision_transformer import vit_large  # noqa: E402
    from chexfound.data.transforms import make_classification_eval_transform  # noqa: E402
    from PIL import Image

    report = {"torch": torch.__version__}
    model = vit_large(
        patch_size=16, img_size=512, num_register_tokens=4, ffn_layer="swiglufused",
        block_chunks=0, qkv_bias=True, proj_bias=True, ffn_bias=True, init_values=1.0e-5,
        drop_path_rate=0.0, interpolate_antialias=False, interpolate_offset=0.1,
    )
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    report["checkpoint_top_keys"] = list(sd.keys())
    teacher = sd["teacher"]
    new = {}
    for k, v in teacher.items():  # official remapping from notebooks/chexfound_example.ipynb
        if k.startswith("backbone"):
            ls = k.split(".")
            new[".".join([ls[1], *ls[3:]]) if "blocks" in k else ".".join(ls[1:])] = v
    res = model.load_state_dict(new, strict=False)
    report["missing_keys"] = list(res.missing_keys)
    report["unexpected_keys"] = list(res.unexpected_keys)
    report["n_backbone_tensors_loaded"] = len(new) - len(res.unexpected_keys)
    report["non_backbone_teacher_prefixes"] = sorted({k.split(".")[0] for k in teacher if not k.startswith("backbone")})
    model.eval().requires_grad_(False)

    tf = make_classification_eval_transform(resize_size=512, crop_size=512)
    x = torch.stack([tf(Image.open(p).convert("RGB")) for p in image_paths])
    report["input_shape"] = list(x.shape)
    with torch.inference_mode():
        out = model.forward_features(x)
        out2 = model.forward_features(x)
        single = torch.cat([model.forward_features(x[i:i + 1])["x_norm_clstoken"] for i in range(len(x))])
    report["forward_features_keys"] = {k: list(v.shape) for k, v in out.items() if torch.is_tensor(v)}
    cls = out["x_norm_clstoken"]
    report["cls_dim"] = cls.shape[-1]
    report["all_finite"] = bool(torch.isfinite(cls).all())
    report["deterministic_repeat_max_abs_diff"] = float((cls - out2["x_norm_clstoken"]).abs().max())
    report["batch1_vs_batchN_max_abs_diff"] = float((cls - single).abs().max())
    report["cls_cosine_between_two_examples"] = float(torch.nn.functional.cosine_similarity(cls[0:1], cls[1:2]))
    json.dump(report, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
