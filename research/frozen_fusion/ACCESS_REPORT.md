# Frozen-model access check (P4.1), 2026-11-27

Scope: plan section 4 (M01–M08) and milestone P4.1. Only public example images were used
(`COVID-Net/assets/ex-covid.jpeg`, `torchxrayvision/tests/00000001_000.png`). No CDSL data was touched.
Exact files, hashes and input/output contracts are in `configs/models.lock.yaml`.

| ID | Model | Status | Evidence |
|---|---|---|---|
| M05 | TorchXRayVision DenseNet121-all | **verified** | hash pinned (identical on GitHub release and HF); smoke test passed |
| M02 | COVIDNet-CXR-3 | **verified** | 4 TF1 files pinned; runs under tensorflow-cpu 2.21 via `tf.compat.v1`; smoke test passed |
| M01 | CovidPrognosis MoCo encoder | **verified (encoder only)** | loads strictly into torchvision DenseNet121; no SIP/adverse-event head is public |
| M07 | CheXFound | **downloaded** | 1.61 GB teacher checkpoint + config pinned; smoke test **not run** (see below) |
| M03/M04 | COVIDNet severity GEO/OPC | **not public** | short links resolve, but all four Drive folders (S-GEO, S-OPC, SEV-GEO, SEV-OPC) return 404 to anonymous listing |
| M08 | Google CXR Foundation | **gated** | HF gate is `auto`; needs HAI-DEF terms accepted by an account holder plus an HF token |
| M06 | Ark+ | **request only** | links are shown after a request form is submitted |

## Findings that change the plan

1. **COVID-Net severity weights are not obtainable from the public links.** Under plan 7.1 the
   XRV-only semantic F02 fallback must be locked *before* any outcome analysis, unless the authors provide the weights.
2. **The severity decoding is not a free 0–8 regression.** `inference_severity.py` takes 3 logits
   (`MLP/dense_1/MatMul:0`), softmax, then the expectation over bin centres {1/6, 1/2, 5/6}, times 8.
   The decoded score is therefore bounded to [1.33, 6.67]. Store the 3 logits as the raw output.
   Upstream's default checkpoints are `SEV-GEO/SEV-OPC`, not the `S-GEO/S-OPC` named in the plan.
3. **CXR-3 needs the MEDUSA two-input path** (`--is_medusa_backbone`). That is a 480 px BGR input with
   no top or central crop, plus a 256 px z-scored grayscale input. The plan's single NHWC input
   description applies to other COVID-Net checkpoints. Output: 2 classes {0: negative, 1: positive};
   pre-softmax logits are at `final_output/BiasAdd:0`.
4. **Severity models use an 8% top crop plus a central square crop.** This interacts with the I1–I3
   bbox exports and should be logged as lung fraction retained (plan 5.3).
5. **XRV `model(x)` is operating-point normalised.** It differs from `sigmoid(logits)` by up to 0.49
   on the test images. Extract logits from `classifier(pooled features)` as the plan proposes.
6. **CheXFound has 4 register tokens.** At 512 px the sequence is 1 CLS + 4 registers + 1,024 patches,
   and embed_dim is 1,024 (`vit_large`). The official notebook loads with `strict=False` without
   reporting the result. `scripts/smoke_chexfound.py` reports missing and unexpected keys instead.
7. **The MoCo checkpoint holds a 1024→128 projection, not a task head.** The plan's "pooled before
   projection head" representation is 1,024-d.
8. **No separate TF1 environment was needed** for COVID-Net on this CPU (TF 2.21 `compat.v1`).

## Not done / open

- CheXFound smoke test: running the cloned upstream model code was blocked by the sandbox
  permission policy. Command, once approved:
  `python -I scripts/smoke_chexfound.py <CheXFound repo> <weights>/chexfound/teacher_checkpoint.pth <images...>`
- Byte-level parity against the upstream COVID-Net CLI was not run. The preprocessing was
  re-implemented from upstream `data.py`/`inference.py`.
- Licences: code licences confirmed (XRV Apache-2.0 on HF card; COVID-Net AGPL-3.0; CovidPrognosis MIT;
  CheXFound MIT). Weight terms, and whether they cover local inference on CDSL, still need DUA review (plan gate 5).
- Training-data overlap with CDSL (plan 5.2) is not assessed.
