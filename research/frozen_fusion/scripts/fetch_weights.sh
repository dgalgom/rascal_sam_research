#!/usr/bin/env bash
# Download the publicly accessible frozen-model checkpoints listed in
# configs/models.lock.yaml and verify their SHA256. Gated / request-only models
# (Google CXR Foundation, Ark+, COVID-Net severity, Meta SIP head) are not fetched.
#
# Usage: scripts/fetch_weights.sh <dest_dir> [xrv|moco|cxr3|chexfound ...]
# Needs network access to github.com release assets, dl.fbaipublicfiles.com and
# drive.usercontent.google.com. Weights must never be committed to git.
set -euo pipefail

DEST=${1:?usage: fetch_weights.sh <dest_dir> [model ...]}
shift || true
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(xrv moco cxr3 chexfound)

fetch() {  # fetch <url> <out> <sha256>
  local url=$1 out=$2 sha=$3
  mkdir -p "$(dirname "$out")"
  if [ -f "$out" ] && echo "$sha  $out" | sha256sum -c --status; then
    echo "ok (cached)  $out"; return
  fi
  curl -fL --retry 4 --retry-delay 5 -o "$out.part" "$url"
  echo "$sha  $out.part" | sha256sum -c --status || { echo "SHA256 MISMATCH: $out" >&2; rm -f "$out.part"; exit 1; }
  mv "$out.part" "$out"; echo "ok           $out"
}
gdrive() { echo "https://drive.usercontent.google.com/download?id=$1&export=download&confirm=t"; }

for m in "${MODELS[@]}"; do
  case $m in
    xrv)
      fetch https://github.com/mlmed/torchxrayvision/releases/download/v1/nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt \
        "$DEST/xrv/nih-pc-chex-mimic_ch-google-openi-kaggle-densenet121-d121-tw-lr001-rot45-tr15-sc15-seed0-best.pt" \
        56524913dd16a906422e8d8b66a7a5c46be1d82eb7ac012d8103776f1aa68899 ;;
    moco)
      fetch https://dl.fbaipublicfiles.com/CovidPrognosis/pretrained_models/mimic-chexpert_lr_0.01_bs_128_fd_128_qs_65536.pt \
        "$DEST/moco/mimic-chexpert_lr_0.01_bs_128_fd_128_qs_65536.pt" \
        b8096dc6b8ea6e4e59c23cda501e2e8279c3b6bd919e3af64367276c86332f5c ;;
    cxr3)
      fetch "$(gdrive 1dM1dckEttdcdqMWaf4uDhx7xCojr_xrG)" "$DEST/covidnet_cxr3/checkpoint" 011c96b970c1f56137037924fe1a0f0851369b0ee6692e120aea798615326f48
      fetch "$(gdrive 1raASOFKc11W6LLKbOhsweUtycxStcWuG)" "$DEST/covidnet_cxr3/model.index" 88e322bfddf83c60043ab36bc391adf2a5774a96f1975882d9fbe8850ab46eb1
      fetch "$(gdrive 1txBKQR7_sSW2z0htv77uHN51Ir-xIOA3)" "$DEST/covidnet_cxr3/model.meta" 758773197b2c9ef9d4e934f5d2588cfaa26f98bbba155447ed1b213adaa3da30
      fetch "$(gdrive 1_V9Exlzn0HNFip3W63S_6Ta9qQY9uiYQ)" "$DEST/covidnet_cxr3/model.data-00000-of-00001" f0a732d3c6843ed6e60e717dd510307903cf268a08949595b823080d9438462a ;;
    chexfound)
      fetch "$(gdrive 1nd2OA6kPgaDO_SuYrbobSyQtofD2XIHW)" "$DEST/chexfound/config.yaml" e2589192806ae53dc5a6a983fe435e181e86ec4cd146fc8527ef6b8f8ca91659
      fetch "$(gdrive 1qvbxNIVhTiUWwAnOYy83I8ZX7s__FaMQ)" "$DEST/chexfound/teacher_checkpoint.pth" 839de84b9971d7ad77cda2d032801503d71aca5ac30cbb08126e76b8e3660909 ;;
    *) echo "unknown model: $m" >&2; exit 2 ;;
  esac
done
