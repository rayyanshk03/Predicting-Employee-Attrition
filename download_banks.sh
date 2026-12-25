#!/bin/bash
# Fetch the public datasets this project uses (about 2.6 GB unpacked). No Kaggle login needed.
# The competition data itself is not included: accept the rules on Kaggle and download it there.
set -euo pipefail
cd "$(dirname "$0")"
get() { # folder, dataset
  local d="$1/${2//\//__}"; [ -d "$d" ] && return; mkdir -p "$d"
  curl -fsSL -o "$d/a.zip" "https://www.kaggle.com/api/v1/datasets/download/$2" && unzip -oq "$d/a.zip" -d "$d" && rm "$d/a.zip"; echo "ok $2"
}
for r in georgymamarin/s6e12-oof-test-predictions-16-models-one-split next2060/s6e12-oof-judge next2060/s6e12-next2060-oof \
  superduperspacezebra/s6e12-giraffe-pure-oof-bank sametsssx/s6e12-oof-bank-glmboost-token-te dimitriostsiakoulias/s6e12-attrition-oof-test-predictions \
  megayak/s6e12-own-member-predictions jinusun/s6e12-generative-field-token-oof subodhdahal/s6e12-oof-18-models \
  vedant26s/s6e12-gpt2-fixed-order-oof areebbb/s6e12-screened-ga2m-token-realmlp-oof; do get data/banks "$r"; done
for r in amanatar/s6e12-5fold-canonical-oof-bank dhananjayk2609/s6e12-attrition-own-members superduperspacezebra/s6e12-hier-pvte-bpe-pmi-tabm-oof \
  superduperspacezebra/s6e12-k32-fixed-order-gentf-oof superduperspacezebra/s6e12-k40-k42-exact-gentf-cat-oof \
  manmandeai/s6e12-employee-attrition-oof-and-test-predictions jinusun/s6e12-catboost-value-token-oof jinusun/s6e12-pair-token-members-oof \
  shahriarahmedseam/s6e12-10f-genar-hier-glm-oofs aphoristicartist/s6e12-tabm-realmlp-oof zhurunda/s6e12-attrition-oof-bank \
  noir1112/s6e12-attrition-oof-and-test-prediction-bank sanikamal/s6e12-employee-attrition-oof-and-test-logits; do get data/banks2 "$r"; done
