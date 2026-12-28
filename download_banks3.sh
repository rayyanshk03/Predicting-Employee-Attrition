#!/bin/bash
# Third batch: public prediction banks shared or updated since the first blend (28 Dec). No Kaggle login needed.
set -uo pipefail
cd "$(dirname "$0")"
get() { # folder, dataset
  local d="$1/${2//\//__}"; [ -d "$d" ] && return; mkdir -p "$d"
  curl -fsSL --retry 3 -o "$d/a.zip" "https://www.kaggle.com/api/v1/datasets/download/$2" && unzip -oq "$d/a.zip" -d "$d" && rm "$d/a.zip" && echo "ok $2" || { echo "FAILED $2"; rm -rf "$d"; }
}
for r in dariushafshar/s6e12-oof-super-bank goodpjw2008/s6e12-attrition-series-artifacts dhananjayk2609/s6e12-attrition-own-members next2060/s6e12-oof-judge \
  sarath02003/s6e12-oof-test-5-diverse-models masayakawamata/s6e12-gpt2-small-five-fold-predictions superduperspacezebra/s6e12-k34-hpvte-nll-surprise-10f-oof \
  superduperspacezebra/s6e12-k50-k52-parzen-knn-bpe-nll-oof qiuqiuh/s6e12-gentf-surprise-oof-audit-bank najiama/s6e12-oof-and-test-predictions \
  monya1/s6e12-hpvte-own-v4-oof monya1/s6e12-diverse-members-oof-bank aphoristicartist/s6e12-oof-library adrianmcmahon/s6e12-lightgbm-baseline-oof-test-predictions \
  sirrajnish/s6e12-lightgbm-oof-and-test-predictions ramprasadatluri/s6e12-catboost-xgb-lgbm-oof-bank godofthunder2407/s6e12-lightgbm-ensemble \
  jinusun/s6e12-credited-partner-files abulrob/s6e12-artifacts sadamtorres/s6e12-attrition-v2-artifacts sadamtorres/s6e12-attrition-artifacts \
  asteriospanoras/s6e12-starter-assets lucifer19/golden-signal-s6e12-members; do get data/banks3 "$r"; done
