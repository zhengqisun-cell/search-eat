#!/bin/bash
# 用法: prepare_cases.sh <run_dir> <tag>；为蓝/绿/橙建立只含符号链接的渲染目录，manifest 复制并改标题。
set -e
RUN=$1; TAG=$2; V=$(cd "$(dirname "$0")" && pwd)
for c in blue green orange; do
  A=$RUN/results/target-control/$c/test-01; O=$V/$TAG/$c; mkdir -p $O
  for f in $A/*; do n=$(basename $f); [ "$n" = manifest.json ] || ln -sfn $f $O/$n; done
  python3 -I - $A/manifest.json $O/manifest.json "$c" "$TAG" <<'PY'
import json,sys
m=json.load(open(sys.argv[1])); m['label']=f'Symmetric three obstacles | Target behind {sys.argv[3]} | {sys.argv[4]}'
json.dump(m,open(sys.argv[2],'w'),ensure_ascii=False,indent=2)
PY
done
