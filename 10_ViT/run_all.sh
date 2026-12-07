#!/bin/bash
# 전체 실험(20 epoch, 18개 설정). 끝난 설정(results/runs/*.json 있음)은 train.py가 건너뜀. 로그: results/logs/
cd "$(dirname "$0")"; mkdir -p results/logs
run() { .venv/bin/python train.py --model $1 --init $2 --frac $3 ${4:+--patch $4} 2>&1 | grep --line-buffered -v Warning >> "results/logs/$1_$2_f$3${4:+_p$4}.log"; }
for init in scratch pretrained; do for f in 0.1 0.5 1.0; do
  run resnet18 $init $f
  run vit $init $f 4
done; done
for p in 8 2; do for init in scratch pretrained; do for f in 0.1 0.5 1.0; do
  run vit $init $f $p
done; done; done
echo ALL DONE $(date)
