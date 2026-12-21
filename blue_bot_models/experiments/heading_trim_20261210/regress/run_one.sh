#!/bin/bash
# $1 = tree (baseline|work), $2 = test file; prints "tree test exit lastline"
D=/Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/heading_trim_20261210
cd $D/$1 || exit 9
out=$(PYTHONDONTWRITEBYTECODE=1 /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/.venv/bin/python tests/$2 2>&1 < /dev/null); rc=$?
echo "$out" > $D/regress/$1__$2.log
echo "$1 $2 rc=$rc :: $(echo "$out" | grep -v -i warn | tail -1 | cut -c1-110)"
