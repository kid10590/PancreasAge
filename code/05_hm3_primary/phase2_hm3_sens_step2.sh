#!/bin/bash
set -euo pipefail
PKG=/data1/LBX/pancreas_age/Results/swin3d_kl_reg_0801/APAG_results_package_1202
M=${1:?model}
seq 1 22 | xargs -P 6 -I{} bash "$PKG/code_1202/phase2_hm3_sens_step2_one.sh" {} "$M"
echo "[$(date)] $M hm3 sensitivity step2 done"
