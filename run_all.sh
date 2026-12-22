#!/usr/bin/env bash
# Reproduce every experiment (CPU only; several hours on a 2-core machine).
set -e
cd "$(dirname "$0")"
mkdir -p logs
python3 experiments/e01_pa_twins.py APA_200MHz APA_200MHz_b DPA_200MHz PHY-GaN PHY-GaN-Trap | tee logs/e01.log
python3 experiments/e02_dpd_baselines.py APA_200MHz PHY-GaN PHY-GaN-Trap | tee logs/e02.log
NDPD_NN=GRU-16 python3 experiments/e02_dpd_baselines.py APA_200MHz_b DPA_200MHz | tee -a logs/e02.log
python3 experiments/e03_power_sweep.py | tee logs/e03.log
python3 experiments/e05_pa_adaptation.py | tee logs/e05.log
python3 experiments/e05b_transfer_equal_budget.py | tee logs/e05b.log
python3 experiments/e04_complexity.py PHY-GaN-Trap | tee logs/e04_trap.log
python3 experiments/e04_complexity.py APA_200MHz | tee logs/e04_apa.log
python3 experiments/e04b_long_memory_gmp.py | tee logs/e04b.log
python3 experiments/build_dashboard_cache.py
python3 experiments/make_figures.py
python3 experiments/fill_readme.py
python3 docs/make_pipeline_figure.py
python3 docs/build_report.py
python3 experiments/e02b_fairness_seeds.py | tee logs/e02b.log
python3 experiments/e06_noise_floor.py
python3 experiments/e01b_twin_search.py
python3 experiments/e06_noise_floor.py --learnability
python3 experiments/fill_readme.py
python3 docs/build_report.py
