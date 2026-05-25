@echo off
echo Starting Ablation Experiments for Mini Project 4...
echo ===================================================

echo [1/4] Running Ablation: No Defense, Alpha=2 (Weak Attack)
python secure_federated_peft.py --exp_name Ablation_NoDef_Alpha2 --attack_alpha 2.0

echo [2/4] Running Ablation: No Defense, Alpha=50 (Strong Attack)
python secure_federated_peft.py --exp_name Ablation_NoDef_Alpha50 --attack_alpha 50.0

echo [3/4] Running Ablation: Defense ON, Alpha=2 (Weak Attack)
python secure_federated_peft.py --exp_name Ablation_Def_Alpha2 --attack_alpha 2.0 --use_defense

echo [4/4] Running Ablation: Defense ON, Alpha=50 (Strong Attack)
python secure_federated_peft.py --exp_name Ablation_Def_Alpha50 --attack_alpha 50.0 --use_defense

echo ===================================================
echo All ablation experiments finished.
pause