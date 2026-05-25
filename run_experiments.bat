@echo off
echo Starting Mini Project 4 Experiments...

echo === Running E1: Clean FedAvg ===
python secure_federated_peft.py --exp_name E1_Clean --attack_alpha 0.0

echo === Running E2: Attack + FedAvg ===
python secure_federated_peft.py --exp_name E2_Attack --attack_alpha 10.0

echo === Running E3: Attack + Defense (Median) ===
python secure_federated_peft.py --exp_name E3_Defense --attack_alpha 10.0 --use_defense

echo === Running E4: Ablation (Attack Alpha=20, Defense ON) ===
python secure_federated_peft.py --exp_name E4_Ablation_Alpha20 --attack_alpha 20.0 --use_defense

echo All experiments finished.
pause