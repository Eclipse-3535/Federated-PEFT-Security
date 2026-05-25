import json
import matplotlib.pyplot as plt
import os
import numpy as np


def get_final_acc(filename):
    """读取 JSON 日志并返回最后一轮的准确率，若文件不存在则返回 0"""
    path = f"logs/{filename}.json"
    if os.path.exists(path):
        with open(path, 'r') as f:
            data = json.load(f)
            return data["accuracy"][-1]
    else:
        print(f"Warning: File {path} not found.")
        return 0.0


def plot_ablation():
    # 测试的三种攻击强度
    alphas = ['Alpha = 2\n(Weak Attack)', 'Alpha = 10\n(Medium Attack)', 'Alpha = 50\n(Strong Attack)']

    # 无防御组 (FedAvg) 的最终准确率
    acc_no_def = [
        get_final_acc("Ablation_NoDef_Alpha2"),
        get_final_acc("E2_Attack"),
        get_final_acc("Ablation_NoDef_Alpha50")
    ]

    # 开启防御组 (Median) 的最终准确率
    acc_def = [
        get_final_acc("Ablation_Def_Alpha2"),
        get_final_acc("E3_Defense"),
        get_final_acc("Ablation_Def_Alpha50")
    ]

    x = np.arange(len(alphas))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    rects1 = ax.bar(x - width / 2, acc_no_def, width, label='No Defense (FedAvg)', color='salmon')
    rects2 = ax.bar(x + width / 2, acc_def, width, label='Defense ON (Median)', color='mediumseagreen')

    ax.set_ylabel('Final Accuracy')
    ax.set_title('Ablation Study: Impact of Attack Strength on Defense Robustness')
    ax.set_xticks(x)
    ax.set_xticklabels(alphas)
    ax.set_ylim(0.4, 1.0)
    ax.legend(loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            if height > 0:
                ax.annotate(f'{height:.2f}',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom')

    autolabel(rects1)
    autolabel(rects2)

    os.makedirs("results", exist_ok=True)
    plt.tight_layout()
    plt.savefig('results/ablation_attack_strength.png', dpi=300)
    print("消融图已保存至 results/ablation_attack_strength.png")
    plt.show()


if __name__ == "__main__":
    plot_ablation()