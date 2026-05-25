import json
import matplotlib.pyplot as plt
import os


def load_acc(filename):
    path = f"logs/{filename}.json"
    if os.path.exists(path):
        with open(path, 'r') as f: return json.load(f)["accuracy"]
    return [0] * 5


def plot_main_results():
    rounds = [1, 2, 3, 4, 5]
    plt.figure(figsize=(8, 5))

    plt.plot(rounds, load_acc("E1_Clean"), 'o-', label='E1: Clean (FedAvg)', color='blue')
    plt.plot(rounds, load_acc("E2_Attack"), 'X--', label='E2: Attack (alpha=10)', color='red')
    plt.plot(rounds, load_acc("E3_Defense"), 's-', label='E3: Attack + Defense (Median)', color='green')

    plt.xlabel("Communication Rounds")
    plt.ylabel("Accuracy")
    plt.title("Security in PEFT: Impact of Attack and Defense")
    plt.ylim(0.45, 0.95)
    plt.legend()
    plt.grid(True)
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/security_main.png")
    print("Saved results/security_main.png")


if __name__ == "__main__":
    plot_main_results()