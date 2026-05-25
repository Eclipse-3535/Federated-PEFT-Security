import argparse
import os
import json
import torch
import flwr as fl
import numpy as np
import evaluate
from collections import OrderedDict
from tqdm import tqdm
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, logging
from peft import LoraConfig, get_peft_model, TaskType, get_peft_model_state_dict, set_peft_model_state_dict

logging.set_verbosity_error()
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


MODEL_NAME = "google-bert/bert-base-uncased"
LORA_R = 4
NUM_CLIENTS = 3
NUM_ROUNDS = 5
LOCAL_EPOCHS = 1
BATCH_SIZE = 32


class RobustMedianStrategy(fl.server.strategy.FedAvg):
    def __init__(self, use_defense=False, **kwargs):
        super().__init__(**kwargs)
        self.use_defense = use_defense

    def aggregate_fit(self, server_round, results, failures):
        # 如果不开启防御，或者没有结果，直接使用标准的 FedAvg
        if not self.use_defense or not results:
            print(f"[Server] Round {server_round}: Using standard FedAvg (No Defense).")
            return super().aggregate_fit(server_round, results, failures)

        print(f"[Server] Round {server_round}: Using Robust Median Defense!")

        # 提取所有客户端发来的参数
        weights_results = [
            fl.common.parameters_to_ndarrays(fit_res.parameters)
            for _, fit_res in results
        ]

        # 逐层计算中位数
        median_weights = []
        num_layers = len(weights_results[0])
        for layer_idx in range(num_layers):
            layer_params = np.stack([weights[layer_idx] for weights in weights_results])
            layer_median = np.median(layer_params, axis=0)  # 取中位数抗异常点
            median_weights.append(layer_median)

        parameters_aggregated = fl.common.ndarrays_to_parameters(median_weights)

        # 伪造一个 metric 字典返回
        metrics_aggregated = {}
        return parameters_aggregated, metrics_aggregated


class SecureSST2Client(fl.client.NumPyClient):
    def __init__(self, cid, model, train_dataset, eval_dataset, tokenizer, attack_alpha):
        self.cid = cid
        self.model = model
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.metric = evaluate.load("accuracy")

        # Client 2 固定为攻击者
        self.is_malicious = (cid == "2")
        self.attack_alpha = attack_alpha

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in get_peft_model_state_dict(self.model).items()]

    def set_parameters(self, parameters):
        params_dict = zip(get_peft_model_state_dict(self.model).keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        set_peft_model_state_dict(self.model, state_dict)

    def fit(self, parameters, config):
        global_params = [np.copy(p) for p in parameters]  # 保存全局参数用于计算更新量
        self.set_parameters(parameters)

        train_loader = DataLoader(self.train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                                  collate_fn=DataCollatorWithPadding(self.tokenizer))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-4)

        self.model.train()
        for epoch in range(LOCAL_EPOCHS):
            pbar = tqdm(train_loader, desc=f"Client {self.cid} Training", leave=False)
            for batch in pbar:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                loss = self.model(**batch).loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        local_params = self.get_parameters(config={})
        torch.cuda.empty_cache()

        # 异常攻击：放大更新量
        if self.is_malicious and self.attack_alpha > 0:
            print(f"\n[Client {self.cid}] Malicious behavior triggered! Scaling update by {self.attack_alpha}x")
            malicious_params = []
            for w_loc, w_glob in zip(local_params, global_params):
                delta = w_loc - w_glob
                w_mal = w_glob + (self.attack_alpha * delta)
                malicious_params.append(w_mal)
            return malicious_params, len(self.train_dataset), {}

        return local_params, len(self.train_dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        eval_loader = DataLoader(self.eval_dataset, batch_size=BATCH_SIZE,
                                 collate_fn=DataCollatorWithPadding(self.tokenizer))
        self.model.eval()
        all_preds, all_labels = [], []
        for batch in eval_loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with torch.no_grad():
                preds = torch.argmax(self.model(**batch).logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch["labels"].cpu().numpy())

        acc = self.metric.compute(predictions=all_preds, references=all_labels)["accuracy"]
        return 0.0, len(self.eval_dataset), {"accuracy": float(acc)}


def partition_data():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    raw_ds = load_dataset("glue", "sst2")
    tokenized_ds = raw_ds.map(lambda ex: tokenizer(ex["sentence"], truncation=True, max_length=128), batched=True,
                              remove_columns=["sentence", "idx"])

    # 随机打乱并均匀切分给 3 个客户端 (IID)
    train_ds = tokenized_ds["train"].shuffle(seed=42)
    client_datasets = [train_ds.shard(num_shards=NUM_CLIENTS, index=i) for i in range(NUM_CLIENTS)]
    return client_datasets, tokenized_ds["validation"], tokenizer


def weighted_average(metrics):
    accuracies = [m["accuracy"] for _, m in metrics]
    examples = [n for n, _ in metrics]
    return {"accuracy": sum(acc * n for acc, n in zip(accuracies, examples)) / sum(examples)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", type=str, required=True, help="Name of experiment log (e.g., E1_Clean)")
    parser.add_argument("--attack_alpha", type=float, default=0.0, help="Attack intensity (0 means no attack)")
    parser.add_argument("--use_defense", action="store_true", help="Enable robust median defense")
    args = parser.parse_args()

    print(f"--- Running {args.exp_name}: Attack Alpha={args.attack_alpha}, Defense={args.use_defense} ---")

    clients_ds, val_ds, tokenizer = partition_data()

    def client_fn(cid):
        base_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
        peft_config = LoraConfig(task_type=TaskType.SEQ_CLS, r=LORA_R, target_modules=["query", "value"])
        model = get_peft_model(base_model, peft_config).to("cuda")
        return SecureSST2Client(cid, model, clients_ds[int(cid)], val_ds, tokenizer, args.attack_alpha).to_client()

    strategy = RobustMedianStrategy(
        use_defense=args.use_defense,
        evaluate_metrics_aggregation_fn=weighted_average
    )

    history = fl.simulation.start_simulation(
        client_fn=client_fn, num_clients=NUM_CLIENTS, config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy, client_resources={"num_gpus": 0.3},
        ray_init_args={"ignore_reinit_error": True, "num_cpus": 4}
    )

    os.makedirs("logs", exist_ok=True)
    log_path = f"logs/{args.exp_name}.json"
    with open(log_path, "w") as f:
        json.dump({"accuracy": [acc for _, acc in history.metrics_distributed["accuracy"]]}, f)
    print(f"Experiment finished. Log saved to {log_path}")


if __name__ == "__main__":
    main()