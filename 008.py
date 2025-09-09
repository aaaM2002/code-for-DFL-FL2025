
import os

# 解决OpenMP冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, Subset, ConcatDataset

import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import random
import sys

# ========== 全局设置 ==========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
random.seed(SEED)


class CollaborationTracker:
    

    def __init__(self, num_clients):
        self.num_clients = num_clients
        self.weight_history = defaultdict(list)  # 存储每轮的权重矩阵
        self.current_round = 0

    def record_weights(self, client_id, neighbor_ids, mss_weights):

        if len(self.weight_history[self.current_round]) == 0:
            self.weight_history[self.current_round] = np.zeros((self.num_clients, self.num_clients))

        weight_matrix = self.weight_history[self.current_round]

        
        mss_weights = np.array(mss_weights)
        if len(mss_weights) > 0:
            
            mss_weights = mss_weights + 0.1
            total_weight = mss_weights.sum()
            normalized_weights = mss_weights / total_weight

            
            local_weight = 0.7
            neighbor_total_weight = 0.3

            
            weight_matrix[client_id, client_id] = local_weight

            
            for neighbor_id, norm_weight in zip(neighbor_ids, normalized_weights):
                weight_matrix[client_id, neighbor_id] = neighbor_total_weight * norm_weight

    def next_round(self):
        
        self.current_round += 1

    def get_final_weight_matrix(self):
        
        if len(self.weight_history) == 0:
            return np.eye(self.num_clients)

        
        last_round = max(self.weight_history.keys())
        return self.weight_history[last_round]

    def get_average_weight_matrix(self):
        
        if len(self.weight_history) == 0:
            return np.eye(self.num_clients)

        all_matrices = list(self.weight_history.values())
        return np.mean(all_matrices, axis=0)

    def save_weight_history(self, filepath):
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        
        history_data = {}
        for round_num, matrix in self.weight_history.items():
            history_data[f'round_{round_num}'] = matrix.tolist()

        import json
        with open(filepath, 'w') as f:
            json.dump(history_data, f, indent=2)

        print(f"权重历史已保存到: {filepath}")


def plot_collaboration_graph(weight_matrix, title="Collaboration Graph",
                             save_path=None, figsize=(8, 6)):
    
    plt.figure(figsize=figsize)

    
    sns.heatmap(weight_matrix,
                annot=False,  
                fmt='.3f',  
                cmap='Greens',  
                square=True,  
                cbar=True, 
                xticklabels=[f'Client {i}' for i in range(weight_matrix.shape[1])],
                yticklabels=[f'Client {i}' for i in range(weight_matrix.shape[0])],
                vmin=0,  
                vmax=1)  

    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Source Client', fontsize=12)
    plt.ylabel('Target Client', fontsize=12)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"协作图已保存到: {save_path}")

    plt.show()
    plt.close()


def plot_multiple_collaboration_graphs(weight_matrices, titles,
                                       save_path=None, figsize=(15, 5)):
    
    num_graphs = len(weight_matrices)
    fig, axes = plt.subplots(1, num_graphs, figsize=figsize)

    if num_graphs == 1:
        axes = [axes]

    for i, (matrix, title) in enumerate(zip(weight_matrices, titles)):
        sns.heatmap(matrix,
                    annot=True,
                    fmt='.2f',
                    cmap='Greens',
                    square=True,
                    cbar=True,
                    ax=axes[i],
                    xticklabels=[f'{j}' for j in range(matrix.shape[1])],
                    yticklabels=[f'{j}' for j in range(matrix.shape[0])],
                    vmin=0,
                    vmax=1)

        axes[i].set_title(title, fontsize=12, fontweight='bold')
        axes[i].set_xlabel('Client ID')
        axes[i].set_ylabel('Client ID')

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"对比协作图已保存到: {save_path}")

    plt.show()
    plt.close()


def analyze_collaboration_patterns(weight_matrix):
    
    num_clients = weight_matrix.shape[0]

    
    self_weights = np.diag(weight_matrix)
    avg_self_weight = np.mean(self_weights)

    
    neighbor_weights = weight_matrix - np.diag(np.diag(weight_matrix))
    avg_neighbor_weight = np.mean(neighbor_weights[neighbor_weights > 0])

    
    collaboration_intensity = np.sum(neighbor_weights, axis=1)

    
    def gini_coefficient(x):
        x = np.sort(x)
        n = len(x)
        cumsum = np.cumsum(x)
        return (2 * np.sum((np.arange(1, n + 1) * x)) - (n + 1) * cumsum[-1]) / (n * cumsum[-1])

    uniformity_scores = []
    for i in range(num_clients):
        row_weights = weight_matrix[i]
        non_zero_weights = row_weights[row_weights > 1e-6]
        if len(non_zero_weights) > 1:
            uniformity_scores.append(1 - gini_coefficient(non_zero_weights))
        else:
            uniformity_scores.append(1.0)

    analysis = {
        'avg_self_weight': avg_self_weight,
        'avg_neighbor_weight': avg_neighbor_weight if not np.isnan(avg_neighbor_weight) else 0,
        'collaboration_intensity': collaboration_intensity.tolist(),
        'avg_collaboration_intensity': np.mean(collaboration_intensity),
        'weight_uniformity': uniformity_scores,
        'avg_uniformity': np.mean(uniformity_scores),
        'total_connections': np.sum(neighbor_weights > 1e-6),
        'connection_density': np.sum(neighbor_weights > 1e-6) / (num_clients * (num_clients - 1))
    }

    return analysis


class CNNModel(nn.Module):
    def __init__(self, num_classes=10):
        super(CNNModel, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(4096, 2048)
        self.bn = nn.BatchNorm1d(2048)
        self.fc2 = nn.Linear(2048, num_classes)  # 修改为支持不同类别数
        self.num_classes = num_classes
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.bn(self.fc1(x)))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.fc2(x)

class CNNModelMNIST(nn.Module):
    def __init__(self, num_classes=5):
        super(CNNModelMNIST, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)  # 输入通道改为1
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.num_classes = num_classes


    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # (N, 32, 14, 14)
        x = self.pool(F.relu(self.conv2(x)))  # (N, 64, 7, 7)
        x = x.view(x.size(0), -1)            # (N, 64*7*7)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def partition_data(dataset, labels, num_clients, homogenous, test_ratio):
    train_x, train_y, test_x, test_y = [], [], [], []

    if isinstance(dataset, ImageFolder):
        data = torch.stack([img[0] for img in dataset])  # Tensor shape: [N, 3, 32, 32]
        labels = torch.tensor([img[1] for img in dataset], dtype=torch.long)
    else:
        data = dataset  
        labels = labels

    if homogenous:
        data_chunks = torch.chunk(data, num_clients)
        label_chunks = torch.chunk(labels, num_clients)
    else:
        idx = labels.argsort()
        data, labels = data[idx], labels[idx]
        data_chunks = torch.chunk(data, num_clients)
        label_chunks = torch.chunk(labels, num_clients)

    for d_chunk, l_chunk in zip(data_chunks, label_chunks):
        n = len(d_chunk)
        split = int(n * (1 - test_ratio))
        train_x.append(d_chunk[:split])
        train_y.append(l_chunk[:split])
        test_x.append(d_chunk[split:])
        test_y.append(l_chunk[split:])
    return train_x, train_y, test_x, test_y



def train_model(model, x, y, epochs=5):
    model.train()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)
    for _ in range(epochs):
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            output = model(batch_x)
            loss = loss_fn(output, batch_y)
            loss.backward()
            optimizer.step()



def evaluate_model(model, x, y):
    model.eval()
    loader = DataLoader(TensorDataset(x, y), batch_size=128)
    correct, total = 0, 0
    with torch.no_grad():
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            logits = model(bx)
            pred = logits.argmax(1)
            correct += (pred == by).sum().item()
            total += by.size(0)
    return correct / total


def compute_per_class_similarity(local_model, neighbor_models, epsilon=0.1):

    w_self = local_model.fc2.weight.data.cpu().numpy()
    num_classes = local_model.num_classes

    mss = []
    for peer in neighbor_models:
        w_peer = peer.fc2.weight.data.cpu().numpy()
        sim_per_class = []
        sim_list = []
        for i in range(num_classes):
            norm_self = np.linalg.norm(w_self[i])
            norm_peer = np.linalg.norm(w_peer[i])
            if norm_self > 0 and norm_peer > 0:
                cos_sim = np.dot(w_self[i], w_peer[i]) / (norm_self * norm_peer)
                sim_per_class.append(cos_sim)
                
                cos_sim = cos_sim * (1 - epsilon) + epsilon * np.random.uniform(0.8, 1.0)
                sim_list.append(cos_sim)
            else:
                sim_list.append(0.5)  
        mss.append(np.mean(sim_list))

    return np.array(mss)

def compute_mss(local_model, neighbor_models, epsilon=0.1):

    w_self = local_model.fc2.weight.data.cpu().numpy()
    num_classes = local_model.num_classes

    mss = []
    for peer in neighbor_models:
        w_peer = peer.fc2.weight.data.cpu().numpy()
        sim_per_class = []
        sim_list = []
        for i in range(num_classes):
            norm_self = np.linalg.norm(w_self[i])
            norm_peer = np.linalg.norm(w_peer[i])
            if norm_self > 0 and norm_peer > 0:
                cos_sim = np.dot(w_self[i], w_peer[i]) / (norm_self * norm_peer)
                sim_per_class.append(cos_sim)
                cos_sim = cos_sim * (1 - epsilon) + epsilon * np.random.uniform(0.8, 1.0)
                sim_list.append(cos_sim)
            else:
                sim_list.append(0.5)
        mss.append(np.mean(sim_list))

    return mss





def aggregate_models(local_model, neighbor_models, mss, tracker, client_id, neighbor_ids, alpha=0.3):

    tracker.record_weights(client_id, neighbor_ids, mss)


    state_dict = local_model.state_dict()
    new_state = {}


    mss = np.array(mss)
    if mss.max() - mss.min() > 1e-8:
        mss = (mss - mss.min()) / (mss.max() - mss.min())
    mss = mss + 0.1  # 添加基础权重

    total = mss.sum()


    personalized_layers = ['fc2.weight', 'fc2.bias']

    for key in state_dict:

        if key in personalized_layers:
            local_weight = 0.8
        else:
            local_weight = 1.0 - alpha

        agg = state_dict[key].clone() * local_weight


        for peer, weight in zip(neighbor_models, mss):
            peer_w = peer.state_dict()[key].clone().detach()
            agg = agg + peer_w * ((1 - local_weight) * weight / total)


        if key.endswith('weight'):
            noise = torch.randn_like(agg) * 0.001
            agg = agg + noise

        new_state[key] = agg

    local_model.load_state_dict(new_state)



def compute_collaborative_fairness(gamma_list, acc_list):

    if len(gamma_list) < 2:
        return 0.0


    if np.std(gamma_list) < 1e-6 or np.std(acc_list) < 1e-6:
        return 0.0

    try:
        correlation = np.corrcoef(gamma_list, acc_list)[0, 1]
        if np.isnan(correlation):
            return 0.0
        return correlation
    except:
        return 0.0



def dynamic_topology(num_clients, max_neighbors=3):
    neighbors = {}
    for i in range(num_clients):
        others = list(set(range(num_clients)) - {i})
        neighbors[i] = random.sample(others, k=random.randint(1, min(max_neighbors, len(others))))
    return neighbors

def plot_metrics(df, out_dir="006/cifar10"):
    os.makedirs(out_dir, exist_ok=True)


    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x="round", y="accuracy", hue="client", marker='o')
    plt.title("Client Accuracy over Rounds")
    plt.ylabel("Accuracy")
    plt.xlabel("Round")
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "accuracy_trend.png"),dpi=300)
    plt.close()


    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x="round", y="avg_mss", hue="client", marker='o')
    plt.title("Client mss (γ) over Rounds")
    plt.ylabel("avg_mss")
    plt.xlabel("Round")
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "mss_trend.png"),dpi=300)
    plt.close()


    plt.figure(figsize=(8, 5))
    plt.plot(df["round"], df["collaborative_fairness"], marker='o', color="red")
    plt.title("Collaborative Fairness Over Rounds")
    plt.xlabel("Round")
    plt.ylabel("Correlation (γ vs Accuracy)")
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "fairness_curve.png"),dpi=300)
    plt.close()

def plot_accuracy_from_csv(csv_path="006/cifar10/accuracy_log.csv", out_dir="006/cifar10"):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    client_cols = [col for col in df.columns if col.startswith("client_")]


    plt.figure(figsize=(10, 6))
    for col in client_cols:
        sns.lineplot(x=df["round"], y=df[col], label=col)
    plt.title("Client Accuracy Over Rounds")
    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "client_accuracy_curve.png"), dpi=300)
    plt.close()


    plt.figure(figsize=(10, 6))
    x = df["round"]
    y = df["avg_acc"]
    std = df["std_acc"]

    plt.plot(x, y, label="Average Accuracy", color="blue")
    plt.fill_between(x, y - std, y + std, color="blue", alpha=0.2, label="±1 Std Dev")


    best_round = y.idxmax()
    best_x = x[best_round]
    best_y = y[best_round]
    plt.scatter(best_x, best_y, color="red", zorder=5)
    plt.text(best_x, best_y + 0.01, f"Best: {best_y:.2%} @ Round {int(best_x)}", fontsize=9, ha='center')

    plt.title("Average Accuracy and Std Dev Over Rounds")
    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "avg_std_accuracy_curve.png"), dpi=300)
    plt.close()



def run_dfl(num_clients, rounds, test_ratio, homogenous, dataset_name):
    import numpy as np

    collaboration_tracker = CollaborationTracker(num_clients)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])


    if dataset_name.lower() == 'cifar10':
        dataset_class = torchvision.datasets.CIFAR10
        num_classes = 10
        data_size = 50000

        dataset = dataset_class(
            root=r'C:\Users\aylmx\.keras\datasets',
            train=True,
            download=True,
            transform=transform
        )

        loader = DataLoader(dataset, batch_size=len(dataset))
        data, targets = next(iter(loader))
        data, targets = data[:data_size], targets.clone().detach()[:data_size]

    elif dataset_name.lower() == 'cifar100':
        dataset_class = torchvision.datasets.CIFAR100
        num_classes = 100
        data_size = 30000

        dataset = dataset_class(
            root=r'C:\Users\aylmx\.keras\datasets',
            train=True,
            download=True,
            transform=transform
        )

        loader = DataLoader(dataset, batch_size=len(dataset))
        data, targets = next(iter(loader))
        data, targets = data[:data_size], targets.clone().detach()[:data_size]

    elif dataset_name.lower() == 'mnist':
        import numpy as np
        npz_path = r'C:\Users\aylmx\.keras\datasets\mnist.npz'
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"MNIST dataset not found at {npz_path}")

        with np.load(npz_path) as data:
            x_train = data['x_train']
            y_train = data['y_train']


        x_train = x_train.astype(np.float32) / 255.0
        x_train = np.expand_dims(x_train, axis=1)  # (N, 1, 28, 28)
        y_train = y_train.astype(np.int64)


        data = torch.from_numpy(x_train)
        targets = torch.from_numpy(y_train)

        num_classes = 5
        data_size = 60000  # MNIST 训练集大小

        print(f"[MNIST] Loaded {data_size} samples")

    elif dataset_name.lower() == 'cinic10':
        num_classes = 5
        max_train_size = 135000  # 可调参数
        base_path = r'C:\Users\aylmx\.keras\datasets\CINIC-10.tar\CINIC-10'


        trainset = ImageFolder(os.path.join(base_path, 'train'), transform=transform)
        validset = ImageFolder(os.path.join(base_path, 'valid'), transform=transform)

        combined = ConcatDataset([trainset, validset])

        print(f"[CINIC-10] 原始训练集大小: {len(combined)} 张")


        if max_train_size and max_train_size <= len(combined):
            indices = random.sample(range(len(combined)), max_train_size)
            combined = Subset(combined, indices)
            print(f"[CINIC-10] 使用子集大小: {max_train_size} 张")


        data = torch.stack([combined[i][0] for i in range(len(combined))])
        targets = torch.tensor([combined[i][1] for i in range(len(combined))], dtype=torch.long)

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    print(f"Using {dataset_name.upper()} dataset with {num_classes} classes")

    if targets.max().item() + 1 > num_classes:
        print(f"Filtering dataset to keep only the first {num_classes} classes (0 to {num_classes - 1})...")
        mask = targets < num_classes
        data = data[mask]
        targets = targets[mask]
        print(f"Dataset filtered. New total samples = {len(data)}")
    train_x, train_y, test_x, test_y = partition_data(data, targets, num_clients, homogenous, test_ratio)

    df_result = {
        'round': [],
        'client': [],
        'accuracy': [],
        'avg_mss': [],
        'collaborative_fairness': [],
    }
    accuracy_log = []

    clients = []

    for i in range(num_clients):
        torch.manual_seed(SEED + i)
        if dataset_name.lower() == 'mnist':
            model = CNNModelMNIST(num_classes=num_classes).to(device)
        else:
            model = CNNModel(num_classes=num_classes).to(device)
        clients.append(model)


    utility_matrix_final_round = np.zeros((num_clients, num_classes))
    round_acc = []
    for i in range(num_clients):
        acc = evaluate_model(clients[i], test_x[i], test_y[i])
        round_acc.append(acc)
    accuracy_log.append({
        "round": 0,
        **{f"client_{i}": round_acc[i] for i in range(num_clients)},
        "avg_acc": np.mean(round_acc),
        "std_acc": np.std(round_acc)
    })

    consecutive_degeneracy = 0
    best_avg_acc = 0


    for rnd in range(rounds):
        print(f"\n[Round {rnd + 1}]")

        neighbors_map = dynamic_topology(num_clients)

        new_models = []
        all_gammas = []
        all_accs = []

        for i in range(num_clients):
            local = clients[i]
            neighbor_idxs = neighbors_map[i]
            neighbors = [clients[j] for j in neighbor_idxs]

            mss = compute_mss(local, neighbors)
            gamma = np.mean(mss)

            if rnd % 2 == 0:
                aggregate_models(local, neighbors, mss,collaboration_tracker, i, neighbor_idxs)

            train_model(local, train_x[i], train_y[i], epochs=3)

            acc = evaluate_model(local, test_x[i], test_y[i])

            all_gammas.append(gamma)
            all_accs.append(acc)
            new_models.append(local)

            print(f"Client {i} aggregated from {neighbor_idxs} with acc={acc:.4f}, gamma={gamma:.4f}")

        if rnd == rounds - 1:
            print("\n--- Calculating Per-Class Contribution Matrix for Fed-CSA (Final Round) ---")
            for i in range(num_clients):
                local_model = clients[i]
                neighbor_idx = [j for j in range(num_clients) if j != i]
                neighbors = [clients[j] for j in neighbor_idx]

                if not neighbors: continue

                per_class_sims = compute_per_class_similarity(local_model, neighbors)


                utility_matrix_final_round[i] = np.mean(per_class_sims, axis=0)
                print(f"Contribution vector for Client {i + 1} calculated.")
        collaboration_tracker.next_round()


        accuracy_log.append({
            "round": rnd + 1,
            **{f"client_{i}": all_accs[i] for i in range(num_clients)},
            "avg_acc": np.mean(all_accs),
            "std_acc": np.std(all_accs)
        })

        fairness = compute_collaborative_fairness(all_gammas, all_accs)
        print(f"[Fairness @ Round {rnd + 1}]: {fairness:.4f}")


        for i in range(num_clients):
            df_result['round'].append(rnd + 1)
            df_result['client'].append(i)
            df_result['accuracy'].append(all_accs[i])
            df_result['avg_mss'].append(all_gammas[i])
            df_result['collaborative_fairness'].append(fairness)

        avg_gamma = np.mean(all_gammas)
        avg_acc = np.mean(all_accs)

        if avg_gamma > 0.98:
            consecutive_degeneracy += 1
            print(f"[Warning] High similarity detected (avg_gamma={avg_gamma:.4f})")

            if consecutive_degeneracy >= 3:
                print("[Early Stop] Models are converging to identical state")
                print("\n--- Calculating Per-Class Contribution Matrix for Fed-CSA (Final Round) ---")
                for i in range(num_clients):
                    local_model = clients[i]

                    neighbor_idx = [j for j in range(num_clients) if j != i]
                    neighbors = [clients[j] for j in neighbor_idx]

                    if not neighbors: continue

                    per_class_sims = compute_per_class_similarity(local_model, neighbors)

                    utility_matrix_final_round[i] = np.mean(per_class_sims, axis=0)
                    print(f"Contribution vector for Client {i + 1} calculated.")
                break
        else:
            consecutive_degeneracy = 0

        if avg_acc > best_avg_acc:
            best_avg_acc = avg_acc

        clients = new_models


    output_path = "006/cifar10/fed_csa_heatmap_data.csv"
    pd.DataFrame(utility_matrix_final_round).to_csv(output_path, header=False, index=False)
    print(f"\nFed-CSA heatmap data saved to {output_path}")

    df = pd.DataFrame(df_result)
    filename = f"006/cifar10/dfl_{dataset_name}_clients={num_clients}_rounds={rounds}_testsplit={test_ratio}_homog={homogenous}.csv"
    df.to_csv(filename, index=False)
    plot_metrics(df)
    print("训练完成，结果与图像已保存。")
    print(f"\n结果保存为 {filename}")
    print(f"最佳平均准确率: {best_avg_acc:.4f}")

    acc_df = pd.DataFrame(accuracy_log)
    acc_df.to_csv("006/cifar10/accuracy_log.csv", index=False)
    plot_accuracy_from_csv()
    print("acc相关图像已保存。")

    final_accs = [evaluate_model(clients[i], test_x[i], test_y[i]) for i in range(num_clients)]
    print(f"最终准确率: {final_accs}")
    print(f"平均准确率: {np.mean(final_accs):.4f}")
    print(f"标准差: {np.std(final_accs):.4f}")


    final_weights = collaboration_tracker.get_final_weight_matrix()
    avg_weights = collaboration_tracker.get_average_weight_matrix()

    collaboration_tracker.save_weight_history("006/cifar10/weight_history.json")


    plot_collaboration_graph(final_weights,
                             f"Final Collaboration Graph (Round {rounds})",
                             "006/cifar10/final_collaboration_graph.png")

    plot_collaboration_graph(avg_weights,
                             "Average Collaboration Graph",
                             "006/cifar10/avg_collaboration_graph.png")

    print("\n=== Final Collaboration Analysis ===")
    final_analysis = analyze_collaboration_patterns(final_weights)
    print(f"平均自身权重: {final_analysis['avg_self_weight']:.3f}")
    print(f"平均邻居权重: {final_analysis['avg_neighbor_weight']:.3f}")
    print(f"平均协作强度: {final_analysis['avg_collaboration_intensity']:.3f}")
    print(f"连接密度: {final_analysis['connection_density']:.3f}")
    print(f"权重均匀性: {final_analysis['avg_uniformity']:.3f}")

    print(f"\n最终权重矩阵:")
    print(final_weights)


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("Usage: python script.py <num_clients> <num_rounds> <test_ratio> <homogenous> [dataset]")
        print("dataset: cifar10 (default) or cifar100")
        print("Using default parameters...")
        num_clients = 5
        num_rounds = 10
        test_ratio = 0.2
        homogenous = True
        dataset_name = 'cifar10'
    else:
        num_clients = int(sys.argv[1])
        num_rounds = int(sys.argv[2])
        test_ratio = float(sys.argv[3])
        homogenous = bool(int(sys.argv[4]))
        dataset_name = sys.argv[5] if len(sys.argv) > 5 else 'cifar10'

    run_dfl(num_clients=num_clients, rounds=num_rounds, test_ratio=test_ratio,
            homogenous=homogenous, dataset_name=dataset_name)

