import os
import sys
from collections import deque

import networkx as nx
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from tabulate import tabulate
from torchvision.transforms import Compose, Normalize, ToTensor
from transformers import AutoModel


def validate_required_files(model_path, files_txt="files.txt"):
    if not os.path.isdir(model_path):
        raise NotADirectoryError("Model path does not exist: " + model_path)

    required_files = []
    with open(files_txt, "r") as f:
        for line in f:
            name = line.strip()
            if not name:
                continue
            if name.startswith("#"):
                continue
            required_files.append(name)

    missing = []
    for fname in required_files:
        full_path = os.path.join(model_path, fname)
        if not os.path.exists(full_path):
            missing.append(fname)

    if missing:
        msg = "Missing required files in " + model_path + ":\n"
        for m in missing:
            msg += "  - " + m + "\n"
        raise FileNotFoundError(msg)


# helpfer function to download huggingface repo and use model
def download(repo_id, path, HF_TOKEN=None):
    os.makedirs(path, exist_ok=True)
    files_path = os.path.join(path, "files.txt")
    if not os.path.exists(files_path):
        hf_hub_download(
            repo_id,
            "files.txt",
            token=HF_TOKEN,
            local_dir=path,
            local_dir_use_symlinks=False,
        )
    with open(os.path.join(path, "files.txt"), "r") as f:
        files = f.read().split("\n")
    for file in [f for f in files if f] + [
        "config.json",
        "wrapper.py",
        "model.safetensors",
    ]:
        full_path = os.path.join(path, file)
        if not os.path.exists(full_path):
            hf_hub_download(
                repo_id,
                file,
                token=HF_TOKEN,
                local_dir=path,
                local_dir_use_symlinks=False,
            )


def load_model_from_local_path(path):
    cwd = os.getcwd()
    os.chdir(path)
    validate_required_files(path)
    sys.path.insert(0, path)
    model = AutoModel.from_pretrained(
        path, local_files_only=True, trust_remote_code=True
    )
    os.chdir(cwd)
    sys.path.pop(0)
    return model


# helpfer function to download huggingface repo and use model
def load_model_by_repo_id(repo_id, save_path, HF_TOKEN=None, force_download=False):
    if force_download:
        if os.path.exists(save_path):
            shutil.rmtree(save_path)
    download(repo_id, save_path, HF_TOKEN)
    return load_model_from_local_path(save_path)


class Vit_Kprpe_Base:
    def __init__(
        self,
        model_path="cvlface_adaface_vit_base_kprpe_webface12m",
        aligner_path="cvlface_DFA_mobilenet",
        device="cpu",
    ):
        # if not os.path.exists(model_path):
        #     msg = f"{model_path} does not exist!"
        #     raise FileNotFoundError(msg)

        # if not os.path.exists(aligner_path):
        #     msg = f"{aligner_path} does not exist!"
        #     raise FileNotFoundError(msg)

        if os.path.exists(model_path):
            self.model = load_model_from_local_path(os.path.abspath(model_path))
        else:
            repo_id = "minchul/cvlface_adaface_vit_base_kprpe_webface12m"
            self.model = load_model_by_repo_id(repo_id, os.path.abspath(model_path))

        if os.path.exists(aligner_path):
            self.aligner = load_model_from_local_path(os.path.abspath(aligner_path))
        else:
            repo_id = "minchul/cvlface_DFA_mobilenet"
            self.aligner = load_model_by_repo_id(repo_id, os.path.abspath(aligner_path))
        self.device = device

    @staticmethod
    def get_cosine_similarity(emb1, emb2):
        """
        Compute cosine similarity between two embedding sets.

        Args:
            emb1: numpy array of shape (n, d)
            emb2: numpy array of shape (m, d)

        Returns:
            cosine similarity matrix of shape (n, m)
        """
        # Convert to numpy if needed
        emb1 = np.asarray(emb1)
        emb2 = np.asarray(emb2)

        # L2 normalize
        emb1_norm = emb1 / np.linalg.norm(emb1, axis=1, keepdims=True)
        emb2_norm = emb2 / np.linalg.norm(emb2, axis=1, keepdims=True)

        # Cosine similarity = dot product of normalized vectors
        return np.dot(emb1_norm, emb2_norm.T)

    @staticmethod
    def print_cosine_matrix(
        mat,
        row_labels=None,
        col_labels=None,
        precision=3,
        save_csv=False,
        csv_path="cosine_matrix.csv",
    ):
        mat = np.asarray(mat)
        fmt = "{:." + str(precision) + "f}"

        table = [
            [row_labels[i] if row_labels else i] + [fmt.format(x) for x in mat[i]]
            for i in range(mat.shape[0])
        ]

        headers = [""] + (col_labels if col_labels else list(range(mat.shape[1])))

        if save_csv:
            df = pd.DataFrame(mat, index=row_labels, columns=col_labels)
            df.to_csv(csv_path, index=True, header=True)

        print(tabulate(table, headers=headers, tablefmt="github"))

    @staticmethod
    def reject_distant_inter_person_embeddings_cosine(
        embeddings, cosine_similarity_thresh
    ):
        """Remove embeddings whose inter-person cosine similarity is < similarity_thresh."""
        # Convert embeddings to a numpy array
        emb_array = np.array([np.squeeze(emb) for emb in embeddings])

        # Normalize embeddings to unit vectors for cosine similarity
        normalized_emb_array = emb_array / np.linalg.norm(
            emb_array, axis=1, keepdims=True
        )

        # Compute pairwise cosine similarity
        inter_sims = np.dot(
            normalized_emb_array, normalized_emb_array.T
        )  # Cosine similarity matrix

        sim_matrix = inter_sims
        n = len(sim_matrix)
        nodes = [chr(65 + i) for i in range(n)]
        node_dict = {nodes[i]: i for i in range(n)}

        # === Step 1: Build full similarity graph ===
        G_full = nx.Graph()
        G_full.add_nodes_from(nodes)

        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                w = sim_matrix[i][j]
                G_full.add_edge(nodes[i], nodes[j], weight=w)

        # === Step 2: Find central node ===
        strong_counts = dict.fromkeys(nodes, 0)
        for u, v, d in G_full.edges(data=True):
            if d["weight"] > cosine_similarity_thresh:
                strong_counts[u] += 1
                strong_counts[v] += 1

        max_val = max(strong_counts.values())
        max_keys = [k for k, v in strong_counts.items() if v == max_val]

        def avg_above_thresh(k):
            vals = [
                v
                for v in sim_matrix[node_dict[k]].tolist()
                if v > cosine_similarity_thresh
            ]
            return sum(vals) / len(vals) if vals else 0

        central_node = (
            max_keys[0] if len(max_keys) == 1 else max(max_keys, key=avg_above_thresh)
        )

        # === Step 3: Controlled directional expansion ===
        G_custom = nx.DiGraph()
        visited = set()
        traversal_order = []

        queue = deque([central_node])
        visited.add(central_node)

        while queue:
            current = queue.popleft()
            traversal_order.append(current)

            # Get all unvisited neighbors with weight > threshold
            neighbors = []
            for neighbor in G_full.neighbors(current):
                if neighbor not in visited:
                    w = G_full[current][neighbor]["weight"]
                    if w > cosine_similarity_thresh:
                        neighbors.append((neighbor, w))

            # Sort neighbors by weight (optional)
            neighbors.sort(key=lambda x: -x[1])

            for neighbor, weight in neighbors:
                G_custom.add_edge(current, neighbor, weight=weight)
                visited.add(neighbor)
                queue.append(neighbor)

        traverse_indices = [node_dict[traverse] for traverse in traversal_order]
        filtered_embeddings = [embeddings[index] for index in traverse_indices]
        inter_non_outliers = [
            True if i in traverse_indices else False for i in range(n)
        ]

        return filtered_embeddings, inter_non_outliers

    def get_model_embeddings(self, img_np_array):
        """
        Process a batch of images and return embeddings.

        Args:
            img_paths (list): List of image file paths.

        Returns:
            np.ndarray: Array of embeddings (batch_size, embedding_dim).
        """
        # Set model to evaluation mode to ensure consistency in BatchNorm behavior
        self.model.eval()
        self.aligner.eval()

        trans = Compose(
            [ToTensor(), Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])]
        )

        # Load and transform images
        images = [trans(img_np) for img_np in img_np_array]

        # Stack images into a single tensor and move to the same device as the model
        input_tensor = torch.stack(images).to(self.device)

        # Move the model to the same device (ensure consistency)
        self.model.to(self.device)
        self.aligner.to(self.device)

        # Ensure deterministic behavior
        # For cpu doesn't matter
        # torch.backends.cudnn.deterministic = True
        # torch.backends.cudnn.benchmark = False

        aligned_x, orig_ldmks, aligned_ldmks, score, thetas, bbox = self.aligner(
            input_tensor
        )
        keypoints = orig_ldmks.to(self.device)  # torch.randn(1, 5, 2)

        # Forward pass
        with torch.no_grad():  # Disable gradient computation for efficiency
            out = self.model(input_tensor, keypoints)
            # out = model(input_tensor)

        # Move output to CPU before converting to NumPy
        return out.detach().cpu().numpy()
