# emb_dataset.py
import os, io
import json
import pickle
from collections import Counter
from typing import List, Dict, Any

import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from rdkit import Chem

def torch_load_with_tqdm(path, *, map_location="cpu", **kwargs):
    file_size = os.path.getsize(path)
    desc = f"Loading {os.path.basename(path)}"

    class _TqdmReader(io.BufferedReader):
        def __init__(self, raw, total):
            super().__init__(raw)
            self.bar = tqdm(total=total, unit="B", unit_scale=True,
                            unit_divisor=1024, desc=desc, leave=False)
        def read(self, size=-1):
            chunk = super().read(size)
            if chunk:
                self.bar.update(len(chunk))
            return chunk
        def close(self):
            try:
                self.bar.close()
            finally:
                return super().close()

    with open(path, "rb") as f, _TqdmReader(f, file_size) as rf:
        return torch.load(rf, map_location=map_location, **kwargs)


class PairedLMDBJsonlDataset(Dataset):
    def __init__(self, lmdb_dir, jsonl_path):
        # Открываем LMDB один раз
        if not os.path.exists(lmdb_dir):
            raise FileNotFoundError(f"LMDB directory not found: {lmdb_dir}")
        self.lmdb_env = lmdb.open(
            lmdb_dir,
            readonly=True,
            lock=False,
            readahead=False,
            max_readers=1
        )
        print('Loading embeddings...')
        with self.lmdb_env.begin() as txn:
            # self.lmdb_keys = list(txn.cursor().iternext(keys=True, values=False))
            cursor = txn.cursor()
            self.lmdb_keys = sorted(
                cursor.iternext(keys=True, values=False),
                key=lambda k: int(k.decode())
            )
        # print(self.lmdb_keys[0:12])

        # Читаем .jsonl в список один раз (быстро)
        print('Loading json prompts...')
        with open(jsonl_path, "r", encoding="utf-8") as f:
            self.prompts = [json.loads(line) for line in f]

        if len(self.prompts) != len(self.lmdb_keys):
            raise ValueError(f"❌ Несовпадение длины LMDB {len(self.lmdb_keys)} и JSONL {len(self.prompts)}.")

    def __len__(self):
        return len(self.lmdb_keys)
    
    def __getitem__(self, idx):
        key = self.lmdb_keys[idx]

        # Загружаем эмбеддинги
        with self.lmdb_env.begin(write=False) as txn:
            buf = txn.get(key)
            embedding = pickle.loads(buf)

        # Загружаем prompt и метки
        raw = self.prompts[idx]
        input_text = raw["input"]        # string
        output_text = raw["output"]      # string

        # Парсим пары из input (до строки 'Atoms:')
        lines = input_text.strip().splitlines()
        atom_start_idx = [i for i, line in enumerate(lines) if line.startswith("Atoms:")]
        if not atom_start_idx:
            raise RuntimeError(f"Не найдена строка 'Atoms:' в input на idx={idx}")
        bond_lines = lines[1:atom_start_idx[0]-1]  # пропускаем заголовок
        

        try:
            pairs = [tuple(map(int, line.strip().split())) for line in bond_lines]
            labels = list(map(int, output_text.strip().split()))
            if len(pairs) != len(labels):
                raise ValueError(f"🔴 Несовпадение пар и меток на idx={idx}: {len(pairs)} vs {len(labels)}")
            labeled_pairs = [(i, j, l) for (i, j), l in zip(pairs, labels)]
        except Exception as e:
            raise RuntimeError(f"Ошибка при парсинге input/output на idx={idx}: {e}")

        return {
            "atom_embeddings": embedding["atom_embeddings"],     # numpy [N, D_atom]
            "pair_embeddings": embedding["pair_embeddings"],     # numpy [N, N, D_edge]
            "labels": labeled_pairs,                             # список (i, j, label)
            "prompt": input_text                                 # str (простой текст)
        }


def collate_graph_batch(batch: List[dict]):
    batch_size = len(batch)
    D_atom = batch[0]["atom_embeddings"].shape[1]
    D_edge = batch[0]["pair_embeddings"].shape[2]

    N_max = max([item["atom_embeddings"].shape[0] for item in batch])

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    atom_tensor = torch.zeros((batch_size, N_max, D_atom), dtype=torch.float32).to(device)
    pair_tensor = torch.zeros((batch_size, N_max, N_max, D_edge), dtype=torch.float32).to(device)

    labels = []
    pair_indices = []
    prompts = []

    for b, item in enumerate(batch):
        N = item["atom_embeddings"].shape[0]
        
        atom_tensor[b, :N] = item["atom_embeddings"]
        pair_tensor[b, :N, :N] = item["pair_embeddings"]

        for i, j, lbl in item["labels"]:
            pair_indices.append((b, i, j))
            labels.append(lbl)

        prompts.append(item["prompt"])  # уже str
        
    ret_dict = {
        "atom_embeddings": atom_tensor,
        "pair_embeddings": pair_tensor,
        "pair_indices": torch.tensor(pair_indices, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "prompts": prompts
    }
    # for key, item in ret_dict.items():
    #     if torch.is_tensor(item):
    #         print(key, item.shape)
    #     else:
    #         print(key, len(item))
    return ret_dict

class PairedLMDBSMILESDataset(Dataset):
    """
    Читает:
      - LMDB с эмбеддингами (ключи — "0","1",...)
      - .pt с метаданными, где mol["name"] — нужный SMILES (как в твоём коде)
    Возвращает по образцу TRL: сырые эмбеддинги + готовый prompt и целевой смайлс.
    """
    def __init__(self, lmdb_dir: str, smiles_path: str):
        if not os.path.exists(lmdb_dir):
            raise FileNotFoundError(f"LMDB directory not found: {lmdb_dir}")
        self.env = lmdb.open(lmdb_dir, readonly=True, lock=False, readahead=False, max_readers=1)

        with self.env.begin() as txn:
            cur = txn.cursor()
            self.keys = sorted(cur.iternext(keys=True, values=False), key=lambda k: int(k.decode()))

        # BUGFIX: было torch.loadsmiles_dir(...)
        free, total = torch.cuda.mem_get_info()  # bytes
        print(f"BEFORE free={free/1024**2:.0f} MiB  total={total/1024**2:.0f} MiB")

        mol_data = torch.load(smiles_path, map_location="cuda")

        free, total = torch.cuda.mem_get_info()  # bytes
        print(f"AFTER free={free/1024**2:.0f} MiB  total={total/1024**2:.0f} MiB")

        self.smiles = [m["name"] for m in mol_data]

        if len(self.smiles) != len(self.keys):
            raise ValueError(f"LMDB {len(self.keys)} != SMILES {len(self.smiles)}")

    def __len__(self): return len(self.keys)

    @staticmethod
    def _atom_multiset_from_smiles(smi: str) -> Dict[str,int]:
        mol = Chem.MolFromSmiles(smi)
        if mol is None: return {}
        cnt = Counter([a.GetSymbol() for a in mol.GetAtoms()])
        return dict(sorted(cnt.items()))

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        key = self.keys[idx]
        with self.env.begin(write=False) as txn:
            buf = txn.get(key)
            emb = pickle.loads(buf)

        # ожидаем поля из твоего LMDB: "atom_embeddings": [N, D_atom], "pair_embeddings": [N, N, D_edge]
        atom = torch.from_numpy(np.asarray(emb["atom_embeddings"])).float()  # [N, D_atom]
        pair = torch.from_numpy(np.asarray(emb["pair_embeddings"])).float()  # [N, N, D_edge]
        smi  = self.smiles[idx]

        atom_ms = self._atom_multiset_from_smiles(smi)  # для подсказки и проверки
        # Текстовый prompt — передаём только счётчик атомов (чтобы не отдавать всю структуру)
        prompt = "Predict canonical SMILES.\n"
        if atom_ms:
            atom_part = ", ".join([f"{k}:{v}" for k, v in atom_ms.items()])
            prompt += f"Atom counts: {atom_part}.\nReturn only the SMILES string."

        return {
            "atom_embeddings": atom,           # [N, D_atom]
            "pair_embeddings": pair,           # [N, N, D_edge]
            "prompt": prompt,                  # str
            "target_smiles": smi,              # str
            "atom_multiset": atom_ms,          # dict[str,int]
        }


def collate_graph_smiles_batch(batch: List[Dict[str,Any]]):
    """
    Правильный collate:
      - паддим до N_max
      - НИЧЕГО не переносим на CUDA (это сделает Trainer)
      - строки и dict'ы оставляем списками той же длины
    """
    B = len(batch)
    N_max = max(x["atom_embeddings"].shape[0] for x in batch)
    D_atom = batch[0]["atom_embeddings"].shape[1]
    D_edge = batch[0]["pair_embeddings"].shape[2]

    atom = torch.zeros((B, N_max, D_atom), dtype=torch.float32)
    pair = torch.zeros((B, N_max, N_max, D_edge), dtype=torch.float32)
    mask = torch.zeros((B, N_max), dtype=torch.bool)  # true где реальный атом

    prompts, targets, multisets = [], [], []

    for b, item in enumerate(batch):
        N = item["atom_embeddings"].shape[0]
        atom[b, :N] = item["atom_embeddings"]
        pair[b, :N, :N] = item["pair_embeddings"]
        mask[b, :N] = True
        prompts.append(item["prompt"])
        targets.append(item["target_smiles"])
        multisets.append(item["atom_multiset"])

    return {
        "atom_embeddings": atom,           # [B,N_max,D_atom]
        "pair_embeddings": pair,           # [B,N_max,N_max,D_edge]
        "atom_mask": mask,                 # [B,N_max]
        "prompt": prompts,                 # List[str]
        "target_smiles": targets,          # List[str]
        "atom_multiset": multisets,        # List[dict]
    }
