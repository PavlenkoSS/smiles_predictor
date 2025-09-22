# launch_grpo_train.py
import comet_ml  # must be imported before HF/TRL if you use Comet
import os
import argparse
import numpy as np

from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")  # silence RDKit

import torch
from torch.utils.data import DataLoader, random_split

# --- your code ---
import emb_dataset as ds
from emb_dataset import PairedLMDBSMILESDataset, collate_graph_smiles_batch

# --- model + reward adapter we discussed ---
from llm_grpo_pl import SmilesPredictorLLM       # <- put the GRPO model here
from grpo_reward_fn import make_grpo_reward           # <- the adapter I gave you

# Logging (optional)
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint

from reward_smiles import (
    reward_valid_smiles, reward_atomcount_match,
    reward_mcs_bond_overlap, reward_cross_entropy, combine_rewards
)


# ----------------------- CLI -----------------------
parser = argparse.ArgumentParser(description="GRPO SMILES training")
parser.add_argument('--train_test_setup', type=str, default='train', choices=('train', 'test'))
parser.add_argument('--epochs', type=int, default=1)
parser.add_argument('--batch_size', type=int, default=1)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--llm_id', type=str, default='Qwen/Qwen1.5-0.5B')
parser.add_argument('--d_llm', type=int, default=1024)
parser.add_argument('--finetune_last_n', type=int, default=8)
parser.add_argument('--group_size', type=int, default=6)
parser.add_argument('--kl_beta', type=float, default=0.05)
parser.add_argument('--max_new_tokens', type=int, default=64)
parser.add_argument('--temperature', type=float, default=1.0)
parser.add_argument('--top_k', type=int, default=0)
parser.add_argument('--top_p', type=float, default=1.0)
parser.add_argument('--pairs_cap', type=int, default=128, help='max pair indices per molecule')
parser.add_argument('--use_wandb', action='store_true', default=False)
parser.add_argument('--project', type=str, default='xyz2smiles')
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------- paths -------------------
if args.train_test_setup == 'train':
    LMDB_DIR    = "../data/molecule_embeddings.lmdb"
    SMILES_PATH = "../data/geom_train.pt"
else:
    LMDB_DIR    = "../data/molecule_embeddings_test.lmdb"
    SMILES_PATH = "../data/geom_test.pt"

# ------------------- Comet (optional) -------------------
os.environ["COMET_LOG_ASSETS"] = "True"
os.environ.setdefault("COMET_API_KEY", "FQrLYpG4DOufjA1gazGtJnsdP")
os.environ.setdefault("COMET_PROJECT_NAME", "xyz2smiles")
os.environ.setdefault("COMET_WORKSPACE", "stepan-pavlenko")

# set COMET_API_KEY and COMET_WORKSPACE in your shell (or set defaults here)
try:
    comet_ml.login()
except Exception:
    pass

# ------------------- Data -------------------
seed_everything(args.seed)

full_ds = PairedLMDBSMILESDataset(LMDB_DIR, SMILES_PATH)

train_size = int(0.9 * len(full_ds))
val_size   = len(full_ds) - train_size
train_ds, val_ds = random_split(
    full_ds, [train_size, val_size],
    generator=torch.Generator().manual_seed(args.seed)
)

def dl(ds_, shuffle, bs):
    return DataLoader(
        ds_, batch_size=bs, shuffle=shuffle,
        collate_fn=collate_graph_smiles_batch, num_workers=4, pin_memory=True
    )

loader_train = dl(train_ds, True,  args.batch_size)
loader_val   = dl(val_ds,   False, max(1, args.batch_size // 2))

# Probe dims
probe = full_ds[0]
D_ATOM = probe["atom_embeddings"].shape[1]
D_EDGE = probe["pair_embeddings"].shape[2]

# ------------------- helper: build pair_indices -------------------
def build_pair_indices(atom_mask: torch.Tensor, pairs_cap: int = 256) -> torch.Tensor:
    """
    atom_mask: [B, N] (bool), true where atom exists
    Returns pair_indices: [K, 3] with rows (mol_idx, i, j)
    We sample up to pairs_cap per molecule from upper triangle (i<j).
    """
    B, N = atom_mask.shape
    indices = []
    for b in range(B):
        valid = torch.nonzero(atom_mask[b], as_tuple=False).squeeze(1).tolist()
        pairs = []
        for i in range(len(valid)):
            for j in range(i+1, len(valid)):
                pairs.append( (b, valid[i], valid[j]) )
        if len(pairs) > pairs_cap:
            # random sample for large graphs
            sel = torch.randperm(len(pairs))[:pairs_cap].tolist()
            pairs = [pairs[k] for k in sel]
        indices.extend(pairs)
    if not indices:
        return torch.zeros((0,3), dtype=torch.long)
    return torch.tensor(indices, dtype=torch.long)

# ------------------- model -------------------
model = SmilesPredictorLLM(
    llm_id=args.llm_id,
    d_atom=D_ATOM, d_edge=D_EDGE, d_llm=args.d_llm,
    lr=2e-5,
    concat_order="graph_first",
    finetune_llm=args.finetune_last_n,
    group_size=args.group_size,
    kl_beta=args.kl_beta,
    max_new_tokens=args.max_new_tokens,
    temperature=args.temperature,
    top_k=args.top_k,
    top_p=args.top_p,
).to(DEVICE)

# ------------------- reward wiring -------------------
# choose what you want to optimize (you can change on the fly later)
reward_weights = {
    "valid": 0.2,   # RDKit-valid SMILES
    "atom":  0.3,   # atom count multiset overlap
    "mcs":   0.5,   # MCS bond overlap vs target
    "ce":    0.0,   # LM cross-entropy reward on target
}
model.reward_fn = make_grpo_reward(model, reward_weights)

# ------------------- logging -------------------
tb_logger = TensorBoardLogger(save_dir="logs", name="grpo_qwen")
callbacks = [
    ModelCheckpoint(
        dirpath="ckpts",
        filename="best-{val/reward_mean:.4f}",
        monitor="val/reward_mean",
        mode="max",
        save_top_k=1,
        save_last=True,
        save_weights_only=True,
    )
]
loggers = [tb_logger]

if args.use_wandb:
    try:
        wandb_logger = WandbLogger(project=args.project, name="grpo-qwen")
        loggers.append(wandb_logger)
    except Exception:
        pass

trainer = Trainer(
    accelerator="gpu" if DEVICE == "cuda" else "cpu",
    devices=1,
    precision=16 if DEVICE == "cuda" else 32,
    max_epochs=args.epochs,
    gradient_clip_val=1.0,
    log_every_n_steps=10,
    callbacks=callbacks,
    logger=loggers,
)

# ------------------- training loop -------------------
# We just need to inject `pair_indices` and rename `prompt`→`prompts`
# without touching your dataset. We can do it via a simple wrapper
# around the trainer by overriding the dataloader iteration.

class BatchPrep(torch.utils.data.IterableDataset):
    """Wrap a DataLoader to augment each batch for the model."""
    def __init__(self, dataloader, pairs_cap: int):
        self.dataloader = dataloader
        self.pairs_cap = pairs_cap
    def __iter__(self):
        for batch in self.dataloader:
            # build pair indices
            pair_idx = build_pair_indices(batch["atom_mask"], pairs_cap=self.pairs_cap)
            batch["pair_indices"] = pair_idx
            # rename prompt to prompts (list[str])
            batch["prompts"] = batch.pop("prompt")
            yield batch
    def __len__(self):
        return len(self.dataloader)

train_iter = BatchPrep(loader_train, pairs_cap=args.pairs_cap)
val_iter   = BatchPrep(loader_val,   pairs_cap=args.pairs_cap)

trainer.fit(model, train_dataloaders=train_iter, val_dataloaders=val_iter)
