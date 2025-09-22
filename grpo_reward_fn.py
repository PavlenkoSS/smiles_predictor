# adapters_reward.py
from typing import Dict, Any, List
import torch
from collections import Counter

# import your rewards exactly as written
from reward_smiles import (
    reward_valid_smiles,
    reward_atomcount_match,
    reward_mcs_bond_overlap,
    reward_cross_entropy,
    combine_rewards,
)

def make_grpo_reward(
    model,                                  # SmilesPredictorLLM instance (for .llm/.tok/.device)
    weights: Dict[str, float] = None,       # e.g. {"valid":0.2, "atom":0.3, "mcs":0.5, "ce":0.0}
) -> callable:
    """
    Returns a function: reward_fn(smiles_list, batch_item) -> torch.FloatTensor[g]

    batch_item is the per-molecule slice the trainer passes in:
      - batch_item["prompts"]        : str or list[str] (we’ll replicate to group size)
      - batch_item["target_smiles"]  : str (optional; needed for MCS/CE)
      - batch_item["atom_multiset"]  : Dict[str,int] or List[Dict[str,int]] (optional; for atom-count)
      - batch_item["atom_symbols"]   : List[str] (optional alternative to atom_multiset)

    Notes:
      * We auto-replicate single references to the group size g.
      * We pass (model.llm, model.tok) when CE is used.
    """
    if weights is None:
        weights = {"valid": 1.0}  # default: only validity

    # sanitize keys & default zeros
    w_valid = float(weights.get("valid", 0.0))
    w_atom  = float(weights.get("atom",  0.0))
    w_mcs   = float(weights.get("mcs",   0.0))
    w_ce    = float(weights.get("ce",    0.0))

    def _tile_ref(ref, g):
        # replicate a single dict/str to [g] if needed
        if isinstance(ref, list):
            return ref if len(ref) == g else [ref[0]] * g
        if ref is None:
            return [None] * g
        return [ref] * g

    def reward_fn(smiles_list: List[str], batch_item: Dict[str, Any]) -> torch.FloatTensor:
        g = len(smiles_list)

        # --- gather references from batch_item and tile to group size ---
        target = batch_item.get("target_smiles", None)
        target_list = _tile_ref(target, g)

        prompts = batch_item.get("prompts", "")
        # 'prompts' can be a single string or a list[str]; we only need the textual prompt for CE
        if isinstance(prompts, list) and prompts:
            prompt_text = prompts[0]
        elif isinstance(prompts, str):
            prompt_text = prompts
        else:
            prompt_text = ""
        prompts_list = [prompt_text] * g

        atom_multiset = batch_item.get("atom_multiset", None)
        atom_symbols  = batch_item.get("atom_symbols", None)

        # If only atom_symbols are provided, convert to a dict once.
        if atom_multiset is None and atom_symbols is not None:
            if isinstance(atom_symbols, list):  # list of symbols for the molecule
                atom_multiset = Counter(atom_symbols)
        atom_multiset_list = _tile_ref(atom_multiset, g)

        # --- compute individual reward components (only if weighted) ---
        parts = []
        part_weights = []

        if w_valid > 0.0:
            parts.append(reward_valid_smiles(smiles_list))
            part_weights.append(w_valid)

        if w_atom > 0.0:
            # reward_atomcount_match expects 'atom_multiset' iterable aligned with completions
            parts.append(
                reward_atomcount_match(smiles_list, atom_multiset=atom_multiset_list)
            )
            part_weights.append(w_atom)

        if w_mcs > 0.0:
            # needs a single target SMILES per completion — we pass the same one for the group
            # if target is missing, the function returns zeros
            parts.append(
                reward_mcs_bond_overlap(smiles_list, target_smiles=target_list[0])
            )
            part_weights.append(w_mcs)

        if w_ce > 0.0:
            # cross-entropy-based reward; uses model + tokenizer and prompt + target
            parts.append(
                reward_cross_entropy(
                    smiles_list,
                    prompts=prompts_list,
                    target_smiles=target_list,
                    model=model.llm,
                    tokenizer=model.tok,
                )
            )
            part_weights.append(w_ce)

        if not parts:
            # no components selected -> zeros
            totals = [0.0] * g
        else:
            totals = combine_rewards(part_weights, *parts)

        return torch.tensor(totals, dtype=torch.float32, device=model.device)

    return reward_fn
