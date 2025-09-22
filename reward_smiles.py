# reward_smiles.py
from typing import List, Optional, Dict, Any
from collections import Counter
from rdkit import Chem
from rdkit.Chem import rdFMCS
import numpy as np
import torch

def _as_text(c: Any) -> str:
    if isinstance(c, str):
        return c.strip()
    if isinstance(c, dict) and "content" in c:
        return (c["content"] or "").strip()
    if isinstance(c, list) and c:
        # take last item with content
        for x in reversed(c):
            if isinstance(x, dict) and "content" in x:
                return (x["content"] or "").strip()
            if isinstance(x, str):
                return x.strip()
    return str(c).strip()

def _mol(s: str):
    try:
        return Chem.MolFromSmiles((s or ""))
    except Exception:
        return None


# ---- 1) валидность SMILES ----
def reward_valid_smiles(completions: str | List[Any], **kwargs) -> List[float]:
    """
    completions == predicted smiles [num_preds]
    """
    outs = []
    if isinstance(completions, str):
        ok = _mol(completions) is not None
        outs.append(1.0 if ok else 0.0)
    else:
        for comp in completions:
            ok = _mol(comp) is not None
            outs.append(1.0 if ok else 0.0)
    return outs

# ---- 2) совпадение мультисета атомов ----
def reward_atomcount_match(completions: List[Any],
                           atom_multiset: Optional[Dict[str,int]] = None,
                           atom_symbols: Optional[List[str]] = None,
                           **kwargs):
    # accept either dict counts or list of symbols
    # if atom_symbols is not None:
    #     ref = Counter(atom_symbols or [])
    # else:
    #     ref = Counter(atom_multiset or {})
    scores = []
    for comp, ref in zip(completions, atom_multiset):
        mol = _mol(_as_text(comp))
        if mol is None or not ref:
            scores.append(0.0); continue
        pred = Counter(a.GetSymbol() for a in mol.GetAtoms())
        keys = set(ref) | set(pred)
        den = sum(max(ref.get(k,0), pred.get(k,0)) for k in keys)
        if den == 0: 
            scores.append(0)
        else:
            num = sum(min(ref.get(k,0), pred.get(k,0)) for k in keys)
            scores.append(float(num/den))
    return scores

# ---- 3) MCS-перекрытие связей ----
def reward_mcs_bond_overlap(completions: List[Any], target_smiles: Optional[str] = None, **kwargs):
    mg = _mol(target_smiles or "")
    if mg is None:
        return [0.0 for _ in completions]
    nb_gold = max(1, mg.GetNumBonds())
    scores = []
    for comp in completions:
        mp = _mol(_as_text(comp))
        if mp is None:
            scores.append(0.0); continue
        try:
            mcs = rdFMCS.FindMCS([mp, mg], matchValences=True,
                                 ringMatchesRingOnly=True, completeRingsOnly=False,
                                 timeout=5)
            patt = Chem.MolFromSmarts(mcs.smartsString) if mcs and mcs.smartsString else None
            nb_mcs = patt.GetNumBonds() if patt is not None else 0
            scores.append(float(nb_mcs/nb_gold))
        except Exception:
            scores.append(0.0)
    return scores

# ---- 4) CE (teacher-forced NLL of target | prompt) ----
@torch.no_grad()
def reward_cross_entropy(completions: List[Any],
                         prompts: Optional[List[str]] = None,
                         target_smiles: Optional[List[str]] = None,
                         model=None, tokenizer=None, **kwargs):
    if model is None or tokenizer is None or not prompts or not target_smiles:
        return [0.0 for _ in completions]
    # Use batch-average scalar (cheap & stable)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Concatenate prompt + target; mask prompt tokens in labels
    enc_p = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt")
    enc_t = tokenizer(target_smiles, add_special_tokens=False, padding=True, return_tensors="pt")
    # align batch sizes if TRL passed same prompt/target for group
    b = min(enc_p["input_ids"].size(0), enc_t["input_ids"].size(0))
    for k in ("input_ids","attention_mask"):
        enc_p[k] = enc_p[k][:b]; enc_t[k] = enc_t[k][:b]
    input_ids = torch.cat([enc_p["input_ids"], enc_t["input_ids"]], dim=1)
    attn_mask = torch.cat([enc_p["attention_mask"], enc_t["attention_mask"]], dim=1)
    labels = input_ids.clone()
    labels[:, : enc_p["input_ids"].size(1)] = -100

    device = next(model.parameters()).device
    input_ids, attn_mask, labels = input_ids.to(device), attn_mask.to(device), labels.to(device)
    loss = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels).loss.detach().float()
    val = float(torch.exp(-loss).clamp(0.0, 1.0).item())
    return [val for _ in completions]

def combine_rewards(ws, *reward_lists):
    arrs = [np.asarray(r, dtype=np.float32) for r in reward_lists]
    total = np.zeros_like(arrs[0])
    for w, r in zip(ws, arrs):
        total += float(w) * r
    return total.tolist()


# # ---- 1) валидность SMILES ----
# def reward_valid_smiles(completions: List[List[Dict[str,str]]], **kwargs) -> List[float]:
#     outs = []
#     for comp in completions:
#         text = comp[0]["content"] if isinstance(comp, list) else comp["content"]
#         ok = Chem.MolFromSmiles(text) is not None
#         outs.append(1.0 if ok else 0.0)
#     return outs

# # ---- 2) совпадение мультисета атомов (из prompt) ----
# def reward_atomcount_match(completions, atom_multiset: List[Dict[str,int]], **kwargs):
#     scores = []
#     for comp, target_ms in zip(completions, atom_multiset):
#         text = comp[0]["content"] if isinstance(comp, list) else comp["content"]
#         mol = Chem.MolFromSmiles(text)
#         if mol is None or not target_ms:
#             scores.append(0.0); continue
#         pred_ms = {}
#         for a in mol.GetAtoms():
#             s = a.GetSymbol()
#             pred_ms[s] = pred_ms.get(s, 0) + 1
#         # Jaccard по мультисетам упрощённо: доля совпавших по элементам и количествам
#         keys = set(target_ms) | set(pred_ms)
#         num = sum(min(target_ms.get(k,0), pred_ms.get(k,0)) for k in keys)
#         den = sum(max(target_ms.get(k,0), pred_ms.get(k,0)) for k in keys) + 1e-6
#         scores.append(float(num/den))
#     return scores

# # ---- 3) MCS-перекрытие связей ----
# def reward_mcs_bond_overlap(completions, target_smiles: List[str], **kwargs):
#     scores = []
#     for comp, gold in zip(completions, target_smiles):
#         text = comp[0]["content"] if isinstance(comp, list) else comp["content"]
#         mol_p = Chem.MolFromSmiles(text)
#         mol_g = Chem.MolFromSmiles(gold)
#         if mol_p is None or mol_g is None:
#             scores.append(0.0); continue
#         try:
#             mcs = rdFMCS.FindMCS([mol_p, mol_g], matchValences=True, ringMatchesRingOnly=True, completeRingsOnly=False)
#             patt = Chem.MolFromSmarts(mcs.smartsString)
#             # кол-во связей в MCS относительно числа связей в gold
#             nb_mcs = patt.GetNumBonds() if patt is not None else 0
#             nb_gold= mol_g.GetNumBonds() + 1e-6
#             scores.append(float(nb_mcs / nb_gold))
#         except Exception:
#             scores.append(0.0)
#     return scores

# # ---- 4) CE как плотный сигнал (teacher-forced NLL) ----
# @torch.no_grad()
# def reward_cross_entropy(completions, prompt: List[str], target_smiles: List[str],
#                          model=None, tokenizer=None, **kwargs):
#     """
#     Числим NLL(target | prompt+graph_prefix) как положительную награду = exp(-loss) или -loss.
#     Здесь берём exp(-loss) в [0,1] для стабильности.
#     """
#     if model is None or tokenizer is None:
#         return [0.0 for _ in completions]

#     # Готовим батч таргетов (left padding как в trainer'е)
#     tok = tokenizer(target_smiles, return_tensors="pt", padding=True, truncation=True, add_special_tokens=True)
#     tok = {k: v.to(next(model.parameters()).device) for k, v in tok.items()}
#     # labels — сами input_ids
#     outputs = model(**tok, labels=tok["input_ids"])
#     loss = outputs.loss.detach().float()  # усреднённый по батчу
#     # преобразуем к скалярной награде (одинаковой для всех в группе, для простоты)
#     val = float(torch.exp(-loss).clamp(0, 1.0).item())
#     return [val for _ in completions]

# def combine_rewards(ws, *reward_lists):
#     # ws: список весов той же длины, reward_lists: список списков по батчу
#     # на выход — усреднённая (взвешенная) сумма по каждому примеру
#     reward_lists = [np.array(r, dtype=np.float32) for r in reward_lists]
#     total = np.zeros_like(reward_lists[0])
#     for w, r in zip(ws, reward_lists):
#         total += w * r
#     return list(total.tolist())
