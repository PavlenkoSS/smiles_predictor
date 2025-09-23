import torch
import copy
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from transformers import AutoTokenizer, AutoModelForCausalLM


class SmilesPredictorLLM(pl.LightningModule):
    """
    Decoder-only LLM that generates SMILES strings conditioned on graph-prefix embeddings + text prompt.
    Trained with GRPO-style loss:
        L = - E[ (r - r_bar_group) * log pi(y|x) ] + beta * KL(pi || pi_ref)

    You can override/assign `self.reward_fn` to change the reward.
    """
    def __init__(
        self,
        llm_id: str,
        d_atom: int,
        d_edge: int,
        d_llm: int,
        lr: float = 2e-5,
        concat_order: str = "graph_first",
        finetune_llm = "all",
        # GRPO params
        group_size: int = 4,
        kl_beta: float = 0.05,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_k: int = 0,              # 0 => no top-k
        top_p: float = 1.0,          # 1.0 => no nucleus
        eos_token: str = "</s>",     # will fall back to tokenizer.eos_token if missing
    ):
        super().__init__()
        self.save_hyperparameters()

        # --- tokenizer & model (decoder-only causal LM) ---
        self.tok = AutoTokenizer.from_pretrained(llm_id)
        if self.tok.pad_token is None:
            # ensure pad is set (helps with attention masks)
            self.tok.pad_token = self.tok.eos_token or "</s>"
        self.llm = AutoModelForCausalLM.from_pretrained(llm_id)
        self.llm.gradient_checkpointing_enable()
        self.llm.config.use_cache = False
        # freeze / unfreeze policy
        self._freeze_llm()
        if finetune_llm in ("all", -1):
            for p in self.llm.parameters(): p.requires_grad = True
        elif isinstance(finetune_llm, int) and finetune_llm > 0:
            self._unfreeze_last_layers(finetune_llm)

        # reference (π₀) — stopgrad clone for KL
        free, total = torch.cuda.mem_get_info()  # bytes
        print(f"BEFORE free={free/1024**2:.0f} MiB  total={total/1024**2:.0f} MiB")

        self.ref_model = copy.deepcopy(self.llm).eval()

        for p in self.ref_model.parameters(): p.requires_grad = False
        self.ref_model.to("cpu")

        self.lr = lr
        self.concat_order = concat_order

        # graph projections -> LLM hidden size
        self.atom_proj = nn.Linear(d_atom, d_llm)
        self.edge_proj = nn.Linear(d_edge, d_llm)
        self.token_proj = nn.Linear(3 * d_llm, d_llm)

        # GRPO hyperparams
        self.group_size = group_size
        self.kl_beta = kl_beta
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p

        # eos handling
        self.eos_id = self.tok.convert_tokens_to_ids(eos_token) if eos_token in self.tok.get_vocab() else (self.tok.eos_token_id or None)

        # default reward: +1 if tokenizer can round-trip to valid non-empty string (placeholder)
        self.reward_fn = self._default_reward

    def _with_ref_model_detached(self, fn):
        ref_model = getattr(self, "ref_model", None)
        if ref_model is None:
            return fn()

        self.ref_model = None
        try:
            result = fn()
        finally:
            ref_model.to("cpu")
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad = False
            self.ref_model = ref_model
        return result

    # ---------------------- utils: freeze/unfreeze ----------------------
    def _freeze_llm(self):
        for p in self.llm.parameters():
            p.requires_grad = False
        self.llm.eval()

    def _getattr_path(self, root, path: str):
        obj = root
        for part in path.split("."):
            obj = getattr(obj, part)
        return obj

    def _get_blocks_and_norm(self, model):
        m = model
        CANDIDATE_PATHS = [
            ("model.layers", "model.norm"),            # LLaMA/Mistral/Qwen2-like
            ("transformer.h", "transformer.ln_f"),     # GPT-2/BLOOM/Falcon
            ("h", "ln_f"),
            ("layers", "norm"),
        ]
        for blocks_path, norm_path in CANDIDATE_PATHS:
            try:
                blocks = self._getattr_path(m, blocks_path)
                if isinstance(blocks, nn.ModuleList) and len(blocks) > 0:
                    norm = None
                    if norm_path:
                        try: norm = self._getattr_path(m, norm_path)
                        except AttributeError: norm = None
                    return blocks, norm
            except AttributeError:
                pass
        # fallback: best ModuleList
        best = None
        for name, module in m.named_modules():
            if isinstance(module, nn.ModuleList) and len(module) > 0:
                score = len(module)
                last = name.lower().split(".")[-1]
                if last in ("layers","layer","block","h"): score += 100
                if best is None or score > best[0]:
                    best = (score, name, module)
        if best:
            _, name, blocks = best
            parent = m
            for part in name.split(".")[:-1]:
                parent = getattr(parent, part)
            norm = None
            for cand in ("norm","ln_f","final_layer_norm","layer_norm","LayerNorm","layernorm"):
                if hasattr(parent, cand):
                    norm = getattr(parent, cand)
                    break
            return blocks, norm
        raise AttributeError("Could not locate transformer blocks for unfreezing.")

    def _unfreeze_last_layers(self, n: int):
        if n <= 0: return
        blocks, final_norm = self._get_blocks_and_norm(self.llm)
        n = min(n, len(blocks))
        for block in list(blocks)[-n:]:
            for p in block.parameters(): p.requires_grad = True
        if final_norm is not None:
            for p in final_norm.parameters(): p.requires_grad = True

    # ---------------------- graph-prefix construction ----------------------
    def _build_prefix_embeddings(self, atom_emb, pair_emb, pair_idx, prompts):
        """
        Returns:
            per-mol prefix embeds (list of [T_prefix, d_llm] tensors) and attention masks
        """
        device = atom_emb.device
        B, N, _ = atom_emb.shape

        atom_llm = self.atom_proj(atom_emb)     # [B,N,d]
        edge_llm = self.edge_proj(pair_emb)     # [B,N,N,d]

        mol_idx, i_idx, j_idx = pair_idx[:,0], pair_idx[:,1], pair_idx[:,2]
        A_i = atom_llm[mol_idx, i_idx]
        A_j = atom_llm[mol_idx, j_idx]
        E_ij = edge_llm[mol_idx, i_idx, j_idx]
        token_input = torch.cat([A_i, A_j, E_ij], dim=-1)  # [K, 3d]
        input_tokens = self.token_proj(token_input)        # [K, d]

        prefixes = []
        for mol_id in range(B):
            mask = (mol_idx == mol_id)
            if not mask.any():
                # at least keep prompt only
                tokenized = self.tok(prompts[mol_id], return_tensors="pt").to(device)
                prompt_emb = self.llm.get_input_embeddings()(tokenized.input_ids).squeeze(0)
                prefixes.append(prompt_emb)
                continue
            mol_tokens = input_tokens[mask]  # [K_mol, d]
            tokenized = self.tok(prompts[mol_id], return_tensors="pt").to(device)
            prompt_emb = self.llm.get_input_embeddings()(tokenized.input_ids).squeeze(0)

            if self.concat_order == "graph_first":
                prefix = torch.cat([mol_tokens, prompt_emb], dim=0)
            else:
                prefix = torch.cat([prompt_emb, mol_tokens], dim=0)
            prefixes.append(prefix)
        return prefixes

    # ---------------------- sampling & logprob utils ----------------------
    @torch.no_grad()
    def _generate_group(self, prefix_emb, g, max_new_tokens, temperature, top_k, top_p, eos_id):
        device = prefix_emb.device
        bsz = 1
        seqs, seq_logps = [], []

        def _sample_next_token(pkv, last_token_id):
            if last_token_id is None:
                # Feed a single dummy token to step with existing cache.
                # Prefer BOS if available, else PAD/EOS.
                start_id = (
                    self.tok.bos_token_id
                    if self.tok.bos_token_id is not None
                    else (self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id)
                )
                input_ids = torch.tensor([[start_id]], device=device, dtype=torch.long)
            else:
                input_ids = torch.tensor([[last_token_id]], device=device, dtype=torch.long)

            outputs = self.llm(input_ids=input_ids, use_cache=True, past_key_values=pkv, return_dict=True)
            return outputs.past_key_values, outputs.logits[:, -1, :]  # new cache, last-step logits

        for _ in range(g):
            # Rebuild Cache from prefix for each sample (keeps type, avoids cloning issues)
            out = self.llm(inputs_embeds=prefix_emb.unsqueeze(0), use_cache=True, return_dict=True)
            pkv = out.past_key_values  # <-- this is a HF Cache object (keep it as-is)

            generated = []
            total_logp = 0.0
            last_token_id = None

            for _t in range(max_new_tokens):
                pkv, logits = _sample_next_token(pkv, last_token_id)

                # temperature / top-k / top-p
                logits = logits / max(temperature, 1e-6)
                if top_k and top_k > 0:
                    topk_vals, topk_idx = torch.topk(logits, top_k, dim=-1)
                    mask = torch.full_like(logits, float("-inf"))
                    mask.scatter_(1, topk_idx, topk_vals)
                    logits = mask
                if top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                    probs_sorted = torch.softmax(sorted_logits, dim=-1)
                    cumsum = probs_sorted.cumsum(dim=-1)
                    cutoff_idx = (cumsum > top_p).float().argmax(dim=-1, keepdim=True).item()
                    sorted_logits[:, cutoff_idx + 1 :] = float("-inf")
                    logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_idx, sorted_logits)

                probs = torch.softmax(logits, dim=-1)
                token = torch.multinomial(probs, num_samples=1)  # [1,1]
                logp = torch.log(torch.gather(probs, 1, token)).squeeze()

                last_token_id = int(token.item())
                generated.append(last_token_id)
                total_logp = total_logp + float(logp)

                if eos_id is not None and last_token_id == eos_id:
                    break

            seqs.append(torch.tensor(generated, dtype=torch.long, device=device))
            seq_logps.append(torch.tensor(total_logp, dtype=torch.float32, device=device))

        return seqs, seq_logps

    def _start_token_id(self):
        # Prefer BOS, else PAD, else EOS
        return (
            self.tok.bos_token_id
            if self.tok.bos_token_id is not None
            else (self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id)
        )

    def _sequence_logprob_with_prefix(self, prefix_emb, seq_ids):
        device = prefix_emb.device
        with torch.no_grad():
            out = self.llm(inputs_embeds=prefix_emb.unsqueeze(0), use_cache=True, return_dict=True)
            pkv = out.past_key_values  # keep as HF Cache

        tokens = seq_ids.unsqueeze(0)  # [1, L]
        L = tokens.size(1)
        if L == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)

        inp = tokens[:, :-1]  # [1, L-1]
        tgt = tokens[:, 1:]   # [1, L-1]

        total_logp = 0.0
        cur_pkv = pkv

        # First step: predict tokens[:,0] given a start token + prefix cache
        start_id = self._start_token_id()
        prev = torch.tensor([[start_id]], device=device, dtype=torch.long)

        # We will iterate over all L tokens as targets; for t=0, we used start token as input.
        # After that, we feed the ground-truth previous token (teacher forcing).
        for t in range(L):
            out = self.llm(input_ids=prev, use_cache=True, past_key_values=cur_pkv, return_dict=True)
            cur_pkv = out.past_key_values
            log_probs = F.log_softmax(out.logits[:, -1, :], dim=-1)  # [1, vocab]
            target_t = tokens[:, t:t+1]                               # [1,1]
            lp = torch.gather(log_probs, 1, target_t).squeeze()       # scalar
            total_logp = total_logp + lp

            # next input is the ground-truth token we just scored
            prev = target_t

        return total_logp

    @torch.no_grad()
    def _ref_sequence_logprob_with_prefix(self, prefix_emb, seq_ids):
        device = prefix_emb.device
        out = self.ref_model(inputs_embeds=prefix_emb.unsqueeze(0), use_cache=True, return_dict=True)
        pkv = out.past_key_values

        tokens = seq_ids.unsqueeze(0)  # [1, L]
        L = tokens.size(1)
        if L == 0:
            return torch.tensor(0.0, device=device)

        total_logp = 0.0
        cur_pkv = pkv
        start_id = self._start_token_id()
        prev = torch.tensor([[start_id]], device=device, dtype=torch.long)

        for t in range(L):
            out = self.ref_model(input_ids=prev, use_cache=True, past_key_values=cur_pkv, return_dict=True)
            cur_pkv = out.past_key_values
            log_probs = F.log_softmax(out.logits[:, -1, :], dim=-1)
            target_t = tokens[:, t:t+1]
            lp = torch.gather(log_probs, 1, target_t).squeeze()
            total_logp = total_logp + lp
            prev = target_t

        return total_logp


    # ---------------------- default reward (replace in practice) ----------------------
    def _default_reward(self, smiles_list, batch_item):
        """
        smiles_list: list[str] (group for one prompt)
        Return: torch.FloatTensor [g] rewards
        Default: +1 for non-empty strings; 0 otherwise (placeholder).
        """
        g = len(smiles_list)
        rewards = torch.zeros(g, device=self.device)
        for i, s in enumerate(smiles_list):
            rewards[i] = 1.0 if isinstance(s, str) and len(s.strip()) > 0 else 0.0
        return rewards

    # ---------------------- forward() = generate one SMILES per mol ----------------------
    @torch.no_grad()
    def forward(self, batch):
        """
        Inference-time: returns list of generated SMILES per molecule (g=1).
        """
        atom_emb = batch["atom_embeddings"]    # [B,N,D_atom]
        pair_emb = batch["pair_embeddings"]    # [B,N,N,D_edge]
        pair_idx = batch["pair_indices"]       # [K,3]
        prompts  = batch["prompts"]            # list[str]

        prefixes = self._build_prefix_embeddings(atom_emb, pair_emb, pair_idx, prompts)
        smiles_out = []
        for pref in prefixes:
            seqs, _ = self._generate_group(
                pref, g=1,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_k=self.top_k, top_p=self.top_p,
                eos_id=self.eos_id
            )
            text = self.tok.decode(seqs[0].tolist(), skip_special_tokens=True)
            smiles_out.append(text)
        return smiles_out

    # ---------------------- Lightning training (GRPO) ----------------------
    def training_step(self, batch, batch_idx):
        """
        For each molecule/prompt:
          - Build prefix
          - Sample `group_size` sequences with current policy
          - Compute rewards via self.reward_fn(smiles_list, batch_item)
          - Compute per-seq logprob under current policy and ref policy
          - GRPO loss with per-prompt group baseline
        """
        atom_emb = batch["atom_embeddings"]
        pair_emb = batch["pair_embeddings"]
        pair_idx = batch["pair_indices"]
        prompts  = batch["prompts"]

        prefixes = self._build_prefix_embeddings(atom_emb, pair_emb, pair_idx, prompts)

        total_pg_loss = 0.0
        total_kl_loss = 0.0
        total_samples = 0

        all_debug_rewards = []
        all_debug_lengths = []

        for mol_id, pref in enumerate(prefixes):
            # sample group
            seqs, seq_logps_sampled = self._generate_group(
                pref, g=self.group_size,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_k=self.top_k, top_p=self.top_p,
                eos_id=self.eos_id
            )
            # decode → reward
            smiles_list = [self.tok.decode(s.tolist(), skip_special_tokens=True) for s in seqs]
            rewards = self.reward_fn(smiles_list, {k: (v[mol_id] if isinstance(v, torch.Tensor) and v.dim()>0 else v) for k,v in batch.items()})
            # safety: ensure tensor on device
            if not isinstance(rewards, torch.Tensor):
                rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
            rewards = rewards.to(self.device).view(-1)

            # group baseline (r - mean)
            adv = rewards - rewards.mean()

            # recompute exact log pi and log pi_ref with gradient on pi only
            seq_logps = []
            ref_logps = []
            for s in seqs:
                lp = self._sequence_logprob_with_prefix(pref, s)
                seq_logps.append(lp)
                ref_lp = self._ref_sequence_logprob_with_prefix(pref, s)
                ref_logps.append(ref_lp)
            seq_logps = torch.stack(seq_logps)   # [g]
            ref_logps = torch.stack(ref_logps)   # [g]

            # policy gradient term (maximize -> minimize negative)
            pg_loss = -(adv.detach() * seq_logps).mean()

            # KL term (token-level sum approximated as sequence-level logprob KL)
            # KL(pi||pi0) ~ (log pi - log pi0) averaged over sequences
            kl_loss = (seq_logps - ref_logps).mean()

            total_pg_loss += pg_loss
            total_kl_loss += kl_loss
            total_samples += 1

            all_debug_rewards.append(rewards.mean().detach())
            all_debug_lengths += [float(len(s)) for s in seqs]

        if total_samples == 0:  # degenerate safety
            loss = torch.tensor(0.0, device=self.device, requires_grad=True)
            self.log("train/degenerate_batch", 1.0, prog_bar=True)
            return loss

        pg = total_pg_loss / total_samples
        kl = total_kl_loss / total_samples
        loss = pg + self.kl_beta * kl

        # logs
        if len(all_debug_rewards) > 0:
            self.log_dict({
                "train/loss": loss,
                "train/pg": pg,
                "train/kl": kl,
                "train/reward_mean": torch.stack(all_debug_rewards).mean(),
                "train/len_mean": torch.tensor(all_debug_lengths, device=self.device).mean() if len(all_debug_lengths)>0 else torch.tensor(0.0, device=self.device),
            }, prog_bar=True, on_step=True, on_epoch=True)
        else:
            self.log_dict({
                "train/loss": loss,
                "train/pg": pg,
                "train/kl": kl,
            }, prog_bar=True, on_step=True, on_epoch=True)

        return loss

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        # generate 1 sample per prompt and log reward
        atom_emb = batch["atom_embeddings"]
        pair_emb = batch["pair_embeddings"]
        pair_idx = batch["pair_indices"]
        prompts  = batch["prompts"]
        prefixes = self._build_prefix_embeddings(atom_emb, pair_emb, pair_idx, prompts)

        rewards_all = []
        lens = []
        for mol_id, pref in enumerate(prefixes):
            seqs, _ = self._generate_group(
                pref, g=1,
                max_new_tokens=self.max_new_tokens,
                temperature=1.0,
                top_k=0, top_p=1.0,
                eos_id=self.eos_id
            )
            text = self.tok.decode(seqs[0].tolist(), skip_special_tokens=True)
            r = self.reward_fn([text], {k: (v[mol_id] if isinstance(v, torch.Tensor) and v.dim()>0 else v) for k,v in batch.items()})[0]
            rewards_all.append(float(r))
            lens.append(float(len(seqs[0])))

        r_mean = torch.tensor(rewards_all, device=self.device).mean() if rewards_all else torch.tensor(0.0, device=self.device)
        l_mean = torch.tensor(lens, device=self.device).mean() if lens else torch.tensor(0.0, device=self.device)
        self.log_dict({"val/reward_mean": r_mean, "val/len_mean": l_mean}, prog_bar=True)

    def configure_optimizers(self):
        trainable = filter(lambda p: p.requires_grad, self.parameters())
        return torch.optim.AdamW(trainable, lr=self.lr)

    # Ensure ref_model always stays on CPU/eval regardless of device casts
    def to(self, *args, **kwargs):
        return self._with_ref_model_detached(lambda: super().to(*args, **kwargs))

    def cuda(self, *args, **kwargs):
        return self._with_ref_model_detached(lambda: super().cuda(*args, **kwargs))

    def cpu(self, *args, **kwargs):
        return self._with_ref_model_detached(lambda: super().cpu(*args, **kwargs))

    def type(self, *args, **kwargs):
        return self._with_ref_model_detached(lambda: super().type(*args, **kwargs))
