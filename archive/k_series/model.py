"""Front + back around the swappable core (rnn.py).

    x_t   = [video_t (SLOTS*F) ; question (2V+4)]  (question repeated at every step) + Gaussian input noise (train only)
    h_T   = core(x)                                 <- rnn.py
    logit = h_T W_out + b_out   (+ -1e9 on answers impossible for the question type if model.answer_mask)
    loss  = cross-entropy + spatial penalty + coordinate loss (repulsion) of the dynamic layout
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from questions import ALLOWED, N_CLASSES
from rnn import RecurrentCore, penalty


SLOTS, FEAT, PARTNER0, PRESENT = 6, 37, 14, 23       # annotation input: 6 object slots x 37 features per step (perception.py)


def permute_slots(video, order=None):
    """video [B, T, 6*37] -> the 6 object slots in a random order per sample (the same order at every time step).
    partner0..5 are columns that NAME slots, so they are re-ordered with the same permutation.  new slot i = old slot order[i]."""
    B, T, _ = video.shape
    x = video.reshape(B, T, SLOTS, FEAT)
    if order is None:
        order = torch.argsort(torch.rand(B, SLOTS, device=video.device), dim=1)
    x = torch.gather(x, 2, order[:, None, :, None].expand(B, T, SLOTS, FEAT))
    pc = x[..., PARTNER0:PARTNER0 + SLOTS]
    pc = torch.gather(pc, 3, order[:, None, None, :].expand(B, T, SLOTS, SLOTS))
    x = torch.cat([x[..., :PARTNER0], pc, x[..., PARTNER0 + SLOTS:]], -1)
    return x.reshape(B, T, SLOTS * FEAT)


class SeRNN(nn.Module):
    def __init__(self, cfg: dict, geom, d_video: int, d_q: int, seed: int, emb=None):
        super().__init__()
        m, r = cfg["model"], cfg["reg"]
        self.cfg = cfg
        self.geom = geom
        geom.attach(self)
        self.form, self.gamma, self.eps = r["form"], float(r["gamma"]), float(r["eps"])
        self.answer_mask, self.noise = bool(m["answer_mask"]), float(m["input_noise"])
        in_mask = out_mask = None
        if m["io"] == "restricted":
            ins, outs = geom.io_nodes(m.get("io_nodes", 25))
            in_mask = np.zeros(m["units"], np.float32)
            in_mask[ins] = 1
            out_mask = np.zeros(m["units"], np.float32)
            out_mask[outs] = 1
        elif m["io"] != "all":
            raise ValueError(f"unknown model.io {m['io']}")
        self.slot_shuffle = bool(m.get("slot_shuffle", False))   # augmentation (training only): random order of the 6 object slots
        self._force_shuffle = False                              # analysis switch: shuffle also at evaluation time
        od = int(m.get("obj_dim", 0))                            # shared per-object encoder (annotation input only): 37 -> od per slot, same weights for all 6 slots
        self.objmode = m.get("obj_mode", "concat")               # "concat" (6*od, keeps the slot positions) | "pool" (sum and max over slots, order-free)
        self.objenc = None
        d_video_eff = d_video
        if (od or self.slot_shuffle) and d_video != SLOTS * FEAT:
            raise ValueError("model.slot_shuffle / model.obj_dim need the annotation input (6 slots x 37 features)")
        if od:
            self.objenc = nn.Sequential(nn.Linear(FEAT, od), nn.ReLU())
            d_video_eff = SLOTS * od if self.objmode == "concat" else 2 * od
        sq = int(m.get("slot_q", 0))                             # opt-in (nsdr input): question-conditioned shared slot encoder, [slot features, question] -> sq, pooled (sum, max) over slots
        self.slot_feat = int(m.get("slot_feat", 26))
        self.slotq = None
        if sq:
            n_sl = d_video // self.slot_feat
            self.n_stream = int(m.get("slot_streams", 2))
            self.slots_per_stream = n_sl // self.n_stream
            dq_s = int(m.get("q_dim", 300)) * (2 if m.get("q_split", False) else 1) if m.get("q_encoder", "mean") == "mean_embed" else d_q
            self.wordemb = bool(m.get("slot_wordemb", False)) and m.get("attr_word_ids") is not None and m.get("q_encoder", "mean") == "mean_embed"
            qd_ = int(m.get("q_dim", 300))
            self.wdim = int(m.get("wordemb_dim", 32))
            nchunk = dq_s // qd_
            extra = (self.wdim + nchunk * self.wdim) if self.wordemb else 0     # projected slot attribute words + their products with the projected question part(s)
            self.tokc = int(m.get("tokmatch", 0)) if self.wordemb else 0         # opt-in: phrase grounding, per slot: similarity to every question/choice word, conv over word positions, max
            extra += 2 * self.tokc
            self.slotq = nn.Sequential(nn.Linear(self.slot_feat + self.n_stream + dq_s + extra, sq), nn.ReLU(), nn.Linear(sq, sq), nn.ReLU())
            self.slotq_mode = m.get("slot_q_mode", "pool")       # "pool" (sum, max over slots) | "concat" (slot order = object id kept) | "both"
            d_video_eff = {"pool": 2 * sq, "concat": n_sl * sq, "both": (2 + n_sl) * sq}[self.slotq_mode]
        pq = int(m.get("pair_q", 0))                             # opt-in (nsdr input): question-conditioned relation encoder over object pairs of each stream (collision of the pair), pooled
        self.pairq = None
        if pq:
            self.slot_feat = int(m.get("slot_feat", 26))
            n_sl = d_video // self.slot_feat
            self.n_stream = int(m.get("slot_streams", 2))
            self.slots_per_stream = n_sl // self.n_stream
            dq_p = int(m.get("q_dim", 300)) * (2 if m.get("q_split", False) else 1) if m.get("q_encoder", "mean") == "mean_embed" else d_q
            k = self.slots_per_stream
            self.register_buffer("pair_i", torch.tensor([i for i in range(k) for j in range(i + 1, k)]))
            self.register_buffer("pair_j", torch.tensor([j for i in range(k) for j in range(i + 1, k)]))
            self.wordemb = bool(m.get("slot_wordemb", False)) and m.get("attr_word_ids") is not None and m.get("q_encoder", "mean") == "mean_embed"
            qd_ = int(m.get("q_dim", 300))
            self.wdim = int(m.get("wordemb_dim", 32))
            extra_p = 2 * (dq_p // qd_) * self.wdim if self.wordemb else 0     # products of object i / object j attribute words with the question part(s), projected
            self.tokc = int(m.get("tokmatch", 0)) if self.wordemb else 0
            extra_p += 4 * self.tokc                                              # phrase match of object i and of object j (question part, choice part)
            self.pairq = nn.Sequential(nn.Linear(3 * self.slot_feat + 1 + self.n_stream + dq_p + extra_p, pq), nn.ReLU(), nn.Linear(pq, pq), nn.ReLU())
            d_video_eff = (d_video_eff if sq else 0) + 2 * pq
        if getattr(self, "wordemb", False):
            self.wproj = nn.Linear(int(m.get("q_dim", 300)), self.wdim, bias=False)   # shared projection of word vectors (slot attributes and question parts)
            if getattr(self, "tokc", 0):
                self.tokconv = nn.Conv1d(1, self.tokc, 3, padding=1)
        vd = int(m.get("video_dim", 0))                        # optional learned linear reduction of the per-frame video feature (0 = off)
        self.vproj = nn.Linear(d_video_eff, vd) if vd else None
        self.qenc = m.get("q_encoder", "mean")               # "mean" (default, question = one fixed vector) | "positional" | "seq_core" (word-order encodings, no LSTM/GRU)
        d_in = (vd or d_video_eff) + d_q
        if self.qenc == "mean_embed":                            # control: word embeddings learned from THIS dataset's questions (answers only), averaged
            if emb is None:
                raise ValueError("model.q_encoder needs data.question_encoding = word_seq")
            qd = int(m.get("q_dim", 300))
            self.qemb = nn.Embedding(len(emb), qd, padding_idx=0)
            self.q_split = bool(m.get("q_split", False))         # opt-in: average the question words and the choice words (after SEP) separately, then concatenate
            if m.get("attr_word_ids") is not None:
                self.register_buffer("attr_ids", torch.tensor(m["attr_word_ids"], dtype=torch.long))
            self.sep_id = len(emb) - 1
            d_in = (vd or d_video_eff) + qd * (2 if self.q_split else 1)
        elif self.qenc != "mean":
            if emb is None:
                raise ValueError("model.q_encoder needs data.question_encoding = word_seq")
            qd = int(m.get("q_dim", 32))
            self.qemb = nn.Embedding.from_pretrained(torch.tensor(emb, dtype=torch.float32), freeze=True, padding_idx=0)
            self.qproj = nn.Linear(self.qemb.embedding_dim, qd)
            d_in = (vd or d_video_eff) + (d_q * qd if self.qenc == "positional" else qd)
        mk = int(m.get("module_k", 0))                           # opt-in: learned soft module assignment (replaces the hand-made masks)
        self.module_gamma, self.module_ent, self.module_bal = float(m.get("module_gamma", 0.0)), float(m.get("module_ent", 0.0)), float(m.get("module_bal", 0.0))
        self.mod_logits = nn.Parameter(0.1 * torch.randn(m["units"], mk)) if mk else None
        self.in_norm = nn.LayerNorm(d_in) if m.get("in_norm", False) else None      # opt-in: normalise the core input per step (stabilises the ReLU core with large pooled inputs)
        self.core = RecurrentCore(cfg, d_in, seed, in_mask)
        self.imagine = int(m.get("imagine_steps", 0))            # opt-in "future simulation": K extra steps after the video with a learned input (the question stays on), the answer is read after them
        self.imag_in = nn.Parameter(torch.zeros(vd or d_video_eff)) if self.imagine else None
        self.aux_w = float(m.get("future_loss", 0.0))            # opt-in: the hidden state at frame t must predict the video feature of frame t+1 (learns the dynamics), weight of that MSE loss
        self.aux_head = nn.Linear(m["units"], d_video) if self.aux_w > 0 else None
        self._aux = None
        self.core.keep_seq = self.aux_head is not None
        # opt-in "self simulation" (no PropNet): the core predicts the next object states itself (state_loss on the observed part)
        # and, after the observed steps, feeds its own predictions back as input for `self_sim` more steps before answering
        self.self_sim = int(m.get("self_sim", 0))
        self.state_w = float(m.get("state_loss", 0.0))
        self.obs_steps = int(m.get("obs_steps", 26))
        self.selfsim_on = bool(self.self_sim or self.state_w > 0)
        if self.selfsim_on:
            self.slot_feat = int(m.get("slot_feat", 26))
            self.n_slots_total = d_video // self.slot_feat
            self.state_head = nn.Linear(m["units"], self.n_slots_total * 5)      # per slot: x y vx vy (standardised) + present logit
            self.aux_w = self.state_w
        self.register_buffer("out_mask", torch.ones(m["units"]) if out_mask is None else torch.as_tensor(out_mask))
        self.readout = nn.Linear(m["units"], N_CLASSES)
        self.register_buffer("allowed", torch.as_tensor(ALLOWED))
        # opt-in: make the 4 start clusters (layout.kind = tetra_clusters, cluster = nearest vertex at the START) take roles
        #   model.cluster_role = "io_split": video input only into C0, question input only into C1, answer read only from C3 (C2 internal)
        #                        "gate":     the question sets a 0-1 gate per cluster (all neurons of the cluster multiplied by it); loss terms
        #                                    make each question use few clusters (gate_ent) while every cluster stays in use over a batch (gate_bal)
        #                        "aux":      each cluster must also read one scene quantity at every observed step (weight cl_aux):
        #                                    C0 number of objects, C1 which colours are present, C2 fastest speed, C3 closest pair distance
        #   reg.cross_factor f:  a weight between neurons of different start clusters costs f times more in the spatial penalty
        self.cl_role = m.get("cluster_role", "none")
        self.cross_f = float(r.get("cross_factor", 1.0))
        self._extra = None
        self.core.gate = None
        self.core.probe = None
        if self.cl_role != "none" or self.cross_f != 1.0:
            lab0 = geom.region_of(geom.coords0.astype(np.float64))
            self.register_buffer("lab0", torch.as_tensor(lab0, dtype=torch.long))
            if self.cross_f != 1.0:
                cr = 1.0 + (self.cross_f - 1.0) * (lab0[:, None] != lab0[None, :])
                self.register_buffer("cross", torch.as_tensor(cr, dtype=torch.float32))
            if self.cl_role == "io_split":
                qdim = int(m.get("q_dim", 300)) * (2 if m.get("q_split", False) else 1)
                vpart = d_in - qdim
                m2 = np.zeros((d_in, m["units"]), np.float32)
                m2[:vpart, lab0 == 0] = 1.0
                m2[vpart:, lab0 == 1] = 1.0
                self.register_buffer("io_in2", torch.as_tensor(m2))
                self.out_mask.copy_(torch.as_tensor((lab0 == 3).astype(np.float32)))
            elif self.cl_role == "gate":
                qdim = int(m.get("q_dim", 300)) * (2 if m.get("q_split", False) else 1)
                self.gate_head = nn.Linear(qdim, 4)
                nn.init.constant_(self.gate_head.bias, 2.0)                  # start open (sigmoid 0.88)
                self.gate_ent, self.gate_bal = float(m.get("gate_ent", 0.05)), float(m.get("gate_bal", 1.0))
            elif self.cl_role == "aux":
                self.cl_aux = float(m.get("cl_aux", 0.1))
                self.cl_heads = nn.ModuleList([nn.Linear(int((lab0 == k).sum()), o) for k, o in enumerate((1, 8, 1, 1))])
                self.core.keep_seq = True
            elif self.cl_role != "none":
                raise ValueError(f"unknown model.cluster_role {self.cl_role}")

    def forward(self, video, q, grp):
        if self.cfg["model"].get("video_off", False):      # control: question-only model (video features zeroed)
            video = torch.zeros_like(video)
        raw = video
        p_drop = float(self.cfg["model"].get("video_dropout", 0.0))     # regularisation: dropout on the video features (training only)
        if self.training and p_drop > 0:
            video = torch.nn.functional.dropout(video, p_drop, True)
        if self.slot_shuffle and (self.training or self._force_shuffle):
            video = permute_slots(video)
        if self.objenc is not None:
            B, T, _ = video.shape
            x5 = video.reshape(B, T, SLOTS, FEAT)
            h = self.objenc(x5) * x5[..., PRESENT:PRESENT + 1]            # empty slots contribute nothing
            video = h.reshape(B, T, -1) if self.objmode == "concat" else torch.cat([h.sum(2), h.max(2).values], -1)
        video = self._encode_slots(video, q)
        if self.vproj is not None:
            video = self.vproj(video)
        fa = int(self.cfg["model"].get("frame_avg", 0))          # opt-in: moving average of the encoded video over `fa` neighbouring OBSERVED steps,
        if fa > 1:                                               # stride 1 (steps 1-3, 2-4, ...); the observed part gets fa-1 steps shorter, the future steps stay
            To = min(int(self.cfg["model"].get("obs_steps", 26)), video.shape[1])
            avg = video[:, :To].unfold(1, fa, 1).mean(-1)        # [B, To-fa+1, D]
            video = torch.cat([avg, video[:, To:]], 1)
        if getattr(self, "selfsim_on", False):
            return self._selfsim(raw, video, q, grp)
        T_obs = video.shape[1]
        if self.imag_in is not None:
            video = torch.cat([video, self.imag_in.expand(video.shape[0], self.imagine, -1)], 1)
        if self.qenc == "mean":
            x = torch.cat([video, q[:, None, :].expand(-1, video.shape[1], -1)], -1)
        elif self.qenc == "mean_embed":
            qv = self.q_vector(q)
            x = torch.cat([video, qv[:, None, :].expand(-1, video.shape[1], -1)], -1)
        else:
            ids = q.long()
            e = self.qproj(self.qemb(ids)) * (ids > 0).unsqueeze(-1)            # [B, L, qd], padding = 0
            if self.qenc == "positional":                                       # words keep their position, no recurrence
                x = torch.cat([video, e.flatten(1)[:, None, :].expand(-1, video.shape[1], -1)], -1)
            else:                                                               # the core itself reads the words one by one, then the frames
                B, L, T = video.shape[0], e.shape[1], video.shape[1]
                xw = torch.cat([video.new_zeros(B, L, video.shape[2]), e], -1)
                xv = torch.cat([video, e.new_zeros(B, T, e.shape[2])], -1)
                x = torch.cat([xw, xv], 1)
        if self.in_norm is not None:
            x = self.in_norm(x)
        if self.training and self.noise > 0:
            x = x + self.noise * torch.randn_like(x)
        self._extra = None
        if self.cl_role == "io_split":
            self.core.in_mask2 = self.io_in2
        elif self.cl_role == "gate":
            g = torch.sigmoid(self.gate_head(qv))                               # [B, 4]
            self._gate = g.detach()
            self.core.gate = g[:, self.lab0]
            if self.training:
                p = g / g.sum(1, keepdim=True).clamp(min=1e-6)
                ent = -(p * torch.log(p + 1e-9)).sum(1).mean()
                bal = ((p.mean(0) - 0.25) ** 2).sum() * 4
                self._extra = self.gate_ent * ent + self.gate_bal * bal
        h_last = self.core(x)
        if self.cl_role == "aux" and self.training:
            self._extra = self.cl_aux * self._cluster_aux(raw)
        self._aux = None
        if self.aux_head is not None and self.training and T_obs > 1 and getattr(self.core, "seq", None) is not None:
            pred = self.aux_head(self.core.seq[:, :T_obs - 1])                   # state after frame t -> feature of frame t+1
            self._aux = torch.nn.functional.mse_loss(pred, raw[:, 1:T_obs].detach())
        logits = self.readout(h_last * self.out_mask)
        return logits + (self.allowed[grp] - 1.0) * 1e9 if self.answer_mask else logits

    def _selfsim(self, raw, enc, q, grp):
        B = raw.shape[0]
        To = min(self.obs_steps, enc.shape[1])
        qv = self.q_vector(q)

        def core_in(e):
            x = torch.cat([e, qv[:, None, :].expand(-1, e.shape[1], -1)], -1)
            if self.in_norm is not None:
                x = self.in_norm(x)
            if self.training and self.noise > 0:
                x = x + self.noise * torch.randn_like(x)
            return x
        hs, st = self.core.run(core_in(enc[:, :To]))
        S, F_ = self.n_slots_total, self.slot_feat
        x5 = raw[:, :To].reshape(B, To, S, F_).float()
        self._aux = None
        if self.training and self.state_w > 0 and To > 1:
            p = self.state_head(hs[:, :To - 1]).reshape(B, To - 1, S, 5)
            tgt = x5[:, 1:To]
            pres_t = (tgt[..., 4] != 0).float()
            mse = (((p[..., :4] - tgt[..., :4]) ** 2).sum(-1) * pres_t).sum() / pres_t.sum().clamp(min=1.0)
            self._aux = mse + torch.nn.functional.binary_cross_entropy_with_logits(p[..., 4], pres_t)
        h = hs[:, -1]
        seq_all = [hs]
        attrs = x5[..., F_ - 13:].amax(1)                                              # [B, S, 13] attributes (constant)
        for _ in range(self.self_sim):
            p = self.state_head(h).reshape(B, S, 5)
            pr = torch.sigmoid(p[..., 4:5])
            xn = torch.cat([p[..., :4] * pr, pr, p.new_zeros(B, S, 7), pr, attrs * pr], -1)   # same 26-feature layout, future flag on
            e = self._encode_slots(xn.reshape(B, 1, S * F_), q)
            if self.vproj is not None:
                e = self.vproj(e)
            hs2, st = self.core.run(core_in(e), st)
            h = hs2[:, -1]
            seq_all.append(hs2)
        if getattr(self.core, "keep_seq", False):
            self.core.seq = torch.cat(seq_all, 1)                                        # all hidden states (observed + imagined), for analysis
        logits = self.readout(h * self.out_mask)
        return logits + (self.allowed[grp] - 1.0) * 1e9 if self.answer_mask else logits

    def _encode_slots(self, video, q):
        """question-conditioned slot / pair / phrase modules on raw nsdr slot features [B, T, S*F] -> [B, T, D]"""
        raw_slots = video
        if self.slotq is not None or self.pairq is not None:
            if self.qenc == "mean_embed":
                qv_ = self.q_vector(q)
            else:
                qv_ = q
            B, T_ = video.shape[0], video.shape[1]
            x5 = raw_slots.reshape(B, T_, -1, self.slot_feat)
            S_ = x5.shape[2]
            pres = (x5[..., 4:5] != 0).float()                                   # nsdr feature 4 = present (empty slots contribute nothing)
            parts = []
            wv = None
            if getattr(self, "wordemb", False):
                A = self.qemb.weight[self.attr_ids] * (self.attr_ids > 0).unsqueeze(-1).float()     # [13, qd] word vectors of the attribute words
                qd_ = A.shape[-1]
                wv = self.wproj(x5[..., self.slot_feat - 13:] @ A)                                 # [B, T, S, wdim] slot = sum of its attribute words, projected
                qchunks = [self.wproj(c) for c in qv_.split(qd_, -1)]
                prods = torch.cat([wv * c[:, None, None, :] for c in qchunks], -1)                # similarity signal per slot and question part
                if getattr(self, "tokc", 0):
                    ids_t = q.long()
                    is_sep = ids_t == self.sep_id
                    after = torch.cumsum(is_sep.long(), 1) > 0
                    valid = (ids_t > 0) & ~is_sep
                    tok = self.wproj(self.qemb(ids_t))                                              # [B, L, wdim]
                    attr = x5[..., self.slot_feat - 13:].amax(1)                                    # [B, S, 13] attributes of each slot (constant over time)
                    sv = self.wproj(attr @ A)                                                       # [B, S, wdim]
                    sim = torch.einsum("bsd,bld->bsl", sv, tok) * valid[:, None, :].float()          # [B, S, L]
                    Bs, Ss, Ls = sim.shape
                    cm = self.tokconv(sim.reshape(Bs * Ss, 1, Ls)).reshape(Bs, Ss, self.tokc, Ls)  # phrase-level match profile
                    neg = -1e4
                    mq = cm.masked_fill(~(valid & ~after)[:, None, None, :], neg).amax(-1)
                    mc_ = cm.masked_fill(~(valid & after)[:, None, None, :], neg).amax(-1)
                    has_c = (valid & after).any(1)[:, None, None].float()
                    tm = torch.cat([mq, mc_ * has_c], -1).clamp(min=-50.0)                         # [B, S, 2C]
                    tm = tm[:, None].expand(-1, T_, -1, -1)
                    prods = torch.cat([prods, tm], -1)
            if self.slotq is not None:
                sid = torch.arange(S_, device=video.device) // self.slots_per_stream
                st = torch.nn.functional.one_hot(sid, self.n_stream).float()[None, None].expand(B, T_, -1, -1)
                ins = [x5, st, qv_[:, None, None, :].expand(-1, T_, S_, -1)] + ([wv, prods] if wv is not None else [])
                h = self.slotq(torch.cat(ins, -1))
                h = h * pres
                pooled = torch.cat([h.sum(2), (h - (1 - pres) * 1e4).max(2).values.clamp(min=0.0)], -1)
                parts.append(pooled if self.slotq_mode == "pool" else (h.flatten(2) if self.slotq_mode == "concat" else torch.cat([pooled, h.flatten(2)], -1)))
            if self.pairq is not None:
                k = self.slots_per_stream
                xs = x5.reshape(B, T_, self.n_stream, k, self.slot_feat)
                ps = pres.reshape(B, T_, self.n_stream, k, 1)
                fi, fj = xs[:, :, :, self.pair_i], xs[:, :, :, self.pair_j]                       # [B, T, streams, pairs, F]
                col = torch.gather(fi[..., 6:6 + k], -1, self.pair_j.view(1, 1, 1, -1, 1).expand(B, T_, self.n_stream, -1, 1))   # partner one-hot of i at j
                stp = torch.eye(self.n_stream, device=video.device)[None, None, :, None, :].expand(B, T_, -1, fi.shape[3], -1)
                P_ = fi.shape[3]
                pin = [fi + fj, fi * fj, (fi - fj).abs(), col, stp, qv_[:, None, None, None, :].expand(-1, T_, self.n_stream, P_, -1)]
                if wv is not None:
                    pw = prods.reshape(B, T_, self.n_stream, k, -1)
                    pin += [pw[:, :, :, self.pair_i] + pw[:, :, :, self.pair_j], pw[:, :, :, self.pair_i] * pw[:, :, :, self.pair_j]]
                hp = self.pairq(torch.cat(pin, -1))
                pm = ps[:, :, :, self.pair_i] * ps[:, :, :, self.pair_j]
                hp = (hp * pm).flatten(2, 3)
                pm = pm.flatten(2, 3)
                parts.append(torch.cat([hp.sum(2), (hp - (1 - pm) * 1e4).max(2).values.clamp(min=0.0)], -1))
            video = torch.cat(parts, -1)
        return video

    def q_vector(self, q):
        """learned-embedding mean of the question ids; with q_split the words before and after SEP are averaged separately"""
        ids = q.long()
        e = self.qemb(ids)
        if not getattr(self, "q_split", False):
            msk = (ids > 0).unsqueeze(-1).float()
            return (e * msk).sum(1) / msk.sum(1).clamp(min=1.0)
        is_sep = (ids == self.sep_id)
        after = torch.cumsum(is_sep.long(), 1) > 0
        valid = (ids > 0) & ~is_sep
        mq = (valid & ~after).unsqueeze(-1).float()
        mc = (valid & after).unsqueeze(-1).float()
        return torch.cat([(e * mq).sum(1) / mq.sum(1).clamp(min=1.0), (e * mc).sum(1) / mc.sum(1).clamp(min=1.0)], -1)

    def aux_loss(self):
        a = self.aux_w * self._aux if self._aux is not None else 0.0
        return a + self._extra if getattr(self, "_extra", None) is not None else a

    def _cluster_aux(self, raw):
        """model.cluster_role = aux: per observed step, cluster k reads one scene quantity from the base stream"""
        hs = self.core.seq
        To = min(self.obs_steps, hs.shape[1], raw.shape[1])
        B = raw.shape[0]
        sf = getattr(self, "slot_feat", 26)
        x = raw[:, :To, :6 * sf].float().reshape(B, To, 6, sf)
        pres = (x[..., 4] > 0.5).float()
        count = pres.sum(-1, keepdim=True) / 6.0
        colors = ((x[..., 13:21] > 0.5).float() * pres[..., None]).amax(2)
        speed = (torch.sqrt(x[..., 2] ** 2 + x[..., 3] ** 2 + 1e-9) * pres).amax(-1, keepdim=True)
        d = torch.cdist(x[..., :2].reshape(B * To, 6, 2), x[..., :2].reshape(B * To, 6, 2)).reshape(B, To, 6, 6)
        both = pres[..., :, None] * pres[..., None, :] * (1 - torch.eye(6, device=raw.device))
        mind = torch.where(both > 0, d, torch.full_like(d, 3.0)).amin((-1, -2)).clamp(max=3.0)[..., None]
        out = [self.cl_heads[k](hs[:, :To][..., self.lab0 == k]) for k in range(4)]
        F = torch.nn.functional
        return (F.mse_loss(out[0], count) + F.binary_cross_entropy_with_logits(out[1], colors)
                + F.mse_loss(out[2], speed) + F.mse_loss(out[3], mind))

    def module_labels(self):
        return None if self.mod_logits is None else self.mod_logits.detach().argmax(1).cpu().numpy()

    def spatial_penalty(self):
        dist = self.geom.distance()
        if getattr(self, "cross_f", 1.0) != 1.0:
            if self.geom.method == "fixed":
                dist = dist * self.cross
            else:                                   # nodes change place (role_swap ...): clusters = the vertex each node sits at NOW
                lab = torch.as_tensor(self.geom.region_of(self.geom.coords_numpy().astype(np.float64)), device=dist.device)
                dist = dist * (1.0 + (self.cross_f - 1.0) * (lab[:, None] != lab[None, :]).float())
        base = penalty(self.core.effective_recurrent(), dist, self.form, self.gamma, self.eps)
        if self.mod_logits is None:
            return base
        S = torch.softmax(self.mod_logits, 1)
        w = self.core.effective_recurrent().abs()
        pen = self.module_gamma * (w * (1.0 - S @ S.T)).sum() / w.numel()          # weight between neurons of different modules costs
        pen = pen + self.module_ent * (-(S * torch.log(S + 1e-9)).sum(1).mean())    # sharpen the assignment
        pen = pen + self.module_bal * ((S.mean(0) - 1.0 / S.shape[1]) ** 2).sum()   # keep every module in use
        return base + pen
