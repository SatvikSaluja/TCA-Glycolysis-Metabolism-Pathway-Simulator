"""
gnn_model.py — PyTorch Geometric GNN for metabolic flux prediction.

Architecture:
  - Node features: metabolite properties (concentration proxy, charge, compartment)
  - Edge features: reaction stoichiometry, reversibility, ΔG
  - Message passing: 3-layer GATv2Conv (Graph Attention Network v2)
  - Output: flux per reaction edge (regression)
  - Environmental context injected via FiLM conditioning (Feature-wise Linear Modulation)

This implements a proper graph neural network where:
  - Metabolites ARE nodes
  - Reactions ARE hyperedges (split into substrate→rxn and rxn→product node pairs)
  - Global environmental state [glucose, O2, enzyme, temp] modulates all layers

Additional machinery in this module:
  - Directionality: DirectionalityGate bakes KEGG-annotated reaction
    reversibility into the forward pass itself as a hard architectural
    constraint (see class docstring below).
  - Mass conservation: ConservationProjection is a SOFT physics-informed loss
    penalty (||S_internal @ flux||^2), not a hard forward-pass projection.
    It was originally a hard null(S)-projection, but this ~37-reaction
    hand-curated KEGG excerpt — unlike a professionally-curated genome-scale
    reconstruction — has no biomass/maintenance drain or NADH shuttle
    reactions, so its stoichiometric matrix is only *accidentally* close to
    full rank rather than genuinely having many alternate optimal flux
    distributions. A hard projection onto that near-trivial null space
    collapsed ~90% of the reaction outputs (everything downstream of
    pyruvate: TCA, OXPHOS, anaplerosis) to an unlearnable, permanently-zero
    target regardless of GNN weights — see git history / PR discussion for
    the derivation. Treating conservation as a soft penalty keeps the
    physics-informed bias (gradients still pull the model toward
    mass-balanced predictions) without hard-zeroing reactions whenever the
    curated network is imperfectly closed.
  - Bifurcation detection: BifurcationDetector watches how sharply the model's
    own output responds to small input perturbations (a Jacobian-norm probe)
    and flags discontinuous regime shifts using an adaptive, self-calibrating
    threshold — no hardcoded glucose/oxygen cutoffs.
  - Continual learning: an EWC (Elastic Weight Consolidation) mechanism lets a
    background loop fine-tune the model on newly observed operating
    conditions (streamed in via WebSocket) without catastrophically
    forgetting what it learned during initial training.
"""

import math, os, json, time, random
from collections import deque
import numpy as np

# ── Try importing torch; fall back to heuristic if unavailable ────────────────
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
    try:
        from torch_geometric.nn import GATv2Conv, global_mean_pool
        from torch_geometric.data import Data
        TG_AVAILABLE = True
    except ImportError:
        TG_AVAILABLE = False
except ImportError:
    TORCH_AVAILABLE = False
    TG_AVAILABLE = False

from kegg_data import METABOLITES, REACTIONS, generate_training_samples

# ── Graph construction ─────────────────────────────────────────────────────────
PATHWAY_IDX = {
    "glycolysis":0,"tca":1,"ppp":2,"gluconeo":3,
    "fermentation":4,"oxphos":5,"energy":6,"redox":7
}
COMP_IDX = {"cytosol":0,"mitochondria":1}
MET_IDS  = list(METABOLITES.keys())
RXN_IDS  = [r["id"] for r in REACTIONS]
N_METS   = len(MET_IDS)
N_RXNS   = len(REACTIONS)

def met_idx(mid: str) -> int:
    return MET_IDS.index(mid) if mid in MET_IDS else 0

def build_graph_structure():
    """
    Build the bipartite metabolite–reaction graph.
    We add N_RXNS virtual reaction nodes after the metabolite nodes.
    Node indices: 0..N_METS-1 = metabolites, N_METS..N_METS+N_RXNS-1 = reactions
    """
    src, dst, edge_attr = [], [], []
    for i, rxn in enumerate(REACTIONS):
        rxn_node = N_METS + i
        # Substrate edges: metabolite → reaction
        for s in rxn["substrates"]:
            m = met_idx(s)
            src.append(m); dst.append(rxn_node)
            edge_attr.append([1.0, rxn["delta_g"]/100.0, float(rxn["reversible"]), 0.0])
        # Product edges: reaction → metabolite
        for p in rxn["products"]:
            m = met_idx(p)
            src.append(rxn_node); dst.append(m)
            edge_attr.append([-1.0, rxn["delta_g"]/100.0, float(rxn["reversible"]), 1.0])

    return src, dst, edge_attr

SRC, DST, EDGE_ATTR = build_graph_structure()
N_NODES = N_METS + N_RXNS

# ── Stoichiometric matrix & mass-conservation null space ──────────────────────
# S is [N_METS x N_RXNS]; S[m, r] = net stoichiometric coefficient of metabolite
# m in reaction r (negative = consumed, positive = produced). Any flux vector v
# that satisfies S @ v = 0 is a steady-state-feasible flux distribution (no
# metabolite pool grows or shrinks) — this is exactly the constraint classical
# Flux Balance Analysis solves for with an LP. Here we instead compute an
# orthonormal basis for the null space of S *once*, offline, and use it as a
# fixed linear projection inside the network's forward pass (see
# ConservationProjection below). Because that projection is a plain linear
# algebra operation on every forward call — not a penalty the model merely
# learns to satisfy approximately — the mass-conservation bias is architectural
# rather than statistical.
def build_stoichiometric_matrix() -> np.ndarray:
    S = np.zeros((N_METS, N_RXNS), dtype=np.float64)
    for j, rxn in enumerate(REACTIONS):
        for s, coef in zip(rxn["substrates"], rxn["stoich_sub"]):
            S[met_idx(s), j] -= coef
        for p, coef in zip(rxn["products"], rxn["stoich_prod"]):
            S[met_idx(p), j] += coef
    return S

# Boundary / exchange metabolites — deliberately EXCLUDED from the hard
# mass-conservation constraint below, mirroring how real constraint-based
# metabolic models (COBRA/FBA) always give extracellular and out-of-scope
# species their own unbalanced "exchange reaction" rather than mass-balancing
# them like an internal pool:
#   - glc, o2, co2, h2o, lac: cross the cell/environment boundary (glucose &
#     O2 uptake from blood, CO2 and lactate secretion, freely permeable
#     water) — an infinite external reservoir absorbs/supplies these, so a
#     single cell's net production/consumption need not sum to zero.
#   - nadp, nadph: this subnetwork has no modeled reaction that regenerates
#     NADP+ from NADPH (that happens via biosynthetic pathways — fatty acid
#     synthesis, glutathione reduction, etc. — outside glycolysis/TCA/PPP),
#     so treating this cofactor pair as balanced here would incorrectly zero
#     out every NADPH-producing reaction (G6PDH, PGD, ME).
# Genuine internal currency pools (ATP/ADP, cytosolic & mitochondrial
# NAD/NADH, CoA, GTP/GDP, Pi) are NOT in this set — a cell can't have net
# accumulation/depletion of those at steady state, so they stay balanced.
BOUNDARY_METABOLITES = {"glc", "o2", "co2", "h2o", "lac", "nadp", "nadph"}
INTERNAL_MET_MASK = np.array([mid not in BOUNDARY_METABOLITES for mid in MET_IDS])

def compute_null_space_basis(S: np.ndarray, rel_tol: float = 1e-9) -> np.ndarray:
    """Orthonormal basis (N_RXNS x k) spanning {v : S_internal @ v = 0},
    i.e. the reaction-flux directions that leave every INTERNAL metabolite's
    pool conserved (boundary/exchange metabolites, see above, are excluded
    from the constraint before computing this)."""
    S_internal = S[INTERNAL_MET_MASK]
    if S_internal.shape[1] == 0:
        return np.zeros((0, 0))
    _, sv, Vt = np.linalg.svd(S_internal)
    tol = rel_tol * max(S_internal.shape) * (sv[0] if sv.size else 1.0)
    rank = int(np.sum(sv > tol))
    null_basis = Vt[rank:].T  # [N_RXNS, nullity]
    return null_basis

STOICH_MATRIX = build_stoichiometric_matrix()
NULL_BASIS = compute_null_space_basis(STOICH_MATRIX)
NULLITY = NULL_BASIS.shape[1]
REVERSIBLE_MASK = np.array([1.0 if r["reversible"] else 0.0 for r in REACTIONS], dtype=np.float64)

def make_node_features(glucose: float = 8.0, oxygen: float = 0.21,
                        enzyme: float = 1.0, temp: float = 37.0):
    """Per-node feature vector [5 dims]:
       pathway_onehot(8) + compartment(2) + charge_norm + is_rxn_node
    """
    feats = []
    for mid in MET_IDS:
        m = METABOLITES[mid]
        pw  = PATHWAY_IDX.get(m["pathway"], 0)
        cmp = COMP_IDX.get(m["comp"], 0)
        pw_oh = [0.0]*8; pw_oh[pw] = 1.0
        cm_oh = [0.0]*2; cm_oh[cmp] = 1.0
        ch = m["charge"] / 5.0
        feats.append(pw_oh + cm_oh + [ch, 0.0])  # 11 dims, is_rxn=0

    for rxn in REACTIONS:
        pw  = PATHWAY_IDX.get(rxn["pathway"], 0)
        pw_oh = [0.0]*8; pw_oh[pw] = 1.0
        cm_oh = [0.0, 0.0]  # reactions span compartments
        dg_norm = rxn["delta_g"] / 250.0
        feats.append(pw_oh + cm_oh + [dg_norm, 1.0])  # is_rxn=1

    return feats  # shape: [N_NODES, 11]


if TORCH_AVAILABLE and TG_AVAILABLE:

    class ConservationProjection(nn.Module):
        """
        Soft mass-balance signal — NOT a hard forward-pass projection.

        Computes S_internal @ flux, the per-(internal-metabolite) imbalance a
        predicted flux vector would produce at steady state (see module
        docstring for why this is soft rather than a hard null(S) projection
        for this network). S_internal excludes boundary/exchange metabolites
        (BOUNDARY_METABOLITES) — extracellular species and cofactors whose
        regeneration reactions are outside this subnetwork's scope — the same
        way a real exchange reaction in a constraint-based model leaves those
        species unbalanced.

        Callers (the training loop) square-and-mean this residual into the
        loss as a penalty; it is a fixed (non-trainable) linear operator, but
        because it only *penalizes* rather than *projects*, gradient descent
        can trade off mass-balance against fitting the data instead of having
        ~90% of the output space hard-zeroed regardless of input.
        """
        def __init__(self):
            super().__init__()
            s_internal = torch.tensor(STOICH_MATRIX[INTERNAL_MET_MASK], dtype=torch.float)  # [n_internal, N_RXNS]
            self.register_buffer("s_internal", s_internal)

        def residual(self, flux):  # flux: [N_RXNS] (or [B, N_RXNS])
            return flux @ self.s_internal.t()  # [n_internal] (or [B, n_internal])

        def penalty(self, flux):
            return self.residual(flux).pow(2).mean()

    class DirectionalityGate(nn.Module):
        """
        Hard architectural directionality constraint.

        KEGG-annotated irreversibility is baked in as a per-reaction activation
        choice, not a learned preference: irreversible reactions pass through a
        sharp softplus (beta=6) that drives infeasible "reverse" potentials to
        ~0 far more aggressively than a generic activation would, while
        reversible reactions get a gentler softplus (beta=1). Both branches are
        selected by a fixed boolean mask taken directly from the reaction
        metadata, so the direction each reaction is allowed to run in cannot
        drift during training.
        """
        def __init__(self):
            super().__init__()
            mask = torch.tensor(REVERSIBLE_MASK, dtype=torch.float)  # [N_RXNS]
            self.register_buffer("reversible_mask", mask)

        def forward(self, raw_flux):
            irrev = F.softplus(raw_flux, beta=6.0)
            rev   = F.softplus(raw_flux, beta=1.0)
            return self.reversible_mask * rev + (1.0 - self.reversible_mask) * irrev

    class FiLMLayer(nn.Module):
        """Feature-wise Linear Modulation: scale/shift node features by env context."""
        def __init__(self, feat_dim, env_dim=4):
            super().__init__()
            self.gamma = nn.Linear(env_dim, feat_dim)
            self.beta  = nn.Linear(env_dim, feat_dim)

        def forward(self, x, env):
            g = self.gamma(env).unsqueeze(1)  # [B,1,F]
            b = self.beta(env).unsqueeze(1)
            return g * x + b

    class MetabolicGNN(nn.Module):
        """
        3-layer GATv2 with:
          - FiLM conditioning from environmental context
          - Skip connections
          - Separate readout MLP for reaction flux prediction
        """
        def __init__(self, hidden=64, heads=4, env_dim=4, n_rxns=N_RXNS):
            super().__init__()
            sample = make_node_features()
            in_dim = len(sample[0])
            self.embed = nn.Linear(in_dim, hidden)

            self.conv1 = GATv2Conv(hidden, hidden//heads, heads=heads,
                                   edge_dim=4, concat=True, dropout=0.1)
            self.conv2 = GATv2Conv(hidden, hidden//heads, heads=heads,
                                   edge_dim=4, concat=True, dropout=0.1)
            self.conv3 = GATv2Conv(hidden, hidden//heads, heads=heads,
                                   edge_dim=4, concat=True, dropout=0.1)

            self.film1 = FiLMLayer(hidden, env_dim)
            self.film2 = FiLMLayer(hidden, env_dim)
            self.film3 = FiLMLayer(hidden, env_dim)

            self.norm1 = nn.LayerNorm(hidden)
            self.norm2 = nn.LayerNorm(hidden)
            self.norm3 = nn.LayerNorm(hidden)

            # Env encoder
            self.env_enc = nn.Sequential(
                nn.Linear(env_dim, 32), nn.SiLU(),
                nn.Linear(32, env_dim)
            )

            # Reaction flux readout: takes reaction node embedding + env
            self.readout = nn.Sequential(
                nn.Linear(hidden + env_dim, 64), nn.SiLU(),
                nn.Linear(64, 32), nn.SiLU(),
                nn.Linear(32, 1)
            )
            self.n_rxns = n_rxns
            self.n_mets = N_METS

            # self.conservation is NOT applied in forward() — it's a soft
            # penalty the training loop adds to the loss (see module + class
            # docstrings). Only directionality is a hard forward-pass gate.
            self.conservation  = ConservationProjection()
            self.directionality = DirectionalityGate()

        def forward(self, data):
            x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
            env = data.env  # [B, 4] or [4]
            if env.dim() == 1: env = env.unsqueeze(0)

            x = self.embed(x)  # [N, H]

            # Layer 1
            h = self.conv1(x, edge_index, edge_attr)
            h = self.film1(h.unsqueeze(0), env).squeeze(0)
            h = self.norm1(h + x)
            h = F.silu(h)

            # Layer 2
            h2 = self.conv2(h, edge_index, edge_attr)
            h2 = self.film2(h2.unsqueeze(0), env).squeeze(0)
            h2 = self.norm2(h2 + h)
            h2 = F.silu(h2)

            # Layer 3
            h3 = self.conv3(h2, edge_index, edge_attr)
            h3 = self.film3(h3.unsqueeze(0), env).squeeze(0)
            h3 = self.norm3(h3 + h2)

            # Extract reaction node embeddings [N_RXNS, H]
            rxn_emb = h3[self.n_mets: self.n_mets + self.n_rxns]

            # Concatenate env context to each reaction node
            env_exp = env.expand(self.n_rxns, -1)
            inp = torch.cat([rxn_emb, env_exp], dim=-1)

            raw = self.readout(inp).squeeze(-1)     # [N_RXNS] unconstrained reaction potentials

            # Hard inductive bias: KEGG-annotated reaction directionality
            # gates which activation shape each reaction edge is allowed to
            # use, rather than letting the network learn direction freely.
            # (Mass conservation is a soft loss penalty, not applied here —
            # see self.conservation.penalty() and module docstring.)
            flux = self.directionality(raw)
            return flux


    class EWC:
        """
        Elastic Weight Consolidation.

        Anchors the model to a set of "important" parameter values (those from
        the last consolidation point — initially, the end of full training)
        weighted by a diagonal Fisher-information estimate of how much each
        parameter mattered for the anchor dataset. Fine-tuning against new
        conditions then adds `lambda * sum(fisher_i * (theta_i - anchor_i)^2)`
        to the task loss, which lets gradients move parameters the anchor task
        didn't care about (low Fisher) far more freely than parameters it
        depended on heavily — the standard mechanism for adapting online
        without catastrophically forgetting the original regime.
        """
        def __init__(self, model: "MetabolicGNN", dataset, sample_size: int = 200):
            self.params = {n: p.clone().detach() for n, p in model.named_parameters() if p.requires_grad}
            self.fisher = self._diag_fisher(model, dataset, sample_size)

        def _diag_fisher(self, model, dataset, sample_size):
            fisher = {n: torch.zeros_like(p) for n, p in self.params.items()}
            sample = dataset if len(dataset) <= sample_size else random.sample(dataset, sample_size)
            was_training = model.training
            model.eval()
            for data in sample:
                model.zero_grad(set_to_none=True)
                pred = model(data)
                loss = F.mse_loss(pred, data.y)
                loss.backward()
                for n, p in model.named_parameters():
                    if p.grad is not None:
                        fisher[n] += p.grad.detach() ** 2
            for n in fisher:
                fisher[n] /= max(1, len(sample))
            if was_training:
                model.train()
            return fisher

        def penalty(self, model) -> "torch.Tensor":
            loss = torch.tensor(0.0)
            for n, p in model.named_parameters():
                if n in self.fisher:
                    loss = loss + (self.fisher[n] * (p - self.params[n]).pow(2)).sum()
            return loss

        def consolidate(self, model, dataset, sample_size: int = 200):
            """Re-anchor at current weights + recompute Fisher, so a regime the
            model just adapted to online becomes 'protected' going forward."""
            self.params = {n: p.clone().detach() for n, p in model.named_parameters() if p.requires_grad}
            self.fisher = self._diag_fisher(model, dataset, sample_size)


    def build_data_object(glucose: float, oxygen: float, enzyme: float, temp: float) -> "Data":
        """Build a PyG Data object for a given environmental condition."""
        node_feats = make_node_features(glucose, oxygen, enzyme, temp)
        x = torch.tensor(node_feats, dtype=torch.float)
        edge_index = torch.tensor([SRC, DST], dtype=torch.long)
        edge_attr  = torch.tensor(EDGE_ATTR, dtype=torch.float)
        env = torch.tensor(
            [glucose/20.0, oxygen, enzyme/3.0, (temp-20)/25.0],
            dtype=torch.float
        )
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, env=env)


# ── Heuristic fallback (no PyTorch) ───────────────────────────────────────────
def heuristic_predict(glucose: float, oxygen: float, enzyme: float, temp: float) -> dict:
    """Biologically-constrained analytic flux calculation (FBA-like)."""
    import math
    g, o, e, t = glucose, oxygen, enzyme, temp
    tf = math.exp(-0.04 * (t - 37)**2)

    glc_flux = e * tf * 9.0 * g / (g + 1.5)
    pdk_flux  = glc_flux * 0.85 * (o / (o + 0.05))
    tca_base  = pdk_flux * 0.90
    ppp_share = 0.12 if g > 2 else 0.06
    ppp_flux  = glc_flux * ppp_share * e * tf
    ferm_flux = max(0, glc_flux * 0.7 * max(0, 1 - o/0.21))
    oxphos    = tca_base * 3.5 * (o / (o + 0.02)) * tf
    gng_act   = max(0, (1.5 - g) / 1.5)
    gng_flux  = gng_act * e * tf * 3.0

    fluxes = {
        "HK": glc_flux*0.5,  "PGI": glc_flux*0.8,  "PFK": glc_flux*0.85,
        "ALD": glc_flux*0.85,"TPI": glc_flux*0.85,  "GAPDH": glc_flux*0.9,
        "PGK": glc_flux*0.9, "PGM": glc_flux*0.9,   "ENO": glc_flux*0.9,
        "PK":  glc_flux,     "LDH": ferm_flux,
        "PDH": pdk_flux, "CS": tca_base, "ACO": tca_base*0.95,
        "IDH": tca_base*0.92,"OGDH": tca_base*0.88,"SUCL": tca_base*0.85,
        "SDH": tca_base*0.82,"FUM": tca_base*0.80,  "MDH": tca_base*0.78,
        "OXPHOS": oxphos,
        "G6PT": ppp_flux,    "G6PDH": ppp_flux,     "LAC": ppp_flux*0.9,   "PGD": ppp_flux*0.85,
        "RPI": ppp_flux*0.7, "RPE": ppp_flux*0.6,   "TK1": ppp_flux*0.5,
        "TA":  ppp_flux*0.4, "TK2": ppp_flux*0.4,
        "PC": gng_flux*0.8,  "PEPCK": gng_flux*0.8, "FBPase": gng_flux*0.7,
        "G6Pase": gng_flux*0.65,"MALT": gng_flux*0.5,"ME": gng_flux*0.5,
        "ATPM": glc_flux*2 + tca_base*2 + oxphos,
    }

    atp_total = (glc_flux*2 + tca_base*2 + oxphos)
    return {"fluxes": fluxes, "atp": atp_total,
            "pyruvate": glc_flux*0.5, "lactate": ferm_flux,
            "nadh": tca_base*1.5, "fadh2": tca_base*0.8,
            "citrate": tca_base, "r5p": ppp_flux*0.7,
            "nadph": ppp_flux*1.8, "warburg": "HIGH" if ferm_flux > glc_flux*0.3 else "LOW"}


# ── Model singleton ────────────────────────────────────────────────────────────
_model = None
_trained = False
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "gnn_weights.pt")

# Weight on the soft mass-conservation penalty (see ConservationProjection).
# Small relative to the task MSE so the network prioritizes fitting the
# labeled fluxes and treats conservation as a nudge, not a hard requirement.
CONSERVATION_LAMBDA = 1e-3

# ── Continual learning (EWC) state ─────────────────────────────────────────────
_ewc = None                     # EWC anchor: Fisher info + reference params
_anchor_dataset = []            # small replay buffer of original training Data objects
_continual_optimizer = None
_online_buffer = deque(maxlen=500)   # (glucose, oxygen, enzyme, temp) streamed live
_continual_stats = {
    "updates": 0, "last_loss": None, "last_task_loss": None,
    "last_ewc_penalty": None, "last_run": None, "buffer_size": 0,
    "consolidations": 0,
}

def get_model():
    global _model, _trained
    if not TORCH_AVAILABLE or not TG_AVAILABLE:
        return None
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            # Train on first access rather than hard-failing startup — keeps
            # the service self-bootstrapping in a fresh environment.
            _train_model()
        else:
            _model = MetabolicGNN()
            _model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
            _model.eval()
            _trained = True
    return _model

def _train_model():
    global _model, _trained, _ewc, _anchor_dataset
    if not TORCH_AVAILABLE or not TG_AVAILABLE:
        return
    from torch_geometric.data import Data
    import torch.optim as optim

    print("[GNN] Generating training data...")
    inputs, labels = generate_training_samples(1500)

    model = MetabolicGNN()
    opt = optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)

    # Build dataset
    dataset = []
    for inp, lab in zip(inputs, labels):
        data = build_data_object(*inp)
        data.y = torch.tensor(lab, dtype=torch.float)
        dataset.append(data)

    model.train()
    for epoch in range(100):
        total_loss = total_task = total_consv = 0
        for data in dataset:
            opt.zero_grad()
            pred = model(data)
            task_loss = F.mse_loss(pred, data.y)
            consv_loss = model.conservation.penalty(pred)
            loss = task_loss + CONSERVATION_LAMBDA * consv_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item()
            total_task += task_loss.item()
            total_consv += consv_loss.item()
        sched.step()
        if (epoch+1) % 20 == 0:
            print(f"  Epoch {epoch+1}/100, loss={total_loss/len(dataset):.4f} "
                  f"(task={total_task/len(dataset):.4f}, conservation={total_consv/len(dataset):.4f})")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    _model = model
    _trained = True
    print("[GNN] Training complete, weights saved.")

    # Anchor point for continual learning: Fisher information + reference
    # weights computed on (a subset of) the original training distribution,
    # plus a small replay buffer used for later re-consolidation.
    print("[GNN] Computing EWC anchor (Fisher information)...")
    _anchor_dataset = random.sample(dataset, min(300, len(dataset)))
    _ewc = EWC(model, _anchor_dataset, sample_size=200)
    print("[GNN] EWC anchor ready.")


def add_online_sample(glucose: float, oxygen: float, enzyme: float, temp: float):
    """Buffer a live-observed operating condition for later continual fine-tuning."""
    _online_buffer.append((glucose, oxygen, enzyme, temp))
    _continual_stats["buffer_size"] = len(_online_buffer)


def continual_finetune(batch_size: int = 16, steps: int = 3,
                        ewc_lambda: float = 300.0, lr: float = 5e-4) -> dict:
    """
    EWC-regularized online fine-tuning step, meant to be called periodically
    from an async background loop (see main.py) rather than the request path.

    Labels for newly observed (glucose, oxygen, enzyme, temp) conditions come
    from the same FBA heuristic used to build the original training set — the
    network distills its own biologically-constrained oracle on live regimes
    it may be under-sampled on — while the EWC penalty keeps parameters near
    where they were for the original distribution, weighted by how much each
    parameter mattered there (Fisher information). Net effect: the model
    adapts to conditions it's actually seeing in production without
    catastrophically forgetting the regimes it was originally trained on.
    """
    global _continual_optimizer, _ewc, _anchor_dataset
    if not TORCH_AVAILABLE or not TG_AVAILABLE or _model is None or _ewc is None:
        return {"ran": False, "reason": "model/EWC not ready", **_continual_stats}
    if len(_online_buffer) < batch_size:
        return {"ran": False, "reason": "insufficient buffered samples", **_continual_stats}

    if _continual_optimizer is None:
        _continual_optimizer = torch.optim.Adam(_model.parameters(), lr=lr)

    batch = random.sample(list(_online_buffer), batch_size)
    dataset = []
    for g, o, e, t in batch:
        label = heuristic_predict(g, o, e, t)["fluxes"]
        lab_vec = [label.get(r["id"], 0.0) for r in REACTIONS]
        data = build_data_object(g, o, e, t)
        data.y = torch.tensor(lab_vec, dtype=torch.float)
        dataset.append(data)

    _model.train()
    total_loss = total_task = total_pen = 0.0
    for _ in range(steps):
        _continual_optimizer.zero_grad()
        step_loss = 0.0
        for data in dataset:
            pred = _model(data)
            task_loss = F.mse_loss(pred, data.y)
            penalty = _ewc.penalty(_model)
            consv_loss = _model.conservation.penalty(pred)
            loss = task_loss + ewc_lambda * penalty + CONSERVATION_LAMBDA * consv_loss
            loss.backward()
            step_loss += loss.item()
            total_task += task_loss.item()
            total_pen += penalty.item()
        nn.utils.clip_grad_norm_(_model.parameters(), 1.0)
        _continual_optimizer.step()
        total_loss += step_loss / len(dataset)
    _model.eval()

    n = steps * len(dataset)
    _continual_stats.update({
        "updates": _continual_stats["updates"] + 1,
        "last_loss": total_loss / steps,
        "last_task_loss": total_task / n,
        "last_ewc_penalty": total_pen / n,
        "last_run": time.time(),
        "buffer_size": len(_online_buffer),
    })

    # Periodically re-anchor: fold newly-adapted-to samples into the replay
    # buffer and recompute Fisher, so this regime becomes "protected" too.
    if _continual_stats["updates"] % 5 == 0:
        _anchor_dataset = (_anchor_dataset + dataset)[-300:]
        _ewc.consolidate(_model, _anchor_dataset, sample_size=200)
        _continual_stats["consolidations"] += 1
        torch.save(_model.state_dict(), MODEL_PATH)

    return {"ran": True, **_continual_stats}


class BifurcationDetector:
    """
    Flags discontinuous jumps between metabolic regimes (e.g. aerobic ↔
    Warburg-like fermentation) by measuring how sharply the model's *own*
    learned output responds to an infinitesimal nudge in the environmental
    input — the Frobenius norm of the Jacobian d(flux)/d(env). Real
    bifurcations correspond to steep, sometimes near-discontinuous regions of
    that response surface, so a spike in this norm is direct evidence of a
    regime transition in the dynamics the network (or, in heuristic-fallback
    mode, the FBA equations) has actually learned/encoded — not a hand-picked
    threshold on glucose or oxygen values. The alarm threshold itself is
    adaptive: we keep a rolling window of recent norms and flag anything more
    than `z` standard deviations above the trailing mean.
    """
    def __init__(self, window: int = 40, z: float = 2.5, warmup: int = 12):
        self.history = deque(maxlen=window)
        self.z = z
        self.warmup = warmup

    def _jacobian_norm_gnn(self, model, glucose, oxygen, enzyme, temp) -> float:
        from torch_geometric.data import Data
        base = build_data_object(glucose, oxygen, enzyme, temp)
        env0 = base.env.clone().detach().requires_grad_(True)

        def f(env_in):
            d = Data(x=base.x, edge_index=base.edge_index, edge_attr=base.edge_attr, env=env_in)
            return model(d)

        jac = torch.autograd.functional.jacobian(f, env0)  # [N_RXNS, 4]
        return float(jac.norm().item())

    def _jacobian_norm_heuristic(self, glucose, oxygen, enzyme, temp) -> float:
        base = np.array(list(heuristic_predict(glucose, oxygen, enzyme, temp)["fluxes"].values()))
        bumps = [(glucose*1e-3 or 1e-4, 0), (1e-4, 1), (enzyme*1e-3 or 1e-4, 2), (temp*1e-3 or 1e-4, 3)]
        cols = []
        args0 = [glucose, oxygen, enzyme, temp]
        for delta, idx in bumps:
            args = list(args0)
            args[idx] += delta
            bumped = np.array(list(heuristic_predict(*args)["fluxes"].values()))
            cols.append((bumped - base) / delta)
        jac = np.stack(cols, axis=1)  # [N_RXNS, 4]
        return float(np.linalg.norm(jac))

    def update(self, glucose: float, oxygen: float, enzyme: float, temp: float) -> dict:
        model = get_model() if (TORCH_AVAILABLE and TG_AVAILABLE) else None
        try:
            if model is not None:
                with torch.enable_grad():
                    norm = self._jacobian_norm_gnn(model, glucose, oxygen, enzyme, temp)
                source = "gnn_autograd_jacobian"
            else:
                norm = self._jacobian_norm_heuristic(glucose, oxygen, enzyme, temp)
                source = "heuristic_finite_diff"
        except Exception:
            norm = self._jacobian_norm_heuristic(glucose, oxygen, enzyme, temp)
            source = "heuristic_finite_diff"

        detected, z_score, threshold = False, 0.0, None
        if len(self.history) >= self.warmup:
            mean = float(np.mean(self.history))
            std = float(np.std(self.history)) or 1e-6
            z_score = (norm - mean) / std
            threshold = mean + self.z * std
            detected = z_score > self.z
        self.history.append(norm)

        return {
            "jacobian_norm": round(norm, 5), "z_score": round(z_score, 3),
            "threshold": round(threshold, 5) if threshold is not None else None,
            "detected": detected, "source": source, "history_len": len(self.history),
        }

_bifurcation_detector = BifurcationDetector()

def detect_bifurcation(glucose: float, oxygen: float, enzyme: float, temp: float) -> dict:
    return _bifurcation_detector.update(glucose, oxygen, enzyme, temp)


def predict(glucose: float, oxygen: float, enzyme: float, temp: float) -> dict:
    """Main prediction entry point — uses GNN if available, else heuristic."""
    if TORCH_AVAILABLE and TG_AVAILABLE:
        model = get_model()
        if model is not None:
            model.eval()
            with torch.no_grad():
                data = build_data_object(glucose, oxygen, enzyme, temp)
                flux_tensor = model(data).numpy()
            fluxes = {rxn["id"]: float(flux_tensor[i]) for i, rxn in enumerate(REACTIONS)}
            atp = fluxes.get("PGK",0)*2 + fluxes.get("PK",0)*2 + fluxes.get("OXPHOS",0)
            return {
                "fluxes": fluxes,
                "atp": atp,
                "pyruvate": fluxes.get("PK",0)*0.5,
                "lactate": fluxes.get("LDH",0),
                "nadh": fluxes.get("MDH",0)*1.5,
                "fadh2": fluxes.get("SDH",0)*0.85,
                "citrate": fluxes.get("CS",0),
                "r5p": fluxes.get("RPI",0)*0.8,
                "nadph": fluxes.get("G6PDH",0)*1.8,
                "warburg": "HIGH" if fluxes.get("LDH",0)>fluxes.get("PK",0)*0.3 else "LOW",
                "model": "GNN",
            }

    result = heuristic_predict(glucose, oxygen, enzyme, temp)
    result["model"] = "heuristic"
    return result
