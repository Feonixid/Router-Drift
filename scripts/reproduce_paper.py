# reproduce_paper.py
#
# Reruns everything reported in the paper - the single-run conditions in
# 4.1-4.3, the separability test in 4.4, the calibrate/replay/EWC comparison
# in 4.5, and both figures. This replaces the old round-by-round scripts as
# the one thing to run; the RNG bug those had (threads racing on init before
# training even started) is fixed here from the start, see methods section.
#
# Kaggle: paste the whole thing in one cell, GPU T4 x2, then go make coffee.
# ~25-35 min.

import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, random, time, threading
import matplotlib.pyplot as plt

# --- setup ---
BASE_SEED = 42
random.seed(BASE_SEED); np.random.seed(BASE_SEED); torch.manual_seed(BASE_SEED)

n_gpus = torch.cuda.device_count()
assert n_gpus >= 2, (
    f"This script expects 2 GPUs but found {n_gpus}. "
    "In Kaggle: Notebook Settings -> Accelerator -> GPU T4 x2."
)
DEVICE0 = torch.device("cuda:0")
DEVICE1 = torch.device("cuda:1")
print(f"Found {n_gpus} GPUs: {torch.cuda.get_device_name(0)} / {torch.cuda.get_device_name(1)}")
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)
try:
    torch.use_deterministic_algorithms(True, warn_only=True)
except TypeError:
    torch.use_deterministic_algorithms(True)

# config. VOCAB_SIZE=150 because domains 0-2 live in [0,50) and domain 3
# (the separability test) lives in [100,150) - disjoint on purpose
VOCAB_SIZE   = 150
CLS_ID       = VOCAB_SIZE
SEQ_LEN      = 32
NUM_CLASSES  = 4
D_MODEL      = 128
N_HEAD       = 4
N_LAYERS     = 3
FFN_DIM      = 256
NUM_EXPERTS  = 4
SAMPLES_PER_DOMAIN = 10000
TEST_SAMPLES = 2000
BATCH_SIZE   = 256
EPOCHS_PER_PHASE = 25
CALIBRATION_EPOCHS = 40
LR           = 3e-4
LAMBDA_AUX   = 0.5
REPLAY_BUFFER_SIZE = 800
EWC_LAMBDAS_SWEEP = [10000.0, 20000.0, 35000.0, 50000.0]
EWC_BEST_LAMBDA = 20000.0
SEEDS = [42, 123, 777]
MARKERS = [5, 15, 25, 35]
DOMAIN_TO_EXPERT = {0: 0, 1: 1, 2: 2, 3: 3}
SNAPSHOT_EVERY = 5

# the three domains, plus a 4th (disjoint vocab) used only for the
# separability test in 4.4
def make_domain0(n, seed):
    rng = np.random.RandomState(seed)
    X = rng.randint(0, 50, size=(n, SEQ_LEN))
    counts = (X >= 25).sum(axis=1)
    y = np.digitize(counts, bins=[13, 16, 19])
    return X, y

def make_domain1(n, seed):
    rng = np.random.RandomState(seed)
    X = rng.randint(0, 50, size=(n, SEQ_LEN))
    y = np.digitize(X[:, 0], bins=[13, 25, 37])
    return X, y

def make_domain2(n, seed):
    rng = np.random.RandomState(seed)
    X = rng.randint(0, 50, size=(n, SEQ_LEN))
    y = np.zeros(n, dtype=np.int64)
    for i in range(n):
        rates = rng.uniform(1, 6, size=4)
        winner = int(np.argmax(rates))
        rates[winner] += 2.0
        counts = [max(1, int(rng.poisson(r))) for r in rates]
        seq = X[i].copy()
        for m_idx, m_id in enumerate(MARKERS):
            for _ in range(counts[m_idx]):
                seq[rng.randint(0, SEQ_LEN)] = m_id
        X[i] = seq
        y[i] = int(np.argmax(counts))
    return X, y

def make_domain3(n, seed):
    rng = np.random.RandomState(seed)
    X = rng.randint(100, 150, size=(n, SEQ_LEN))
    counts = (X >= 125).sum(axis=1)
    y = np.digitize(counts, bins=[13, 16, 19])
    return X, y

DOMAIN_MAKERS = {0: make_domain0, 1: make_domain1, 2: make_domain2, 3: make_domain3}

def to_tensors(X, y):
    return torch.tensor(X, dtype=torch.long), torch.tensor(y, dtype=torch.long)

def make_loader(X, y, batch_size=BATCH_SIZE, shuffle=True, seed=BASE_SEED):
    ds = torch.utils.data.TensorDataset(X, y)
    g = torch.Generator(); g.manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                                        drop_last=True, num_workers=0, generator=g)

print("Generating synthetic domain data (0-3)...")
domain_data = {}
for d in range(4):
    Xtr, ytr = to_tensors(*DOMAIN_MAKERS[d](SAMPLES_PER_DOMAIN, seed=BASE_SEED))
    Xte, yte = to_tensors(*DOMAIN_MAKERS[d](TEST_SAMPLES, seed=BASE_SEED + 999))
    domain_data[d] = dict(Xtr=Xtr, ytr=ytr,
                           train_loader=make_loader(Xtr, ytr, seed=BASE_SEED + d),
                           test_X=Xte, test_y=yte)
DOM_A = [0, 1, 2]
DOM_B = [0, 1, 2, 3]

def make_combined_loader(domains, seed_offset=100):
    Xs = [domain_data[d]['Xtr'] for d in domains]
    ys = [domain_data[d]['ytr'] for d in domains]
    dbs = [torch.full((len(domain_data[d]['Xtr']),), d, dtype=torch.long) for d in domains]
    ds = torch.utils.data.TensorDataset(torch.cat(Xs), torch.cat(ys), torch.cat(dbs))
    g = torch.Generator(); g.manual_seed(BASE_SEED + seed_offset)
    return torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True,
                                        drop_last=True, num_workers=0, generator=g)

# dense baseline + the MoE variant (router with straight-through top-1)
class DenseClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE + 1, D_MODEL)
        self.pos   = nn.Parameter(torch.randn(1, SEQ_LEN + 1, D_MODEL) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=D_MODEL, nhead=N_HEAD,
                                            dim_feedforward=FFN_DIM, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.head = nn.Linear(D_MODEL, NUM_CLASSES)

    def forward(self, x, target_expert=None, return_gates=False):
        b = x.size(0)
        cls = torch.full((b, 1), CLS_ID, dtype=torch.long, device=x.device)
        xin = torch.cat([cls, x], dim=1)
        h = self.encoder(self.embed(xin) + self.pos)
        logits = self.head(h[:, 0, :])
        return (logits, None, None) if return_gates else (logits, None)

class MoEFFN(nn.Module):
    def __init__(self, d_model=D_MODEL, ffn_dim=FFN_DIM, num_experts=NUM_EXPERTS):
        super().__init__()
        self.num_experts = num_experts
        self.router = nn.Linear(d_model, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, ffn_dim), nn.ReLU(), nn.Linear(ffn_dim, d_model))
            for _ in range(num_experts)
        ])

    def forward(self, x, target_expert=None):
        logits = self.router(x)
        soft = F.softmax(logits, dim=-1)
        hard_idx = soft.argmax(dim=-1)
        hard_onehot = F.one_hot(hard_idx, self.num_experts).float()
        gate = hard_onehot + soft - soft.detach()
        expert_outs = torch.stack([e(x) for e in self.experts], dim=-2)
        out = (gate.unsqueeze(-1) * expert_outs).sum(dim=-2)
        aux_loss = None
        if target_expert is not None:
            if isinstance(target_expert, torch.Tensor):
                tgt = target_expert.unsqueeze(1).expand(-1, x.size(1))
            else:
                tgt = torch.full((x.size(0), x.size(1)), target_expert, dtype=torch.long, device=x.device)
            aux_loss = F.cross_entropy(logits.reshape(-1, self.num_experts), tgt.reshape(-1))
        return out, aux_loss, soft.mean(dim=(0, 1))

class MoEEncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(D_MODEL, N_HEAD, batch_first=True)
        self.norm1 = nn.LayerNorm(D_MODEL)
        self.moe = MoEFFN()
        self.norm2 = nn.LayerNorm(D_MODEL)

    def forward(self, x, target_expert=None):
        attn_out, _ = self.self_attn(x, x, x, need_weights=False)
        x = self.norm1(x + attn_out)
        moe_out, aux_loss, gate_dist = self.moe(x, target_expert=target_expert)
        x = self.norm2(x + moe_out)
        return x, aux_loss, gate_dist

class MoERoutedClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB_SIZE + 1, D_MODEL)
        self.pos   = nn.Parameter(torch.randn(1, SEQ_LEN + 1, D_MODEL) * 0.02)
        self.layers = nn.ModuleList([MoEEncoderLayer() for _ in range(N_LAYERS)])
        self.head = nn.Linear(D_MODEL, NUM_CLASSES)

    def forward(self, x, target_expert=None, return_gates=False):
        b = x.size(0)
        cls = torch.full((b, 1), CLS_ID, dtype=torch.long, device=x.device)
        xin = torch.cat([cls, x], dim=1)
        h = self.embed(xin) + self.pos
        total_aux, aux_count = 0.0, 0
        gate_dists = []
        for layer in self.layers:
            h, aux, gate_dist = layer(h, target_expert=target_expert)
            if aux is not None:
                total_aux = total_aux + aux
                aux_count += 1
            gate_dists.append(gate_dist)
        logits = self.head(h[:, 0, :])
        aux_loss = total_aux / aux_count if aux_count > 0 else None
        if return_gates:
            return logits, aux_loss, torch.stack(gate_dists, dim=0).mean(dim=0)
        return logits, aux_loss

    def freeze_router(self):
        for layer in self.layers:
            for p in layer.moe.router.parameters():
                p.requires_grad = False

    def freeze_backbone(self):
        for p in self.embed.parameters():
            p.requires_grad = False
        self.pos.requires_grad = False
        for layer in self.layers:
            for p in layer.self_attn.parameters():
                p.requires_grad = False
            for p in layer.norm1.parameters():
                p.requires_grad = False
            for p in layer.norm2.parameters():
                p.requires_grad = False

@torch.no_grad()
def audit_routing(model, device, domains):
    model.eval()
    table = np.zeros((len(domains), NUM_EXPERTS))
    for i, d in enumerate(domains):
        X = domain_data[d]['test_X'][:512].to(device)
        _, _, gate = model(X, return_gates=True)
        table[i] = gate.cpu().numpy()
    model.train()
    return table

@torch.no_grad()
def evaluate(model, X, y, device, batch_size=512):
    model.eval()
    correct, total = 0, 0
    for i in range(0, len(X), batch_size):
        xb = X[i:i+batch_size].to(device)
        yb = y[i:i+batch_size].to(device)
        logits, _ = model(xb)
        pred = logits.argmax(dim=-1)
        correct += (pred == yb).sum().item()
        total += len(xb)
    return correct / total

def eval_all(model, device, domains):
    return {d: evaluate(model, domain_data[d]['test_X'], domain_data[d]['test_y'], device) for d in domains}

# continual training loop, used for moe_default / freeze_router / freeze_backbone
# / freeze_both, plus the calibration runner for moe_calibrate. track=True
# turns on the per-epoch audit snapshots that feed the lockstep drift figure.
def run_continual(model, device, domains, use_aux, freeze_policy, tag, track=False):
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    hist = {d: [] for d in domains}
    track_list = [] if track else None
    for i, dom in enumerate(domains):
        target_expert = DOMAIN_TO_EXPERT[dom] if use_aux else None
        model.train()
        for ep in range(EPOCHS_PER_PHASE):
            for xb, yb in domain_data[dom]['train_loader']:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                optimizer.zero_grad()
                if use_aux:
                    logits, aux = model(xb, target_expert=target_expert)
                else:
                    logits, aux = model(xb)
                loss = F.cross_entropy(logits, yb)
                if aux is not None:
                    loss = loss + LAMBDA_AUX * aux
                loss.backward()
                optimizer.step()
            if track_list is not None and (ep % SNAPSHOT_EVERY == 0 or ep == EPOCHS_PER_PHASE - 1):
                table = audit_routing(model, device, domains)
                track_list.append((f"phase D{dom}", ep, table.copy()))
        if i == 0 and freeze_policy in ("router", "both") and hasattr(model, "freeze_router"):
            model.freeze_router()
        if i == 0 and freeze_policy in ("backbone", "both") and hasattr(model, "freeze_backbone"):
            model.freeze_backbone()
        if i == 0 and freeze_policy in ("router", "backbone", "both"):
            optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
        accs = eval_all(model, device, domains)
        for d in domains: hist[d].append(accs[d])
        print(f"[{tag}] phase D{dom}: " + ", ".join(f"D{d}={accs[d]:.3f}" for d in domains))
    return hist, model, track_list

def run_calibrate(model, device, domains, tag, seed_tag=""):
    combined_loader = make_combined_loader(domains, seed_offset=100 + len(domains))
    hist, model, _ = run_continual(model, device, domains, use_aux=True, freeze_policy=None,
                                    tag=f"{tag}{seed_tag}[seq]")
    print(f"[{tag}{seed_tag}] freezing backbone, starting stabilized calibration...")
    model.freeze_backbone()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CALIBRATION_EPOCHS)
    model.train()
    last_snapshots = {d: [] for d in domains}
    for ep in range(CALIBRATION_EPOCHS):
        for xb, yb, db in combined_loader:
            xb, yb, db = xb.to(device), yb.to(device), db.to(device)
            optimizer.zero_grad()
            logits, aux = model(xb, target_expert=db.clone())
            loss = F.cross_entropy(logits, yb) + LAMBDA_AUX * aux
            loss.backward(); optimizer.step()
        scheduler.step()
        if ep % SNAPSHOT_EVERY == 0 or ep == CALIBRATION_EPOCHS - 1:
            accs = eval_all(model, device, domains)
            for d in domains:
                hist[d].append(accs[d])
                last_snapshots[d].append(accs[d])
            print(f"[{tag}{seed_tag}][calib] epoch {ep}: " + ", ".join(f"D{d}={accs[d]:.3f}" for d in domains))
    final = {d: float(np.mean(last_snapshots[d][-3:])) for d in domains}
    return hist, model, final

# replay baseline - just mixes in a buffer of old data each phase
def run_dense_replay(model, device, domains, tag, buffer_size=REPLAY_BUFFER_SIZE):
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    hist = {d: [] for d in domains}
    replay_X, replay_y = [], []
    for dom in domains:
        Xcur, ycur = domain_data[dom]['Xtr'], domain_data[dom]['ytr']
        if replay_X:
            X = torch.cat([Xcur] + replay_X, dim=0); y = torch.cat([ycur] + replay_y, dim=0)
        else:
            X, y = Xcur, ycur
        g = torch.Generator(); g.manual_seed(BASE_SEED + 300 + dom)
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X, y), batch_size=BATCH_SIZE,
                                              shuffle=True, drop_last=True, num_workers=0, generator=g)
        model.train()
        for ep in range(EPOCHS_PER_PHASE):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits, _ = model(xb)
                loss = F.cross_entropy(logits, yb)
                loss.backward(); optimizer.step()
        accs = eval_all(model, device, domains)
        for d in domains: hist[d].append(accs[d])
        print(f"[{tag}] phase D{dom}: " + ", ".join(f"D{d}={accs[d]:.3f}" for d in domains))
        idx = torch.randperm(len(Xcur))[:buffer_size]
        replay_X.append(Xcur[idx]); replay_y.append(ycur[idx])
    return {d: hist[d][-1] for d in domains}, hist[0][0]

# EWC - diagonal Fisher, computed from a batch of the domain's own data
# right after finishing it, then penalize moving away from those weights
def compute_fisher(model, X, y, device, n_samples=1000, batch_size=64):
    model.eval()
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    idx = torch.randperm(len(X))[:n_samples]
    Xs, ys = X[idx], y[idx]
    count = 0
    for i in range(0, len(Xs), batch_size):
        xb = Xs[i:i+batch_size].to(device); yb = ys[i:i+batch_size].to(device)
        model.zero_grad()
        loss = F.cross_entropy(model(xb)[0], yb)
        loss.backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                fisher[n] += (p.grad.detach() ** 2) * xb.size(0)
        count += xb.size(0)
    for n in fisher:
        fisher[n] /= max(count, 1)
    model.train(); model.zero_grad()
    return fisher

def ewc_penalty(model, ewc_tasks, lam):
    if not ewc_tasks:
        return 0.0
    total = 0.0
    for (params_star, fisher) in ewc_tasks:
        for n, p in model.named_parameters():
            if n in fisher:
                total = total + (fisher[n] * (p - params_star[n]) ** 2).sum()
    return lam * total

def run_dense_ewc(model, device, domains, lam, tag):
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    hist = {d: [] for d in domains}
    ewc_tasks = []
    d1_own_phase = None
    for dom in domains:
        model.train()
        for ep in range(EPOCHS_PER_PHASE):
            for xb, yb in domain_data[dom]['train_loader']:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = F.cross_entropy(model(xb)[0], yb) + ewc_penalty(model, ewc_tasks, lam)
                loss.backward(); optimizer.step()
        accs = eval_all(model, device, domains)
        for d in domains: hist[d].append(accs[d])
        if dom == 1: d1_own_phase = accs[1]
        print(f"[{tag}] phase D{dom}: " + ", ".join(f"D{d}={accs[d]:.3f}" for d in domains))
        fisher = compute_fisher(model, domain_data[dom]['Xtr'], domain_data[dom]['ytr'], device)
        params_star = {n: p.detach().clone() for n, p in model.named_parameters()}
        ewc_tasks.append((params_star, fisher))
    return hist, d1_own_phase

# all models get built here, one at a time, seed reset before each - this
# is the fix for the RNG race that broke the earlier round scripts. do not
# move any of this construction inside the threads below.
results = {}

torch.manual_seed(BASE_SEED); m_dense = DenseClassifier().to(DEVICE0)
torch.manual_seed(BASE_SEED); m_default = MoERoutedClassifier().to(DEVICE1)
torch.manual_seed(BASE_SEED); m_freeze_router = MoERoutedClassifier().to(DEVICE0)
torch.manual_seed(BASE_SEED); m_freeze_backbone = MoERoutedClassifier().to(DEVICE1)
torch.manual_seed(BASE_SEED); m_freeze_both = MoERoutedClassifier().to(DEVICE0)
torch.manual_seed(SEEDS[0]);  m_calib_s0 = MoERoutedClassifier().to(DEVICE1)
torch.manual_seed(SEEDS[1]);  m_calib_s1 = MoERoutedClassifier().to(DEVICE0)
torch.manual_seed(SEEDS[2]);  m_calib_s2 = MoERoutedClassifier().to(DEVICE1)
torch.manual_seed(SEEDS[0]);  m_replay_s0 = DenseClassifier().to(DEVICE0)
torch.manual_seed(SEEDS[1]);  m_replay_s1 = DenseClassifier().to(DEVICE1)
torch.manual_seed(SEEDS[2]);  m_replay_s2 = DenseClassifier().to(DEVICE0)
torch.manual_seed(BASE_SEED); m_default_4d = MoERoutedClassifier().to(DEVICE1)
torch.manual_seed(BASE_SEED); m_calibrate_4d = MoERoutedClassifier().to(DEVICE0)
torch.manual_seed(BASE_SEED); m_ewc_10000 = DenseClassifier().to(DEVICE1)
torch.manual_seed(BASE_SEED); m_ewc_20000 = DenseClassifier().to(DEVICE0)
torch.manual_seed(BASE_SEED); m_ewc_35000 = DenseClassifier().to(DEVICE1)
torch.manual_seed(BASE_SEED); m_ewc_50000 = DenseClassifier().to(DEVICE0)
torch.manual_seed(SEEDS[0]);  m_ewc_best_s0 = DenseClassifier().to(DEVICE1)
torch.manual_seed(SEEDS[1]);  m_ewc_best_s1 = DenseClassifier().to(DEVICE0)
torch.manual_seed(SEEDS[2]);  m_ewc_best_s2 = DenseClassifier().to(DEVICE1)

t_global = time.time()

def th(target, *args):
    return threading.Thread(target=target, args=args)

def wrap_continual(name, model, device, domains, use_aux, freeze_policy, track=False):
    hist, m, tl = run_continual(model, device, domains, use_aux, freeze_policy, name, track=track)
    results[name] = dict(hist=hist, model=m, track=tl)

def wrap_calibrate(name, model, device, domains, seed_tag=""):
    hist, m, final = run_calibrate(model, device, domains, name, seed_tag=seed_tag)
    results[f"{name}{seed_tag}"] = dict(hist=hist, model=m, final=final)

def wrap_replay(name, model, device, domains):
    final, peak = run_dense_replay(model, device, domains, name)
    results[name] = dict(final=final, peak=peak)

def wrap_ewc_sweep(name, model, device, domains, lam):
    hist, d1own = run_dense_ewc(model, device, domains, lam, name)
    results[name] = dict(hist=hist, d1_own=d1own)

def wrap_ewc_best(name, model, device, domains, lam):
    hist, d1own = run_dense_ewc(model, device, domains, lam, name)
    results[name] = dict(hist=hist, d1_own=d1own)

print("\n=== Round 1/10: dense vs moe_default (with drift tracking) ===")
r1a = th(wrap_continual, "dense", m_dense, DEVICE0, DOM_A, False, None, False)
r1b = th(wrap_continual, "moe_default", m_default, DEVICE1, DOM_A, True, None, True)
r1a.start(); r1b.start(); r1a.join(); r1b.join()

print("\n=== Round 2/10: moe_freeze_router (tracking) vs moe_freeze_backbone ===")
r2a = th(wrap_continual, "moe_freeze_router", m_freeze_router, DEVICE0, DOM_A, True, "router", True)
r2b = th(wrap_continual, "moe_freeze_backbone", m_freeze_backbone, DEVICE1, DOM_A, True, "backbone", False)
r2a.start(); r2b.start(); r2a.join(); r2b.join()

print("\n=== Round 3/10: moe_freeze_both vs moe_calibrate seed42 ===")
r3a = th(wrap_continual, "moe_freeze_both", m_freeze_both, DEVICE0, DOM_A, True, "both", False)
r3b = th(wrap_calibrate, "moe_calibrate", m_calib_s0, DEVICE1, DOM_A, "_s42")
r3a.start(); r3b.start(); r3a.join(); r3b.join()

print("\n=== Round 4/10: moe_calibrate seed123 vs seed777 ===")
r4a = th(wrap_calibrate, "moe_calibrate", m_calib_s1, DEVICE0, DOM_A, "_s123")
r4b = th(wrap_calibrate, "moe_calibrate", m_calib_s2, DEVICE1, DOM_A, "_s777")
r4a.start(); r4b.start(); r4a.join(); r4b.join()

print("\n=== Round 5/10: dense_replay seed42 vs seed123 ===")
r5a = th(wrap_replay, "dense_replay_s42", m_replay_s0, DEVICE0, DOM_A)
r5b = th(wrap_replay, "dense_replay_s123", m_replay_s1, DEVICE1, DOM_A)
r5a.start(); r5b.start(); r5a.join(); r5b.join()

print("\n=== Round 6/10: dense_replay seed777 vs moe_default_4d ===")
r6a = th(wrap_replay, "dense_replay_s777", m_replay_s2, DEVICE0, DOM_A)
r6b = th(wrap_continual, "moe_default_4d", m_default_4d, DEVICE1, DOM_B, True, None, False)
r6a.start(); r6b.start(); r6a.join(); r6b.join()

print("\n=== Round 7/10: moe_calibrate_4d vs ewc lambda=10000 ===")
r7a = th(wrap_calibrate, "moe_calibrate_4d", m_calibrate_4d, DEVICE0, DOM_B, "")
r7b = th(wrap_ewc_sweep, "ewc_10000", m_ewc_10000, DEVICE1, DOM_A, EWC_LAMBDAS_SWEEP[0])
r7a.start(); r7b.start(); r7a.join(); r7b.join()

print("\n=== Round 8/10: ewc lambda=20000 vs lambda=35000 ===")
r8a = th(wrap_ewc_sweep, "ewc_20000", m_ewc_20000, DEVICE0, DOM_A, EWC_LAMBDAS_SWEEP[1])
r8b = th(wrap_ewc_sweep, "ewc_35000", m_ewc_35000, DEVICE1, DOM_A, EWC_LAMBDAS_SWEEP[2])
r8a.start(); r8b.start(); r8a.join(); r8b.join()

print("\n=== Round 9/10: ewc lambda=50000 vs ewc_best seed42 ===")
r9a = th(wrap_ewc_sweep, "ewc_50000", m_ewc_50000, DEVICE0, DOM_A, EWC_LAMBDAS_SWEEP[3])
r9b = th(wrap_ewc_best, "ewc_best_s42", m_ewc_best_s0, DEVICE1, DOM_A, EWC_BEST_LAMBDA)
r9a.start(); r9b.start(); r9a.join(); r9b.join()

print("\n=== Round 10/10: ewc_best seed123 vs seed777 ===")
r10a = th(wrap_ewc_best, "ewc_best_s123", m_ewc_best_s1, DEVICE0, DOM_A, EWC_BEST_LAMBDA)
r10b = th(wrap_ewc_best, "ewc_best_s777", m_ewc_best_s2, DEVICE1, DOM_A, EWC_BEST_LAMBDA)
r10a.start(); r10b.start(); r10a.join(); r10b.join()

print(f"\nTotal wall-clock time: {time.time()-t_global:.1f}s")

# report: sections 4.1-4.3 single-run numbers
print("\n" + "="*80)
print("SECTIONS 4.1-4.3: single-run forgetting numbers (Domain 0)")
print("=" * 80)
for name in ["dense", "moe_default", "moe_freeze_router", "moe_freeze_backbone", "moe_freeze_both"]:
    h = results[name]['hist'][0]
    print(f"{name:<22} after D0={h[0]:.3f}  after D1={h[1]:.3f}  after D2={h[2]:.3f}  "
          f"forgetting={h[0]-h[2]:.3f}")

# report: separability test (section 4.4)
print("\n" + "="*80)
print("SECTION 4.4: separability test")
print("=" * 80)
model_4d_default = results['moe_default_4d']['model']
model_4d_calib = results['moe_calibrate_4d']['model']
dev4d_a = next(model_4d_default.parameters()).device
dev4d_b = next(model_4d_calib.parameters()).device
t_default_4d = audit_routing(model_4d_default, dev4d_a, DOM_B)
t_calib_4d = audit_routing(model_4d_calib, dev4d_b, DOM_B)
print("moe_default_4d final audit:")
for i, d in enumerate(DOM_B):
    print(f"  D{d}: " + ", ".join(f"e{e}={t_default_4d[i,e]:.3f}" for e in range(NUM_EXPERTS)))
print("moe_calibrate_4d final audit:")
for i, d in enumerate(DOM_B):
    print(f"  D{d}: " + ", ".join(f"e{e}={t_calib_4d[i,e]:.3f}" for e in range(NUM_EXPERTS)))
print(f"D3 (disjoint vocab) home-expert confidence: default={t_default_4d[3,3]:.3f}  "
      f"calibrated={t_calib_4d[3,3]:.3f}")

t_calib_3d = audit_routing(results['moe_calibrate_s42']['model'],
                            next(results['moe_calibrate_s42']['model'].parameters()).device, DOM_A)
print(f"For comparison, moe_calibrate (3-domain) D0/D1 home-expert confidence: "
      f"D0={t_calib_3d[0,0]:.3f}  D1={t_calib_3d[1,1]:.3f}")

# report: table 1 (moe_calibrate, 3 seeds)
print("\n" + "="*80)
print("TABLE 1: moe_calibrate, mean +/- std over 3 seeds")
print("=" * 80)
calib_d0 = [results[f'moe_calibrate_s{s}']['final'][0] for s in SEEDS]
calib_d1 = [results[f'moe_calibrate_s{s}']['final'][1] for s in SEEDS]
calib_d2 = [results[f'moe_calibrate_s{s}']['final'][2] for s in SEEDS]
print(f"D0: {np.mean(calib_d0):.3f} +/- {np.std(calib_d0):.3f}")
print(f"D1: {np.mean(calib_d1):.3f} +/- {np.std(calib_d1):.3f}")
print(f"D2: {np.mean(calib_d2):.3f} +/- {np.std(calib_d2):.3f}")

# report: ewc bisection + table 2 + figure 1 + figure 2
print("\n" + "="*80)
print("EWC BISECTION SWEEP")
print("=" * 80)
for lam in EWC_LAMBDAS_SWEEP:
    name = f"ewc_{int(lam)}"
    h = results[name]['hist']
    print(f"lambda={lam:>8.0f}  D1 own-phase acc={results[name]['d1_own']:.3f}  "
          f"D0 final={h[0][-1]:.3f}")

replay_d0 = [results[f'dense_replay_s{s}']['final'][0] for s in SEEDS]
replay_d1 = [results[f'dense_replay_s{s}']['final'][1] for s in SEEDS]
replay_d2 = [results[f'dense_replay_s{s}']['final'][2] for s in SEEDS]
replay_peak = [results[f'dense_replay_s{s}']['peak'] for s in SEEDS]

ewc_best_d0 = [results[f'ewc_best_s{s}']['hist'][0][-1] for s in SEEDS]
ewc_best_d1 = [results[f'ewc_best_s{s}']['hist'][1][-1] for s in SEEDS]
ewc_best_d2 = [results[f'ewc_best_s{s}']['hist'][2][-1] for s in SEEDS]

print("\n" + "="*80)
print("TABLE 2: final three-way comparison, mean +/- std over 3 seeds")
print("=" * 80)
print(f"{'method':<20}{'D0':>18}{'D1':>18}{'D2':>18}")
print(f"{'dense_replay':<20}{np.mean(replay_d0):.3f}+/-{np.std(replay_d0):.3f}   "
      f"{np.mean(replay_d1):.3f}+/-{np.std(replay_d1):.3f}   "
      f"{np.mean(replay_d2):.3f}+/-{np.std(replay_d2):.3f}")
print(f"{'ewc (best)':<20}{np.mean(ewc_best_d0):.3f}+/-{np.std(ewc_best_d0):.3f}   "
      f"{np.mean(ewc_best_d1):.3f}+/-{np.std(ewc_best_d1):.3f}   "
      f"{np.mean(ewc_best_d2):.3f}+/-{np.std(ewc_best_d2):.3f}")
print(f"{'moe_calibrate':<20}{np.mean(calib_d0):.3f}+/-{np.std(calib_d0):.3f}   "
      f"{np.mean(calib_d1):.3f}+/-{np.std(calib_d1):.3f}   "
      f"{np.mean(calib_d2):.3f}+/-{np.std(calib_d2):.3f}")

# figures
fig1, ax1 = plt.subplots(1, 1, figsize=(8, 6))
lams = EWC_LAMBDAS_SWEEP
d1own_vals = [results[f"ewc_{int(l)}"]['d1_own'] for l in lams]
d0final_vals = [results[f"ewc_{int(l)}"]['hist'][0][-1] for l in lams]
ax1.plot(lams, d1own_vals, marker='o', label="D1 own-phase acc (plasticity)")
ax1.plot(lams, d0final_vals, marker='s', label="D0 final acc (stability)")
ax1.axhline(0.85, color='red', linestyle=':', label='plasticity floor (0.85)')
ax1.axvline(EWC_BEST_LAMBDA, color='green', linestyle='--', label=f'selected lambda ({int(EWC_BEST_LAMBDA)})')
ax1.set_xscale('log')
ax1.set_xlabel('EWC lambda (log scale)')
ax1.set_ylabel('accuracy')
ax1.set_title('EWC transition zone: stability gained vs plasticity lost')
ax1.legend(fontsize=8)
ax1.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('/kaggle/working/fig_ewc_transition.png', dpi=150)
plt.show()

fig2, ax2 = plt.subplots(1, 1, figsize=(9, 6))
methods = ['dense_replay', 'ewc (best)', 'moe_calibrate']
d0m = [np.mean(replay_d0), np.mean(ewc_best_d0), np.mean(calib_d0)]
d0s = [np.std(replay_d0), np.std(ewc_best_d0), np.std(calib_d0)]
d1m = [np.mean(replay_d1), np.mean(ewc_best_d1), np.mean(calib_d1)]
d1s = [np.std(replay_d1), np.std(ewc_best_d1), np.std(calib_d1)]
d2m = [np.mean(replay_d2), np.mean(ewc_best_d2), np.mean(calib_d2)]
d2s = [np.std(replay_d2), np.std(ewc_best_d2), np.std(calib_d2)]
x = np.arange(3); w = 0.25
ax2.bar(x - w, d0m, w, yerr=d0s, label='D0 (stability)', capsize=4)
ax2.bar(x, d1m, w, yerr=d1s, label='D1 (plasticity)', capsize=4)
ax2.bar(x + w, d2m, w, yerr=d2s, label='D2', capsize=4)
ax2.set_xticks(x); ax2.set_xticklabels(methods)
ax2.axhline(0.25, color='gray', linestyle='--', linewidth=1, label='chance')
ax2.set_ylabel('final accuracy')
ax2.set_title('Final three-way comparison, mean +/- std over 3 seeds')
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('/kaggle/working/fig_final_comparison.png', dpi=150)
plt.show()

# the lockstep drift figure - this is the one that actually needed the
# continuous tracking, everything else above is a snapshot at the end
fig3, ax3 = plt.subplots(1, 1, figsize=(9, 6))
for name, color in [("moe_default", "tab:orange"), ("moe_freeze_router", "tab:green")]:
    tl = results[name]['track']
    if not tl:
        continue
    x_idx = list(range(len(tl)))
    d0_prob = [table[0, 0] for (_, _, table) in tl]
    d1_prob = [table[1, 1] for (_, _, table) in tl]
    ax3.plot(x_idx, d0_prob, marker='.', color=color, linestyle='-', label=f'{name}: D0 -> expert0')
    ax3.plot(x_idx, d1_prob, marker='.', color=color, linestyle='--', label=f'{name}: D1 -> expert1')
n_snap_per_phase = EPOCHS_PER_PHASE // SNAPSHOT_EVERY + 1
ax3.axvline(n_snap_per_phase, color='gray', linestyle=':', label='D0 phase ends / D1 starts')
ax3.axvline(2 * n_snap_per_phase, color='gray', linestyle='--', label='D1 phase ends / D2 starts')
ax3.set_xlabel('snapshot index (every 5 epochs, across all 3 phases)')
ax3.set_ylabel('P(route to home expert)')
ax3.set_title('D0 declining while D1 improves in lockstep, despite a frozen router')
ax3.legend(fontsize=7)
ax3.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('/kaggle/working/fig_lockstep_drift.png', dpi=150)
plt.show()

print("\nDone. Figures saved to /kaggle/working/: fig_ewc_transition.png, "
      "fig_final_comparison.png, fig_lockstep_drift.png")
