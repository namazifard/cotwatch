"""Attention-probe grouping and training (architecture: attention_probe, pinned reference
checkout 9e13410; install it separately, see README). Validation selects among the fixed grid.
"""
import os

GROUP_CAP = 262144
PROTOCOL = {"training": {"seed": 5, "train_iterations": 2000}}


def _probe_cls():
    from attention_probe import AttentionProbe
    return AttentionProbe

def setup_torch():
    import torch
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda")

def make_groups(seqs, ys, device, cap=GROUP_CAP):
    """Length-sorted groups, each padded to its own max and masked like B.
    Returns list of (x fp32, mask, position, y, original_indices)."""
    import torch
    order = sorted(range(len(seqs)), key=lambda i: seqs[i].shape[0])
    groups, cur = [], []
    for i in order:
        L = seqs[i].shape[0]
        if cur and (len(cur) + 1) * max(L, max(seqs[j].shape[0] for j in cur)) > cap:
            groups.append(cur); cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    out = []
    for g in groups:
        Lm = max(seqs[i].shape[0] for i in g)
        H = seqs[g[0]].shape[1]
        x = torch.zeros(len(g), Lm, H, dtype=torch.float32, device=device)
        mask = torch.zeros(len(g), Lm, dtype=torch.float32, device=device)
        pos = torch.zeros(len(g), Lm, dtype=torch.int32, device=device)
        for r, i in enumerate(g):
            L = seqs[i].shape[0]
            x[r, :L] = seqs[i].to(device=device, dtype=torch.float32)
            mask[r, :L] = 1
            pos[r, :L] = torch.arange(L, dtype=torch.int32, device=device)
        y = torch.tensor([ys[i] for i in g], dtype=torch.float32, device=device)
        out.append((x, mask, pos, y, g))
    return out

def train_attempt(groups, N, d_in, cfg, seed, device):
    """One B-style training run (train_probe_iteration, train_lbfgs=False)."""
    import torch
    import torch.nn.functional as F
    AttentionProbe = _probe_cls()
    torch.manual_seed(seed)
    probe = AttentionProbe(d_in, cfg["n_heads"], output_dim=1, hidden_dim=0,
                           use_tanh=False, attn_dropout_p=cfg["attn_dropout_p"])
    probe = probe.to(device, torch.float32)
    opt = torch.optim.AdamW(probe.parameters(), lr=cfg["learning_rate"],
                            weight_decay=cfg["weight_decay"])
    hist, loss, stopped, it = [], float("inf"), False, 0
    for it in range(PROTOCOL["training"]["train_iterations"]):
        opt.zero_grad()
        tot = 0.0
        for x, mask, pos, y, _ in groups:
            out = probe(x, mask, pos)
            l = F.binary_cross_entropy_with_logits(out, y[..., None], reduction="sum")
            (l / N).backward()
            tot += float(l)
        loss = tot / N
        hist.append(loss)
        if len(hist) > 200 and min(hist[:-100]) < min(hist[-100:]):
            stopped = True
        opt.step()                      # B applies the triggering step, then stops
        if stopped:
            break
    return probe, loss, dict(iterations=it + 1, early_stopped=stopped,
                             final_train_loss=loss)

def train_probe(groups, N, d_in, cfg, device):
    """B's train_probe: restart with seed+1 while final loss > 0.5, at most 5 times."""
    seed, attempts = PROTOCOL["training"]["seed"], []
    for k in range(6):
        probe, loss, info = train_attempt(groups, N, d_in, cfg, seed + k, device)
        attempts.append(dict(seed=seed + k, **info))
        if not (loss > 0.5 and k < 5):
            return probe, attempts
        del probe

def predict(probe, groups, n):
    import torch
    probe.eval()
    p = [None] * n
    with torch.no_grad():
        for x, mask, pos, _, idx in groups:
            s = torch.sigmoid(probe(x, mask, pos)[:, 0].float()).cpu().numpy()
            for r, i in enumerate(idx):
                p[i] = float(s[r])
    probe.train()
    return p
