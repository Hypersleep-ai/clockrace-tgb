"""Two fitted stages on top of a frozen ClockRace forecast."""
from events import DATA

import torch
from torch import nn
from torch.nn import functional as F

GRAPH = {"review", "myket"}
TYPED = {"forum", "myket"}
WIDTH = 32
LEVELS = 4
CAUSES = 4
FLAGS = (0, 10, 20, 26, 44, 47, 51, 54)


def count_index(name):
    return (0, 10, 18, 20, 23, 26) + ((30, 32, 37) if name in TYPED else ())


def transform_walk(w):
    # Direct mass, shared mass, directional share, individual concentration,
    # effective support, item background, and lift over that background.
    direct, mass, forward, peak, support, bg = w.unbind(-1)
    z = mass.clamp_min(1e-20)
    return torch.stack(
        (
            torch.log1p(1e5 * direct) / 6,
            torch.log1p(1e7 * mass) / 6,
            forward / z,
            peak / z,
            torch.log1p(support) / 4,
            torch.log1p(1e7 * bg) / 6,
            torch.log1p(mass / bg.clamp_min(1e-20)) / 4,
        ),
        -1,
    )


def walk_prior(name, score, r, x, w, valid):
    """Fixed M1 and M1-R rates. Zero offered mass gives bit-identical rates."""
    if name == "review":
        mass = torch.where(x[..., 0] > 0, 0.0, w[..., 1])
        k = score.new_full((len(score), 1), 0.1)
    elif name == "myket":
        mass = 0.09 * w[..., 0] + 0.729 * w[..., 1]
        k = torch.where(r[:, None] == 0, 3.0, 0.3)
    else:
        raise ValueError(name)
    mass = mass.masked_fill(~valid, 0.0)
    total = mass.sum(dim=1, keepdim=True)
    z = torch.logsumexp(score.masked_fill(~valid, -torch.inf), dim=1, keepdim=True)
    offer = z + k.log() + mass.clamp_min(1e-30).log() - total.clamp_min(1e-30).log()
    return torch.where(mass > 0, torch.logaddexp(score, offer), score)


class CounterRace(nn.Module):
    """Count-only challenge. Role exposures, distinct counts, pair, reverse and typed counts."""

    def __init__(self, name, rel_count):
        super().__init__()
        self.register_buffer("columns", torch.tensor(count_index(name)))
        self.node = nn.Linear(2 * len(self.columns), 32)
        self.source = nn.Linear(3, 32)
        self.rel = nn.Embedding(rel_count, 32)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.normal_(self.rel.weight, std=0.15)

    def forward(self, x, g, r):
        a = x.index_select(-1, self.columns)
        f = torch.cat([a * 0.25, (a > 0).float()], -1)
        ctx = self.source(g[:, [0, 8, 10]] * 0.25) + self.rel(r)
        return self.out(self.node(f) + ctx[:, None]).squeeze(-1)


class RaceLevel(nn.Module):
    """Weight four nonlinear projections by their softmax rates."""

    def __init__(self, width=WIDTH, causes=CAUSES):
        super().__init__()
        self.width = width
        self.causes = causes
        self.propose = nn.Linear(width, width + causes)
        self.merge = nn.Linear(width, width, bias=False)
        self.scale = nn.Parameter(torch.tensor(0.35))

    def forward(self, x):
        p, h = self.propose(x).split([self.width, self.causes], -1)
        # One race per candidate. No address learns anything about other rows.
        rate = torch.softmax(h, dim=-1)
        y = F.silu(p).reshape(*p.shape[:-1], self.causes, -1) * (self.causes * rate.unsqueeze(-1))
        return x + self.scale * self.merge(y.flatten(-2))


class DelayedRace(nn.Module):
    def __init__(self, name, rel_count, extra=0):
        super().__init__()
        self.name = name
        self.graph = name in GRAPH
        self.register_buffer("flags", torch.tensor(FLAGS))
        self.node = nn.Linear(56 + len(FLAGS) + (7 if self.graph else 0) + extra, WIDTH)
        self.source = nn.Linear(16, WIDTH)
        self.rel = nn.Embedding(rel_count, WIDTH)
        nn.init.normal_(self.rel.weight, std=0.15)
        self.levels = nn.ModuleList([RaceLevel() for _ in range(LEVELS)])
        self.norm = nn.LayerNorm(WIDTH)
        self.fresh = nn.Linear(WIDTH, 1)
        self.credit = nn.Linear(WIDTH, 1)
        nn.init.zeros_(self.credit.weight)
        nn.init.zeros_(self.credit.bias)
        self.calibration = nn.Parameter(torch.zeros(rel_count))

    def forward(self, x, g, r, anchor, w=None, extra=None):
        pieces = [x * 0.2, (x.index_select(-1, self.flags) > 0).float()]
        if self.graph:
            pieces.append(transform_walk(w))
        if extra is not None:
            pieces.append(extra)
        h = F.silu(self.node(torch.cat(pieces, -1)) + (self.rel(r) + self.source(g * 0.2))[:, None])
        for level in self.levels:
            h = level(h)
        # Normalization is local to the candidate. A known rate remains available
        # on its own route and every added correction starts exactly at zero.
        z = self.norm(h)
        fresh = self.fresh(z).squeeze(-1)
        delta = self.credit(z).squeeze(-1)
        return fresh, anchor * (1.0 + 0.5 * torch.tanh(self.calibration[r, None])) + delta


class Duel(nn.Module):
    def __init__(self, name, rel_count):
        super().__init__()
        self.name = name
        self.counter = CounterRace(name, rel_count)
        self.deep = DelayedRace(name, rel_count)

    def forward(self, x, g, r, anchor, w, valid):
        competitor = self.counter(x, g, r)
        prior = walk_prior(self.name, anchor, r, x, w, valid) if self.name in GRAPH else anchor
        fresh, corrected = self.deep(x, g, r, prior, w)
        return dict(counter=competitor, fresh=fresh, corrected=corrected, prior=prior)


def objective(y, valid, focus):
    # Cross-entropy uses eligible rivals. The second stage masks other true outcomes.
    # Later passes also penalize high-scoring eligible rivals.
    y = y.masked_fill(~valid, -torch.inf)
    pos = y[:, :1]
    result = (torch.logsumexp(y, 1) - pos[:, 0]).mean()
    if focus:
        pressure = torch.sigmoid((y[:, 1:] - pos) * 2.0)
        result = result + focus * (1.0 - (1.0 + pressure.sum(1)).reciprocal()).mean()
    return result

GROUPS = 4
DEPTH = {"flight", "review"}


def opportunities(x):
    # Prior pair, other prior recipient, source-only appearance, anonymous.
    return (x[..., 0] <= 0).long() * (1 + (x[..., 10] <= 0).long() * (1 + (x[..., 20] <= 0).long()))


class DelayedCascade(nn.Module):
    """Two four-level routes. Entire first-round member retained without gradient updates."""

    def __init__(self, name, rel_count, acquired):
        super().__init__()
        self.acquired = acquired.requires_grad_(False).eval()
        self.graph = name in GRAPH
        self.register_buffer("flags", torch.tensor(FLAGS))
        self.node = nn.Linear(56 + len(FLAGS) + 48 + 7 * self.graph, WIDTH)
        self.source = nn.Linear(16, WIDTH)
        self.role = nn.Embedding(rel_count, WIDTH)
        nn.init.normal_(self.role.weight, std=0.15)
        self.levels = nn.ModuleList([RaceLevel() for _ in range(LEVELS)])
        self.norm = nn.LayerNorm(WIDTH)
        self.context = nn.Linear(WIDTH, 1)
        self.residual = nn.Linear(WIDTH, 1)
        self.recheck = nn.Linear(WIDTH + GROUPS + 5, WIDTH)
        self.upper = nn.ModuleList([RaceLevel() for _ in range(LEVELS)])
        self.out = nn.LayerNorm(WIDTH)
        self.delta = nn.Linear(WIDTH, GROUPS + 1)
        self.scales = nn.Parameter(torch.zeros(rel_count, GROUPS))
        self.adjust = nn.Parameter(torch.zeros(rel_count))
        for m in (self.residual, self.delta):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, g, r, anchor, w, valid, context, first=None):
        self.acquired.eval()
        with torch.no_grad():
            old = (self.acquired(x, g, r, anchor, w, valid) if first is None else
                   {k: first[k] for k in ("counter", "fresh", "corrected", "prior")})
        extra = context.float()
        parts = [x * 0.2, (x.index_select(-1, self.flags) > 0).float(), extra / 64.0, (extra > 0).float()]
        if self.graph:
            parts.append(transform_walk(w))
        h = F.silu(self.node(torch.cat(parts, -1)) + (self.role(r) + self.source(g * 0.2))[:, None])
        for level in self.levels:
            h = level(h)
        z = self.norm(h)
        direct = self.context(z).squeeze(-1) if hasattr(self, "context") else None
        prior = old["prior"]
        residual = None
        if hasattr(self, "residual"):
            residual = prior * (1.0 + 0.5 * torch.tanh(self.adjust[r, None])) + self.residual(z).squeeze(-1)
        # Each specialist observes only its own earlier predictions, prior evidence and role.
        # The prior logits are clipped as inputs only. The original prediction remains exact.
        prev = old["corrected"]
        kind = opportunities(x)
        marker = F.one_hot(kind, num_classes=GROUPS).float()
        hints = torch.stack((anchor, prior, old["fresh"], prev, old["counter"]), dim=-1)
        y = z + F.silu(self.recheck(torch.cat((z, marker, hints.clamp(-30.0, 30.0) / 6.0), -1)))
        for level in self.upper:
            y = level(y)
        delta = self.delta(self.out(y))
        correction = delta[..., 0] + torch.gather(delta[..., 1:], -1, kind.unsqueeze(-1)).squeeze(-1)
        scale = self.scales[r].gather(1, kind)
        stack = prev * (1.0 + 0.5 * torch.tanh(scale)) + correction
        return dict(**old, context=direct, residual=residual, stack=stack)


def short(model):
    # Same input, same specialists and common initial parameters by name.
    model.levels = nn.ModuleList([model.levels[0]])
    model.upper = nn.ModuleList([model.upper[0]])
    return model


class Predictor(nn.Module):
    """The selected scoring paths for one seed. Fitting also uses auxiliary losses."""

    def __init__(self, name):
        super().__init__()
        n = DATA[name][-1]
        self.base = Duel(name, n)
        self.full = DelayedCascade(name, n, self.base)
        del self.full.context
        if name in DEPTH:
            self.thin = short(DelayedCascade(name, n, self.base))
            del self.thin.context
            for m in (self.thin, self.full):
                del m.residual, m.adjust
        self.requires_grad_(False).eval()

    def forward(self, *inputs):
        full = self.full(*inputs)
        if hasattr(self, "thin"):
            return 0.5 * (self.thin(*inputs, first=full)["stack"] + full["stack"])
        return 0.5 * (full["residual"] + full["stack"])
