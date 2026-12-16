"""Two-tower retrieval model (CPU).

Item tower: id + tag bag + duration bucket + video type + popularity numerics.
User tower: id (or the shared "anonymous" row) + categorical profile + signal-weighted mean
of the item-tower vectors of the user's recent positives. Because history is pooled from item
vectors, a brand-new session gets a meaningful user vector after its first few positive swipes.
"""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from pulse.data.features import N_DURATION_BUCKETS, ItemFeatures, Popularity, UserFeatures
from pulse.models.tower_np import NumpyTower

CAT_DIM = 32


@dataclass(frozen=True)
class TowerSpec:
    n_users: int
    user_cards: list[int]
    n_items: int
    n_tags: int
    n_vtypes: int
    n_item_num: int
    dim: int


def _mlp(d_in: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Linear(128, d_out))


class TwoTower(nn.Module):
    def __init__(self, spec: TowerSpec):
        super().__init__()
        self.spec = spec
        d = spec.dim
        self.anon = spec.n_users  # row index used for sessions without a KuaiRand user id
        self.user_id = nn.Embedding(spec.n_users + 1, d)
        self.user_cat = nn.EmbeddingBag(sum(spec.user_cards), CAT_DIM, mode="mean")
        self.register_buffer("cat_offsets", torch.tensor(np.cumsum([0, *spec.user_cards[:-1]])))
        self.item_id = nn.Embedding(spec.n_items, d)
        self.tag = nn.EmbeddingBag(spec.n_tags, CAT_DIM, mode="mean", padding_idx=0)
        self.dur = nn.Embedding(N_DURATION_BUCKETS, 8)
        self.vtype = nn.Embedding(spec.n_vtypes, 4)
        self.item_mlp = _mlp(d + CAT_DIM + 8 + 4 + spec.n_item_num, d)
        self.user_mlp = _mlp(d + CAT_DIM + d, d)
        # Item side inputs live in buffers so the whole catalog is encoded in one call.
        self.register_buffer("i_tags", torch.zeros(spec.n_items, 1, dtype=torch.long))
        self.register_buffer("i_dur", torch.zeros(spec.n_items, dtype=torch.long))
        self.register_buffer("i_vtype", torch.zeros(spec.n_items, dtype=torch.long))
        self.register_buffer("i_num", torch.zeros(spec.n_items, spec.n_item_num))

    def set_item_inputs(self, items: ItemFeatures, pop: Popularity) -> None:
        self.i_tags = torch.from_numpy(items.tags)
        self.i_dur = torch.from_numpy(items.duration_bucket)
        self.i_vtype = torch.from_numpy(items.video_type)
        self.i_num = torch.from_numpy(pop.numeric())

    def item_vectors(self) -> torch.Tensor:
        x = torch.cat(
            [
                self.item_id.weight,
                self.tag(self.i_tags),
                self.dur(self.i_dur),
                self.vtype(self.i_vtype),
                self.i_num,
            ],
            dim=1,
        )
        return F.normalize(self.item_mlp(x), dim=1)

    def user_vectors(
        self,
        user_idx: torch.Tensor,  # [B]
        user_cats: torch.Tensor,  # [B, C], 0 = unknown
        hist: torch.Tensor,  # [B, L], -1 = pad
        hist_w: torch.Tensor,  # [B, L]
        item_vecs: torch.Tensor,  # [n_items, d]
    ) -> torch.Tensor:
        pooled = (item_vecs[hist.clamp(min=0)] * hist_w.unsqueeze(-1)).sum(1)
        pooled = pooled / hist_w.sum(1, keepdim=True).clamp(min=1e-6)
        x = torch.cat(
            [self.user_id(user_idx), self.user_cat(user_cats + self.cat_offsets), pooled], dim=1
        )
        return F.normalize(self.user_mlp(x), dim=1)

    def save(self, path: Path) -> None:
        torch.save({"spec": asdict(self.spec), "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path: Path) -> "TwoTower":
        blob = torch.load(path, weights_only=False)
        model = cls(TowerSpec(**blob["spec"]))
        for name in ("i_tags", "i_dur", "i_vtype", "i_num"):  # item inputs carry their own shape
            setattr(model, name, blob["state"][name])
        model.load_state_dict(blob["state"])
        return model.eval()


def build_model(users: UserFeatures, items: ItemFeatures, pop: Popularity, dim: int) -> TwoTower:
    spec = TowerSpec(
        n_users=users.cats.shape[0],
        user_cards=users.cardinalities,
        n_items=items.tags.shape[0],
        n_tags=max(items.n_tags, 70),
        n_vtypes=int(items.video_type.max()) + 1,
        n_item_num=pop.numeric().shape[1],
        dim=dim,
    )
    model = TwoTower(spec)
    model.set_item_inputs(items, pop)
    return model


def in_batch_softmax_loss(
    user_vecs: torch.Tensor,
    pos_item_vecs: torch.Tensor,
    item_ids: torch.Tensor,
    log_q: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Sampled softmax over in-batch negatives with logQ correction for popularity bias."""
    logits = user_vecs @ pos_item_vecs.T / temperature - log_q[item_ids].unsqueeze(0)
    same = item_ids.unsqueeze(0) == item_ids.unsqueeze(1)
    eye = torch.eye(len(item_ids), dtype=torch.bool)
    logits = logits.masked_fill(same & ~eye, float("-inf"))
    return F.cross_entropy(logits, torch.arange(len(item_ids)))


@dataclass
class TowerBatch:
    """Column-aligned numpy arrays for positive training examples."""

    users: np.ndarray
    cats: np.ndarray
    hist: np.ndarray
    hist_w: np.ndarray
    items: np.ndarray

    def __len__(self) -> int:
        return len(self.items)

    def take(self, idx: np.ndarray) -> "TowerBatch":
        return TowerBatch(
            *(a[idx] for a in (self.users, self.cats, self.hist, self.hist_w, self.items))
        )


def item_log_q(items: np.ndarray, n_items: int) -> torch.Tensor:
    counts = np.bincount(items, minlength=n_items).astype(np.float64) + 1.0
    return torch.from_numpy(np.log(counts / counts.sum())).float()


def train_steps(
    model: TwoTower,
    opt: torch.optim.Optimizer,
    data: TowerBatch,
    log_q: torch.Tensor,
    *,
    batch_size: int,
    temperature: float,
    id_dropout: float,
    rng: np.random.Generator,
    epochs: int = 1,
) -> list[float]:
    """Run SGD over `data`; returns per-step losses. Shared by offline and online training."""
    model.train()
    losses = []
    for _ in range(epochs):
        order = rng.permutation(len(data))
        for s in range(0, len(order), batch_size):
            b = data.take(order[s : s + batch_size])
            if len(b) < 2:
                continue
            users = torch.from_numpy(b.users.astype(np.int64))
            cats = torch.from_numpy(b.cats)
            drop = torch.from_numpy(rng.random(len(b)) < id_dropout)
            users = torch.where(drop, torch.full_like(users, model.anon), users)
            cats = torch.where(drop.unsqueeze(1), torch.zeros_like(cats), cats)
            item_ids = torch.from_numpy(b.items.astype(np.int64))
            ivecs = model.item_vectors()
            u = model.user_vectors(
                users, cats, torch.from_numpy(b.hist), torch.from_numpy(b.hist_w), ivecs
            )
            loss = in_batch_softmax_loss(u, ivecs[item_ids], item_ids, log_q, temperature)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
    model.eval()
    return losses


@torch.no_grad()
def export_numpy(model: TwoTower, version: int = 0) -> NumpyTower:
    model.eval()
    lin1, lin2 = model.user_mlp[0], model.user_mlp[2]
    return NumpyTower(
        item_vecs=model.item_vectors().numpy(),
        user_id_emb=model.user_id.weight.numpy().copy(),
        user_cat_emb=model.user_cat.weight.numpy().copy(),
        cat_offsets=model.cat_offsets.numpy().copy(),
        w1=lin1.weight.numpy().copy(),
        b1=lin1.bias.numpy().copy(),
        w2=lin2.weight.numpy().copy(),
        b2=lin2.bias.numpy().copy(),
        version=version,
    )
