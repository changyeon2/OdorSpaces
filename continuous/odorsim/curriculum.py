"""Spawn curricula over (source, distance bin) cells, see research/reports/FlashSAC 课程学习设计调研.md.

CellCurriculum (scheme A): every reset is drawn from the target distribution with
probability `uniform_frac`; otherwise a (loaded slot, distance bin) cell is drawn
with weight p(1 - p) + eps (SFL-style learnability), p being the cell's success rate.

LevelCurriculum (scheme B): each env holds a distance level; success moves it up,
a timeout that ended farther than half the start distance moves it down, and
success at the top level re-draws it uniformly (legged_gym-style).
"""
import torch

BIN_EDGES = (1.0, 3.0, 5.0, 7.0, 9.01)


def bin_of(geo0, edges):
    return (torch.bucketize(geo0, edges[1:-1], right=True)).clamp(0, len(edges) - 2)


class CellCurriculum:
    def __init__(self, num_sources, device, uniform_frac=0.5, window=32, eps=0.01, edges=BIN_EDGES):
        self.edges = torch.tensor(edges, device=device)
        self.nb = len(edges) - 1
        self.uniform_frac, self.window, self.eps = uniform_frac, window, eps
        self.n = torch.zeros((num_sources, self.nb), device=device)
        self.s = torch.zeros((num_sources, self.nb), device=device)
        self.p = torch.full((num_sources, self.nb), 0.5, device=device)

    def update(self, src, geo0, success):
        """Episodes that just ended. A cell hit several times in one batch gets one combined step."""
        if len(src) == 0:
            return
        b = bin_of(geo0, self.edges)
        flat = src * self.nb + b
        cnt = torch.zeros(self.n.numel(), device=self.n.device).index_add_(0, flat, torch.ones_like(geo0))
        suc = torch.zeros(self.n.numel(), device=self.n.device).index_add_(0, flat, success.float())
        hit = cnt > 0
        n, s, p = self.n.view(-1), self.s.view(-1), self.p.view(-1)
        n_new, s_new = n + cnt, s + suc
        early = hit & (n_new <= self.window)
        late = hit & ~early
        p[early] = (s_new[early] + 1) / (n_new[early] + 2)
        rate = suc[late] / cnt[late]
        p[late] = p[late] + (rate - p[late]) * (cnt[late] / self.window).clamp(max=1)
        n.copy_(n_new)
        s.copy_(s_new)

    def on_reload(self, src):
        """A source was loaded again: keep at most 8 old episodes' worth of evidence."""
        scale = (8.0 / self.n[src].clamp(min=8.0))
        self.n[src] *= scale
        self.s[src] *= scale

    def weights(self, slot_src, slot_bin_ok):
        p = self.p[slot_src]
        return (p * (1 - p) + self.eps) * slot_bin_ok.float()

    def stats(self, slot_src, slot_bin_ok):
        p = self.p[slot_src][slot_bin_ok]
        w = self.weights(slot_src, slot_bin_ok)[slot_bin_ok]
        return dict(cur_p_mean=float(p.mean()), cur_p_sampled=float((w * p).sum() / w.sum()))


class LevelCurriculum:
    def __init__(self, num_envs, device, uniform_frac=0.25, edges=BIN_EDGES, seed=0):
        self.edges = torch.tensor(edges, device=device)
        self.nb = len(edges) - 1
        self.uniform_frac = uniform_frac
        g = torch.Generator(device=device).manual_seed(seed + 7)
        self.gen = g
        self.level = torch.randint(0, 2, (num_envs,), device=device, generator=g)

    def update(self, env_ids, success, final_geo, geo0):
        lv = self.level[env_ids]
        up = success
        down = ~success & (final_geo > 0.5 * geo0)
        top = up & (lv == self.nb - 1)
        lv = torch.where(up, lv + 1, torch.where(down, lv - 1, lv)).clamp(0, self.nb - 1)
        redraw = torch.randint(0, self.nb, (len(env_ids),), device=lv.device, generator=self.gen)
        self.level[env_ids] = torch.where(top, redraw, lv)

    def stats(self):
        return {f"level_{k}": float((self.level == k).float().mean()) for k in range(self.nb)}
