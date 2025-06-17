import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from xai.model.modules.mixin import SummaryMixin, SymmetricAntisymmetricMixin
from xai.tool import mutation


class AdditiveBaseline(nn.Module):
    def __init__(self, df: pd.DataFrame, new_pos_bias: float = -1.0):
        super().__init__()

        singles = df[df.aa_nham == 1].copy()
        # ... add 'pos' column to singles
        singles["pos"] = singles.aa_variant.str.extract(r"(\d+)").astype(int) - 1

        seq_len = singles.aa_seq.apply(len).max()
        pos_scores = np.full(seq_len, new_pos_bias)
        pos_vars = np.full_like(pos_scores, np.nan)
        for pos, group in singles.groupby("pos"):
            pos_bias = new_pos_bias * ((20.0 - len(group)) / 20.0)
            pos_scores[pos] = (group.fitness_combined.sum() + pos_bias) / len(group)
            # pos_vars[pos] = group.std_combined.apply(lambda x: x**2).sum()
            pos_vars[pos] = group.fitness_combined.var() if len(group) > 1 else np.nan

        mut_scores, mut_vars = {}, {}
        for _, row in singles.iterrows():
            mut = mutation.Variant.from_str(row.aa_variant).mutations[0]
            mut_scores[mut] = row.fitness_combined
            mut_vars[mut] = row.std_combined**2

        self.singles = singles
        self.new_pos_bias = new_pos_bias
        self.pos_scores = pos_scores
        self.pos_vars = pos_vars
        self.mut_scores = mut_scores
        self.mut_vars = mut_vars

    def forward_pair(self, var0, var1) -> float:
        var0 = mutation.Variant.from_str(var0)
        var1 = mutation.Variant.from_str(var1)

        # ... sum up the scores
        score = 0.0
        variance = 0.0
        # ... from seq0 fitness contribution
        for mut in var0.mutations:
            if mut in self.mut_scores:
                score -= self.mut_scores[mut]
                variance += self.mut_vars[mut]
            else:
                score -= self.pos_scores[mut._pos0]
                variance += self.pos_vars[mut._pos0]
        # ... to seq1 fitness contribution
        for mut in var1.mutations:
            if mut in self.mut_scores:
                score += self.mut_scores[mut]
                variance += self.mut_vars[mut]
            else:
                score += self.pos_scores[mut._pos0]
                variance += self.pos_vars[mut._pos0]
        return score, np.sqrt(variance)

    def forward(self, batch: dict):
        # ... we measure fitness of seq1 relative to seq0
        _, meta = batch["data"], batch["meta"]
        device = next(iter(batch["data"].values())).device

        scores = []
        stds = []

        for vars in meta["var"]:
            score, std = self.forward_pair(vars[0], vars[1])
            scores.append(score)
            stds.append(std)

        # ... return the score
        return torch.tensor(scores, dtype=torch.float32, device=device)


class FlattenedLinearBaseline(nn.Module, SummaryMixin, SymmetricAntisymmetricMixin):
    def __init__(self, d_in: int, d_out: int = 1, bias: bool = False):
        super().__init__()
        self.linear = nn.Linear(d_in, d_out, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.view(x.size(0), -1))
