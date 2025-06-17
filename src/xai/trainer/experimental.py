import toolz.curried as toolz
import torch
import torch.nn.functional as F

from xai.tool.torch_utils import assert_same_shape
from xai.trainer.base import FabricTrainer


class TripleHeadTrainer(FabricTrainer):
    def __init__(
        self, symmetrize: bool = False, symmetrize_weight: float = 1.0, **trainer_kwargs
    ):
        super().__init__(**trainer_kwargs)
        self.symmetrize = symmetrize
        self.symmetrize_weight = symmetrize_weight

    def calc_loss(self, loss_fn, pred, target, *, sample_weight=None, **kwargs):
        if sample_weight is None:
            sample_weight = torch.ones_like(target)
        assert_same_shape(sample_weight, target)

        per_sample_loss = loss_fn(pred, target, reduction="none", **kwargs)
        loss = torch.sum(per_sample_loss * sample_weight) / (
            torch.sum(sample_weight) + 1e-6
        )
        return {
            "loss_per_sample": per_sample_loss,
            "loss": loss,
        }

    def step(self, batch, batch_idx):
        model = self.state["model"]
        input = batch["data"]

        output = {}
        if self.symmetrize:
            symm, asym = model.forward_symm_antisymm(input["embedding"])
            pred = (symm + asym).squeeze()
            output.update(
                {
                    "symm": symm.squeeze(),
                    "asym": asym.squeeze(),
                }
            )
            loss_symm = self.calc_loss(
                F.mse_loss,
                output["symm"][:, -1],
                torch.zeros_like(output["symm"][:, -1]),
            )
        else:
            pred = model(input["embedding"])
            loss_symm = {}

        # collect outputs
        output.update(
            {
                "pred": pred.squeeze(),
                "label_logits": pred[:, :-1],
                "fitness": pred[:, -1],
            }
        )

        # label loss
        loss_label = self.calc_loss(
            F.cross_entropy, output["label_logits"], input["label"]
        )

        # fitness loss
        loss_fitness = self.calc_loss(
            F.mse_loss,
            output["fitness"],
            input["fitness"],
            sample_weight=input["high_quality"],
        )

        loss = (
            loss_label["loss"]
            + loss_fitness["loss"]
            + self.symmetrize_weight * loss_symm.get("loss", 0.0)
        )
        loss_dict = (
            toolz.keymap(lambda x: x + "_label", loss_label)
            | toolz.keymap(lambda x: x + "_fitness", loss_fitness)
            | (toolz.keymap(lambda x: x + "_symm", loss_symm) if loss_symm else {})
        )

        # loss_std = self.loss_fn(nn.functional.mse_loss, pred_std, torch.zeros_like(pred_std))
        # loss_confidence
        # pred_fitness - target
        # loss_confidence = self.loss_fn(nn.functional.mse_loss, pred_confidence, torch.zeros_like(pred_confidence))

        return {
            "loss": loss,
            "outputs": output
            | {"label": batch["data"]["label"], "fitness": batch["data"]["fitness"]},
            "loss_dict": loss_dict,
        }

    def training_step(self, batch, batch_idx):
        return self.step(batch, batch_idx)

    def validation_step(self, batch, batch_idx):
        return self.step(batch, batch_idx)
