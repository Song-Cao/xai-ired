import toolz.curried as toolz
import torch
import torch.nn.functional as F

from xai.tool.torch_utils import assert_same_shape
from xai.trainer.base import FabricTrainer


class TripleHeadTrainer(FabricTrainer):
    def calc_loss(self, loss_fn, pred, target, sample_weight=None, **kwargs):
        if sample_weight is None:
            sample_weight = torch.ones_like(pred)
        assert_same_shape(pred, target)
        assert_same_shape(sample_weight, pred)

        per_sample_loss = loss_fn(pred, target, reduction="none", **kwargs)
        loss = torch.sum(per_sample_loss * sample_weight) / torch.sum(sample_weight)
        return {
            "loss_per_sample": per_sample_loss,
            "loss": loss,
        }

    def training_step(self, batch, batch_idx, is_accumulating: bool = False):
        model = self.state["model"]
        cfg = self.state["cfg"]

        x = batch["data"]["embedding"]
        B, L, D = x.shape
        y = batch["data"]["fitness"]

        if cfg.trainer.get("symmetrize", False):
            symm, asym = model.forward_symm_antisymm(x)
            symm.squeeze_()
            asym.squeeze_()
            output = dict(label_logits=(symm + asym)[:, :-1], fitness=symm[:, -1])
            loss_label = self.calc_loss(
                F.cross_entropy, output["label_logits"], batch["data"]["label"]
            )
            loss_fitness = self.calc_loss(
                F.mse_loss,
                output["fitness"],
                batch["data"]["fitness"],
                sample_weight=batch["data"]["high_quality"].as_type(torch.float32),
            )
            loss_symm = self.calc_loss(
                F.mse_loss, symm[:, -1], torch.zeros_like(symm[:, -1])
            )
            loss = loss_label["loss"] + loss_fitness["loss"] + loss_symm["loss"]
            loss_dict = (
                toolz.keymap(lambda x: x + "_label", loss_label)
                | toolz.keymap(lambda x: x + "_fitness", loss_fitness)
                | toolz.keymap(lambda x: x + "_symm", loss_symm)
            )
        else:
            y = model(x)
            y.squeeze_()
            output = dict(
                label_logits=y[:, :-1],
                fitness=y[:, -1],
            )
            loss_label = self.calc_loss(
                F.cross_entropy, output["label_logits"], batch["data"]["label"]
            )
            loss_fitness = self.calc_loss(
                F.mse_loss,
                output["fitness"],
                batch["data"]["fitness"],
                sample_weight=batch["data"]["high_quality"].as_type(torch.float32),
            )
            loss = loss_label["loss"] + loss_fitness["loss"]
            loss_dict = toolz.keymap(lambda x: x + "_label", loss_label) | toolz.keymap(
                lambda x: x + "_fitness", loss_fitness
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

    # def validation_step(self, batch, batch_idx):
    #     model = self.state["model"]
    #     cfg = self.state["cfg"]

    #     x = batch["data"]["embedding"]
    #     B, L, D = x.shape
    #     y = batch["data"]["fitness"]

    #     if cfg.trainer.get("symmetrize", False):
    #         symm, asym = model.forward_symm_antisymm(x)
    #         pred = symm + asym
    #         pred = pred.squeeze()
    #         loss_dict = self.calc_loss(pred, y)
    #         loss_dict["loss_pred"] = loss_dict["loss"]
    #         loss_dict["loss_symm"] = self.calc_loss(symm, torch.zeros_like(symm))["loss"]
    #         loss = loss_dict["loss_pred"] + loss_dict["loss_symm"]
    #     else:
    #         pred = model(x)
    #         pred = pred.squeeze()
    #         loss_dict = self.calc_loss(pred, y)
    #         loss_dict["loss_pred"] = loss_dict["loss"]
    #         loss = loss_dict["loss_pred"]

    #     return {
    #         "loss": loss,
    #         "outputs": {"pred": pred, "true": y},
    #         "loss_dict": loss_dict,
    #     }
