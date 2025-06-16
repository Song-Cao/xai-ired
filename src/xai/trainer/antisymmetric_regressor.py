# %% Set up training
import torch
import torch.nn as nn

from xai.tool.torch_utils import assert_same_shape
from xai.trainer.base import FabricTrainer


class AntiSymmetricRegressionTrainer(FabricTrainer):
    def __init__(
        self,
        *,
        symmetrize: bool = False,
        symmetrize_weight: float = 1.0,
        **trainer_kwargs,
    ):
        super().__init__(**trainer_kwargs)
        self.symmetrize = symmetrize
        self.symmetrize_weight = symmetrize_weight

    def loss_fn(self, pred, target):
        assert_same_shape(pred, target)
        per_sample_loss = nn.functional.mse_loss(pred, target, reduction="none")
        per_sample_error = torch.abs(pred - target)  # MAE per sample
        return {
            "loss_per_sample": per_sample_loss,
            "loss": per_sample_loss.mean(),
            "error_per_sample": per_sample_error,
            "error": per_sample_error.mean(),
        }

    def training_step(self, batch, batch_idx, is_accumulating: bool = False):
        model = self.state["model"]

        x = batch["data"]["embedding"]
        B, L, D = x.shape
        y = batch["data"]["fitness"]

        if self.symmetrize:
            symm, asym = model.forward_symm_antisymm(x)
            pred = symm + asym

            pred = pred.squeeze()
            loss_dict = self.loss_fn(pred, y)
            loss_dict["loss_pred"] = loss_dict["loss"]
            loss_dict["loss_symm"] = self.loss_fn(symm, torch.zeros_like(symm))["loss"]
            loss = (
                loss_dict["loss_pred"] + self.symmetrize_weight * loss_dict["loss_symm"]
            )
        else:
            pred = model(x)
            pred = pred.squeeze()
            loss_dict = self.loss_fn(pred, y)
            loss_dict["loss_pred"] = loss_dict["loss"]
            loss = loss_dict["loss_pred"]

        loss.backward()

        return {
            "loss": loss,
            "outputs": {"pred": pred, "true": y},
            "loss_dict": loss_dict,
        }

    def validation_step(self, batch, batch_idx):
        model = self.state["model"]

        x = batch["data"]["embedding"]
        B, L, D = x.shape
        y = batch["data"]["fitness"]

        if self.symmetrize:
            symm, asym = model.forward_symm_antisymm(x)
            pred = symm + asym
            pred = pred.squeeze()
            loss_dict = self.loss_fn(pred, y)
            loss_dict["loss_pred"] = loss_dict["loss"]
            loss_dict["loss_symm"] = self.loss_fn(symm, torch.zeros_like(symm))["loss"]
            loss = (
                loss_dict["loss_pred"] + self.symmetrize_weight * loss_dict["loss_symm"]
            )
        else:
            pred = model(x)
            pred = pred.squeeze()
            loss_dict = self.loss_fn(pred, y)
            loss_dict["loss_pred"] = loss_dict["loss"]
            loss = loss_dict["loss_pred"]

        return {
            "loss": loss,
            "outputs": {"pred": pred, "true": y},
            "loss_dict": loss_dict,
        }
