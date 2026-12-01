import torch
import torch.nn as nn
import torch.nn.functional as F
from fungidna.model.config import FungiDNAConfig
from fungidna.model.striped_mamba import StripedMambaBackbone
from fungidna.model.heads import ClassificationHead, MeanPoolHead


def mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
    if attention_mask is None:
        return hidden.mean(dim=1)
    mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
    sum_hidden = (hidden * mask).sum(dim=1)
    valid_len = mask.sum(dim=1).clamp(min=1e-9)
    return sum_hidden / valid_len



class FungiDNAForMLM(nn.Module):

    def __init__(self, config: FungiDNAConfig, token_type: int = 0):
        super().__init__()
        self.config = config
        self.token_type = int(token_type)
        self.backbone = StripedMambaBackbone(config)
        embedding = self.backbone.embedding
        tied = embedding.bpe_embed if self.token_type == 0 else embedding.nt_embed
        self.vocab_size = tied.num_embeddings
        self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)
        self.lm_head.weight = tied.weight

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor = None, add_cls: bool = True):
        hidden = self.backbone(input_ids, token_type=self.token_type, add_cls=add_cls)
        if add_cls:
            logits = self.lm_head(hidden[:, 1:, :])
        else:
            logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                labels.reshape(-1),
                ignore_index=-100,
            )
        return {"loss": loss, "logits": logits} if loss is not None else logits



class FungiDNAForJointTraining(nn.Module):

    def __init__(self, config: FungiDNAConfig, num_species: int = 735,
                 token_type: int = 0):
        super().__init__()
        self.config = config
        self.token_type = int(token_type)
        self.backbone = StripedMambaBackbone(config)

        embedding = self.backbone.embedding
        tied = embedding.bpe_embed if self.token_type == 0 else embedding.nt_embed
        self.vocab_size = tied.num_embeddings
        self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)
        self.lm_head.weight = tied.weight

        self.projection = nn.Sequential(
            nn.Linear(config.hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        mlm_labels: torch.Tensor,
        species_labels: torch.Tensor,
        attention_mask: torch.Tensor,
        lambda_val: float,
    ) -> dict:
        hidden = self.backbone(input_ids, token_type=self.token_type, add_cls=False)

        logits = self.lm_head(hidden)
        loss_mlm = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            mlm_labels.reshape(-1),
            ignore_index=-100,
        )

        pooled = mean_pool(hidden, attention_mask)
        z = F.normalize(self.projection(pooled), p=2, dim=-1)

        from fungidna.training.losses import supcon_loss
        loss_cl = supcon_loss(z, species_labels, temperature=0.1)

        total_loss = loss_mlm + lambda_val * loss_cl

        return {
            "loss": total_loss,
            "mlm_loss": loss_mlm.detach(),
            "cl_loss": loss_cl.detach(),
        }



class FungiDNAForSequenceClassification(nn.Module):
    def __init__(self, config: FungiDNAConfig, num_classes: int, token_type: int = 0):
        super().__init__()
        self.config = config
        self.token_type = token_type
        self.backbone = StripedMambaBackbone(config)
        self.head = ClassificationHead(config.hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(input_ids, token_type=self.token_type)
        return self.head(hidden)


class FungiDNAForBGCBoundary(nn.Module):
    def __init__(self, config: FungiDNAConfig, num_outputs: int = 2, token_type: int = 0):
        super().__init__()
        self.config = config
        self.token_type = token_type
        self.backbone = StripedMambaBackbone(config)
        self.head = MeanPoolHead(config.hidden_size, num_outputs)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.backbone(input_ids, token_type=self.token_type)
        return self.head(hidden)
