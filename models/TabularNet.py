import torch
from einops import rearrange
from einops.layers.torch import Rearrange

from torch import nn, einsum
from torch.nn import AdaptiveAvgPool1d

from typing import Sequence
import torch.nn.functional as F

# Adopted from https://github.com/ai-med/PANIC/blob/main/torchpanic/models/nam.py
class FeatureNet(nn.Module):
    """A neural network for a single feature"""

    def __init__(
            self,
            out_features: int,
            hidden_units: Sequence[int],
            dropout_rate: float = 0.5,
    ) -> None:
        super().__init__()
        in_features = hidden_units[0]
        layers = {
            "in": nn.Sequential(
                nn.utils.weight_norm(nn.Linear(1, in_features)),
                nn.ReLU()),
        }
        for i, units in enumerate(hidden_units[1:]):
            layers[f"dense_{i}"] = nn.Sequential(
                nn.utils.weight_norm(nn.Linear(in_features, units)),
                nn.Dropout(p=dropout_rate),
                nn.ReLU(),
            )
            in_features = units
        layers["dense_out"] = nn.utils.weight_norm(nn.Linear(in_features, out_features, bias=False))
        self.hidden_layers = nn.ModuleDict(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.hidden_layers.values():
            out = layer(out)
        return out


# Adopted from https://github.com/ai-med/PANIC/blob/main/torchpanic/models/nam.py
class TabularEmbedding(nn.Module):
    def __init__(self,
                 idx_real_features: Sequence[int],
                 idx_cat_features: Sequence[int],
                 out_features: int,
                 hidden_units: Sequence[int],
                 dropout_rate: float = 0.5):
        super().__init__()
        self._idx_real_features = idx_real_features
        self._idx_cat_features = idx_cat_features

        # init missing value embeddings
        n_missing = len(idx_cat_features) + len(idx_real_features)
        self.tab_missing_embeddings = nn.Parameter(
            torch.empty((n_missing, out_features), dtype=torch.float32), requires_grad=True)
        nn.init.xavier_uniform_(self.tab_missing_embeddings)

        # init linear layer used to transform categorical features
        self.cat_linear = nn.Parameter(
            torch.empty((len(idx_cat_features), out_features), dtype=torch.float32, requires_grad=True))
        nn.init.xavier_uniform_(self.cat_linear)

        # init linear layer used to transform real features
        layers = {}
        for i in range(len(idx_real_features)):
            layers[f"fnet_{i}"] = nn.Sequential(
                FeatureNet(
                    out_features=out_features,
                    hidden_units=hidden_units,
                    dropout_rate=dropout_rate,
                ),
            )
        self.feature_nns = nn.ModuleDict(layers)

    def forward_real(self, x):
        features = torch.split(x, 1, dim=-1)
        outputs = []
        for x_i, layer in zip(features, self.feature_nns.values()):
            outputs.append(layer(x_i))

        outputs = torch.stack(outputs, dim=1)
        return outputs

    def forward(self, values, is_missing) -> torch.Tensor:
        val_real = values[:, self._idx_real_features]
        miss_real = is_missing[:, self._idx_real_features]
        has_miss_real = miss_real

        val_categ = values[:, self._idx_cat_features]
        miss_categ = is_missing[:, self._idx_cat_features]
        has_miss_categ = miss_categ

        features_real = self.forward_real(val_real) # [b, n_real, feat_dim]
        features_categ = self.cat_linear.unsqueeze(0) * val_categ.unsqueeze(-1) # [1, n_cat, feat_dim] * [b, n_cat, 1]

        # set features to zero where they are mising
        features_real = features_real * miss_real.unsqueeze(-1) # [b, n_real, feat_dim] * [b, n_real, 1]
        features_categ = features_categ * miss_categ.unsqueeze(-1) # [b, n_cat, feat_dim] * [b, n_cat, 1]

        # fill features with missing indicator where they are missing
        filler_real = self.tab_missing_embeddings[len(self._idx_cat_features):].unsqueeze(0) * \
                      (1.0 - has_miss_real.unsqueeze(-1)) # [1, n_real, feat_dim] * [b, n_real, 1]
        filler_categ = self.tab_missing_embeddings[:len(self._idx_cat_features)].unsqueeze(0) * \
                      (1.0 - has_miss_categ.unsqueeze(-1)) # [1, n_cat, feat_dim] * [b, n_cat, 1]
        features_real = features_real + filler_real
        features_categ = features_categ + filler_categ

        return torch.cat((features_real, features_categ), dim=1)

class TabularNet(nn.Module):
    def __init__(self,
                 idx_real_features: Sequence[int],
                 idx_cat_features: Sequence[int],
                 tabular_dim: int,
                 hidden_units: Sequence[int],
                 dropout_rate: float,
                 class_num: int):
        super().__init__()
        self.embedding = TabularEmbedding(
            idx_real_features=idx_real_features,
            idx_cat_features=idx_cat_features,
            out_features=4,
            hidden_units=hidden_units,
            dropout_rate=dropout_rate
        )
        self.fc1 = nn.Sequential(
            nn.utils.weight_norm(nn.Linear(len(idx_real_features + idx_cat_features) * 4, tabular_dim * 8)),
            nn.ReLU(),
        )
        self.fc2 = nn.utils.weight_norm(nn.Linear(512, 256))
        self.fc3 = nn.utils.weight_norm(nn.Linear(256, 128))
        self.fc4 = nn.utils.weight_norm(nn.Linear(128, class_num))

    def forward(self, values: torch.Tensor, is_missing: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(values, is_missing)
        flattened = embedded.view(embedded.size(0), -1)
        fc1 = self.fc1(flattened)
        fc2 = self.fc2(fc1)
        fc3 = self.fc3(fc2)
        fc4 = self.fc4(fc3)
        return fc1, fc2, fc3, fc4