import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from models.medicalNet import resnet50
from models.TabularNet import TabularNet
from torch import nn, einsum
from einops import rearrange
from einops.layers.torch import Rearrange
from torch.nn import AdaptiveAvgPool1d


class MultiModalModel(nn.Module):
    def __init__(self, tabular_continues_idx, tabular_categorical_idx, 
                 mri_pretrain_path, pet_pretrain_path, tabular_pretrain_path,
                 dim=64, num_classes=2):
        super().__init__()
        self.mri_model = resnet50()
        mri_pretrain = torch.load(mri_pretrain_path)
        self.mri_model.load_state_dict(mri_pretrain)

        self.pet_model = resnet50()
        pet_pretrain = torch.load(pet_pretrain_path)
        self.pet_model.load_state_dict(pet_pretrain)

        self.tabular_model = TabularNet(idx_real_features=tabular_continues_idx, idx_cat_features=tabular_categorical_idx,
                                        tabular_dim=dim, hidden_units=[dim // 2, dim // 2], dropout_rate=0.5, class_num=num_classes)
        tabular_pretrain = torch.load(tabular_pretrain_path)
        self.tabular_model.load_state_dict(tabular_pretrain)

        self.layersattn = nn.Linear(150, 1)

        self.fusion_all = nn.Sequential(
            nn.Linear(128 * 3, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def extract_patches(self, x):
        x = x.unfold(2, 5, 5).unfold(3, 6, 6).unfold(4, 5, 5)
        x = x.contiguous().view(x.size(0), 64, -1)
        return x

    def avg_layers(self, mri_layer, pet_layer):
        mri_layer = mri_layer.mean(dim=1, keepdim=True)
        pet_layer = pet_layer.mean(dim=1, keepdim=True)

        mri_layer = self.extract_patches(mri_layer)
        pet_layer = self.extract_patches(pet_layer)

        mri_weights = self.layersattn(mri_layer)
        pet_weights = self.layersattn(pet_layer)

        mri_weights = F.softmax(mri_weights, dim=1)
        pet_weights = F.softmax(pet_weights, dim=1)

        mri_layer_avg = torch.sum(mri_layer * mri_weights, dim=1, keepdim=True)
        mri_layer_avg = mri_layer_avg.squeeze(1)
        pet_layer_avg = torch.sum(pet_layer * pet_weights, dim=1, keepdim=True)
        pet_layer_avg = pet_layer_avg.squeeze(1)

        return mri_layer, pet_layer, mri_layer_avg, pet_layer_avg

    def forward(self, mri_input, pet_input, tabular, tabular_missing, return_stage2=False):
        _, mri_layer2, mri_layer3, mri_layer4, mri_layer5, mri_avg, mri_fc1, mri_fc2, mri_log = self.mri_model(mri_input)
        _, pet_layer2, pet_layer3, pet_layer4, pet_layer5, pet_avg, pet_fc1, pet_fc2, pet_log = self.pet_model(pet_input)
        tabular_avg, tabular_fc1, tabular_fc2, tabular_log = self.tabular_model(tabular, tabular_missing)

        mri_layer2, pet_layer2, mri_layer2_avg, pet_layer2_avg = self.avg_layers(mri_layer2, pet_layer2)
        mri_layer3, pet_layer3, mri_layer3_avg, pet_layer3_avg = self.avg_layers(mri_layer3, pet_layer3)
        mri_layer4, pet_layer4, mri_layer4_avg, pet_layer4_avg = self.avg_layers(mri_layer4, pet_layer4)

        mri_layer5_avg = mri_layer5.view(mri_layer5.size(0), mri_layer5.size(1), -1)
        mri_layer5_avg = mri_layer5_avg.mean(dim=1)
        pet_layer5_avg = pet_layer5.view(pet_layer5.size(0), pet_layer5.size(1), -1)
        pet_layer5_avg = pet_layer5_avg.mean(dim=1)

        fused_feat_all = torch.cat([mri_fc2, pet_fc2, tabular_fc2], dim=1)
        fusion_all = self.fusion_all(fused_feat_all)

        if return_stage2:
            return mri_avg, pet_avg, tabular_avg, mri_fc1, pet_fc1, tabular_fc1, mri_fc2, pet_fc2, tabular_fc2, \
                mri_layer5, pet_layer5

        return fusion_all, mri_log, pet_log, tabular_log, mri_avg, pet_avg, tabular_avg, mri_fc1, pet_fc1, tabular_fc1, mri_fc2, pet_fc2, tabular_fc2, \
            mri_layer2, pet_layer2, mri_layer3, pet_layer3, mri_layer4, pet_layer4, \
            mri_layer2_avg, pet_layer2_avg, mri_layer3_avg, pet_layer3_avg, mri_layer4_avg, pet_layer4_avg, mri_layer5_avg, pet_layer5_avg
