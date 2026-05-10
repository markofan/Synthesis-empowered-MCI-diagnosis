import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from models.Multiorder_featuretrajectory_contrastivelearning import MultiModalModel

from torch import nn, einsum
from einops import rearrange
from einops.layers.torch import Rearrange
from torch.nn import AdaptiveAvgPool1d

def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

# pre-layernorm
class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)

# aft-layernorm
class AftNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.norm(self.fn(x, **kwargs))


# feedforward
class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)

# attention
class Attention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x, context=None, kv_include_self=False):
        b, n, _ = x.shape
        h = self.heads
        context = default(context, x)

        if kv_include_self:
            # cross attention requires CLS token includes itself as key / value
            context = torch.cat((x, context), dim=1)

        qkv = (self.to_q(x), *self.to_kv(context).chunk(2, dim=-1))
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)

        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale

        attn = self.attend(dots)

        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


# tabular-assisted feedforward
class T_Assisted_FeedForward(nn.Module):
    def __init__(self, img_dim, tabular_dim, hidden_dim):
        super().__init__()
        self.aux = nn.Sequential(
            nn.utils.weight_norm(nn.Linear(img_dim + tabular_dim, hidden_dim)),
            nn.ReLU(),
            nn.utils.weight_norm(nn.Linear(hidden_dim, 2 * img_dim))
        )
        self.scale_activation = nn.Tanh()
        self.global_pool = nn.Sequential(Rearrange('b n d -> b d n'),
                                         AdaptiveAvgPool1d(1),
                                         Rearrange('b d n -> b (d n)'))
        self.img_dim = img_dim

    def forward(self, img, context=None):
        squeeze = self.global_pool(img)  # b, dim
        squeeze = torch.cat((squeeze, context), dim=1)  # b, d + d_t
        attention = self.aux(squeeze)  # b, 2d
        v_scale, v_shift = torch.split(attention, self.img_dim, dim=1)
        v_scale = v_scale.view(v_scale.size()[0], 1, v_scale.size()[1]).expand_as(img)
        v_scale = self.scale_activation(v_scale)
        v_shift = v_shift.view(v_shift.size()[0], 1, v_shift.size()[1]).expand_as(img)
        out = (v_scale * img) + ((1 - v_scale) * context.unsqueeze(1)) + v_shift
        return out


class Transformer_T_Assited(nn.Module):
    def __init__(self, dim, tabular_dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.norm = nn.LayerNorm(dim)
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                AftNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                AftNorm(dim, T_Assisted_FeedForward(dim, tabular_dim, mlp_dim))
            ]))

    def forward(self, x, tabular, context=None):
        for attn, ff in self.layers:
            x = attn(x, context=context) + x
            x = ff(x, context=tabular) + x
        return self.norm(x)

class IT_FeedForward_Updated(nn.Module):
    def __init__(self, img_dim, tabular_dim, hidden_dim, num_vectors):
        super().__init__()
        self.aux_tabular = nn.Sequential(
            nn.utils.weight_norm(nn.Linear(tabular_dim, hidden_dim)),
            nn.ReLU(),
            nn.utils.weight_norm(nn.Linear(hidden_dim, img_dim))
        )
        self.aux = nn.Sequential(
            nn.utils.weight_norm(nn.Linear(513 * img_dim, hidden_dim)),
            nn.ReLU(),
            nn.utils.weight_norm(nn.Linear(hidden_dim, 2 * num_vectors))
        )
        self.scale_activation = nn.Sigmoid()
        self.reducion = nn.Sequential(Rearrange('b n d -> b (d n)'))
        self.img_dim = img_dim
        self.num_vectors = num_vectors

    def forward(self, img, context):
        squeeze = self.reducion(img)  # b, 16 * dim
        tabular_feat = self.aux_tabular(context) # context -> (b, num_tabular * 4)
        squeeze = torch.cat((squeeze, tabular_feat), dim=1)  # b, 2d
        attention = self.aux(squeeze)  # b, 2n
        v_scale, v_shift = torch.split(attention, self.num_vectors, dim=1) # b, n
        v_scale = v_scale.view(v_scale.size()[0], 1, v_scale.size()[1]).expand_as(img)
        v_shift = v_shift.view(v_shift.size()[0], 1, v_shift.size()[1]).expand_as(img)
        tabular_feat = tabular_feat.view(tabular_feat.size()[0], 1, tabular_feat.size()[1]).expand_as(img)
        v_scale = self.scale_activation(v_scale)
        out = (v_scale * img) + ((1 - v_scale) * tabular_feat) + v_shift
        return out

class Transformer_IT(nn.Module):
    def __init__(self, dim, tabular_dim, depth, heads, dim_head, mlp_dim, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.norm = nn.LayerNorm(dim)
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                AftNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)),
                AftNorm(dim, IT_FeedForward_Updated(dim, tabular_dim, mlp_dim, num_vectors=150))
            ]))

    def forward(self, x, tabular, context=None):
        for attn, ff in self.layers:
            x = attn(x, context=context) + x
            x = ff(x, context=tabular) + x
        return self.norm(x)


class BrainSynthesisModel(nn.Module):
    def __init__(self, tabular_continues_idx, tabular_categorical_idx, 
                 mri_pretrain_path, pet_pretrain_path, tabular_pretrain_path, all_pretrain_path,
                 dim=64, num_classes=2):
        super().__init__()
        all_pretrain = torch.load(all_pretrain_path)
        self.multiModalModel = MultiModalModel(tabular_continues_idx, tabular_categorical_idx, mri_pretrain_path, pet_pretrain_path, tabular_pretrain_path)
        self.multiModalModel.load_state_dict(all_pretrain)
        for name, param in self.multiModalModel.named_parameters():
            param.requires_grad = False

        # fctofc
        self.fctofc_avg = Transformer_T_Assited(512, 512, 2, 4, 128, 256) # dim, tabular_dim, depth, heads, dim_head, mlp_dim, dropout=0.)
        self.fctofc_fc1 = Transformer_T_Assited(256, 256, 2, 4, 64, 128)
        self.fctofc_fc2 = Transformer_T_Assited(128, 128, 2, 4, 32, 64)
        self.fctofc_fc3 = nn.Linear(128, 2)        

        # fmtofc
        self.fmtofc_layers = Transformer_IT(150, 512, 2, 3, 32, 50) # dim, tabular_dim, depth, heads, dim_head, mlp_dim
        self.fmtofc_fc1 = nn.Linear(512, 256)
        self.fmtofc_fc2 = nn.Linear(256, 128)
        self.fmtofc_fc3 = nn.Linear(128, 2)

        self.relu = nn.ReLU(inplace=True)

        # 总的结果
        self.fusion_all = nn.Sequential(
            nn.Linear(128 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, mri_input, pet_input, tabular, tabular_missing):
        mri_avg, pet_avg, tabular_avg, \
            mri_fc1, pet_fc1, tabular_fc1, mri_fc2, pet_fc2, tabular_fc2, \
            mri_layer5, pet_layer5 = self.multiModalModel(
                mri_input, pet_input, tabular, tabular_missing, return_stage2=True
            )
    
        # FC-to-FC
        fctofc_avg = self.fctofc_avg(mri_avg.unsqueeze(1), tabular_avg)
        fctofc_avg = fctofc_avg.squeeze(1)
        fctofc_fc1 = self.fctofc_fc1(mri_fc1.unsqueeze(1), tabular_fc1)
        fctofc_fc1 = fctofc_fc1.squeeze(1)
        fctofc_fc2 = self.fctofc_fc2(mri_fc2.unsqueeze(1), tabular_fc2)
        fctofc_fc2 = fctofc_fc2.squeeze(1)
        fctofc_log = self.fctofc_fc3(fctofc_fc2)

        # FM-to-FC
        pet_layer5 = pet_layer5.view(pet_layer5.size(0), pet_layer5.size(1), -1)
        mri_layer5 = mri_layer5.view(mri_layer5.size(0), mri_layer5.size(1), -1)
        fmtofc_layers = self.fmtofc_layers(mri_layer5, tabular_avg)

        fmtofc_avg = fmtofc_layers.mean(dim=2)
        fmtofc_fc1 = self.relu(self.fmtofc_fc1(fmtofc_avg))
        fmtofc_fc2 = self.relu(self.fmtofc_fc2(fmtofc_fc1))
        fmtofc_log = self.fmtofc_fc3(fmtofc_fc2)

        final_all = torch.cat([mri_fc2, fctofc_fc2, fmtofc_fc2, tabular_fc2], dim=1)
        fusion_all = self.fusion_all(final_all)

        return fusion_all, fctofc_log, fmtofc_log, \
                fmtofc_layers, pet_layer5, \
                fctofc_avg, fctofc_fc1, fctofc_fc2, \
                fmtofc_fc1, fmtofc_fc2, \
                pet_avg, pet_fc1, pet_fc2
                
