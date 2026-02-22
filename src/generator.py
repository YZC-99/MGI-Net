import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.nn import Softmax
from src.utils import weights_init
from src.RegionNorm import RCNModule


class ChannelLayerNorm2d(nn.Module):
    """
    LayerNorm over channel dimension for (B,C,H,W) tensors.
    Equivalent to LN on channels per spatial location.
    """
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B,C,H,W) -> (B,H,W,C) -> LN -> (B,C,H,W)
        b, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.ln(x)
        return x.permute(0, 3, 1, 2).contiguous()

class FFN2D(nn.Module):
    """
    2D Feed-Forward Network:
      x -> norm -> 1x1 conv (expand) -> act -> dropout -> 1x1 conv (project) -> dropout -> residual
    """
    def __init__(self,
                 dim: int,
                 hidden_dim: int = None,
                 dropout: float = 0.0,
                 act: str = "gelu",
                 norm: str = "cln"):
        super().__init__()
        hidden_dim = hidden_dim or dim * 4

        if norm == "cln":
            self.norm = ChannelLayerNorm2d(dim)
        elif norm == "gn":
            self.norm = nn.GroupNorm(num_groups=min(32, dim), num_channels=dim)
        else:
            raise ValueError(f"Unsupported norm: {norm}")

        self.fc1 = nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=True)

        if act == "gelu":
            self.act = nn.GELU()
        elif act == "relu":
            self.act = nn.ReLU(inplace=True)
        elif act == "silu":
            self.act = nn.SiLU(inplace=True)
        else:
            raise ValueError(f"Unsupported act: {act}")

        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # residual scaling (optional but helps stability)
        self.alpha = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return identity + self.alpha * x

class SGCA(nn.Module):
    """
    Spatial-Guided Channel Attention (SGCA)
    x: (B, C, H, W)
    """
    def __init__(self, pool_kernel: int = 8, pool_mode: str = "avg"):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
        assert pool_mode in ["avg", "adaptive"]
        self.pool_mode = pool_mode
        self.pool_kernel = pool_kernel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        hw = h * w

        # channel-channel attention
        xc = x.view(b, c, hw)            # (B,C,HW)
        xs = xc.transpose(1, 2)          # (B,HW,C)
        energy = torch.bmm(xc, xs)       # (B,C,C)
        A = self.softmax(energy)         # (B,C,C)

        # aggregate
        agg = torch.bmm(xs, A.transpose(1, 2))  # (B,HW,C)
        agg = agg.transpose(1, 2).contiguous().view(b, c, h, w)
        y = self.gamma * agg + x

        # spatial guidance
        g = x.mean(dim=1, keepdim=True)  # (B,1,H,W)

        if self.pool_mode == "adaptive":
            gh = max(1, h // self.pool_kernel)
            gw = max(1, w // self.pool_kernel)
            g_pool = F.adaptive_avg_pool2d(g, (gh, gw))
        else:
            k = self.pool_kernel
            if h < k or w < k:
                g_pool = F.adaptive_avg_pool2d(g, (max(1, h // k), max(1, w // k)))
            else:
                g_pool = F.avg_pool2d(g, kernel_size=k, stride=k)

        g_up = F.interpolate(g_pool, size=(h, w), mode="bilinear", align_corners=False)
        G = torch.sigmoid(g_up)          # (B,1,H,W)

        return y * G

class SGCABlock(nn.Module):
    """
    FFN -> SGCA -> FFN
    Each sub-layer uses residual connection for stability.
    """
    def __init__(self,
                 dim: int,
                 ffn_ratio: float = 4.0,
                 ffn_dropout: float = 0.0,
                 ffn_act: str = "gelu",
                 ffn_norm: str = "cln",
                 sgca_pool_kernel: int = 8,
                 sgca_pool_mode: str = "avg"):
        super().__init__()

        hidden_dim = int(dim * ffn_ratio)
        self.ffn1 = FFN2D(dim, hidden_dim=hidden_dim, dropout=ffn_dropout, act=ffn_act, norm=ffn_norm)
        self.sgca = SGCA(pool_kernel=sgca_pool_kernel, pool_mode=sgca_pool_mode)
        self.ffn2 = FFN2D(dim, hidden_dim=hidden_dim, dropout=ffn_dropout, act=ffn_act, norm=ffn_norm)

        # residual scaling for the SGCA branch (optional, helps)
        self.beta = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ffn1(x)
        x = x + self.beta * (self.sgca(x) - x)  # keep SGCA effect as a residual delta
        x = self.ffn2(x)
        return x
# ------------
# Partial Conv
# ------------
class PartialConv2d(nn.Conv2d):
    def __init__(self, *args, **kwargs):

        # whether the mask is multi-channel or not
        if 'multi_channel' in kwargs:
            self.multi_channel = kwargs['multi_channel']
            kwargs.pop('multi_channel')
        else:
            self.multi_channel = False

        self.return_mask = True

        super(PartialConv2d, self).__init__(*args, **kwargs)

        if self.multi_channel:
            self.weight_maskUpdater = torch.ones(self.out_channels, self.in_channels, self.kernel_size[0],
                                                 self.kernel_size[1])
        else:
            self.weight_maskUpdater = torch.ones(1, 1, self.kernel_size[0], self.kernel_size[1])

        self.slide_winsize = self.weight_maskUpdater.shape[1] * self.weight_maskUpdater.shape[2] * \
                             self.weight_maskUpdater.shape[3]

        self.last_size = (None, None)
        self.update_mask = None
        self.mask_ratio = None

    def forward(self, input, mask=None):

        if mask is not None or self.last_size != (input.data.shape[2], input.data.shape[3]):
            self.last_size = (input.data.shape[2], input.data.shape[3])

            with torch.no_grad():
                if self.weight_maskUpdater.type() != input.type():
                    self.weight_maskUpdater = self.weight_maskUpdater.to(input)

                if mask is None:
                    # if mask is not provided, create a mask
                    if self.multi_channel:
                        mask = torch.ones(input.data.shape[0], input.data.shape[1], input.data.shape[2],
                                          input.data.shape[3]).to(input)
                    else:
                        mask = torch.ones(1, 1, input.data.shape[2], input.data.shape[3]).to(input)
                tem_padding = self.padding[0]
                padded_input = F.pad(mask, (tem_padding, tem_padding, tem_padding, tem_padding), mode='constant', value=1)
                self.update_mask = F.conv2d(padded_input, self.weight_maskUpdater, bias=None, stride=self.stride, dilation=self.dilation, groups=1)
                # self.update_mask = F.conv2d(mask, self.weight_maskUpdater, bias=None, stride=self.stride,
                                            # padding=self.padding, dilation=self.dilation, groups=1)

                self.mask_ratio = self.slide_winsize / (self.update_mask + 1e-8)
                # self.mask_ratio = torch.max(self.update_mask)/(self.update_mask + 1e-8)
                lower_b = (((self.kernel_size[0] * self.kernel_size[1]) * 3 * 2)//10) - 1
                upper_b = (((self.kernel_size[0] * self.kernel_size[1]) * 3 * 2)//10)
                self.update_mask = torch.clamp(self.update_mask, lower_b, upper_b)
                self.update_mask = self.update_mask - lower_b
                self.update_mask = torch.clamp(self.update_mask, 0, 1)
                self.mask_ratio = torch.mul(self.mask_ratio, self.update_mask)

        if self.update_mask.type() != input.type() or self.mask_ratio.type() != input.type():
            self.update_mask.to(input)
            self.mask_ratio.to(input)

        raw_out = super(PartialConv2d, self).forward(torch.mul(input, mask) if mask is not None else input)

        if self.bias is not None:
            bias_view = self.bias.view(1, self.out_channels, 1, 1)
            output = torch.mul(raw_out - bias_view, self.mask_ratio) + bias_view
            output = torch.mul(output, self.update_mask)
        else:
            output = torch.mul(raw_out, self.mask_ratio)

        if self.return_mask:
            return output, self.update_mask
        else:
            return output

# --------------------------
# PConv-BatchNorm-Activation
# --------------------------
class PConvBNActiv(nn.Module):

    def __init__(self, in_channels, out_channels, bn=True, sample='none-3', activ='relu', bias=False):
        super(PConvBNActiv, self).__init__()

        if sample == 'down-7':
            self.conv = PartialConv2d(in_channels, out_channels, kernel_size=7, stride=2, padding=3, bias=bias, multi_channel = True)
        elif sample == 'down-5':
            self.conv = PartialConv2d(in_channels, out_channels, kernel_size=5, stride=2, padding=2, bias=bias, multi_channel = True)
        elif sample == 'down-3':
            self.conv = PartialConv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=bias, multi_channel = True)
        else:
            self.conv = PartialConv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias, multi_channel = True)

        if bn:
            self.bn = nn.BatchNorm2d(out_channels)

        if activ == 'relu':
            self.activation = nn.ReLU()
        elif activ == 'leaky':
            self.activation = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, images, masks):

        images, masks = self.conv(images, masks)
        if hasattr(self, 'bn'):
            images = self.bn(images)
        if hasattr(self, 'activation'):
            images = self.activation(images)

        return images, masks


class PConvRCNActiv(nn.Module):

    def __init__(self, in_channels, out_channels, bn=True, sample='none-3', activ='relu', bias=False):
        super(PConvRCNActiv, self).__init__()

        if sample == 'down-7':
            self.conv = PartialConv2d(in_channels, out_channels, kernel_size=7, stride=2, padding=3, bias=bias, multi_channel = True)
        elif sample == 'down-5':
            self.conv = PartialConv2d(in_channels, out_channels, kernel_size=5, stride=2, padding=2, bias=bias, multi_channel = True)
        elif sample == 'down-3':
            self.conv = PartialConv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=bias, multi_channel = True)
        else:
            self.conv = PartialConv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=bias, multi_channel = True)

        if bn:
            # self.bn = nn.BatchNorm2d(out_channels)
            self.bn = RCNModule(out_channels)

        if activ == 'relu':
            self.activation = nn.ReLU()
        elif activ == 'leaky':
            self.activation = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, images, masks):

        images, masks = self.conv(images, masks)
        if hasattr(self, 'bn'):
            images = self.bn(images,masks)
        if hasattr(self, 'activation'):
            images = self.activation(images)

        return images, masks

class MGI(nn.Module):

    def __init__(self, in_channels=3, out_channels=3, up_sampling_node='nearest',
                 init_weights=True):
        super(MGI, self).__init__()

        self.freeze_ec_bn = False
        self.up_sampling_node = up_sampling_node

        self.ec_images_1 = PConvRCNActiv(in_channels, 64, bn=False, sample='down-7')
        self.ec_images_2 = PConvRCNActiv(64, 128, sample='down-5')
        self.ec_images_3 = PConvRCNActiv(128, 256, sample='down-5')
        self.ec_images_4 = PConvRCNActiv(256, 512, sample='down-3')
        self.ec_images_5 = PConvRCNActiv(512, 512, sample='down-3')
        self.ec_images_6 = PConvRCNActiv(512, 512, sample='down-3')
        self.ec_images_7 = PConvRCNActiv(512, 512, sample='down-3')

        self.sgca_block = SGCABlock(
            dim=512,
            ffn_ratio=4.0,
            ffn_dropout=0.0,
            ffn_act="gelu",
            ffn_norm="cln",
            sgca_pool_kernel=8,
            sgca_pool_mode="avg"
        )

        self.dc_images_7 = PConvBNActiv(512 + 512, 512, activ='leaky')
        self.dc_images_6 = PConvBNActiv(512 + 512, 512, activ='leaky')
        self.dc_images_5 = PConvBNActiv(512 + 512, 512, activ='leaky')
        self.dc_images_4 = PConvBNActiv(512 + 256, 256, activ='leaky')
        self.dc_images_3 = PConvBNActiv(256 + 128, 128, activ='leaky')
        self.dc_images_2 = PConvBNActiv(128 + 64, 64, activ='leaky')
        self.dc_images_1 = PConvBNActiv(64 + out_channels, out_channels, bn=False, sample='none-3', activ=None, bias=True)

        self.tanh = nn.Tanh()

        if init_weights:
            self.apply(weights_init())

    def forward(self, input_images, input_masks):

        ec_images = {}

        ec_images['ec_images_0'], ec_images['ec_images_masks_0'] = input_images, input_masks
        ec_images['ec_images_1'], ec_images['ec_images_masks_1'] = self.ec_images_1(input_images, input_masks)
        ec_images['ec_images_2'], ec_images['ec_images_masks_2'] = self.ec_images_2(ec_images['ec_images_1'], ec_images['ec_images_masks_1'])
        ec_images['ec_images_3'], ec_images['ec_images_masks_3'] = self.ec_images_3(ec_images['ec_images_2'], ec_images['ec_images_masks_2'])
        ec_images['ec_images_4'], ec_images['ec_images_masks_4'] = self.ec_images_4(ec_images['ec_images_3'], ec_images['ec_images_masks_3'])
        ec_images['ec_images_5'], ec_images['ec_images_masks_5'] = self.ec_images_5(ec_images['ec_images_4'], ec_images['ec_images_masks_4'])
        ec_images['ec_images_6'], ec_images['ec_images_masks_6'] = self.ec_images_6(ec_images['ec_images_5'], ec_images['ec_images_masks_5'])
        ec_images['ec_images_7'], ec_images['ec_images_masks_7'] = self.ec_images_7(ec_images['ec_images_6'], ec_images['ec_images_masks_6'])

        ec_images['ec_images_7'] = self.sgca_block(ec_images['ec_images_7'])

        # decoder
        dc_images, dc_images_masks = ec_images['ec_images_7'], ec_images['ec_images_masks_7']
        for level in range(7, 0, -1):
            ec_images_skip_key = f'ec_images_{level - 1}'
            ec_masks_skip_key = f'ec_images_masks_{level - 1}'
            dc_conv_key = f'dc_images_{level}'

            dc_images = F.interpolate(dc_images, scale_factor=2, mode=self.up_sampling_node)
            dc_images_masks = F.interpolate(dc_images_masks, scale_factor=2, mode=self.up_sampling_node)

            dc_images = torch.cat((dc_images, ec_images[ec_images_skip_key]), dim=1)
            dc_images_masks = torch.cat((dc_images_masks, ec_images[ec_masks_skip_key]), dim=1)

            dc_images, dc_images_masks = getattr(self, dc_conv_key)(dc_images, dc_images_masks)

        return self.tanh(dc_images)