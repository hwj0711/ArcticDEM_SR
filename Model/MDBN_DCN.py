import math
import torch
from torch import nn as nn
import torch.nn.functional as F
# from basicsr.utils.registry import ARCH_REGISTRY
from mmcv.ops.modulated_deform_conv import ModulatedDeformConv2dPack as DCN

def make_layer(basic_block, num_basic_block, **kwarg):
    """Make layers by stacking the same blocks.

    Args:
        basic_block (nn.module): nn.module class for basic block.
        num_basic_block (int): number of blocks.

    Returns:
        nn.Sequential: Stacked blocks in nn.Sequential.
    """
    layers = []
    for _ in range(num_basic_block):
        layers.append(basic_block(**kwarg))
    return nn.Sequential(*layers)

# @ARCH_REGISTRY.register()
class MDBN(nn.Module):
    def __init__(self, num_in_ch=1, num_out_ch=1, num_feat=64, num_block=6, upscale=4, res_scale=1.0):
        super(MDBN, self).__init__()
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        # self.body = make_layer(ResidualBlock, num_block, num_feat=num_feat, res_scale=res_scale)
        self.mm1 = ResidualBlock()
        self.mm2 = ResidualBlock()
        self.mm3 = ResidualBlock()
        self.mm4 = ResidualBlock()
        self.mm5 = ResidualBlock()
        self.mm6 = ResidualBlock()
        self.conv_after_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

        self.dconv2_2 = DCN(num_feat, 4 * num_feat, 3, 1, 1)
        # m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
        self.upsample1 = nn.PixelShuffle(2)
        self.dconv2_3 = DCN(num_feat, 4 * num_feat, 3, 1, 1)
        # m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
        self.upsample2 = nn.PixelShuffle(2)
        # self.upsample = Upsample(upscale, num_feat)

        # self.dconv2_2 = DCN(64, 64, 3, 1, 1)
        # self.dconv2_3 = DCN(64, 64, 3, 1, 1)
        # self.dconv2_4 = DCN(64, 1, 3, 1, 1)

        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

    def forward(self, x, weight):
        x = self.conv_first(x)
        x1 = self.mm1(x, weight)
        x2 = self.mm2(x1, weight)
        x3 = self.mm3(x2, weight)
        x4 = self.mm4(x3, weight)
        x5 = self.mm5(x4, weight)
        x6 = self.mm6(x5, weight)

        res = self.conv_after_body(x6)
        res += x

        res = swish(self.dconv2_2(res))
        res = self.upsample1(res)
        res = swish(self.dconv2_3(res))
        y = self.upsample2(res)

        x = self.conv_last(y)
        # x = self.conv_last(res)
        return x
def swish(x):
    return F.relu(x)
class PositionAttentionModule_efficient(nn.Module):
    """ Position attention module"""
    def __init__(self, in_channels, **kwargs):
        super(PositionAttentionModule_efficient, self).__init__()
        self.conv_a = nn.Sequential(
            nn.Conv2d(1, in_channels, 1),
            nn.ReLU()
        )
        self.conv_b = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.conv_c = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.conv_d = nn.Conv2d(in_channels, in_channels, 1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, feature_maps, depth):
        depth_feat = self.conv_a(depth)

        batch_size, _, height, width = feature_maps.size()

        feat_b = self.conv_b(feature_maps).view(batch_size, -1, height * width).permute(0, 2, 1) # bsx(hxw)xch/8
        feat_c = self.conv_c(depth_feat).view(batch_size, -1, height * width) # bsxch/8x(hxw)
        feat_d = self.conv_d(depth_feat).view(batch_size, -1, height * width) # bsxchx(hxw)

        attention_s = self.softmax(torch.bmm(feat_d, feat_b))
        feat_e = torch.bmm(attention_s, feat_c).view(batch_size, -1, height, width)

        return feat_e
class SPADE(nn.Module):#DFN
    def __init__(self, nf, in_channels=1, ks=3, pw=1, param_free_norm_type='instance', use_attention=False):
        super().__init__()
        self.use_attention = use_attention
        if self.use_attention:
            self.attenModule = PositionAttentionModule_efficient(nf)

        if param_free_norm_type == 'instance':
            self.param_free_norm = nn.InstanceNorm2d(nf, affine=False)
        # elif param_free_norm_type == 'syncbatch':
        #     self.param_free_norm = SynchronizedBatchNorm2d(nf, affine=False)
        elif param_free_norm_type == 'batch':
            self.param_free_norm = nn.BatchNorm2d(nf, affine=False)
        else:
            raise ValueError('%s is not a recognized param-free norm type in SPADE'
                             % param_free_norm_type)

        # The dimension of the intermediate embedding space. Yes, hardcoded.
        nhidden = nf
        # ks = 3
        # pw = 1 #ks // 2
        self.mlp_shared = nn.Sequential(
            nn.Conv2d(in_channels, nhidden, kernel_size=ks, padding=pw),
            nn.ReLU()
        )
        self.mlp_gamma = nn.Conv2d(nhidden, nf, kernel_size=ks, padding=pw)
        self.mlp_beta = nn.Conv2d(nhidden, nf, kernel_size=ks, padding=pw)

    def forward(self, x, segmap):
        # upsampling the depth map
        if segmap.shape[2] != x.shape[2]:
            segmap = F.interpolate(segmap, size=x.size()[2:], mode='nearest')

        # use the attention module before normalization
        if self.use_attention:
            x = self.attenModule(x, segmap)

        # Part 1. generate parameter-free normalized activations
        normalized = self.param_free_norm(x)

        # Part 2. produce scaling and bias conditioned on semantic map
        actv = self.mlp_shared(segmap)
        gamma = self.mlp_gamma(actv)
        beta = self.mlp_beta(actv)

        # apply scale and bias
        out = normalized * (1 + gamma) + beta

        return out

class Depth_Residual_Block(nn.Module):#DGB
    def __init__(self, depth_ch=1, nf=64, use_attention=False):
        super(Depth_Residual_Block, self).__init__()
        conv1 = [
            nn.Conv2d(in_channels=nf, out_channels=nf, kernel_size=3, stride=1, padding=1, bias=True),
            nn.InstanceNorm2d(nf, affine=False)
        ]
        self.norm1 = SPADE(nf, in_channels=depth_ch, use_attention=use_attention)
        self.actv1 = nn.ReLU(True)

        conv2 = [
            nn.Conv2d(in_channels=nf, out_channels=nf, kernel_size=3, stride=1, padding=1, bias=True),
            nn.InstanceNorm2d(nf, affine=False)]
        self.norm2 = SPADE(nf, in_channels=depth_ch, use_attention=use_attention)

        self.conv1 = nn.Sequential(*conv1)
        self.conv2 = nn.Sequential(*conv2)

    def forward(self, feature_maps, depth_map):
        fea_norm = self.norm1(self.conv1(feature_maps), depth_map)
        fea_norm_actv = self.actv1(fea_norm)

        fea_norm2 = self.norm2(self.conv2(fea_norm_actv), depth_map)

        out = torch.add(feature_maps, fea_norm2)
        out = F.relu(out)
        return out

class RegionWiseAvgPooling(nn.Module):
    def __init__(self):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, feature_map, mask):
        # if mask.size(2) != feature_map.size(2) or mask.size(3) != feature_map.size(3):
        #     mask = F.interpolate(mask, size=(feature_map.size(2), feature_map.size(3)), mode='bilinear',
        #                          align_corners=True)
        #     mask = (mask >= 0.5).type_as(mask)
        out = list()
        for i in range(mask.size(1)):
            region_mask = torch.cat([mask[:, i, :, :].unsqueeze(1)] * feature_map.size(1), dim=1)
            # new version
            # print("region_mask:",region_mask.shape)
            # print("feature_map:",feature_map.shape)
            matrix = region_mask * feature_map
            # print("matrix:",matrix.shape)
            sum_feat = torch.sum(matrix, dim=(2,3))
            sum_mask = torch.sum(region_mask, dim=(2,3))
            val = sum_feat / (sum_mask+1e-10)
            out.append(val.unsqueeze(1))
            # original version
            # out.append(self.avg_pool(region_mask * feature_map).squeeze(2).squeeze(2).unsqueeze(1))
        return torch.cat(out, dim=1)
class ResidualBlock(nn.Module):
    def __init__(self, num_feat=64, res_scale=1):
        super(ResidualBlock, self).__init__()
        self.res_scale = res_scale
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # Depth-wise average pooling
        self.pool = RegionWiseAvgPooling()

        self.baseblock1 = BaseBlock(num_feat)
        self.baseblock2 = BaseBlock(num_feat)
        self.DGB = Depth_Residual_Block(nf=num_feat)



    def forward(self, x, weight):
        pool = self.pool(feature_map=x, mask=weight)

        # pool = self.avg_pool(x * weight)
        duplicated_st = pool.repeat(1, pool.size(2), 1).unsqueeze(1)

        x = self.baseblock1(x)
        x = self.baseblock2(x)

        identity = self.DGB(x, duplicated_st)

        return identity

class BaseBlock(nn.Module):
    def __init__(self, num_feat):
        super(BaseBlock, self).__init__()
        self.uconv1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.uconv2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.dconv = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.act = nn.GELU()

    def forward(self, x):
        x1 = self.uconv2(self.act(self.uconv1(x)))
        x2 = self.dconv(x)
        x = self.act(x1 + x2)
        return x

class Upsample(nn.Sequential):
    """Upsample module.

    Args:
        scale (int): Scale factor. Supported scales: 2^n and 3.
        num_feat (int): Channel number of intermediate features.
    """

    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # scale = 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(DCN(num_feat, 4 * num_feat, 3, 1, 1))
                # m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(DCN(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. Supported scales: 2^n and 3.')
        super(Upsample, self).__init__(*m)

if __name__ == '__main__':
    upscale = 4
    # height = (1024 // upscale // window_size + 1) * window_size
    # width = (720 // upscale // window_size + 1) * window_size
    model = MDBN()
    print(model)

    lr = torch.randn(8, 1, 64, 64)
    weight = torch.randn(8, 1, 64, 64)
    # rgb = torch.randn(8, 3, 256, 256)

    x = model(lr,weight)
    print(x.shape)
 # 生成代码，计算flops
 #    from thop import profile
 #    from thop import clever_format
 #
 #    flops, params = profile(model, inputs=(lr,))
 #    print('flops: ', flops / 1e9)  # 单位为G
 #    print('params: ', params)
 #
 #    print("###########")
 #    macs, params = clever_format([flops, params], "%.3f")
 #    print(flops, params)

