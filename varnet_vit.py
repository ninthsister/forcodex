"""
Copyright (c) Facebook, Inc. and its affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import fastmri
from fastmri.data import transforms

from unet import Unet


class NormUnet(nn.Module):
    """Unchanged normalized U-Net used by sensitivity-estimation branch."""

    def __init__(
        self,
        chans: int,
        num_pools: int,
        in_chans: int = 2,
        out_chans: int = 2,
        drop_prob: float = 0.0,
    ):
        super().__init__()

        self.unet = Unet(
            in_chans=in_chans,
            out_chans=out_chans,
            chans=chans,
            num_pool_layers=num_pools,
            drop_prob=drop_prob,
        )

    def complex_to_chan_dim(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w, two = x.shape
        assert two == 2
        return x.permute(0, 4, 1, 2, 3).reshape(b, 2 * c, h, w)

    def chan_complex_to_last_dim(self, x: torch.Tensor) -> torch.Tensor:
        b, c2, h, w = x.shape
        assert c2 % 2 == 0
        c = c2 // 2
        return x.view(b, 2, c, h, w).permute(0, 2, 3, 4, 1).contiguous()

    def norm(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        x = x.view(b, 2, c // 2 * h * w)

        mean = x.mean(dim=2).view(b, 2, 1, 1)
        std = x.std(dim=2).view(b, 2, 1, 1)

        x = x.view(b, c, h, w)

        return (x - mean) / std, mean, std

    def unnorm(self, x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return x * std + mean

    def pad(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[List[int], List[int], int, int]]:
        _, _, h, w = x.shape
        w_mult = ((w - 1) | 15) + 1
        h_mult = ((h - 1) | 15) + 1
        w_pad = [math.floor((w_mult - w) / 2), math.ceil((w_mult - w) / 2)]
        h_pad = [math.floor((h_mult - h) / 2), math.ceil((h_mult - h) / 2)]
        x = F.pad(x, w_pad + h_pad)

        return x, (h_pad, w_pad, h_mult, w_mult)

    def unpad(
        self,
        x: torch.Tensor,
        h_pad: List[int],
        w_pad: List[int],
        h_mult: int,
        w_mult: int,
    ) -> torch.Tensor:
        return x[..., h_pad[0] : h_mult - h_pad[1], w_pad[0] : w_mult - w_pad[1]]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not x.shape[-1] == 2:
            raise ValueError("Last dimension must be 2 for complex.")

        x = self.complex_to_chan_dim(x)
        x, mean, std = self.norm(x)
        x, pad_sizes = self.pad(x)

        x = self.unet(x)

        x = self.unpad(x, *pad_sizes)
        x = self.unnorm(x, mean, std)
        x = self.chan_complex_to_last_dim(x)

        return x


class SensitivityModel(nn.Module):
    """Sensitivity-estimation branch kept consistent with original fastMRI code."""

    def __init__(
        self,
        chans: int,
        num_pools: int,
        in_chans: int = 2,
        out_chans: int = 2,
        drop_prob: float = 0.0,
        mask_center: bool = True,
    ):
        super().__init__()
        self.mask_center = mask_center
        self.norm_unet = NormUnet(
            chans,
            num_pools,
            in_chans=in_chans,
            out_chans=out_chans,
            drop_prob=drop_prob,
        )

    def chans_to_batch_dim(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        b, c, h, w, comp = x.shape
        return x.view(b * c, 1, h, w, comp), b

    def batch_chans_to_chan_dim(self, x: torch.Tensor, batch_size: int) -> torch.Tensor:
        bc, _, h, w, comp = x.shape
        c = bc // batch_size
        return x.view(batch_size, c, h, w, comp)

    def divide_root_sum_of_squares(self, x: torch.Tensor) -> torch.Tensor:
        return x / fastmri.rss_complex(x, dim=1).unsqueeze(-1).unsqueeze(1)

    def get_pad_and_num_low_freqs(
        self, mask: torch.Tensor, num_low_frequencies: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if num_low_frequencies is None or num_low_frequencies == 0:
            squeezed_mask = mask[:, 0, 0, :, 0].to(torch.int8)
            cent = squeezed_mask.shape[1] // 2
            left = torch.argmin(squeezed_mask[:, :cent].flip(1), dim=1)
            right = torch.argmin(squeezed_mask[:, cent:], dim=1)
            num_low_frequencies_tensor = torch.max(
                2 * torch.min(left, right), torch.ones_like(left)
            )
        else:
            num_low_frequencies_tensor = num_low_frequencies * torch.ones(
                mask.shape[0], dtype=mask.dtype, device=mask.device
            )

        pad = (mask.shape[-2] - num_low_frequencies_tensor + 1) // 2

        return pad.type(torch.long), num_low_frequencies_tensor.type(torch.long)

    def forward(
        self,
        masked_kspace: torch.Tensor,
        mask: torch.Tensor,
        num_low_frequencies: Optional[int] = None,
    ) -> torch.Tensor:
        if self.mask_center:
            pad, num_low_freqs = self.get_pad_and_num_low_freqs(mask, num_low_frequencies)
            masked_kspace = transforms.batched_mask_center(masked_kspace, pad, pad + num_low_freqs)

        images, batches = self.chans_to_batch_dim(fastmri.ifft2c(masked_kspace))

        return self.divide_root_sum_of_squares(
            self.batch_chans_to_chan_dim(self.norm_unet(images), batches)
        )


class ViTImageRestoration(nn.Module):
    """Patch-based ViT restoration network operating in image domain."""

    def __init__(
        self,
        in_chans: int = 2,
        out_chans: int = 2,
        patch_size: int = 8,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        if embed_dim % 4 != 0:
            raise ValueError("embed_dim must be divisible by 4 for 2D sin-cos embedding.")
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.out_chans = out_chans

        self.patch_embed = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.patch_decode = nn.Linear(embed_dim, out_chans * patch_size * patch_size)

    def _complex_to_channels(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w, two = x.shape
        if c != 1 or two != 2:
            raise ValueError("Expected image tensor with shape [B, 1, H, W, 2].")
        return x.permute(0, 1, 4, 2, 3).reshape(b, 2, h, w)

    def _channels_to_complex(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        if c != 2:
            raise ValueError("Expected channel tensor with shape [B, 2, H, W].")
        return x.view(b, 1, 2, h, w).permute(0, 1, 3, 4, 2).contiguous()

    @staticmethod
    def _build_2d_sincos_pos_embed(
        grid_h: int,
        grid_w: int,
        embed_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if embed_dim % 4 != 0:
            raise ValueError("embed_dim must be divisible by 4.")
        half = embed_dim // 2
        quarter = embed_dim // 4

        ys = torch.arange(grid_h, device=device, dtype=dtype)
        xs = torch.arange(grid_w, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        omega = torch.arange(quarter, device=device, dtype=dtype)
        omega = 1.0 / (10000 ** (omega / max(quarter - 1, 1)))

        out_y = torch.einsum("hw,d->hwd", grid_y, omega)
        out_x = torch.einsum("hw,d->hwd", grid_x, omega)

        pos = torch.cat([out_y.sin(), out_y.cos(), out_x.sin(), out_x.cos()], dim=-1)
        return pos.view(1, grid_h * grid_w, half * 2)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self._complex_to_channels(image)
        b, _, h, w = x.shape

        pad_h = (self.patch_size - h % self.patch_size) % self.patch_size
        pad_w = (self.patch_size - w % self.patch_size) % self.patch_size
        if pad_h or pad_w:
            x = F.pad(x, [0, pad_w, 0, pad_h], mode="reflect")

        hp, wp = x.shape[-2], x.shape[-1]
        tokens = self.patch_embed(x)
        gh, gw = tokens.shape[-2], tokens.shape[-1]
        tokens = tokens.flatten(2).transpose(1, 2)

        pos = self._build_2d_sincos_pos_embed(gh, gw, tokens.shape[-1], tokens.device, tokens.dtype)
        tokens = self.encoder(tokens + pos)

        patch = self.patch_decode(tokens)
        patch = patch.view(b, gh * gw, self.out_chans, self.patch_size, self.patch_size)
        patch = patch.view(b, gh, gw, self.out_chans, self.patch_size, self.patch_size)
        patch = patch.permute(0, 3, 1, 4, 2, 5).contiguous().view(b, self.out_chans, hp, wp)

        if pad_h or pad_w:
            patch = patch[:, :, :h, :w]

        return self._channels_to_complex(patch)


class ViTDataConsistencyBlock(nn.Module):
    """
    One reconstruction stage = image-domain ViT restoration + soft data consistency.
    """

    def __init__(self, image_model: nn.Module):
        super().__init__()
        self.image_model = image_model
        self.dc_weight = nn.Parameter(torch.ones(1))

    def sens_expand(self, x: torch.Tensor, sens_maps: torch.Tensor) -> torch.Tensor:
        return fastmri.fft2c(fastmri.complex_mul(x, sens_maps))

    def sens_reduce(self, x: torch.Tensor, sens_maps: torch.Tensor) -> torch.Tensor:
        return fastmri.complex_mul(fastmri.ifft2c(x), fastmri.complex_conj(sens_maps)).sum(
            dim=1, keepdim=True
        )

    def forward(
        self,
        current_kspace: torch.Tensor,
        ref_kspace: torch.Tensor,
        mask: torch.Tensor,
        sens_maps: torch.Tensor,
    ) -> torch.Tensor:
        zero = torch.zeros(1, 1, 1, 1, 1, device=current_kspace.device, dtype=current_kspace.dtype)
        soft_dc = torch.where(mask, current_kspace - ref_kspace, zero) * self.dc_weight

        image = self.sens_reduce(current_kspace, sens_maps)
        image = self.image_model(image)
        model_term = self.sens_expand(image, sens_maps)

        return current_kspace - soft_dc - model_term


class VarNetViT(nn.Module):
    """
    ViT-based variational reconstruction model.

    Input/output API is kept aligned with fastMRI VarNet:
      - input: masked_kspace [B, C, H, W, 2], mask, optional num_low_frequencies
      - output: reconstructed magnitude image [B, H, W]
    """

    def __init__(
        self,
        num_cascades: int = 12,
        sens_chans: int = 8,
        sens_pools: int = 4,
        mask_center: bool = True,
        vit_patch_size: int = 8,
        vit_embed_dim: int = 256,
        vit_depth: int = 6,
        vit_heads: int = 8,
        vit_mlp_ratio: float = 4.0,
        vit_dropout: float = 0.0,
    ):
        super().__init__()

        self.sens_net = SensitivityModel(
            chans=sens_chans,
            num_pools=sens_pools,
            mask_center=mask_center,
        )

        self.cascades = nn.ModuleList(
            [
                ViTDataConsistencyBlock(
                    ViTImageRestoration(
                        in_chans=2,
                        out_chans=2,
                        patch_size=vit_patch_size,
                        embed_dim=vit_embed_dim,
                        depth=vit_depth,
                        num_heads=vit_heads,
                        mlp_ratio=vit_mlp_ratio,
                        dropout=vit_dropout,
                    )
                )
                for _ in range(num_cascades)
            ]
        )

    def forward(
        self,
        masked_kspace: torch.Tensor,
        mask: torch.Tensor,
        num_low_frequencies: Optional[int] = None,
    ) -> torch.Tensor:
        sens_maps = self.sens_net(masked_kspace, mask, num_low_frequencies)
        kspace_pred = masked_kspace.clone()

        for cascade in self.cascades:
            kspace_pred = cascade(kspace_pred, masked_kspace, mask, sens_maps)

        return fastmri.rss(fastmri.complex_abs(fastmri.ifft2c(kspace_pred)), dim=1)
