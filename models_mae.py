# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# FAREL: Frequency-Aware REconstruction for representation Learning.
# Built on top of the original MAE implementation.
# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# DeiT: https://github.com/facebookresearch/deit
# MAE:  https://github.com/facebookresearch/mae
# --------------------------------------------------------

from functools import partial

import torch
import torch.nn as nn
import torch.distributed as dist

from timm.models.vision_transformer import PatchEmbed, Block

from util.pos_embed import get_2d_sincos_pos_embed


class GatherLayer(torch.autograd.Function):
    """
    Gathers tensors from all processes and supports backward propagation
    for the gradients across processes.
    """

    @staticmethod
    def forward(ctx, x):
        if dist.is_available() and dist.is_initialized():
            x = x.contiguous()  # ensure contiguous before collectives

            world_size = dist.get_world_size()
            output = [torch.empty_like(x) for _ in range(world_size)]
            dist.all_gather(output, x)
        else:
            output = [x]
        # returning a tuple is required for custom autograd Function
        return tuple(t.contiguous() for t in output)

    @staticmethod
    def backward(ctx, *grads):
        if dist.is_available() and dist.is_initialized():
            grads = [g.contiguous() for g in grads]

            # stack -> [world_size, ...]
            all_gradients = torch.stack(grads, dim=0).contiguous()

            # sum grads across ranks so each rank gets the right slice's total grad
            dist.all_reduce(all_gradients)

            grad_out = all_gradients[dist.get_rank()].contiguous()
        else:
            grad_out = grads[0].contiguous()
        return grad_out


def gather(X, dim=0):
    """Gathers tensors from all processes, supporting backward propagation."""
    gathered = GatherLayer.apply(X.contiguous())
    return torch.cat([t.contiguous() for t in gathered], dim=dim).contiguous()


class BarlowTwins(nn.Module):
    """Redundancy-Reduction (RR) head.

    The class token of each branch is passed through a 3-layer MLP projector
    and the redundancy-reduction loss is computed from the cross-correlation
    matrix of the two projected views (see ``forward_all4one``).
    """

    def __init__(self, out_dim, projector, lambd=0.5, norm_layer=nn.BatchNorm1d):
        super().__init__()

        self.lambd = lambd

        sizes = [out_dim] + list(map(int, projector.split('-')))
        layers = []
        for i in range(len(sizes) - 2):
            layers.append(nn.Linear(sizes[i], sizes[i + 1], bias=False))
            layers.append(norm_layer(sizes[i + 1]))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Linear(sizes[-2], sizes[-1], bias=False))
        self.projector = nn.Sequential(*layers)

        # normalization layer for the representations z1 and z2
        self.bn = nn.BatchNorm1d(sizes[-1], affine=False)

    def off_diagonal(self, x):
        # return a flattened view of the off-diagonal elements of a square matrix
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    def forward_all4one(self, y1, y2, lmbda=0.5, return_matrix=False, batch_norm=False):
        """Redundancy-Reduction objective (Eq. 3 in the paper).

        Following All4One, L2-normalization is applied to both projected
        embeddings before computing the cross-correlation matrix. The
        invariance (on-diagonal) and decorrelation (off-diagonal) terms are
        each RMS-normalized before being combined.
        """
        z1 = self.projector(y1)
        z2 = self.projector(y2)

        if batch_norm:
            c = self.bn(z1).T @ self.bn(z2)
            c.div_(y1.shape[0])
        else:
            z1 = torch.nn.functional.normalize(z1, dim=0)
            z2 = torch.nn.functional.normalize(z2, dim=0)
            c = z1.T @ z2

        on_diag = (torch.diagonal(c).add_(-1).pow_(2).mean() * 0.5).sqrt()
        off_diag = (self.off_diagonal(c).pow_(2).mean() * 0.5).sqrt()
        loss = ((1 - lmbda) * on_diag) + (lmbda * off_diag)

        if not return_matrix:
            return loss
        return loss, c, on_diag, off_diag


class FrequencyBandWeighting(nn.Module):
    """Frequency scoring module ``Q`` (paper Section 3.1).

    Partitions the per-patch spectrum into ``num_bins`` bands whose edges are
    log-spaced between half the fundamental patch frequency (``0.5 / patch``)
    and the Nyquist limit (``0.5``). Each band is assigned a scalar importance
    weight, initialized with a cosine profile that emphasizes mid-frequency
    bands, optionally learnable and constrained to ``[min_weight, max_weight]``
    via a sigmoid re-parameterization.
    """

    def __init__(self, patch_size, num_bins=5, learnable_weights=True,
                 min_weight=0.6, max_weight=1.2):
        super().__init__()

        self.patch_size = patch_size
        self.num_bins = num_bins
        self.learnable_weights = learnable_weights
        self.min_weight = min_weight
        self.max_weight = max_weight

        # Frequency bands defined from the fundamental patch frequency f_p = 1/p
        f_p = 1.0 / patch_size
        nyquist = 0.5

        edges = [0.0, 0.5 * f_p]
        if num_bins > 1:
            # log-space from 0.5*f_p to Nyquist
            log_edges = torch.logspace(
                torch.log10(torch.tensor(0.5 * f_p)),
                torch.log10(torch.tensor(nyquist)),
                steps=num_bins,
                device='cpu',
            )
            edges = [0.0] + log_edges.tolist()
        edges[-1] = nyquist  # ensure exact Nyquist

        self.bands = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]

        # Cosine importance profile (higher on mid-frequency bands)
        init_weights = self._cosine_init(num_bins)

        if learnable_weights:
            # store in unconstrained space; forward() maps back through sigmoid
            self.theta = nn.Parameter(self._inverse_sigmoid(init_weights))
        else:
            self.register_buffer("weights", init_weights)

    def _cosine_init(self, num_bins, w_min=0.6, w_max=1.0):
        if num_bins == 1:
            return torch.tensor([w_max])
        fp = torch.linspace(0, 1, steps=num_bins)  # normalized frequency positions
        profile = torch.cos((fp - 0.5) * torch.pi)
        return w_min + (w_max - w_min) * profile

    def _inverse_sigmoid(self, w):
        x = (w - self.min_weight) / (self.max_weight - self.min_weight)
        x = torch.clamp(x, 1e-6, 1 - 1e-6)
        return torch.log(x / (1 - x))

    def forward(self):
        if self.learnable_weights:
            weights = torch.sigmoid(self.theta)
            weights = self.min_weight + (self.max_weight - self.min_weight) * weights
            return weights
        return self.weights


class FAREL(nn.Module):
    """FAREL: Masked Autoencoder with a ViT backbone, a patch-wise frequency
    importance module and a Redundancy-Reduction head.

    A siamese architecture where both branches share the encoder, decoder,
    projector and frequency scoring module. Each branch reconstructs its masked
    view with a frequency-weighted reconstruction loss, while the projected
    class tokens of the two views feed the redundancy-reduction loss.
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3,
                 embed_dim=1024, depth=24, num_heads=16,
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
                 mlp_ratio=4., norm_layer=nn.LayerNorm, norm_pix_loss=False, encoder_state_dict=None,
                 barlowtwins_projetcor='1024-1024-1024', barlowtwins_lambd=0.5, barlowtwins_loss_coef=0.1,
                 bt_norm_layer=nn.BatchNorm1d,
                 freq_bins=5, freq_weights_learnable=True, freq_min_weight=0.6, freq_max_weight=1.2):
        super().__init__()

        # --------------------------------------------------------------------------
        # MAE encoder specifics
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=False)  # fixed sin-cos embedding

        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, qk_scale=None, norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        # --------------------------------------------------------------------------

        # --------------------------------------------------------------------------
        # MAE decoder specifics
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))

        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False)  # fixed sin-cos embedding

        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, qk_scale=None, norm_layer=norm_layer)
            for i in range(decoder_depth)])

        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * in_chans, bias=True)  # decoder to patch
        # --------------------------------------------------------------------------

        self.norm_pix_loss = norm_pix_loss

        # --------------------------------------------------------------------------
        # Redundancy-Reduction head
        self.barlow_twins = BarlowTwins(out_dim=embed_dim, projector=barlowtwins_projetcor,
                                        lambd=barlowtwins_lambd, norm_layer=bt_norm_layer)
        self.barlowtwins_loss_coef = barlowtwins_loss_coef
        # --------------------------------------------------------------------------

        # --------------------------------------------------------------------------
        # Frequency scoring module Q
        self.frequency_module = FrequencyBandWeighting(
            patch_size=patch_size, num_bins=freq_bins, learnable_weights=freq_weights_learnable,
            min_weight=freq_min_weight, max_weight=freq_max_weight)
        # --------------------------------------------------------------------------

        self.initialize_weights()

        if encoder_state_dict is not None:
            self.load_state_dict_encoder(encoder_state_dict)

    def load_state_dict_encoder(self, state_dict_path):
        checkpoint = torch.load(state_dict_path, map_location='cpu')

        print("Load pre-trained checkpoint from: %s" % state_dict_path)
        checkpoint_model = checkpoint['model']

        _to_delete = []
        for k in checkpoint_model.keys():
            if not k.startswith('blocks'):
                print(f'deleting key {k} from checkpoint...')
                _to_delete.append(k)

        for k in _to_delete:
            del checkpoint_model[k]

        for k in self.blocks.state_dict().keys():
            checkpoint_model[k] = checkpoint_model.pop('blocks.' + k)

        self.blocks.load_state_dict(checkpoint_model)

    def freeze_decoder(self):
        to_freeze = [self.decoder_embed, self.decoder_blocks, self.decoder_pred]
        for block in to_freeze:
            for param in block.parameters():
                param.requires_grad = False

    def unfreeze_decoder(self):
        to_freeze = [self.decoder_embed, self.decoder_blocks, self.decoder_pred]
        for block in to_freeze:
            for param in block.parameters():
                param.requires_grad = True

    def freeze_barlow_twins(self):
        for param in self.barlow_twins.parameters():
            param.requires_grad = False

    def unfreeze_barlow_twins(self):
        for param in self.barlow_twins.parameters():
            param.requires_grad = True

    def initialize_weights(self):
        # initialize (and freeze) pos_embed by sin-cos embedding
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.patch_embed.num_patches**.5), cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        decoder_pos_embed = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], int(self.patch_embed.num_patches**.5), cls_token=True)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        # initialize patch_embed like nn.Linear (instead of nn.Conv2d)
        w = self.patch_embed.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        # timm's trunc_normal_(std=.02) is effectively normal_(std=0.02) as cutoff is too big (2.)
        torch.nn.init.normal_(self.cls_token, std=.02)
        torch.nn.init.normal_(self.mask_token, std=.02)

        # initialize nn.Linear and nn.LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # we use xavier_uniform following official JAX ViT:
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def patchify(self, imgs):
        """
        imgs: (N, 3, H, W)
        x: (N, L, patch_size**2 *3)
        """
        p = self.patch_embed.patch_size[0]
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], 3, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p**2 * 3))
        return x

    def unpatchify(self, x):
        """
        x: (N, L, patch_size**2 *3)
        imgs: (N, 3, H, W)
        """
        p = self.patch_embed.patch_size[0]
        h = w = int(x.shape[1]**.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, 3))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], 3, h * p, h * p))
        return imgs

    def frequency_importance_scores(self, x, eps=1e-6):
        """Frequency scoring module Q (paper Section 3.1).

        Computes a per-patch importance score by running a 2D-FFT *locally
        within each patch* (preserving the spatial-frequency correspondence
        that a global FFT would destroy), aggregating the magnitude spectrum
        over the log-spaced frequency bands weighted by the learned band
        weights, and min-max normalizing the result to [0, 1] per image.

        Args:
            x: (B, C, H, W) input images.
        Returns:
            (B, N) patch importance scores in [0, 1].
        """
        B, C, H, W = x.shape
        patch = self.patch_embed.patch_size[0]
        N_h, N_w = H // patch, W // patch

        # ---- grayscale (luminance) ----
        if C == 3:
            x_gray = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        else:
            x_gray = x[:, 0]  # (B, H, W)

        # ---- extract patches (B, N_h, N_w, patch, patch) ----
        x_patches = x_gray.view(B, N_h, patch, N_w, patch)
        x_patches = x_patches.permute(0, 1, 3, 2, 4).contiguous()

        # ---- FFT per patch ----
        freq = torch.fft.fft2(x_patches, norm="ortho")     # (B, N_h, N_w, patch, patch)
        freq = torch.fft.fftshift(freq, dim=(-2, -1))       # center DC within each patch
        mag = freq.abs()

        # ---- radial frequency map on the patch grid ----
        yy, xx = torch.meshgrid(
            torch.linspace(-0.5, 0.5, patch, device=x.device),
            torch.linspace(-0.5, 0.5, patch, device=x.device),
            indexing="ij",
        )
        r = torch.sqrt(xx**2 + yy**2)  # (patch, patch)

        bands = self.frequency_module.bands
        band_weights = self.frequency_module().to(x.device)

        # ---- weighted per-patch energy per band ----
        freq_energy_patch = torch.zeros(B, N_h, N_w, device=x.device)
        for band, w in zip(bands, band_weights):
            f_low, f_high = band
            mask = ((r >= f_low) & (r < f_high)).float()   # (patch, patch)
            E = (mag * mask).mean(dim=(-2, -1))            # (B, N_h, N_w)
            freq_energy_patch += w * E

        freq_energy_patch = freq_energy_patch.view(B, -1)  # (B, N)

        # ---- min-max normalize to [0, 1] per image ----
        freq_energy_patch = (freq_energy_patch - freq_energy_patch.min(dim=1, keepdim=True)[0]) / \
                            (freq_energy_patch.max(dim=1, keepdim=True)[0] -
                             freq_energy_patch.min(dim=1, keepdim=True)[0] + eps)

        return freq_energy_patch

    def random_masking(self, x, mask_ratio):
        """
        Perform per-sample random masking by per-sample shuffling.
        Per-sample shuffling is done by argsort random noise.
        x: [N, L, D], sequence
        """
        N, L, D = x.shape  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        # generate the binary mask: 0 is keep, 1 is remove
        mask = torch.ones([N, L], device=x.device)
        mask[:, :len_keep] = 0
        # unshuffle to get the binary mask
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def forward_encoder(self, x, mask_ratio):
        # embed patches
        x = self.patch_embed(x)

        # add pos embed w/o cls token
        x = x + self.pos_embed[:, 1:, :]

        # masking: length -> length * mask_ratio
        x, mask, ids_restore = self.random_masking(x, mask_ratio)

        # append cls token
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # apply Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        return x, mask, ids_restore

    def forward_decoder(self, x, ids_restore):
        # embed tokens
        x = self.decoder_embed(x)

        # append mask tokens to sequence
        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)  # no cls token
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))  # unshuffle
        x = torch.cat([x[:, :1, :], x_], dim=1)  # append cls token

        # add pos embed
        x = x + self.decoder_pos_embed

        # apply Transformer blocks
        for blk in self.decoder_blocks:
            x = blk(x)

        x = self.decoder_norm(x)

        # predictor projection
        x = self.decoder_pred(x)

        # remove cls token
        x = x[:, 1:, :]

        return x

    def frequency_weighted_loss(self, pred, target, freq_scores, mask, alpha=0.3):
        """Frequency-weighted reconstruction loss (paper Eq. 2).

        Only masked patches contribute. Each masked patch n is weighted by
        ``omega_n = (1 - alpha) + alpha * s_n`` where ``s_n`` is its frequency
        importance score. ``alpha = 0`` recovers the standard unweighted MAE
        reconstruction loss.

        pred/target: (B, N, D)  patch pixels
        freq_scores: (B, N)     per-patch importance in [0, 1]
        mask:        (B, N)     0 = keep, 1 = remove
        """
        B = pred.size(0)
        batch_idx = torch.arange(B, device=pred.device).unsqueeze(1)

        # masked patch indices (fixed count per sample)
        masked_idx = mask.nonzero(as_tuple=False).view(B, -1, 2)[:, :, 1]

        # smoothed frequency weights
        w = freq_scores[batch_idx, masked_idx]              # (B, num_masked)
        w = (1 - alpha) + alpha * w.unsqueeze(-1)           # (B, num_masked, 1)

        pred_masked = pred[batch_idx, masked_idx]           # (B, num_masked, D)
        target_masked = target[batch_idx, masked_idx]

        loss = ((pred_masked - target_masked) ** 2) * w
        return loss.mean()

    def forward_representations(self, imgs, return_global_pooling=False):
        """
        imgs: [N, 3, H, W]
        Returns the (normalized) class-token representation, used for kNN eval.
        """
        x = self.patch_embed(imgs)
        x = x + self.pos_embed[:, 1:, :]
        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        for blk in self.blocks:
            x = blk(x)

        final_cls = self.norm(x)
        final_cls = final_cls[:, 0]

        if return_global_pooling:
            pooled = x[:, 1:, :].mean(dim=1)  # global pool without cls token
            pooled = self.norm(pooled)
            return final_cls, pooled

        return final_cls

    def forward(self, x1, x2, mask_ratio=0.75, mask_ratio2=None, bt_coef=None,
                freq_loss_alpha=0.3, bt_global_pooling=False, all4one_batch_normalization=False):
        """FAREL forward pass over the two augmented views.

        Returns the two frequency-weighted reconstruction losses, the
        redundancy-reduction loss, and the cross-correlation matrix with its
        on/off-diagonal terms (for logging).
        """
        if mask_ratio2 is None:
            mask_ratio2 = mask_ratio

        # encode + reconstruct both masked views
        latent1, mask1, ids_restore1 = self.forward_encoder(x1, mask_ratio)
        latent2, mask2, ids_restore2 = self.forward_encoder(x2, mask_ratio2)

        pred1 = self.forward_decoder(latent1, ids_restore1)  # [N, L, p*p*3]
        pred2 = self.forward_decoder(latent2, ids_restore2)  # [N, L, p*p*3]

        # frequency-weighted reconstruction (module Q scores the full input)
        target1 = self.patchify(x1)
        target2 = self.patchify(x2)
        freq_scores1 = self.frequency_importance_scores(x1)
        freq_scores2 = self.frequency_importance_scores(x2)
        mae_loss1 = self.frequency_weighted_loss(pred1, target1, freq_scores1, mask1, alpha=freq_loss_alpha)
        mae_loss2 = self.frequency_weighted_loss(pred2, target2, freq_scores2, mask2, alpha=freq_loss_alpha)

        # global image-level representation for the redundancy-reduction head
        if bt_global_pooling:
            y1 = latent1[:, 1:, :].mean(dim=1)  # global pool without cls token
            y2 = latent2[:, 1:, :].mean(dim=1)
        else:
            y1 = latent1[:, 0, :]  # class token
            y2 = latent2[:, 0, :]

        bt_loss, c, on_diag, off_diag = self.barlow_twins.forward_all4one(
            gather(y1), gather(y2), lmbda=self.barlow_twins.lambd,
            return_matrix=True, batch_norm=all4one_batch_normalization)

        if bt_coef is None:
            bt_coef = self.barlowtwins_loss_coef
        bt_loss = bt_coef * bt_loss

        return mae_loss1, mae_loss2, bt_loss, c, on_diag, off_diag


def farel_vit_base_patch16_dec512d8b(**kwargs):
    model = FAREL(
        patch_size=16, embed_dim=768, depth=12, num_heads=12,
        decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def farel_vit_small_patch16_dec512d8b(**kwargs):
    model = FAREL(
        patch_size=16, embed_dim=384, depth=12, num_heads=6,
        decoder_embed_dim=384, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def farel_vit_tiny_patch16_dec192d8b(**kwargs):
    model = FAREL(
        patch_size=16, embed_dim=192, depth=12, num_heads=3,
        decoder_embed_dim=192, decoder_depth=8, decoder_num_heads=16,
        mlp_ratio=4, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


# set recommended archs
farel_vit_base_patch16 = farel_vit_base_patch16_dec512d8b   # decoder: 512 dim, 8 blocks
farel_vit_small_patch16 = farel_vit_small_patch16_dec512d8b
farel_vit_tiny_patch16 = farel_vit_tiny_patch16_dec192d8b
