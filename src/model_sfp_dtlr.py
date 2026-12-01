import math

import torch
import torch.nn.functional as F
from torch import nn

from model.model import RECLIPPP as _BaseRECLIPPP


def _cfg_get(obj, name, default):
    return getattr(obj, name, default) if obj is not None else default


class DomainTransformRecursiveFilter(nn.Module):

    def __init__(self, sigma_s=30.0, sigma_r=0.30, num_iterations=1):
        super().__init__()
        self.sigma_s = float(sigma_s)
        self.sigma_r = float(sigma_r)
        self.num_iterations = int(num_iterations)

    def forward(self, img, joint_image):

        B, C, H, W = img.shape
        device = img.device
        dtype = img.dtype

        guide = joint_image.to(device=device, dtype=dtype)

        if guide.shape[-2:] != (H, W):
            guide = F.interpolate(
                guide,
                size=(H, W),
                mode="bilinear",
                align_corners=False
            )

        guide_min = guide.amin(dim=(2, 3), keepdim=True)
        guide_max = guide.amax(dim=(2, 3), keepdim=True)
        guide = (guide - guide_min) / (guide_max - guide_min).clamp_min(1e-6)

        grad_x = torch.abs(guide[:, :, :, 1:] - guide[:, :, :, :-1])
        grad_y = torch.abs(guide[:, :, 1:, :] - guide[:, :, :-1, :])

        grad_x = grad_x.sum(dim=1, keepdim=True)
        grad_y = grad_y.sum(dim=1, keepdim=True)

        ct_x = 1.0 + (self.sigma_s / max(self.sigma_r, 1e-6)) * grad_x
        ct_y = 1.0 + (self.sigma_s / max(self.sigma_r, 1e-6)) * grad_y

        ct_x = F.pad(ct_x, (1, 0, 0, 0), value=1.0)
        ct_y = F.pad(ct_y, (0, 0, 1, 0), value=1.0)

        out = img.clone()
        num_iter = max(int(self.num_iterations), 1)

        for i in range(num_iter):
            sigma_h = self.sigma_s * (
                math.sqrt(3.0) * (2.0 ** (num_iter - i - 1))
            ) / math.sqrt((4.0 ** num_iter) - 1.0)
            sigma_h = max(sigma_h, 1e-6)

            feedback = math.exp(-math.sqrt(2.0) / sigma_h)
            log_feedback = math.log(max(feedback, 1e-12))

            a_x = torch.exp(ct_x * log_feedback)
            a_y = torch.exp(ct_y * log_feedback)

            out = self._filter_horizontal(out, a_x)
            out = self._filter_vertical(out, a_y)

        return out

    def _filter_horizontal(self, img, a):
        B, C, H, W = img.shape
        out = img.clone()

        for w in range(1, W):
            out[:, :, :, w] = img[:, :, :, w] + a[:, :, :, w] * (
                out[:, :, :, w - 1] - img[:, :, :, w]
            )

        for w in range(W - 2, -1, -1):
            out[:, :, :, w] = out[:, :, :, w] + a[:, :, :, w + 1] * (
                out[:, :, :, w + 1] - out[:, :, :, w]
            )

        return out

    def _filter_vertical(self, img, a):
        B, C, H, W = img.shape
        out = img.clone()

        for h in range(1, H):
            out[:, :, h, :] = img[:, :, h, :] + a[:, :, h, :] * (
                out[:, :, h - 1, :] - img[:, :, h, :]
            )

        for h in range(H - 2, -1, -1):
            out[:, :, h, :] = out[:, :, h, :] + a[:, :, h + 1, :] * (
                out[:, :, h + 1, :] - out[:, :, h, :]
            )

        return out


class RECLIPPP(_BaseRECLIPPP):

    def __init__(self, cfg, clip_model, rank):
        super().__init__(cfg, clip_model, rank)


        sfp_cfg = _cfg_get(cfg.MODEL, "SFP_DTLR", None)

        # --- CP-SFP / PG-CP-SFP settings (source 862:615-623) ---
        self.sfp_enable = True
        self.sfp_topk = int(_cfg_get(sfp_cfg, "TOPK", 800))

        self.sfp_top_fraction = float(_cfg_get(sfp_cfg, "TOP_FRACTION", -1.0))
        self.sfp_min_score = -1e9
        self.sfp_logit_beta = float(_cfg_get(sfp_cfg, "LOGIT_BETA", 0.55))
        self.sfp_conf_thd = float(_cfg_get(sfp_cfg, "CONF_THD", 0.97))
        self.sfp_conf_scale = float(_cfg_get(sfp_cfg, "CONF_SCALE", 10.0))


        self.sfp_entropy_gate = bool(_cfg_get(sfp_cfg, "ENTROPY_GATE", False))
        self.sfp_entropy_tau_unrel = float(_cfg_get(sfp_cfg, "ENTROPY_TAU_UNREL", 0.0745))
        self.sfp_entropy_tau_rel = float(_cfg_get(sfp_cfg, "ENTROPY_TAU_REL", 0.1154))

        # Margin-aware SFP selection (source 862:625-632) -- left at the
        # shipped 862 defaults (disabled; ranking-only if ever enabled).
        self.sfp_margin_enable = False
        self.sfp_margin_lambda = 0.30
        self.sfp_margin_hard_enable = False
        self.sfp_margin_thd = 0.20

        self.sfp_debug_export = False
        self.sfp_debug_maps = {}
        self.sfp_last_stats_batch = []
        self.sfp_last_outlier_mask = None


        self.sfp_proxy_enable = bool(_cfg_get(sfp_cfg, "PROXY_ENABLE", True))
        self.sfp_proxy_lambda = float(_cfg_get(sfp_cfg, "PROXY_LAMBDA", 2.00))
        self.sfp_proxy_conf_thd = float(_cfg_get(sfp_cfg, "PROXY_CONF_THD", 0.95))
        self.sfp_proxy_kernel = int(_cfg_get(sfp_cfg, "PROXY_KERNEL", 5))
        self.sfp_cpsfp_update = bool(_cfg_get(sfp_cfg, "CPSFP_UPDATE", True))


        self.sfp_dtlr_enable = bool(_cfg_get(sfp_cfg, "DTLR_ENABLE", True))
        self.sfp_dtlr_beta = float(_cfg_get(sfp_cfg, "DTLR_BETA", 1.20))
        self.sfp_dtlr_sigma_s = float(_cfg_get(sfp_cfg, "DTLR_SIGMA_S", 70.0))

        self.sfp_dtlr_sigma_s_rel = float(_cfg_get(sfp_cfg, "DTLR_SIGMA_S_REL", -1.0))
        self.sfp_dtlr_sigma_r = float(_cfg_get(sfp_cfg, "DTLR_SIGMA_R", 1.50))
        self.sfp_dtlr_num_iter = int(_cfg_get(sfp_cfg, "DTLR_NUM_ITER", 1))
        self.sfp_dtlr_boundary_only = False

        self.sfp_dtlr_structure_protect_enable = True
        self.sfp_dtlr_structure_gain_thd = float(
            _cfg_get(sfp_cfg, "DTLR_STRUCTURE_GAIN_THD", 0.00)
        )

        self.sfp_dtlr_structure_classes = tuple(
            _cfg_get(sfp_cfg, "DTLR_STRUCTURE_CLASSES", [4, 8, 10])
        )
        self.sfp_dtlr_class_beta_enable = False
        self.sfp_dtlr_class_beta_classes = (4, 8, 10)
        self.sfp_dtlr_class_beta_scale = 0.75


        self.sfp_dtlr_filter = DomainTransformRecursiveFilter(
            sigma_s=self.sfp_dtlr_sigma_s,
            sigma_r=self.sfp_dtlr_sigma_r,
            num_iterations=self.sfp_dtlr_num_iter,
        )


        self._sfp_attn_cache = None
        penultimate_block = self.vit.transformer.resblock[-2]
        penultimate_block.attn.register_forward_hook(self._capture_sfp_attn)

        self._sfp_dtlr_print_done = False

    def _capture_sfp_attn(self, module, inputs, output):

        if isinstance(output, tuple) and len(output) > 1 and output[1] is not None:
            self._sfp_attn_cache = output[1].detach()
        else:
            self._sfp_attn_cache = None

    def compute_sfp_score(self, attn_weight, output_h, output_w):

        if attn_weight is None:
            return None

        if attn_weight.dim() == 4:
            attn_weight = attn_weight.mean(dim=1)

        cls_to_patch = attn_weight[:, 0, 1:]  # [B, HW]
        patch_self = torch.diagonal(
            attn_weight[:, 1:, 1:],
            dim1=-2,
            dim2=-1
        )
        sfp_score = cls_to_patch - patch_self
        sfp_score = sfp_score.reshape(attn_weight.shape[0], output_h, output_w)

        return sfp_score

    def sfp_logit_purify(self, output, sfp_score):

        self.sfp_last_outlier_mask = None
        self.sfp_last_stats_batch = []

        if (not getattr(self, "sfp_enable", False)) or sfp_score is None:
            return output

        B, C, H, W = output.shape
        device = output.device
        dtype = output.dtype

        sfp_score = sfp_score.to(device=device, dtype=dtype)
        if sfp_score.shape[-2:] != (H, W):
            sfp_score = F.interpolate(
                sfp_score.unsqueeze(1),
                size=(H, W),
                mode="nearest"
            ).squeeze(1)

        with torch.no_grad():
            prob = torch.softmax(output * float(self.sfp_conf_scale), dim=1)
            conf = prob.max(dim=1)[0]  # [B, H, W]


            p32 = prob.float().clamp_min(1e-12)
            ent = -(p32 * p32.log()).sum(dim=1)
            h_norm = ent / math.log(max(int(prob.shape[1]), 2))

            top2_prob = torch.topk(prob, k=2, dim=1).values  # [B, 2, H, W]
            margin = top2_prob[:, 0] - top2_prob[:, 1]       # [B, H, W], in [0, 1]

            flat_score = sfp_score.reshape(B, -1)
            flat_conf = conf.reshape(B, -1)
            flat_h_norm = h_norm.reshape(B, -1)
            flat_margin = margin.reshape(B, -1)

            outlier_flat = torch.zeros_like(flat_score, dtype=torch.bool)

            margin_enable = bool(getattr(self, "sfp_margin_enable", False))
            margin_lambda = float(getattr(self, "sfp_margin_lambda", 0.30))
            margin_hard_enable = bool(getattr(self, "sfp_margin_hard_enable", False))
            margin_thd = float(getattr(self, "sfp_margin_thd", 0.20))

            if margin_enable:
                score_min = flat_score.amin(dim=1, keepdim=True)
                score_max = flat_score.amax(dim=1, keepdim=True)
                flat_score_rank = (flat_score - score_min) / (score_max - score_min).clamp_min(1e-6)

                rank_score = flat_score_rank + margin_lambda * (1.0 - flat_margin)
            else:
                rank_score = flat_score

            for b in range(B):
                if getattr(self, "sfp_entropy_gate", False):

                    conf_unreliable = flat_h_norm[b] > float(self.sfp_entropy_tau_unrel)
                else:
                    conf_unreliable = flat_conf[b] < float(self.sfp_conf_thd)
                valid = (
                    (flat_score[b] > float(self.sfp_min_score)) &
                    conf_unreliable
                )

                if margin_enable and margin_hard_enable:
                    valid = valid & (flat_margin[b] < margin_thd)

                if not valid.any():
                    continue

                valid_count = int(valid.sum().item())
                top_fraction = float(getattr(self, "sfp_top_fraction", -1.0))
                if top_fraction > 0:
                    k = min(valid_count, int(math.ceil(top_fraction * valid_count)))
                else:
                    k = min(int(self.sfp_topk), valid_count)
                score_b = rank_score[b].masked_fill(~valid, float("-inf"))
                topk_idx = torch.topk(score_b, k=k, dim=0).indices
                outlier_flat[b, topk_idx] = True

            outlier_mask = outlier_flat.reshape(B, H, W)
            self.sfp_last_outlier_mask = outlier_mask.detach().float()

            if getattr(self, "sfp_debug_export", False):
                self.sfp_debug_maps["sfp_score"] = sfp_score.detach().float().cpu()
                self.sfp_debug_maps["sfp_outlier_mask"] = outlier_mask.detach().float().cpu()
                self.sfp_debug_maps["sfp_confidence"] = conf.detach().float().cpu()
                self.sfp_debug_maps["sfp_margin"] = margin.detach().float().cpu()

                self.sfp_debug_maps["normalized_entropy"] = h_norm.detach().float().cpu()
                self.sfp_debug_maps["combined_urd_score"] = rank_score.reshape(B, H, W).detach().float().cpu()
                if getattr(self, "sfp_entropy_gate", False):
                    m_u = (flat_h_norm > float(self.sfp_entropy_tau_unrel))
                else:
                    m_u = (flat_conf < float(self.sfp_conf_thd))
                self.sfp_debug_maps["unreliable_mask_Mu"] = m_u.reshape(B, H, W).detach().float().cpu()

        if not getattr(self, "sfp_cpsfp_update", True):

            return output

        update_mask = outlier_mask.to(device=device, dtype=dtype).unsqueeze(1)
        keep_mask = 1.0 - update_mask

        if update_mask.sum() < 1:
            return output

        kernel = torch.ones((1, 1, 3, 3), device=device, dtype=dtype)
        kernel[:, :, 1, 1] = 0.0

        neigh_sum = F.conv2d(
            output * keep_mask,
            kernel.expand(C, 1, 3, 3),
            padding=1,
            groups=C
        )
        neigh_count = F.conv2d(keep_mask, kernel, padding=1).clamp_min(1.0)
        neigh_mean = neigh_sum / neigh_count

        refined_target = neigh_mean
        proxy_available = torch.zeros((B, 1, H, W), device=device, dtype=dtype)

        if getattr(self, "sfp_proxy_enable", False):
            proxy_kernel_size = int(getattr(self, "sfp_proxy_kernel", 5))
            if proxy_kernel_size not in (3, 5):
                raise ValueError(
                    f"Unsupported sfp_proxy_kernel={proxy_kernel_size}. Use 3 or 5."
                )

            proxy_padding = proxy_kernel_size // 2
            proxy_kernel = torch.ones(
                (1, 1, proxy_kernel_size, proxy_kernel_size),
                device=device,
                dtype=dtype
            )

            if getattr(self, "sfp_entropy_gate", False):
                high_conf = (h_norm < float(self.sfp_entropy_tau_rel)).to(dtype).unsqueeze(1)
            else:
                high_conf = (conf > float(self.sfp_proxy_conf_thd)).to(dtype).unsqueeze(1)
            proxy_source_mask = high_conf * keep_mask

            proxy_sum = F.conv2d(
                output * proxy_source_mask,
                proxy_kernel.expand(C, 1, proxy_kernel_size, proxy_kernel_size),
                padding=proxy_padding,
                groups=C
            )
            proxy_count = F.conv2d(
                proxy_source_mask,
                proxy_kernel,
                padding=proxy_padding
            )

            proxy_available = (proxy_count > 0).to(dtype)
            proxy_mean = proxy_sum / proxy_count.clamp_min(1.0)

            proxy_lambda = float(getattr(self, "sfp_proxy_lambda", 2.0))
            refined_target = neigh_mean + proxy_lambda * proxy_available * (
                proxy_mean - neigh_mean
            )

            if getattr(self, "sfp_debug_export", False):
                self.sfp_debug_maps["high_conf_proxy_mean"] = proxy_mean.detach().float().cpu()
                self.sfp_debug_maps["high_conf_mask"] = high_conf.squeeze(1).detach().float().cpu()
                self.sfp_debug_maps["proxy_available"] = proxy_available.squeeze(1).detach().float().cpu()

        output_clean = output * (1.0 - update_mask) + refined_target * update_mask
        beta = float(self.sfp_logit_beta)
        output_new = (1.0 - beta) * output + beta * output_clean

        if getattr(self, "sfp_debug_export", False):
            self.sfp_debug_maps["cpsfp_delta"] = (output_new - output).abs().mean(dim=1).detach().float().cpu()
            self.sfp_debug_maps["pred_before_cpsfp"] = output.argmax(dim=1).detach().cpu()
            self.sfp_debug_maps["pred_after_cpsfp"] = output_new.argmax(dim=1).detach().cpu()
            self.sfp_debug_maps["local_neighbor_proxy"] = neigh_mean.detach().float().cpu()
            self.sfp_debug_maps["clean_target"] = output_clean.detach().float().cpu()
            self.sfp_debug_maps["purified_logits"] = output_new.detach().float().cpu()
            self.sfp_debug_maps["purification_update"] = (output_new - output).detach().float().cpu()

        with torch.no_grad():
            num_outliers = outlier_mask.float().sum(dim=(1, 2))
            ratio = num_outliers / float(H * W)
            diff = (output_new - output).abs()
            proxy_used = (proxy_available * update_mask).sum(dim=(1, 2, 3))
            update_count = update_mask.sum(dim=(1, 2, 3)).clamp_min(1.0)
            proxy_available_ratio = proxy_used / update_count

            for b in range(B):
                self.sfp_last_stats_batch.append({
                    "H": int(H),
                    "W": int(W),
                    "num_tokens": int(H * W),
                    "outliers": float(num_outliers[b].detach().cpu()),
                    "ratio": float(ratio[b].detach().cpu()),
                    "score_min": float(sfp_score[b].min().detach().cpu()),
                    "score_max": float(sfp_score[b].max().detach().cpu()),
                    "score_mean": float(sfp_score[b].mean().detach().cpu()),
                    "conf_min": float(conf[b].min().detach().cpu()),
                    "conf_max": float(conf[b].max().detach().cpu()),
                    "diff_mean": float(diff[b].mean().detach().cpu()),
                    "diff_max": float(diff[b].max().detach().cpu()),
                    "proxy_enable": int(getattr(self, "sfp_proxy_enable", False)),
                    "proxy_lambda": float(getattr(self, "sfp_proxy_lambda", 0.0)),
                    "proxy_conf_thd": float(getattr(self, "sfp_proxy_conf_thd", 0.0)),
                    "proxy_kernel": int(getattr(self, "sfp_proxy_kernel", 0)),
                    "proxy_available_ratio": float(proxy_available_ratio[b].detach().cpu()),

                    "entropy_gate": int(getattr(self, "sfp_entropy_gate", False)),
                    "h_norm_mean": float(h_norm[b].mean().detach().cpu()),
                    "unrel_frac_conf": float((conf[b] < float(self.sfp_conf_thd)).float().mean().detach().cpu()),
                    "unrel_frac_ent": float((h_norm[b] > float(self.sfp_entropy_tau_unrel)).float().mean().detach().cpu()),
                    "rel_frac_conf": float((conf[b] > float(self.sfp_proxy_conf_thd)).float().mean().detach().cpu()),
                    "rel_frac_ent": float((h_norm[b] < float(self.sfp_entropy_tau_rel)).float().mean().detach().cpu()),

                    "margin_enable": int(getattr(self, "sfp_margin_enable", False)),
                    "margin_lambda": float(getattr(self, "sfp_margin_lambda", 0.0)),
                    "margin_hard_enable": int(getattr(self, "sfp_margin_hard_enable", False)),
                    "margin_thd": float(getattr(self, "sfp_margin_thd", 0.0)),
                    "margin_min": float(margin[b].min().detach().cpu()),
                    "margin_max": float(margin[b].max().detach().cpu()),
                    "margin_mean": float(margin[b].mean().detach().cpu()),
                    "selected_margin_mean": float(
                        margin[b][outlier_mask[b]].mean().detach().cpu()
                    ) if outlier_mask[b].any() else 0.0,
                })

        return output_new

    def sfp_domain_transform_logit_refine(self, output, image):

        if not getattr(self, "sfp_dtlr_enable", False):
            return output

        outlier_mask = getattr(self, "sfp_last_outlier_mask", None)
        if outlier_mask is None:
            return output

        B, C, H, W = output.shape
        device = output.device
        dtype = output.dtype

        outlier_mask = outlier_mask.to(device=device, dtype=dtype)

        if outlier_mask.shape[-2:] != (H, W):
            outlier_mask = F.interpolate(
                outlier_mask.unsqueeze(1),
                size=(H, W),
                mode="nearest"
            ).squeeze(1)

        selected = outlier_mask.unsqueeze(1)

        if selected.sum() < 1:
            return output

        sigma_s_rel = float(getattr(self, "sfp_dtlr_sigma_s_rel", -1.0))
        if sigma_s_rel > 0:
            sigma_s = sigma_s_rel * float(W)
        else:
            sigma_s = float(getattr(self, "sfp_dtlr_sigma_s", 30.0))
        self.sfp_dtlr_filter.sigma_s = sigma_s
        self.sfp_dtlr_filter.sigma_r = float(getattr(self, "sfp_dtlr_sigma_r", 0.30))
        self.sfp_dtlr_filter.num_iterations = int(getattr(self, "sfp_dtlr_num_iter", 1))

        filtered = self.sfp_dtlr_filter(output, image)

        update_mask = selected
        reject_mask = torch.zeros((B, 1, H, W), device=device, dtype=dtype)

        if getattr(self, "sfp_dtlr_boundary_only", False):
            pred = output.argmax(dim=1, keepdim=True)

            boundary = torch.zeros_like(pred, dtype=dtype)
            boundary[:, :, 1:, :] += (pred[:, :, 1:, :] != pred[:, :, :-1, :]).to(dtype)
            boundary[:, :, :-1, :] += (pred[:, :, :-1, :] != pred[:, :, 1:, :]).to(dtype)
            boundary[:, :, :, 1:] += (pred[:, :, :, 1:] != pred[:, :, :, :-1]).to(dtype)
            boundary[:, :, :, :-1] += (pred[:, :, :, :-1] != pred[:, :, :, 1:]).to(dtype)

            boundary = (boundary > 0).to(dtype)
            boundary = F.max_pool2d(boundary, kernel_size=3, stride=1, padding=1)
            update_mask = update_mask * boundary


        if getattr(self, "sfp_dtlr_structure_protect_enable", False):
            scale = float(getattr(self, "sfp_conf_scale", 10.0))

            orig_prob = torch.softmax(output * scale, dim=1)
            filt_prob = torch.softmax(filtered * scale, dim=1)

            orig_conf, orig_cls = orig_prob.max(dim=1, keepdim=True)  # [B,1,H,W]
            filt_conf, filt_cls = filt_prob.max(dim=1, keepdim=True)

            structure_classes = getattr(self, "sfp_dtlr_structure_classes", (1, 8, 10, 15))
            structure_mask = torch.zeros_like(orig_cls, dtype=torch.bool)
            for cls_id in structure_classes:
                structure_mask = structure_mask | (orig_cls == int(cls_id))

            class_flip = filt_cls != orig_cls
            conf_gain = filt_conf - orig_conf
            gain_thd = float(getattr(self, "sfp_dtlr_structure_gain_thd", 0.03))

            reject = structure_mask & class_flip & (conf_gain < gain_thd)
            reject_mask = reject.to(dtype)
            update_mask = update_mask * (1.0 - reject_mask)

            if getattr(self, "sfp_debug_export", False):
                self.sfp_debug_maps["structure_mask"] = structure_mask.squeeze(1).detach().float().cpu()

        if update_mask.sum() < 1:
            return output

        beta = float(getattr(self, "sfp_dtlr_beta", 0.15))
        delta = filtered - output

        if bool(getattr(self, "sfp_dtlr_class_beta_enable", False)):
            with torch.no_grad():
                pred_cls = output.argmax(dim=1, keepdim=True)
                cls_mask = torch.zeros_like(pred_cls, dtype=torch.bool)
                for cls_idx in getattr(self, "sfp_dtlr_class_beta_classes", (4, 8, 10)):
                    cls_mask = cls_mask | (pred_cls == int(cls_idx))

            beta_map = output.new_full((output.shape[0], 1, output.shape[2], output.shape[3]), beta)
            beta_map = torch.where(
                cls_mask,
                beta_map * float(getattr(self, "sfp_dtlr_class_beta_scale", 0.75)),
                beta_map,
            )
        else:
            beta_map = beta

        output_new = output + beta_map * update_mask * delta

        if getattr(self, "sfp_debug_export", False):
            self.sfp_debug_maps["dtlr_update_mask"] = update_mask.detach().float().cpu()
            self.sfp_debug_maps["dtlr_reject_mask"] = reject_mask.detach().float().cpu()
            self.sfp_debug_maps["dtlr_delta"] = (output_new - output).abs().mean(dim=1).detach().float().cpu()
            self.sfp_debug_maps["pred_before_dtlr"] = output.argmax(dim=1).detach().cpu()
            self.sfp_debug_maps["pred_after_dtlr"] = output_new.argmax(dim=1).detach().cpu()
            self.sfp_debug_maps["dtlr_input"] = output.detach().float().cpu()
            self.sfp_debug_maps["rgb_guide"] = image.detach().float().cpu()
            self.sfp_debug_maps["dtlr_residual"] = delta.detach().float().cpu()
            self.sfp_debug_maps["dtlr_residual_magnitude"] = delta.abs().mean(dim=1).detach().float().cpu()
            self.sfp_debug_maps["mask_gated_update"] = (output_new - output).detach().float().cpu()
            self.sfp_debug_maps["structure_aware_logits"] = output_new.detach().float().cpu()

        return output_new

    def forward(self, image, gt_cls, zeroshot_weights, cls_name_token, training=False, img_metas=None,
                return_feat=False):

        output = super().forward(
            image, gt_cls, zeroshot_weights, cls_name_token,
            training=training, img_metas=img_metas, return_feat=return_feat,
        )

        if training or return_feat:
            return output

        H, W = output.shape[-2], output.shape[-1]
        sfp_score = self.compute_sfp_score(self._sfp_attn_cache, H, W)

        if getattr(self, "sfp_debug_export", False):
            self.sfp_debug_maps["input_rgb"] = image.detach().float().cpu()
            self.sfp_debug_maps["initial_logits"] = output.detach().float().cpu()
            self.sfp_debug_maps["initial_pred"] = output.argmax(dim=1).detach().cpu()
            if self._sfp_attn_cache is not None:
                self.sfp_debug_maps["raw_attention"] = self._sfp_attn_cache.detach().float().cpu()

        print("[SFP-DTLR] active")

        output = self.sfp_logit_purify(output, sfp_score)
        if getattr(self, "sfp_dtlr_enable", False):
            output = self.sfp_domain_transform_logit_refine(output, image.to(self.device))

        if getattr(self, "sfp_debug_export", False):
            self.sfp_debug_maps["final_logits"] = output.detach().float().cpu()
            self.sfp_debug_maps["final_pred"] = output.argmax(dim=1).detach().cpu()

        return output
