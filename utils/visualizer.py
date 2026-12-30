import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import utils.box_ops as box_ops
import torch.nn.functional as F
from pathlib import Path
from PIL import Image, ImageDraw


class Visualizer(object):
    def __init__(self, args):
        # Ensure vis_dir is valid
        if not args.vis_dir or args.vis_dir == '':
            args.vis_dir = './i_cot_visualizations'
        
        self.vis_dir = Path(args.vis_dir)
        try:
            self.vis_dir.mkdir(parents=True, exist_ok=True)
            print(f"[Visualizer] Created output directory: {self.vis_dir.absolute()}")
        except Exception as e:
            print(f"[Visualizer] Warning: Failed to create directory {self.vis_dir}: {e}")
        
        self.patch_size = args.vision_patch_size
        self.use_car = bool(getattr(args, "car_anchor_bank", ""))
        self.box_exponent = args.bbox_lambda if self.use_car else 1

    def _scores(self, outputs, index):
        logits = outputs["logits_per_hoi"][index]
        hoi_scores = logits.sigmoid() if self.use_car or logits.ndim == 1 else logits.softmax(dim=-1)
        box_scores = outputs["box_scores"][index].sigmoid()
        return (hoi_scores * box_scores.pow(self.box_exponent)).detach().cpu()

    def visualize_preds(self, images, targets, outputs, vis_threshold=0.1):
        vis_images = images.tensors.permute(0, 2, 3, 1).detach().cpu().numpy()
        image_masks = images.mask

        for b in range(len(vis_images)):
            img_rgb = vis_images[b]
            img_rgb = img_rgb - img_rgb.min()
            img_rgb = (img_rgb / img_rgb.max()) * 255
            img_pd = Image.fromarray(np.uint8(img_rgb))

            img_id = int(targets[b]["image_id"])
            img_mask = image_masks[b]
            ori_h = int(torch.sum(~img_mask[:, 0]))
            ori_w = int(torch.sum(~img_mask[0, :]))

            # visualize preds
            scores = self._scores(outputs, b)

            boxes = outputs["pred_boxes"][b].detach().cpu()
            pboxes = box_ops.box_cxcywh_to_xyxy(boxes[:, :4])
            oboxes = box_ops.box_cxcywh_to_xyxy(boxes[:, 4:])
            pboxes[:, 0::2] = pboxes[:, 0::2] * ori_w
            pboxes[:, 1::2] = pboxes[:, 1::2] * ori_h
            oboxes[:, 0::2] = oboxes[:, 0::2] * ori_w
            oboxes[:, 1::2] = oboxes[:, 1::2] * ori_h

            keep = torch.nonzero(scores > vis_threshold, as_tuple=True)
            scores = scores[keep].numpy()
            classes = keep[1].numpy()
            pboxes = pboxes[keep[0]].numpy()
            oboxes = oboxes[keep[0]].numpy()

            # draw predictions in descending order
            indices = np.argsort(scores)[::-1]
            for i in indices:
                hoi_id = int(classes[i])
                img_pd = Image.fromarray(np.uint8(img_rgb))
                drawing = ImageDraw.Draw(img_pd)
                top_left = (int(pboxes[i, 0]), int(pboxes[i, 1]))
                bottom_right = (int(pboxes[i, 2]), int(pboxes[i, 3]))
                draw_rectangle(drawing, (top_left, bottom_right), color="blue")

                top_left = (int(oboxes[i, 0]), int(oboxes[i, 1]))
                bottom_right = (int(oboxes[i, 2]), int(oboxes[i, 3]))
                draw_rectangle(drawing, (top_left, bottom_right), color="red")

                dst = Image.new('RGB', (img_pd.width, img_pd.height))
                dst.paste(img_pd, (0, 0))
                dst.save(self.vis_dir.joinpath(f'image_{img_id}_hoi_{hoi_id}_score_{scores[i]:.2f}.jpg'))


    def visualize_attention(self, images, targets, outputs, vis_threshold=0.1):
        vis_images = images.tensors.permute(0, 2, 3, 1).detach().cpu().numpy()
        image_masks = images.mask
        bs, h, w, _ = vis_images.shape

        for b in range(bs):
            img_rgb = vis_images[b]
            img_rgb = img_rgb - img_rgb.min()
            img_rgb = (img_rgb / img_rgb.max()) * 255
            img_pd = Image.fromarray(np.uint8(img_rgb))

            img_id = int(targets[b]["image_id"])
            img_mask = image_masks[b]
            ori_h = int(torch.sum(~img_mask[:, 0]))
            ori_w = int(torch.sum(~img_mask[0, :]))

            # visualize preds
            scores = self._scores(outputs, b)

            boxes = outputs["pred_boxes"][b].detach().cpu()
            pboxes = box_ops.box_cxcywh_to_xyxy(boxes[:, :4])
            oboxes = box_ops.box_cxcywh_to_xyxy(boxes[:, 4:])
            pboxes[:, 0::2] = pboxes[:, 0::2] * ori_w
            pboxes[:, 1::2] = pboxes[:, 1::2] * ori_h
            oboxes[:, 0::2] = oboxes[:, 0::2] * ori_w
            oboxes[:, 1::2] = oboxes[:, 1::2] * ori_h

            keep = torch.nonzero(scores > vis_threshold, as_tuple=True)
            scores = scores[keep].numpy()
            classes = keep[1].numpy()
            pboxes = pboxes[keep[0]].numpy()
            oboxes = oboxes[keep[0]].numpy()

            # draw predictions in descending order
            indices = np.argsort(scores)[::-1]
            for i in indices:
                hoi_id = int(classes[i])
                img_pd = Image.fromarray(np.uint8(img_rgb))
                drawing = ImageDraw.Draw(img_pd)
                top_left = (int(pboxes[i, 0]), int(pboxes[i, 1]))
                bottom_right = (int(pboxes[i, 2]), int(pboxes[i, 3]))
                draw_rectangle(drawing, (top_left, bottom_right), color="blue")

                top_left = (int(oboxes[i, 0]), int(oboxes[i, 1]))
                bottom_right = (int(oboxes[i, 2]), int(oboxes[i, 3]))
                draw_rectangle(drawing, (top_left, bottom_right), color="red")

                dst = Image.new('RGB', (img_pd.width, img_pd.height))
                dst.paste(img_pd, (0, 0))
                dst.save(self.vis_dir.joinpath(f'image_{img_id}_hoi_{hoi_id}_score_{scores[i]:.2f}.jpg'))

                # visualize attention maps
                attn_map = outputs["attn_maps"][b]
                token_id = keep[0][i]
                attn = attn_map[token_id, 1:].view(1, h // self.patch_size, w // self.patch_size)
                attn = attn - attn.min()
                attn = attn / attn.max()
                attn = F.interpolate(attn.unsqueeze(0), scale_factor=self.patch_size, mode="nearest")[0][0].detach().cpu().numpy()
                plt.imsave(self.vis_dir.joinpath(f'image_{img_id}_hoi_{hoi_id}_score_{scores[i]:.2f}_attn.jpg'), arr=attn, format='jpg')

    def visualize_i_cot_attention(self, images, targets, outputs, vis_threshold=0.1):
        """可视化I-CoT三阶段注意力图，验证模型是否正确关注人和物体"""
        # 检查是否有I-CoT注意力数据
        print(f"[Visualizer] outputs keys: {list(outputs.keys())}")
        attn_keys = [k for k in outputs.keys() if "attn" in k]
        print(f"[Visualizer] Found attention keys: {attn_keys}")
        
        if not any(k in outputs for k in ["i_cot_attn_spatial", "i_cot_attn_contact", "i_cot_attn_interaction"]):
            print("[Visualizer] 警告: 输出中没有I-CoT注意力图数据，请在推理时设置 return_i_cot_attn=True")
            print(f"[Visualizer] Available keys in outputs: {list(outputs.keys())}")
            return
        
        vis_images = images.tensors.permute(0, 2, 3, 1).detach().cpu().numpy()
        image_masks = images.mask
        bs, h, w, _ = vis_images.shape
        
        for b in range(bs):
            img_rgb = vis_images[b]
            # 归一化图像到 [0, 255]
            img_rgb = (img_rgb - img_rgb.min()) / (img_rgb.max() - img_rgb.min() + 1e-8) * 255
            img_id = int(targets[b]["image_id"])
            
            img_mask = image_masks[b]
            ori_h = int(torch.sum(~img_mask[:, 0]))
            ori_w = int(torch.sum(~img_mask[0, :]))
            
            # 获取预测框（用于验证注意力对齐）
            boxes = outputs["pred_boxes"][b].detach().cpu()
            pboxes = box_ops.box_cxcywh_to_xyxy(boxes[:, :4])  # 人
            oboxes = box_ops.box_cxcywh_to_xyxy(boxes[:, 4:])  # 物体
            pboxes[:, 0::2] = pboxes[:, 0::2] * ori_w
            pboxes[:, 1::2] = pboxes[:, 1::2] * ori_h
            oboxes[:, 0::2] = oboxes[:, 0::2] * ori_w
            oboxes[:, 1::2] = oboxes[:, 1::2] * ori_h
            
            # 获取高置信度的预测用于可视化
            scores = self._scores(outputs, b)
            keep = torch.nonzero(scores > vis_threshold, as_tuple=True)
            
            # 处理三个阶段的注意力图
            attn_maps = {}
            L = None
            patch_h = None
            patch_w = None
            
            # 1. 空间注意力图（自注意力 [B, L, L]）
            if "i_cot_attn_spatial" in outputs and outputs["i_cot_attn_spatial"] is not None:
                spatial_attn = outputs["i_cot_attn_spatial"][b]  # [L, L]
                # 平均所有查询位置的注意力，得到每个位置的重要性
                spatial_attn_avg = spatial_attn.mean(dim=0)  # [L]
                
                # 调试输出
                print(f"[DEBUG] Image {img_id} spatial_attn shape: {spatial_attn.shape}, avg weights min/max/mean: {spatial_attn_avg.min():.6f}, {spatial_attn_avg.max():.6f}, {spatial_attn_avg.mean():.6f}")
                
                # 推导 patch grid 大小（从 attention 权重大小而不是图像大小）
                L = spatial_attn.shape[0]  # 实际序列长度（可能包括额外的 tokens）
                patch_h = int(np.sqrt(L))
                patch_w = int(np.sqrt(L))
                # 如果不是完全平方数，尝试其他因子分解
                if patch_h * patch_w != L:
                    # 尝试找到最接近的矩形因子分解
                    for ph in range(int(np.sqrt(L)), 0, -1):
                        if L % ph == 0:
                            patch_h = ph
                            patch_w = L // ph
                            break
                spatial_attn_map = spatial_attn_avg.view(patch_h, patch_w)
                spatial_attn_map = F.interpolate(
                    spatial_attn_map.unsqueeze(0).unsqueeze(0), 
                    size=(ori_h, ori_w), mode='bilinear', align_corners=False
                )[0, 0].cpu().numpy()
                # 归一化到 [0, 1]
                spatial_attn_map = (spatial_attn_map - spatial_attn_map.min()) / (spatial_attn_map.max() - spatial_attn_map.min() + 1e-8)
                attn_maps['spatial'] = spatial_attn_map
            
            # 2. 接触注意力图（交叉注意力 [B, L, 1]）
            if "i_cot_attn_contact" in outputs and outputs["i_cot_attn_contact"] is not None:
                contact_attn = outputs["i_cot_attn_contact"][b]  # [L, 1]
                contact_attn_weights = contact_attn.squeeze(-1)  # [L]
                
                # 调试输出
                print(f"[DEBUG] Image {img_id} contact_attn shape: {contact_attn.shape}, weights min/max/mean: {contact_attn_weights.min():.6f}, {contact_attn_weights.max():.6f}, {contact_attn_weights.mean():.6f}")
                print(f"[DEBUG] contact_attn_weights top-5: {torch.topk(contact_attn_weights, 5).values}")
                
                # 如果还没有从 spatial attention 推导 L，则从 contact attention 推导
                if L is None:
                    L = contact_attn_weights.numel()
                    patch_h = int(np.sqrt(L))
                    patch_w = int(np.sqrt(L))
                    if patch_h * patch_w != L:
                        for ph in range(int(np.sqrt(L)), 0, -1):
                            if L % ph == 0:
                                patch_h = ph
                                patch_w = L // ph
                                break
                # 使用 patch grid 大小
                if contact_attn_weights.numel() == L:
                    contact_attn_map = contact_attn_weights.view(patch_h, patch_w)
                    contact_attn_map = F.interpolate(
                        contact_attn_map.unsqueeze(0).unsqueeze(0), 
                        size=(ori_h, ori_w), mode='bilinear', align_corners=False
                    )[0, 0].cpu().numpy()
                    contact_attn_map = (contact_attn_map - contact_attn_map.min()) / (contact_attn_map.max() - contact_attn_map.min() + 1e-8)
                    attn_maps['contact'] = contact_attn_map
                else:
                    print(f"[WARNING] contact_attn size {contact_attn_weights.numel()} != spatial size {L}, skipping")
            
            # 3. 交互注意力图（交叉注意力 [B, L, 3]）
            if "i_cot_attn_interaction" in outputs and outputs["i_cot_attn_interaction"] is not None:
                interaction_attn = outputs["i_cot_attn_interaction"][b]  # [L, 3]
                # 如果还没有从前面的 attention 推导 L，则从 interaction attention 推导
                if L is None:
                    L = interaction_attn.shape[0]
                    patch_h = int(np.sqrt(L))
                    patch_w = int(np.sqrt(L))
                    if patch_h * patch_w != L:
                        for ph in range(int(np.sqrt(L)), 0, -1):
                            if L % ph == 0:
                                patch_h = ph
                                patch_w = L // ph
                                break
                # 对三个memory tokens的注意力求平均
                if interaction_attn.numel() == L * 3:
                    interaction_attn_map = interaction_attn.mean(dim=-1).view(patch_h, patch_w)
                    interaction_attn_map = F.interpolate(
                        interaction_attn_map.unsqueeze(0).unsqueeze(0), 
                        size=(ori_h, ori_w), mode='bilinear', align_corners=False
                    )[0, 0].cpu().numpy()
                    interaction_attn_map = (interaction_attn_map - interaction_attn_map.min()) / (interaction_attn_map.max() - interaction_attn_map.min() + 1e-8)
                    attn_maps['interaction'] = interaction_attn_map
                else:
                    print(f"[WARNING] interaction_attn size {interaction_attn.numel()} != expected {L*3}, skipping")
            
            # 如果收集到所有三个阶段的注意力，创建四宫格对比图
            print(f"[Visualizer] Image {img_id}: collected {len(attn_maps)}/3 attention maps: {list(attn_maps.keys())}")
            print(f"[Visualizer] vis_dir: {self.vis_dir}")
            print(f"[Visualizer] spatial_attn is None: {outputs.get('i_cot_attn_spatial') is None}")
            print(f"[Visualizer] contact_attn is None: {outputs.get('i_cot_attn_contact') is None}")
            print(f"[Visualizer] interaction_attn is None: {outputs.get('i_cot_attn_interaction') is None}")
            
            if len(attn_maps) == 3:
                fig, axes = plt.subplots(2, 2, figsize=(16, 16))
                
                # 原始图像
                axes[0, 0].imshow(img_rgb[:ori_h, :ori_w].astype(np.uint8))
                axes[0, 0].set_title("Original Image", fontsize=16, fontweight='bold')
                axes[0, 0].axis('off')
                
                # Stage 1: 空间推理
                axes[0, 1].imshow(img_rgb[:ori_h, :ori_w].astype(np.uint8))
                im1 = axes[0, 1].imshow(attn_maps['spatial'], alpha=0.6, cmap='jet')
                axes[0, 1].set_title("Stage 1: Spatial Reasoning\n(物体在哪里)", fontsize=16, fontweight='bold', color='blue')
                axes[0, 1].axis('off')
                # 添加人框（蓝色）
                for box in pboxes[:3]:
                    rect = plt.Rectangle((box[0], box[1]), box[2]-box[0], box[3]-box[1],
                                        fill=False, edgecolor='blue', linewidth=3)
                    axes[0, 1].add_patch(rect)
                # 添加物体框（红色）
                for box in oboxes[:3]:
                    rect = plt.Rectangle((box[0], box[1]), box[2]-box[0], box[3]-box[1],
                                        fill=False, edgecolor='red', linewidth=3)
                    axes[0, 1].add_patch(rect)
                plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
                
                # Stage 2: 接触推理
                axes[1, 0].imshow(img_rgb[:ori_h, :ori_w].astype(np.uint8))
                im2 = axes[1, 0].imshow(attn_maps['contact'], alpha=0.6, cmap='hot')
                axes[1, 0].set_title("Stage 2: Contact Reasoning\n(如何接触)", fontsize=16, fontweight='bold', color='orange')
                axes[1, 0].axis('off')
                # 添加框
                for box in pboxes[:3]:
                    rect = plt.Rectangle((box[0], box[1]), box[2]-box[0], box[3]-box[1],
                                        fill=False, edgecolor='blue', linewidth=3)
                    axes[1, 0].add_patch(rect)
                for box in oboxes[:3]:
                    rect = plt.Rectangle((box[0], box[1]), box[2]-box[0], box[3]-box[1],
                                        fill=False, edgecolor='red', linewidth=3)
                    axes[1, 0].add_patch(rect)
                plt.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)
                
                # Stage 3: 交互推理
                axes[1, 1].imshow(img_rgb[:ori_h, :ori_w].astype(np.uint8))
                im3 = axes[1, 1].imshow(attn_maps['interaction'], alpha=0.6, cmap='viridis')
                axes[1, 1].set_title("Stage 3: Interaction Reasoning\n(什么动作)", fontsize=16, fontweight='bold', color='green')
                axes[1, 1].axis('off')
                # 添加框
                for box in pboxes[:3]:
                    rect = plt.Rectangle((box[0], box[1]), box[2]-box[0], box[3]-box[1],
                                        fill=False, edgecolor='blue', linewidth=3)
                    axes[1, 1].add_patch(rect)
                for box in oboxes[:3]:
                    rect = plt.Rectangle((box[0], box[1]), box[2]-box[0], box[3]-box[1],
                                        fill=False, edgecolor='red', linewidth=3)
                    axes[1, 1].add_patch(rect)
                plt.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)
                
                # 添加图例
                fig.text(0.5, 0.02, "蓝色框=人 (Person) | 红色框=物体 (Object)\n"
                        "热力图显示模型注意力分布（越亮=关注度越高）", 
                        ha='center', fontsize=14, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                
                plt.tight_layout(rect=[0, 0.03, 1, 1])
                plt.savefig(self.vis_dir / f'image_{img_id}_i_cot_all_stages.jpg', dpi=150, bbox_inches='tight')
                plt.close()
                print(f"[Visualizer] ✓ 已保存 I-CoT 三阶段注意力图: image_{img_id}_i_cot_all_stages.jpg")
            
            # 为每个高置信度预测生成单独的注意力图
            if len(keep[0]) > 0:
                indices = np.argsort(scores[keep].numpy())[::-1][:5]  # 取前5个最高分
                for idx in indices:
                    i = idx
                    hoi_id = int(keep[1][i])
                    score = scores[keep][i].item()
                    
                    # 为每个阶段生成单独的可视化
                    for stage_name, attn_map in attn_maps.items():
                        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
                        
                        # 左图：原始图像+框
                        axes[0].imshow(img_rgb[:ori_h, :ori_w].astype(np.uint8))
                        pbox = pboxes[keep[0][i]]
                        obox = oboxes[keep[0][i]]
                        rect_p = plt.Rectangle((pbox[0], pbox[1]), pbox[2]-pbox[0], pbox[3]-pbox[1],
                                              fill=False, edgecolor='blue', linewidth=3, label='Person')
                        rect_o = plt.Rectangle((obox[0], obox[1]), obox[2]-obox[0], obox[3]-obox[1],
                                              fill=False, edgecolor='red', linewidth=3, label='Object')
                        axes[0].add_patch(rect_p)
                        axes[0].add_patch(rect_o)
                        axes[0].set_title(f"HOI {hoi_id} (score={score:.3f})", fontsize=14)
                        axes[0].legend(loc='upper right')
                        axes[0].axis('off')
                        
                        # 右图：注意力热力图
                        axes[1].imshow(img_rgb[:ori_h, :ori_w].astype(np.uint8))
                        im = axes[1].imshow(attn_map, alpha=0.6, cmap='jet')
                        axes[1].add_patch(plt.Rectangle((pbox[0], pbox[1]), pbox[2]-pbox[0], pbox[3]-pbox[1],
                                                        fill=False, edgecolor='blue', linewidth=3))
                        axes[1].add_patch(plt.Rectangle((obox[0], obox[1]), obox[2]-obox[0], obox[3]-obox[1],
                                                        fill=False, edgecolor='red', linewidth=3))
                        stage_titles = {
                            'spatial': 'Spatial Attention (物体定位)',
                            'contact': 'Contact Attention (接触区域)',
                            'interaction': 'Interaction Attention (动作区域)'
                        }
                        axes[1].set_title(stage_titles[stage_name], fontsize=14)
                        axes[1].axis('off')
                        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
                        
                        plt.tight_layout()
                        plt.savefig(self.vis_dir / f'image_{img_id}_hoi_{hoi_id}_score_{score:.2f}_{stage_name}.jpg', 
                                   dpi=120, bbox_inches='tight')
                        plt.close()


def draw_rectangle(draw, coordinates, color, width=1):
    for i in range(width):
        rect_start = (coordinates[0][0] - i, coordinates[0][1] - i)
        rect_end = (coordinates[1][0] + i, coordinates[1][1] + i)
        draw.rectangle((rect_start, rect_end), outline = color)