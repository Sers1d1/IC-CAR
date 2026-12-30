"""
Incremental Chain-of-Thought (i-CoT) Module for HOI Detection

This module implements progressive reasoning for human-object interaction detection:
- Stage 1 (Spatial): Captures "where" - spatial layout and object positions
- Stage 2 (Contact): Captures "how" - contact patterns between entities  
- Stage 3 (Interaction): Captures "what" - the final interaction semantics

Output is used to initialize HOI Query tokens before the HOI Visual Decoder.
"""

import torch
import torch.nn.functional as F
from torch import nn


class _StageBlock(nn.Module):
    """Single reasoning stage with attention and projection to text space."""
    
    def __init__(self, in_dim: int, text_dim: int, num_heads: int = 4, ff_mult: int = 2):
        super().__init__()
        self.in_dim = in_dim
        self.num_heads = num_heads
        self.ln_in = nn.LayerNorm(in_dim)
        self.attn = nn.MultiheadAttention(in_dim, num_heads, dropout=0.1)
        self.ff = nn.Sequential(
            nn.Linear(in_dim, in_dim * ff_mult),
            nn.GELU(),
            nn.Linear(in_dim * ff_mult, in_dim),
        )
        self.ln_ff = nn.LayerNorm(in_dim)
        # Project to text space for cosine supervision
        self.proj_to_text = nn.Linear(in_dim, text_dim)

    def forward(self, x_feats: torch.Tensor, cond_feats: torch.Tensor = None, 
                text_feats: torch.Tensor = None, return_attn: bool = False, num_heads: int = 4):
        """
        Args:
            x_feats: [B, N, C] visual features
            cond_feats: [B, M, C] conditioning features (from previous stages)
            text_feats: [B, text_dim] text supervision targets
            return_attn: whether to return attention weights
            num_heads: number of attention heads for reshaping attn_weights
        
        Returns:
            dict with 'feat', 'hidden', optionally 'loss' and 'attn_weights'
        """
        h_in = self.ln_in(x_feats)
        # Convert to [L, B, C] for MultiheadAttention
        q = h_in.transpose(0, 1)
        
        is_self_attn = (cond_feats is None)
        if is_self_attn:
            k = q
            v = q
        else:
            # Ensure cond_feats is on same device as x_feats
            cond_feats = cond_feats.to(x_feats.device)
            cond_ln = self.ln_in(cond_feats)
            k = cond_ln.transpose(0, 1)
            v = cond_ln.transpose(0, 1)
        
        # For visualization, we need attention weights for both self and cross attention
        # However, PyTorch 3.8 has CUDA bugs with cross-attention weight return
        # Solution: manually compute attention weights using scaled dot product
        manual_attn_weights = None
        if return_attn:
            # Manual scaled dot-product attention computation
            # Reshape q, k to handle multiple heads
            # q, k: [L, B, C] where C = num_heads * head_dim
            B_temp = q.shape[1]
            L_q, L_k = q.shape[0], k.shape[0]
            head_dim = self.in_dim // self.num_heads
            
            # Reshape for multi-head: [L, B, num_heads, head_dim]
            q_reshaped = q.reshape(L_q, B_temp, self.num_heads, head_dim)
            k_reshaped = k.reshape(L_k, B_temp, self.num_heads, head_dim)
            
            # Compute attention scores for each head: [L_q, B, num_heads, head_dim] @ [head_dim, L_k, B, num_heads]
            # Result: [L_q, B, num_heads, L_k]
            scores = torch.einsum('lbhd,kbhd->lbhk', q_reshaped, k_reshaped) / (head_dim ** 0.5)
            
            # Apply softmax: 
            # For self-attention: softmax over L_k (standard -对key求softmax)
            # For cross-attention with L_k=1: softmax over L_q instead (对query求softmax，得到patch importance)
            if is_self_attn:
                # Standard self-attention: softmax over keys
                attn_weights_heads = F.softmax(scores, dim=-1)  # [L_q, B, num_heads, L_k]
            else:
                # Cross-attention: if only 1 key (L_k=1), softmax over queries to show patch importance
                if L_k == 1:
                    # For single-key attention, softmax over queries to get meaningful distribution
                    attn_weights_heads = F.softmax(scores, dim=0)  # [L_q, B, num_heads, 1]
                    # Note: scores为[L_q, B, num_heads, 1], softmax(dim=0)会在L_q维度softmax
                else:
                    # Multiple keys: softmax normally over keys
                    attn_weights_heads = F.softmax(scores, dim=-1)  # [L_q, B, num_heads, L_k]
            
            # Average over heads and reshape to [B, L_q, L_k]
            attn_weights_avg = attn_weights_heads.mean(dim=2)  # [L_q, B, L_k]
            manual_attn_weights = attn_weights_avg.permute(1, 0, 2)  # [B, L_q, L_k]
        
        # For self-attention, try to get weights from PyTorch
        # For cross-attention, will only have manual weights
        need_weights_flag = return_attn and is_self_attn
        attn_out, attn_weights = self.attn(q, k, v, need_weights=need_weights_flag)
        if not need_weights_flag:
            # Use manual weights for cross-attention
            attn_weights = manual_attn_weights
        
        h_seq = q + attn_out
        # Back to [B, N, C]
        h_bn = h_seq.transpose(0, 1)
        h_bn = h_bn + self.ff(self.ln_ff(h_bn))
        
        # Global pool (hidden space)
        pooled_hidden = h_bn.mean(dim=1)  # [B, in_dim]
        # Project to text space
        feat_text = self.proj_to_text(pooled_hidden)
        feat_text = F.normalize(feat_text, dim=-1)
        
        out = {
            "feat": feat_text,      # [B, text_dim]
            "hidden": pooled_hidden  # [B, in_dim]
        }
        
        # Compute contrastive loss if text supervision provided
        # Using NT-Xent (Normalized Temperature-scaled Cross Entropy) for stronger supervision
        if text_feats is not None:
            # Normalize both features
            feat_text_norm = F.normalize(feat_text, dim=-1)  # [B, text_dim]
            text_feats_norm = F.normalize(text_feats, dim=-1)  # [B, text_dim]
            
            # Compute similarity matrix with temperature scaling (tau=0.07)
            tau = 0.07
            sim = torch.mm(feat_text_norm, text_feats_norm.t()) / tau  # [B, B]
            
            # NT-Xent loss: maximize diagonal (positive pairs), minimize off-diagonals (negatives)
            # Labels: 0, 1, 2, ..., B-1 (diagonal pairs)
            labels = torch.arange(len(feat_text), device=feat_text.device)
            out["loss"] = F.cross_entropy(sim, labels)
        
        # Return attention weights if requested
        # MultiheadAttention may return attn_weights in different formats depending on PyTorch version:
        # - Older: [B*num_heads, L_q, L_k]
        # - Newer/this case: [B, L_q, L_k] (already averaged or in batch format)
        if return_attn and attn_weights is not None:
            try:
                B = x_feats.shape[0]
                # Check the actual shape
                if len(attn_weights.shape) == 3:
                    # Shape is [?, L_q, L_k]
                    first_dim = attn_weights.shape[0]
                    if first_dim == B:
                        # Already in [B, L_q, L_k] format - this is the case we're seeing
                        print(f"  [attn] Already [B, L_q, L_k] format, using directly")
                        out["attn_weights"] = attn_weights
                    elif first_dim % B == 0 and first_dim // B == num_heads:
                        # Shape is [B*num_heads, L_q, L_k] - classic format
                        print(f"  [attn] Reshaping from [B*H, L, S] to [B, H, L, S]")
                        attn_weights_reshaped = attn_weights.reshape(B, num_heads, attn_weights.shape[1], attn_weights.shape[2])
                        # Average over heads: [B, num_heads, L, S] -> [B, L, S]
                        out["attn_weights"] = attn_weights_reshaped.mean(dim=1)
                    else:
                        print(f"  [attn] Unexpected first_dim={first_dim}, B={B}, num_heads={num_heads}. Using as-is.")
                        out["attn_weights"] = attn_weights
                elif len(attn_weights.shape) == 4:
                    # Already reshaped [B, num_heads, L, S]
                    print(f"  [attn] Already [B, H, L, S] format, averaging over heads")
                    out["attn_weights"] = attn_weights.mean(dim=1)
                else:
                    print(f"  [attn] Unexpected shape rank: {len(attn_weights.shape)}, using as-is")
                    out["attn_weights"] = attn_weights
            except Exception as e:
                print(f"[WARNING] Failed to process attention weights: {e}")
                print(f"  attn_weights.shape={attn_weights.shape}, B={B}, num_heads={num_heads}")
                out["attn_weights"] = attn_weights
        
        return out


class IncrementalCoTModule(nn.Module):
    """
    Incremental Chain-of-Thought module for progressive HOI reasoning.
    
    Implements 3-stage reasoning:
    1. Spatial: Self-attention on visual features to capture spatial layout
    2. Contact: Cross-attention conditioned on spatial representation
    3. Interaction: Cross-attention on fused spatial + contact + global context
    """
    
    def __init__(self, hidden_dim: int, text_dim: int, num_heads: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.text_dim = text_dim
        self.num_heads = num_heads
        
        self.spatial_stage = _StageBlock(hidden_dim, text_dim, num_heads=num_heads)
        self.contact_stage = _StageBlock(hidden_dim, text_dim, num_heads=num_heads)
        self.interaction_stage = _StageBlock(hidden_dim, text_dim, num_heads=num_heads)

    def forward(self, image_feats: torch.Tensor, global_feats: torch.Tensor, 
                text_targets: dict = None, return_attn: bool = False):
        """
        Progressive reasoning through three stages.
        
        Args:
            image_feats: [B, N, C] patch features from ViT (e.g., [B, 196, 768])
            global_feats: [B, C] global scene context (e.g., mean pooled features)
            text_targets: dict with keys 'spatial', 'contact', 'action', each [B, text_dim]
            return_attn: whether to return attention maps for visualization
        
        Returns:
            dict containing:
                - F_spatial: [B, text_dim] spatial reasoning features
                - F_contact: [B, text_dim] contact reasoning features
                - F_interaction: [B, text_dim] interaction reasoning features
                - loss_spatial, loss_contact, loss_action: text supervision losses (if targets provided)
                - attn_*: attention weights (if return_attn=True)
        """
        text_targets = text_targets or {}
        B, N, C = image_feats.shape
        
        # Stage 1: Spatial Reasoning - "where" objects are
        # Self-attention on visual features to capture spatial layout
        s_out = self.spatial_stage(
            image_feats, None, 
            text_targets.get("spatial", None), 
            return_attn,
            num_heads=self.num_heads
        )
        s_hidden = s_out["hidden"]  # [B, C] spatial representation
        
        # Stage 2: Contact Reasoning - "how" objects touch
        # Condition on spatial knowledge to infer contact patterns
        s_token = s_hidden.unsqueeze(1)  # [B, 1, C]
        c_out = self.contact_stage(
            image_feats, s_token, 
            text_targets.get("contact", None),
            return_attn,
            num_heads=self.num_heads
        )
        c_hidden = c_out["hidden"]  # [B, C] contact representation
        
        # Stage 3: Interaction Reasoning - "what" action is happening
        # Fuse spatial + contact + global context for final interaction understanding
        c_token = c_hidden.unsqueeze(1)  # [B, 1, C]
        g_token = global_feats.unsqueeze(1)  # [B, 1, C]
        # Memory tokens carry information from previous stages
        fuse_mem = torch.cat([s_token, c_token, g_token], dim=1)  # [B, 3, C]
        i_out = self.interaction_stage(
            image_feats, fuse_mem, 
            text_targets.get("action", None), 
            return_attn,
            num_heads=self.num_heads
        )

        output = {
            # Normalized features for each reasoning stage
            "F_spatial": s_out["feat"],        # [B, text_dim] spatial cues
            "F_contact": c_out["feat"],        # [B, text_dim] contact cues
            "F_interaction": i_out["feat"],    # [B, text_dim] interaction semantics
            # Hidden states (in vision space, before text projection)
            "H_spatial": s_out["hidden"],      # [B, hidden_dim]
            "H_contact": c_out["hidden"],      # [B, hidden_dim]
            "H_interaction": i_out["hidden"],  # [B, hidden_dim]
        }
        
        # Collect text supervision losses
        total_loss = 0.0
        loss_count = 0
        if "loss" in s_out:
            output["loss_spatial"] = s_out["loss"]
            total_loss += s_out["loss"]
            loss_count += 1
        if "loss" in c_out:
            output["loss_contact"] = c_out["loss"]
            total_loss += c_out["loss"]
            loss_count += 1
        if "loss" in i_out:
            output["loss_action"] = i_out["loss"]
            total_loss += i_out["loss"]
            loss_count += 1
        
        if loss_count > 0:
            output["loss_total"] = total_loss / loss_count
        
        # Return attention weights if requested
        if return_attn:
            output.update({
                "attn_spatial": s_out.get("attn_weights"),      # [B, N, N] - self-attention
                "attn_contact": c_out.get("attn_weights"),      # [B, N, 1] - attention to spatial token
                "attn_interaction": i_out.get("attn_weights"),  # [B, N, 3] - attention to fused memory
            })
        
        return output
