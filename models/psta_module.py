"""
PSTA: Progressive Semantic Tree Alignment Module

A hierarchical text-visual alignment framework that progressively refines
HOI recognition from coarse semantic grounding to fine-grained discriminative
matching through a three-layer semantic tree structure.

Architecture Overview:
    Layer 1 - Attribute-Level Semantic Grounding (ASG):
        Extracts foundational visual-attribute embeddings for each HOI category
        via LLM-guided attribute mining, encoding general action semantics.

    Layer 2 - Category-Level Discriminative Alignment (CDA):
        Constructs inter-category discriminative features through semantic
        clustering and pairwise comparison, enabling fine-grained distinction
        between visually similar HOI categories.

    Layer 3 - Adaptive Depth-Aware Fusion (ADF):
        Dynamically selects the optimal alignment depth for each sample via
        adaptive threshold pruning, and fuses multi-granularity scores with
        standard visual-linguistic logits.

Key Innovation:
    Unlike standard CLIP-based HOI recognition that relies on a single text
    prompt per category, PSTA constructs a semantic tree where each node
    captures category attributes at different granularity levels. The adaptive
    depth selection mechanism automatically determines the most informative
    alignment depth, avoiding noise from overly fine-grained decomposition.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from typing import Optional, List, Dict, Tuple


class SemanticTreeBuilder:
    """
    Layer 1 & 2: Offline Semantic Tree Construction
    
    Manages the loading and organization of pre-computed semantic attribute
    trees. Each HOI category is associated with a multi-level embedding tree:
    
        Level 0 (ASG): Base attribute embeddings  [K0, D]
            - General visual attributes (e.g., "riding posture", "saddle", "reins")
        
        Level 1+ (CDA): Discriminative comparison embeddings  [Ki, D]
            - Inter-class distinguishing features generated through
              semantic clustering and pairwise comparison
    """
    
    def __init__(self, dataset_name: str = 'hico'):
        self.dataset_name = dataset_name
        self._tree_cache: Optional[Dict] = None
        
    def load_from_json(self, tree_file_path: str) -> Optional[Dict]:
        """
        Load pre-computed semantic attribute tree from JSON.
        
        Args:
            tree_file_path: Path to the tree embedding JSON file.
                Structure: {hoi_name: [[level0_embs], [level1_embs], ...]}
        
        Returns:
            Dict mapping HOI names to their multi-level embedding lists.
        """
        import json
        import os
        
        if not os.path.exists(tree_file_path):
            print(f"[PSTA] Warning: Semantic tree file not found: {tree_file_path}")
            return None
        
        # Determine HOI name mapping based on dataset
        if "hico" in self.dataset_name.lower():
            from datasets.hico_categories import HICO_INTERACTIONS
            hoi_list = HICO_INTERACTIONS
            name_fn = lambda hoi: " ".join([hoi["action"], hoi["object"]])
        elif "swig" in self.dataset_name.lower():
            from datasets.swig_v1_categories import SWIG_INTERACTIONS
            hoi_list = SWIG_INTERACTIONS
            name_fn = lambda hoi: hoi["name"]
        else:
            print(f"[PSTA] Warning: Unknown dataset: {self.dataset_name}")
            return None
        
        print(f"[PSTA] Loading semantic attribute tree from {tree_file_path}...")
        with open(tree_file_path, "r") as f:
            raw_tree = json.load(f)
        
        # Build structured tree with HOI name alignment
        semantic_tree = {}
        for hoi in hoi_list:
            hoi_name = name_fn(hoi)
            if hoi_name in raw_tree:
                semantic_tree[hoi_name] = raw_tree[hoi_name]
            else:
                # Fallback: try with underscore normalization
                hoi_name_alt = hoi_name.replace("_", " ")
                if hoi_name_alt in raw_tree:
                    semantic_tree[hoi_name] = raw_tree[hoi_name_alt]
                else:
                    print(f"[PSTA] Warning: Missing tree node for: {hoi_name}")
                    semantic_tree[hoi_name] = None
        
        self._tree_cache = semantic_tree
        print(f"[PSTA] ✓ Loaded semantic tree: {len(semantic_tree)} HOI categories")
        return semantic_tree
    
    def get_batch_tree_embeddings(
        self, 
        hoi_names: List[str], 
        full_tree: Dict
    ) -> List:
        """
        Collect tree embeddings for a batch of HOI categories.
        
        Args:
            hoi_names: List of HOI category names in current batch.
            full_tree: Complete semantic tree dictionary.
        
        Returns:
            List of tree embeddings aligned with input HOI names.
        """
        batch_tree = []
        for name in hoi_names:
            emb = full_tree.get(name, None)
            batch_tree.append(emb if emb is not None else [])
        return batch_tree


class AdaptiveDepthSelector(nn.Module):
    """
    Layer 3a: Adaptive Depth Selection
    
    Determines the optimal semantic tree depth for each sample by monitoring
    the marginal gain of deeper alignment levels. When the similarity score
    stops improving (or degrades) at deeper levels, the selector prunes
    subsequent levels to avoid noise from overly fine-grained decomposition.
    
    Mechanism:
        1. Compute similarity scores at each tree depth
        2. Calculate inter-level score differences (marginal gains)
        3. Apply threshold-based pruning: stop at the first level where
           the marginal gain falls below threshold η
        4. Aggregate valid levels via masked weighted sum
    """
    
    def __init__(self, threshold: float = 0.0):
        super().__init__()
        self.threshold = threshold  # η: minimum marginal gain to continue deeper
    
    def forward(
        self, 
        similarity_scores: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply adaptive depth selection to multi-level similarity scores.
        
        Args:
            similarity_scores: [B, L, num_levels] similarity at each tree depth
        
        Returns:
            refined_scores: [B, L] depth-selected aggregated scores
        """
        # Compute marginal gains between consecutive levels
        # diffs[..., i] = score[..., i+1] - score[..., i]
        diffs = similarity_scores[:, :, 1:] - similarity_scores[:, :, :-1]
        
        # Pad first level (always valid)
        padded_diffs = F.pad(diffs, (1, 0, 0, 0, 0, 0), value=1.0)
        
        # Create validity mask: a level is valid if its marginal gain > η
        # Once a level fails the threshold, all subsequent levels are pruned
        valid_mask = padded_diffs > self.threshold
        
        # Cascade pruning: once one level fails, all deeper levels are invalid
        first_invalid = (valid_mask == False).cumsum(dim=-1) >= 1
        valid_mask[first_invalid] = False
        
        # Masked aggregation: weighted mean of valid levels
        refined_scores = (similarity_scores * valid_mask).sum(dim=-1) / (
            valid_mask.sum(dim=-1) + 1e-8
        )
        
        return refined_scores


class MultiGranularityAligner(nn.Module):
    """
    Layer 3b: Multi-Granularity Visual-Semantic Alignment
    
    Performs alignment between visual features and semantic tree embeddings
    at multiple granularity levels:
    
        - Coarse alignment (Level 0 / ASG): 
            Matches visual features against base attribute embeddings.
            Captures general action semantics.
        
        - Fine alignment (Level 1+ / CDA):
            Matches visual features against discriminative comparison embeddings.
            Captures inter-class distinguishing features.
    
    The alignment at each level is computed as:
        score_l = mean(visual_features × tree_embeddings_l^T)
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(
        self,
        visual_features: torch.Tensor,
        tree_embeddings: List,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute multi-granularity alignment scores.
        
        Args:
            visual_features: [B, L, D] normalized visual features
            tree_embeddings: List of N_hoi tree embeddings, 
                each is [[level0_embs], [level1_embs], ...]
        
        Returns:
            coarse_scores: [B, L, N_hoi] Level-0 alignment scores
            fine_scores: [B, L, N_hoi] Depth-selected fine-grained scores
        """
        device = visual_features.device
        coarse_scores_list = []
        fine_scores_list = []
        
        for i, tree_node in enumerate(tree_embeddings):
            # === Coarse Alignment (ASG - Level 0) ===
            level0_emb = torch.tensor(tree_node[0], dtype=visual_features.dtype).to(device)
            coarse_score = torch.matmul(
                visual_features, level0_emb.T
            ).mean(dim=-1)  # [B, L]
            coarse_scores_list.append(coarse_score)
            
            # === Fine Alignment (CDA - Level 1+) ===
            if len(tree_node) > 1:
                level_scores = torch.stack([
                    (visual_features @ torch.tensor(level_emb, dtype=visual_features.dtype).to(device).T).mean(dim=-1)
                    for level_emb in tree_node[1:]
                ], dim=-1)  # [B, L, num_fine_levels]
                
                fine_scores_list.append(level_scores)
            else:
                # No fine levels available, use coarse as fallback
                fine_scores_list.append(None)
        
        coarse_scores = torch.stack(coarse_scores_list, dim=-1)  # [B, L, N_hoi]
        
        return coarse_scores, fine_scores_list


class ProgressiveSemanticTreeAlignment(nn.Module):
    """
    PSTA: Progressive Semantic Tree Alignment
    
    A complete three-layer hierarchical alignment module that integrates:
        1. Attribute-Level Semantic Grounding (ASG) - coarse alignment
        2. Category-Level Discriminative Alignment (CDA) - fine alignment  
        3. Adaptive Depth-Aware Fusion (ADF) - score aggregation
    
    The final HOI logits are computed by fusing:
        - Standard CLIP visual-text logits (global alignment)
        - Coarse-level tree alignment scores (attribute-level)
        - Fine-level tree alignment scores (discriminative-level)
    
    Fusion Formula:
        logits = λ · (coarse_tree + clip_logits) / 2 + (1 - λ) · fine_tree
    
    where λ balances between global CLIP alignment and progressive tree alignment.
    
    Args:
        fusion_weight: λ, balancing weight between CLIP logits and tree logits.
            Higher values favor standard CLIP alignment.
        depth_threshold: η, minimum marginal gain for adaptive depth selection.
            Set to 0 for maximum depth utilization.
    """
    
    def __init__(
        self,
        fusion_weight: float = 0.5,
        depth_threshold: float = 0.0,
    ):
        super().__init__()
        
        # Fusion parameters
        self.fusion_weight = fusion_weight   # λ: CLIP vs tree balance
        self.depth_threshold = depth_threshold  # η: depth pruning threshold
        
        # Sub-modules
        self.aligner = MultiGranularityAligner()
        self.depth_selector = AdaptiveDepthSelector(threshold=depth_threshold)
    
    def forward(
        self,
        visual_features: torch.Tensor,
        clip_logits: torch.Tensor,
        tree_embeddings: List,
    ) -> torch.Tensor:
        """
        Progressive Semantic Tree Alignment forward pass.
        
        Args:
            visual_features: [B, L, D] I-CoT enhanced visual features (normalized)
            clip_logits: [B, L, N_hoi] standard CLIP visual-text logits
            tree_embeddings: List of N_hoi tree embedding nodes
        
        Returns:
            logits_per_hoi: [B, L, N_hoi] fused HOI classification logits
        """
        # Normalize visual features for alignment
        visual_features_norm = F.normalize(visual_features, dim=-1)
        
        # Layer 1 & 2: Multi-granularity alignment
        coarse_scores, fine_scores_list = self.aligner(
            visual_features_norm, tree_embeddings
        )
        
        # Layer 3: Adaptive depth selection + fusion
        fine_scores_aggregated = []
        for i, fine_scores in enumerate(fine_scores_list):
            if fine_scores is not None:
                # Apply adaptive depth selection
                refined = self.depth_selector(fine_scores)  # [B, L]
                fine_scores_aggregated.append(refined)
            else:
                # Fallback to coarse score
                fine_scores_aggregated.append(coarse_scores[:, :, i])
        
        fine_tree_scores = torch.stack(fine_scores_aggregated, dim=-1)  # [B, L, N_hoi]
        
        # Complementary Fusion
        # λ controls the balance between standard CLIP alignment and tree alignment
        logits_per_hoi = (
            self.fusion_weight * (coarse_scores + clip_logits) / 2 
            + (1 - self.fusion_weight) * fine_tree_scores
        )
        
        return logits_per_hoi
    
    def extra_repr(self) -> str:
        return (
            f"fusion_weight(λ)={self.fusion_weight}, "
            f"depth_threshold(η)={self.depth_threshold}"
        )


def build_psta(
    fusion_weight: float = 0.5,
    depth_threshold: float = 0.0,
) -> ProgressiveSemanticTreeAlignment:
    """
    Build PSTA module with specified configuration.
    
    Args:
        fusion_weight: λ for balancing CLIP logits vs tree logits (default: 0.5)
        depth_threshold: η for adaptive depth pruning (default: 0.0) 
    
    Returns:
        Configured ProgressiveSemanticTreeAlignment module
    """
    return ProgressiveSemanticTreeAlignment(
        fusion_weight=fusion_weight,
        depth_threshold=depth_threshold,
    )


def build_semantic_tree_loader(
    dataset_name: str = 'hico',
) -> SemanticTreeBuilder:
    """
    Build SemanticTreeBuilder for offline tree loading.
    
    Args:
        dataset_name: 'hico' or 'swig'
    
    Returns:
        Configured SemanticTreeBuilder instance
    """
    return SemanticTreeBuilder(dataset_name=dataset_name)
