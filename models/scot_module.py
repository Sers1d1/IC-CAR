"""
S-CoT: Semantic Chain-of-Thought Description Module

A text-side chain-of-thought reasoning framework that progressively constructs
multi-granularity semantic descriptions for HOI categories, mirroring the
visual-side I-CoT with a symmetric "think step-by-step" paradigm.

Core Idea:
    Just as human cognition identifies an action by thinking step-by-step —
    "What does this action generally look like?" → "How is it different from
    similar actions?" → "What is THE decisive visual cue?" — S-CoT organizes
    LLM-generated textual descriptions into a progressive reasoning chain
    from coarse to fine, enabling the model to "think before matching".

Architecture Overview (Three Reasoning Steps):

    Think Step 1 — Holistic Semantic Anchoring (HSA):
        "What does this action look like in general?"
        LLM generates holistic visual attribute descriptions for each HOI
        category (e.g., for "ride horse": riding posture, saddle, reins, 
        legs straddling). Encoded into attribute embeddings E₀.
        → Provides broad semantic grounding.

    Think Step 2 — Contrastive Semantic Discrimination (CSD):
        "Among similar actions, what makes this one unique?"
        Semantically similar categories are clustered, and LLM generates
        pairwise contrastive descriptions (e.g., "ride horse vs walk horse:
        body weight on horseback, parallel torso"). Encoded into 
        discriminative embeddings E₁, E₂, ...
        → Sharpens inter-class boundaries.

    Think Step 3 — Adaptive Reasoning Termination (ART):
        "When to stop thinking deeper?"
        Monitors the marginal information gain at each reasoning depth.
        When deeper descriptions no longer improve alignment (Δscore ≤ η),  
        the reasoning chain terminates — preventing noise from over-analysis.
        → Balances depth vs. reliability.

Dual Chain-of-Thought Paradigm:
    ┌──────────────────────────────────────────────────────────────────┐
    │  Visual I-CoT (vision side)    ←→    Semantic S-CoT (text side) │
    │  Step 1: Spatial reasoning     ←→    Step 1: Holistic attributes│
    │  Step 2: Contact reasoning     ←→    Step 2: Contrastive cues   │
    │  Step 3: Interaction reasoning ←→    Step 3: Adaptive depth     │
    │                                                                  │
    │  "See step by step"            ←→    "Describe step by step"    │
    └──────────────────────────────────────────────────────────────────┘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Tuple


# ==============================================================================
#  Think Step 1: Holistic Semantic Anchoring (HSA)
# ==============================================================================

class HolisticSemanticAnchoring(nn.Module):
    """
    Think Step 1 — "What does this action look like in general?"
    
    Performs coarse-grained visual-semantic alignment by matching visual 
    features against holistic attribute embeddings. Each HOI category's
    Level-0 embeddings capture general visual characteristics generated
    by LLM (e.g., posture, objects involved, spatial layout).
    
    This serves as the semantic "first impression" — broad but stable.
    
    Computation:
        s_HSA(i) = mean( V · E₀(i)ᵀ )
        
        where V ∈ R^{B×L×D} are visual features,
              E₀(i) ∈ R^{K₀×D} are holistic attribute embeddings for category i.
    """
    
    def forward(
        self,
        visual_features: torch.Tensor,
        level0_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            visual_features: [B, L, D] normalized visual features
            level0_embeddings: [K0, D] holistic attribute embeddings
        
        Returns:
            anchor_score: [B, L] coarse semantic alignment score
        """
        # Dot product → average over all attribute dimensions
        # Higher score = visual features match more holistic attributes
        anchor_score = torch.matmul(
            visual_features, level0_embeddings.T
        ).mean(dim=-1)  # [B, L]
        
        return anchor_score


# ==============================================================================
#  Think Step 2: Contrastive Semantic Discrimination (CSD)
# ==============================================================================

class ContrastiveSemanticDiscrimination(nn.Module):
    """
    Think Step 2 — "Among similar actions, what makes this one unique?"
    
    Performs fine-grained alignment using contrastive descriptions generated
    through LLM-guided semantic clustering and pairwise comparison.
    
    For each HOI category, Level-1+ embeddings capture discriminative cues
    that distinguish it from semantically similar neighbors:
        - Level 1: Group-level contrasts (cluster-wise comparison)
        - Level 2: Sub-group contrasts (recursive refinement)
        - Level N: Most fine-grained pairwise distinctions
    
    Each level adds specificity, like zooming into what uniquely identifies
    this particular action.
    
    Computation:
        s_CSD(i, l) = mean( V · E_l(i)ᵀ )   for l = 1, 2, ..., N
    """
    
    def forward(
        self,
        visual_features: torch.Tensor,
        multi_level_embeddings: List,
    ) -> torch.Tensor:
        """
        Args:
            visual_features: [B, L, D] normalized visual features
            multi_level_embeddings: List of level embeddings [E₁, E₂, ...],
                each E_l is a list/tensor of shape [K_l, D]
        
        Returns:
            level_scores: [B, L, num_levels] per-level discrimination scores
        """
        device = visual_features.device
        dtype = visual_features.dtype
        
        level_scores = torch.stack([
            (visual_features @ torch.tensor(level_emb, dtype=dtype).to(device).T).mean(dim=-1)
            for level_emb in multi_level_embeddings
        ], dim=-1)  # [B, L, num_levels]
        
        return level_scores


# ==============================================================================
#  Think Step 3: Adaptive Reasoning Termination (ART)
# ==============================================================================

class AdaptiveReasoningTermination(nn.Module):
    """
    Think Step 3 — "When to stop thinking deeper?"
    
    Monitors the marginal gain of each successive reasoning step.
    The key insight: deeper contrastive descriptions are not always better.
    If a finer level of discrimination doesn't improve the alignment score,
    it likely introduces noise rather than signal.
    
    Mechanism (analogous to early stopping in reasoning):
        1. Compute Δ_l = s_CSD(l) - s_CSD(l-1) for each level
        2. If Δ_l > η: this level adds useful information → keep reasoning
        3. If Δ_l ≤ η: diminishing returns → stop the chain here
        4. Aggregate: weighted mean of all valid reasoning steps
    
    This is the "meta-cognition" of the semantic chain — knowing when 
    additional analysis would be counterproductive.
    
    Args:
        threshold: η, minimum marginal gain to continue deeper reasoning.
            η=0: include all levels where score doesn't decrease.
            η>0: more aggressive pruning, only keep clearly beneficial levels.
    """
    
    def __init__(self, threshold: float = 0.0):
        super().__init__()
        self.threshold = threshold  # η: reasoning continuation threshold
    
    def forward(
        self,
        level_scores: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply adaptive termination to multi-level reasoning scores.
        
        Args:
            level_scores: [B, L, num_levels] scores at each reasoning depth
        
        Returns:
            terminated_score: [B, L] optimally-depth-selected score
        """
        # Step 1: Compute marginal gains between consecutive reasoning steps
        # Δ_l = score_{l+1} - score_l  (is deeper thinking helping?)
        marginal_gains = level_scores[:, :, 1:] - level_scores[:, :, :-1]
        
        # Pad first step (always valid — the first thought is always kept)
        padded_gains = F.pad(marginal_gains, (1, 0, 0, 0, 0, 0), value=1.0)
        
        # Step 2: Create validity mask based on marginal gains
        # A reasoning step is "worth it" only if it improves the score
        keep_thinking = padded_gains > self.threshold
        
        # Step 3: Cascade termination — once we stop, we don't resume
        # (like real reasoning: you don't skip ahead and come back)
        stopped = (keep_thinking == False).cumsum(dim=-1) >= 1
        keep_thinking[stopped] = False
        
        # Step 4: Aggregate valid reasoning steps
        terminated_score = (level_scores * keep_thinking).sum(dim=-1) / (
            keep_thinking.sum(dim=-1) + 1e-8
        )
        
        return terminated_score


# ==============================================================================
#  S-CoT: Complete Semantic Chain-of-Thought Module
# ==============================================================================

class SemanticChainOfThought(nn.Module):
    """
    S-CoT: Semantic Chain-of-Thought Description
    
    A unified module that orchestrates the three reasoning steps to produce
    final HOI classification logits. The semantic chain progressively 
    refines text-visual alignment from broad to precise:
    
        Input: Enhanced visual features + CLIP text logits + Semantic tree
        
        Think 1 (HSA): "What does this look like?" → Coarse anchor scores
        Think 2 (CSD): "How is it different?"      → Fine discrimination scores  
        Think 3 (ART): "Should I think deeper?"     → Depth-selected scores
        
        Output: Fused logits combining CLIP, coarse, and fine reasoning
    
    Fusion Formula:
        logits = λ · (s_HSA + s_CLIP) / 2 + (1 - λ) · s_CSD*
        
        where s_CSD* is the depth-terminated contrastive score,
              λ balances global vs progressive alignment.
    
    Args:
        fusion_weight: λ ∈ [0,1], trade-off between CLIP and S-CoT reasoning.
            λ → 1: trust CLIP's global matching more.
            λ → 0: trust S-CoT's progressive reasoning more.
        reasoning_threshold: η, controls when to stop deeper reasoning.
    """
    
    def __init__(
        self,
        fusion_weight: float = 0.5,
        reasoning_threshold: float = 0.0,
    ):
        super().__init__()
        
        self.fusion_weight = fusion_weight        # λ
        self.reasoning_threshold = reasoning_threshold  # η
        
        # Three reasoning steps
        self.think_step1_hsa = HolisticSemanticAnchoring()
        self.think_step2_csd = ContrastiveSemanticDiscrimination()
        self.think_step3_art = AdaptiveReasoningTermination(threshold=reasoning_threshold)
    
    def forward(
        self,
        visual_features: torch.Tensor,
        clip_logits: torch.Tensor,
        semantic_tree: List,
    ) -> torch.Tensor:
        """
        Semantic Chain-of-Thought forward pass.
        
        Args:
            visual_features: [B, L, D] I-CoT enhanced visual features
            clip_logits: [B, L, N] standard CLIP text-visual logits
            semantic_tree: List of N tree nodes, each is 
                [[level0_embs], [level1_embs], ...]
        
        Returns:
            logits_per_hoi: [B, L, N] chain-of-thought refined logits
        """
        visual_norm = F.normalize(visual_features, dim=-1)
        device = visual_features.device
        dtype = visual_features.dtype
        
        hsa_scores_list = []   # Think Step 1 results
        csd_scores_list = []   # Think Step 2 results (after ART)
        
        for i, tree_node in enumerate(semantic_tree):
            # ── Think Step 1: Holistic Semantic Anchoring ──
            # "What does this action generally look like?"
            level0_emb = torch.tensor(tree_node[0], dtype=dtype).to(device)
            hsa_score = self.think_step1_hsa(visual_norm, level0_emb)  # [B, L]
            hsa_scores_list.append(hsa_score)
            
            # ── Think Step 2: Contrastive Semantic Discrimination ──
            # "How is this different from similar actions?"
            if len(tree_node) > 1:
                fine_scores = self.think_step2_csd(
                    visual_norm, tree_node[1:]
                )  # [B, L, num_levels]
                
                # ── Think Step 3: Adaptive Reasoning Termination ──
                # "Should I keep analyzing or stop here?"
                terminated = self.think_step3_art(fine_scores)  # [B, L]
                csd_scores_list.append(terminated)
            else:
                # No contrastive levels → reuse holistic anchoring
                csd_scores_list.append(hsa_score)
        
        # Aggregate across all HOI categories
        s_hsa = torch.stack(hsa_scores_list, dim=-1)   # [B, L, N]
        s_csd = torch.stack(csd_scores_list, dim=-1)   # [B, L, N]
        
        # ── Final Fusion: Combine CLIP global matching with S-CoT reasoning ──
        #
        #   logits = λ · (s_HSA + s_CLIP) / 2 + (1 - λ) · s_CSD*
        #
        #   First term:  global context (CLIP) + broad attributes (Step 1)
        #   Second term: fine discrimination with adaptive depth (Step 2 + 3)
        #
        logits_per_hoi = (
            self.fusion_weight * (s_hsa + clip_logits) / 2
            + (1 - self.fusion_weight) * s_csd
        )
        
        return logits_per_hoi
    
    def extra_repr(self) -> str:
        return (
            f"fusion_weight(λ)={self.fusion_weight}, "
            f"reasoning_threshold(η)={self.reasoning_threshold}"
        )


# ==============================================================================
#  Semantic Tree Loader (Data Pipeline)
# ==============================================================================

class SemanticTreeLoader:
    """
    Manages loading of pre-computed semantic reasoning chains from JSON.
    
    The JSON file contains the "frozen thoughts" of an LLM about each
    HOI category — encoded as CLIP embeddings at multiple reasoning depths.
    
    JSON Structure:
        {
            "ride horse": [
                [[emb1, emb2, ...]],   // Think 1: Holistic attributes
                [[emb3, emb4, ...]],   // Think 2 Step a: Group contrasts
                [[emb5, emb6, ...]]    // Think 2 Step b: Fine contrasts
            ],
            ...
        }
    """
    
    def __init__(self, dataset_name: str = 'hico'):
        self.dataset_name = dataset_name
    
    def load(self, tree_file_path: str) -> Optional[Dict]:
        """Load semantic reasoning chain from JSON file."""
        import json
        import os
        
        if not os.path.exists(tree_file_path):
            print(f"[S-CoT] Warning: Semantic chain file not found: {tree_file_path}")
            return None
        
        if "hico" in self.dataset_name.lower():
            from datasets.hico_categories import HICO_INTERACTIONS
            hoi_list = HICO_INTERACTIONS
            name_fn = lambda hoi: " ".join([hoi["action"], hoi["object"]])
        elif "swig" in self.dataset_name.lower():
            from datasets.swig_v1_categories import SWIG_INTERACTIONS
            hoi_list = SWIG_INTERACTIONS
            name_fn = lambda hoi: hoi["name"]
        else:
            print(f"[S-CoT] Warning: Unknown dataset: {self.dataset_name}")
            return None
        
        print(f"[S-CoT] Loading semantic reasoning chain from {tree_file_path}...")
        with open(tree_file_path, "r") as f:
            raw_data = json.load(f)
        
        chain = {}
        for hoi in hoi_list:
            hoi_name = name_fn(hoi)
            if hoi_name in raw_data:
                chain[hoi_name] = raw_data[hoi_name]
            else:
                alt = hoi_name.replace("_", " ")
                if alt in raw_data:
                    chain[hoi_name] = raw_data[alt]
                else:
                    print(f"[S-CoT] Warning: Missing chain for: {hoi_name}")
                    chain[hoi_name] = None
        
        print(f"[S-CoT] ✓ Loaded semantic chains: {len(chain)} HOI categories")
        return chain


# ==============================================================================
#  Builder Functions
# ==============================================================================

def build_scot(
    fusion_weight: float = 0.5,
    reasoning_threshold: float = 0.0,
) -> SemanticChainOfThought:
    """
    Build S-CoT module.
    
    Args:
        fusion_weight: λ for CLIP vs S-CoT balance (default: 0.5)
        reasoning_threshold: η for adaptive reasoning depth (default: 0.0)
    
    Returns:
        Configured SemanticChainOfThought module
    """
    return SemanticChainOfThought(
        fusion_weight=fusion_weight,
        reasoning_threshold=reasoning_threshold,
    )
