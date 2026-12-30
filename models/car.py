"""Confidence-adaptive text refinement (IC-CAR, equations 10–17)."""

import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F


def residualize_anchors(raw):
    """Orthogonalize [class, label/execution/confusion, embedding] offline."""
    if raw.ndim != 3 or raw.shape[1] != 3 or not raw.shape[0]:
        raise ValueError("Expected a nonempty [classes, 3, embedding_dim] anchor tensor")
    basis = []
    for vector in raw.double().unbind(1):
        vector = F.normalize(vector, dim=-1)
        for previous in basis:
            vector = vector - (vector * previous).sum(-1, keepdim=True) * previous
        norm = vector.norm(dim=-1, keepdim=True)
        invalid = (~torch.isfinite(norm)) | (norm < 1e-6)
        if invalid.any():
            rows = invalid[:, 0].nonzero().flatten().tolist()
            raise ValueError(f"Degenerate anchor type {len(basis)} at category rows {rows}")
        basis.append(vector / norm)
    return torch.stack(basis, dim=1).float()


class ConfidenceAdaptiveRefinement(nn.Module):
    def __init__(self, bank, dim, eta1, eta2, temperature, tau_lab, tau_score, lambda1, lambda2):
        super().__init__()
        if not (0 <= eta1 < eta2 <= 1):
            raise ValueError("CAR requires 0 <= eta1 < eta2 <= 1")
        if not all(math.isfinite(v) and v > 0 for v in (temperature, tau_lab, tau_score)):
            raise ValueError("CAR temperatures must be positive and finite")
        if not all(math.isfinite(v) and v >= 0 for v in (lambda1, lambda2)):
            raise ValueError("CAR increment weights must be nonnegative and finite")
        names = bank["categories"]
        anchors = bank["anchors"].float()
        self.class_index = {name.replace("_", " "): i for i, name in enumerate(names)}
        if (not names or len(self.class_index) != len(names)
                or anchors.shape != (len(names), 3, dim)):
            raise ValueError("CAR bank must have unique category names and shape [classes, 3, embed_dim]")
        gram = anchors @ anchors.transpose(1, 2)
        if not torch.allclose(gram, torch.eye(3).expand_as(gram), atol=1e-4, rtol=0):
            raise ValueError("CAR bank must contain normalized, residualized anchors")
        self.register_buffer("anchors", anchors, persistent=False)
        self.bank_id = hashlib.sha256(
            "\0".join(names).encode("utf-8") + anchors.contiguous().numpy().tobytes()
        ).hexdigest()
        self.project = nn.Linear(dim, 64)
        self.reliability = nn.Sequential(nn.Linear(66, 64), nn.ReLU(), nn.Linear(64, 1))
        self.eta1, self.eta2 = eta1, eta2
        self.temperature = temperature
        self.tau_lab, self.tau_score = tau_lab, tau_score
        self.lambda1, self.lambda2 = lambda1, lambda2

    def get_extra_state(self):
        return {"bank_id": self.bank_id, "eta1": self.eta1, "eta2": self.eta2,
                "temperature": self.temperature, "tau_lab": self.tau_lab,
                "tau_score": self.tau_score, "lambda1": self.lambda1, "lambda2": self.lambda2}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("Use the same CAR bank and CAR hyperparameters as the checkpoint")

    def forward(self, query, box_logits, category_indices):
        visual = F.normalize(query.float(), dim=-1)
        # Reliability uses the entire label vocabulary, even when the training
        # criterion requests logits for only a subset of categories.
        label_cos = visual @ self.anchors[:, 0].T
        responses = label_cos / self.tau_lab
        # H(sigmoid(z)) = softplus(-|z|) + |z| sigmoid(-|z|).
        absolute = responses.abs()
        entropy = F.softplus(-absolute) + absolute * torch.sigmoid(-absolute)
        certainty = 1 - entropy.mean(dim=-1, keepdim=True) / math.log(2)
        cues = torch.cat((self.project(query), box_logits.sigmoid(), certainty), dim=-1)
        rho = self.reliability(cues).sigmoid()
        g1 = torch.sigmoid((rho - self.eta1) / self.temperature)
        g2 = torch.sigmoid((rho - self.eta2) / self.temperature)
        beta1 = self.lambda1 * g1
        beta2 = self.lambda2 * g1 * g2

        indices = torch.as_tensor(category_indices, device=query.device, dtype=torch.long)
        selected = self.anchors.index_select(0, indices)
        numerator = (label_cos.index_select(-1, indices)
                     + beta1 * (visual @ selected[:, 1].T)
                     + beta2 * (visual @ selected[:, 2].T))
        # The three cached anchors are orthonormal. This is exactly the
        # norm in Eq. 14, without allocating [batch, queries, classes, dim].
        denominator = (1 + beta1.square() + beta2.square()).sqrt()
        return numerator / (denominator * self.tau_score)
