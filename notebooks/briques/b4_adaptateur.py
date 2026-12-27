"""Adaptateur résiduel 1x1 et apprentissage contrastif de patches normaux."""
import torch
from torch import nn
import torch.nn.functional as F


class AdaptateurResiduel(nn.Module):
    """Projection 1x1 résiduelle, initialisée à l'identité."""
    def __init__(self, canaux, facteur_residuel=0.1):
        super().__init__()
        self.projection = nn.Conv2d(canaux, canaux, kernel_size=1, bias=False)
        self.facteur_residuel = float(facteur_residuel)
        nn.init.zeros_(self.projection.weight)

    def forward(self, x):
        return x + self.facteur_residuel * self.projection(x)


def perte_contrastive(z1, z2, temperature=0.1):
    """InfoNCE symétrique : les deux vues du même patch forment une paire positive."""
    if z1.ndim != 2 or z2.shape != z1.shape or z1.shape[0] < 2:
        raise ValueError("z1/z2 doivent être deux matrices identiques avec au moins 2 patches")
    if temperature <= 0:
        raise ValueError("temperature doit être positive")
    z1, z2 = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
    logits = (z1 @ z2.T) / temperature
    labels = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def entrainer_adaptateur(adaptateur, vues, epochs=10, batch_size=1024,
                         learning_rate=1e-3, temperature=0.1, seed=42):
    """Entraîne sur paires photométriques source; vues = (N,C,H,W) x 2."""
    vue1, vue2 = [torch.as_tensor(v, dtype=torch.float32) for v in vues]
    if vue1.shape != vue2.shape or vue1.ndim != 4 or len(vue1) < 1:
        raise ValueError("Les deux ensembles de vues doivent avoir la forme (N,C,H,W)")
    device = next(adaptateur.parameters()).device
    vue1, vue2 = vue1.to(device), vue2.to(device)
    optimizer = torch.optim.AdamW(adaptateur.parameters(), lr=learning_rate, weight_decay=1e-4)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    history = []
    adaptateur.train()
    for _ in range(epochs):
        order = torch.randperm(len(vue1), generator=generator)
        losses = []
        for ids in order.split(batch_size):
            if len(ids) < 2:
                continue
            a, b = vue1[ids.to(device)], vue2[ids.to(device)]
            za = adaptateur(a).permute(0, 2, 3, 1).reshape(-1, a.shape[1])
            zb = adaptateur(b).permute(0, 2, 3, 1).reshape(-1, b.shape[1])
            loss = perte_contrastive(za, zb, temperature)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(sum(losses) / max(1, len(losses)))
    adaptateur.eval()
    return history
