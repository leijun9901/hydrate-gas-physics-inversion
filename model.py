"""Network and supervised objective extracted from the frozen research implementation."""
import torch
import torch.nn as nn
import torch.nn.functional as F
VP_CENTER, VP_SCALE = 1800.0, 260.0
AI_CENTER, AI_SCALE = 3.1e6, .75e6
SH_CAP, SG_CAP = .22, .05
SH_THR, SG_THR = .010, .004

def group_count(channels: int) -> int:
    for count in (8, 6, 4, 3, 2, 1):
        if channels % count == 0:
            return count
    return 1

class ResidualBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(group_count(cin), cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(group_count(cout), cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(F.silu(self.norm1(x)))
        y = self.conv2(F.silu(self.norm2(y)))
        return F.silu(y + self.skip(x))

class Decoder(nn.Module):
    def __init__(self, out_channels: int):
        super().__init__()
        self.d4 = ResidualBlock(192 + 144, 144)
        self.d3 = ResidualBlock(144 + 96, 96)
        self.d2 = ResidualBlock(96 + 48, 48)
        self.d1 = ResidualBlock(48 + 24, 24)
        self.head = nn.Conv2d(24, out_channels, 1)

    @staticmethod
    def up(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, mid: torch.Tensor, skips: tuple[torch.Tensor, ...]) -> torch.Tensor:
        e1, e2, e3, e4 = skips
        d4 = self.d4(torch.cat((self.up(mid, e4), e4), dim=1))
        d3 = self.d3(torch.cat((self.up(d4, e3), e3), dim=1))
        d2 = self.d2(torch.cat((self.up(d3, e2), e2), dim=1))
        d1 = self.d1(torch.cat((self.up(d2, e1), e1), dim=1))
        return self.head(d1)

class DualStreamJointResUNet(nn.Module):
    """Seismic stream is primary; low-frequency prior enters only at 1/4 scale."""
    def __init__(self):
        super().__init__()
        self.e1 = ResidualBlock(1, 24)
        self.e2 = ResidualBlock(24, 48)
        self.e3 = ResidualBlock(48, 96)
        self.e4 = ResidualBlock(96, 144)
        self.mid = ResidualBlock(144, 192)
        self.prior_to_e3 = nn.Sequential(nn.AvgPool2d(4), ResidualBlock(2, 96))
        self.elastic = Decoder(2)
        self.saturation = Decoder(4)
        self.pool = nn.MaxPool2d(2)

    def forward(self, seismic: torch.Tensor, prior: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e1 = self.e1(seismic)
        e2 = self.e2(self.pool(e1))
        e3 = F.silu(self.e3(self.pool(e2)) + self.prior_to_e3(prior))
        e4 = self.e4(self.pool(e3))
        mid = self.mid(self.pool(e4))
        skips = (e1, e2, e3, e4)
        return self.elastic(mid, skips), self.saturation(mid, skips)

def saturation_decode(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sh_logit, sg_logit = raw[:, 0], raw[:, 1]
    sh = torch.sigmoid(sh_logit) * torch.sigmoid(raw[:, 2]) * SH_CAP
    sg = torch.sigmoid(sg_logit) * torch.sigmoid(raw[:, 3]) * SG_CAP
    return sh_logit, sg_logit, sh, sg

def losses(
    elastic_raw: torch.Tensor, sat_raw: torch.Tensor, batch: dict[str, torch.Tensor],
    pos_weight: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    mask = batch["mask"].bool()
    elastic = (F.smooth_l1_loss(elastic_raw[:, 0][mask], batch["elastic"][:, 0][mask])
               + F.smooth_l1_loss(elastic_raw[:, 1][mask], batch["elastic"][:, 1][mask]))
    sh_logit, sg_logit, sh, sg = saturation_decode(sat_raw)
    saturation = torch.zeros((), device=elastic.device)
    for logit, pred, truth, threshold, cap, weight in (
        (sh_logit, sh, batch["sh"], SH_THR, SH_CAP, pos_weight[0]),
        (sg_logit, sg, batch["sg"], SG_THR, SG_CAP, pos_weight[1]),
    ):
        present = (truth >= threshold).float()
        cls = F.binary_cross_entropy_with_logits(logit, present, pos_weight=weight, reduction="none")
        reg = F.smooth_l1_loss(pred / cap, truth / cap, reduction="none")
        saturation = saturation + .55 * cls[mask].mean() + ((1 + 7 * present) * reg)[mask].mean()
    total = elastic + saturation
    return total, {"elastic": elastic.detach(), "saturation": saturation.detach()}
