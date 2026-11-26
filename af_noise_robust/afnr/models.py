"""Models.

CRNN            : baseline classifier (4 conv blocks -> BiGRU -> temporal mean pooling).
                  With recon=True it gets a lightweight decoder that reconstructs the
                  clean ECG from the BiGRU features (auxiliary task, training only).
UNet1D          : standalone denoiser for the two-stage (denoise -> classify) baseline.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, k=7, p_drop=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm1d(cout), nn.ReLU(inplace=True),
            nn.Conv1d(cout, cout, k, padding=k // 2, bias=False), nn.BatchNorm1d(cout), nn.ReLU(inplace=True),
            nn.MaxPool1d(2), nn.Dropout(p_drop),
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    """Upsamples BiGRU features (B, C, T/16) back to (B, N). No skip connections, so the
    reconstruction must come from the shared representation (forces it to keep the
    information the reconstruction loss emphasises)."""

    def __init__(self, cin, chs=(64, 32, 16, 16)):
        super().__init__()
        layers = [nn.Conv1d(cin, chs[0], 1)]
        c = chs[0]
        for co in chs:
            layers += [nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
                       nn.Conv1d(c, co, 5, padding=2), nn.ReLU(inplace=True)]
            c = co
        layers += [nn.Conv1d(c, 1, 5, padding=2)]
        self.net = nn.Sequential(*layers)

    def forward(self, h, n):
        y = self.net(h)
        if y.shape[-1] != n:
            y = F.interpolate(y, size=n, mode="linear", align_corners=False)
        return y.squeeze(1)


class CRNN(nn.Module):
    def __init__(self, chs=(32, 64, 128, 128), hid=64, recon=False):
        super().__init__()
        blocks, c = [], 1
        for co in chs:
            blocks.append(ConvBlock(c, co))
            c = co
        self.enc = nn.Sequential(*blocks)
        self.gru = nn.GRU(c, hid, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * hid, 1))
        self.recon = recon
        self.dec = Decoder(2 * hid) if recon else None

    def forward(self, x, want_recon=False):
        h = self.enc(x.unsqueeze(1))                  # (B, C, T)
        s, _ = self.gru(h.transpose(1, 2))           # (B, T, 2H)
        z = s.mean(1)
        out = {"logit": self.head(z).squeeze(1), "z": z}
        if want_recon and self.dec is not None:
            out["recon"] = self.dec(s.transpose(1, 2), x.shape[-1])
        return out


class UNet1D(nn.Module):
    """Small 1-D U-Net denoiser, predicts the clean signal (residual form)."""

    def __init__(self, chs=(16, 32, 64)):
        super().__init__()
        self.downs = nn.ModuleList()
        c = 1
        for co in chs:
            self.downs.append(nn.Sequential(nn.Conv1d(c, co, 9, padding=4), nn.BatchNorm1d(co), nn.ReLU(inplace=True),
                                            nn.Conv1d(co, co, 9, padding=4), nn.BatchNorm1d(co), nn.ReLU(inplace=True)))
            c = co
        self.mid = nn.Sequential(nn.Conv1d(c, c, 9, padding=4), nn.ReLU(inplace=True))
        self.ups = nn.ModuleList()
        for co in reversed(chs):
            self.ups.append(nn.Sequential(nn.Conv1d(c + co, co, 9, padding=4), nn.BatchNorm1d(co), nn.ReLU(inplace=True)))
            c = co
        self.out = nn.Conv1d(c, 1, 1)

    def forward(self, x):
        h = x.unsqueeze(1)
        skips = []
        for d in self.downs:
            h = d(h)
            skips.append(h)
            h = F.max_pool1d(h, 2)
        h = self.mid(h)
        for u, s in zip(self.ups, reversed(skips)):
            h = F.interpolate(h, size=s.shape[-1], mode="linear", align_corners=False)
            h = u(torch.cat([h, s], 1))
        return (x.unsqueeze(1) + self.out(h)).squeeze(1)
