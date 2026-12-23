"""Phase 15 correction branches on top of frozen exp11c (PLAN.md blocks C and D).

C0/C1/C2/C3: complex STFT of the decoder input (window/hop in samples,
default 128/32 @ 16 kHz) -> small conv net -> iSTFT residual with the given
output length. The last spectrogram layer is zero-initialised, so the branch
outputs an exact zero at start and epoch 0 equals frozen exp11c.

C2/C3 add an auxiliary per-STFT-frame activity head (zero-initialised) that
predicts short-sound activity from the input.

D1/D2/D3: compact temporal network (dilated 1D convolutions, encoder stride 4)
with a zero-initialised final layer, matched to the STFT branch parameter
count within +/-20%.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_EPS = 1e-5


class STFTCorrector(nn.Module):
    """STFT-domain residual corrector with an optional activity head."""

    def __init__(
        self,
        win: int = 128,
        hop: int = 32,
        ch: int = 20,
        n_hidden: int = 2,
        with_head: bool = False,
        length: int = 32000,
    ):
        super().__init__()
        self.win = win
        self.hop = hop
        self.length = length
        self.with_head = with_head
        self.in_conv = nn.Conv2d(3, ch, (5, 3), padding=(2, 1))
        self.norms = nn.ModuleList(nn.GroupNorm(4, ch) for _ in range(n_hidden + 1))
        self.hidden = nn.ModuleList(
            nn.Conv2d(ch, ch, (5, 3), padding=(2, 1)) for _ in range(n_hidden)
        )
        self.out_conv = nn.Conv2d(ch, 2, (5, 3), padding=(2, 1))
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)
        if with_head:
            self.head = nn.Conv2d(ch, 1, (5, 3), padding=(2, 1))
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def _stft(self, x: torch.Tensor) -> torch.Tensor:
        win = torch.hann_window(self.win, device=x.device, dtype=x.dtype)
        return torch.stft(
            x,
            self.win,
            self.hop,
            self.win,
            window=win,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )

    def _istft(self, spec: torch.Tensor) -> torch.Tensor:
        win = torch.hann_window(self.win, device=spec.device, dtype=spec.real.dtype)
        return torch.istft(
            spec,
            self.win,
            self.hop,
            self.win,
            window=win,
            center=True,
            length=self.length,
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """x: [B, T] decoder input. Returns correction wave and optional logits."""
        spec = self._stft(x)  # [B, F, T] complex
        mag = spec.abs()
        feats = torch.stack(
            [
                torch.log(mag + LOG_EPS),
                spec.real / (mag + LOG_EPS),
                spec.imag / (mag + LOG_EPS),
            ],
            dim=1,
        )  # [B, 3, F, T]
        h = F.gelu(self.norms[0](self.in_conv(feats)))
        for norm, conv in zip(self.norms[1:], self.hidden):
            h = F.gelu(norm(conv(h)))
        out = self.out_conv(h)  # [B, 2, F, T]
        corr_spec = torch.complex(out[:, 0], out[:, 1])
        corr = self._istft(corr_spec)
        res = {"corr": corr, "n_frames": corr_spec.shape[-1]}
        if self.with_head:
            logits = self.head(h).squeeze(1).mean(dim=1)  # [B, T] (mean over freq)
            res["logits"] = logits
            res["gate"] = torch.sigmoid(logits)
        return res

    def gate_to_samples(self, gate: torch.Tensor) -> torch.Tensor:
        """Linear interpolation of per-frame gate values to sample resolution.

        STFT frame j (center=True) is centred at sample j*hop; the value is
        linearly interpolated between neighbouring frame centres and held at
        the edges. Output length equals the signal length.
        """
        b, t = gate.shape
        gp = torch.cat([gate, gate[:, -1:]], dim=1)  # [B, T+1]
        pos = torch.arange(self.length, device=gate.device)
        j0 = (pos // self.hop).clamp(max=t - 1)
        frac = ((pos % self.hop).to(gate.dtype)) / self.hop
        g0 = gp[:, j0]
        g1 = gp[:, j0 + 1]
        return (1.0 - frac) * g0 + frac * g1


class TemporalCorrector(nn.Module):
    """D-branch: dilated 1D conv net, encoder stride 4, zero-init final layer."""

    def __init__(self, ch: int = 20, dilations=(1, 2, 4), length: int = 32000):
        super().__init__()
        self.length = length
        self.enc = nn.Conv1d(1, ch, 32, stride=4, padding=14)
        self.norms = nn.ModuleList(nn.GroupNorm(4, ch) for _ in dilations)
        self.hidden = nn.ModuleList(
            nn.Conv1d(ch, ch, 9, dilation=d, padding=4 * d) for d in dilations
        )
        self.dec = nn.ConvTranspose1d(ch, 1, 32, stride=4, padding=14)
        nn.init.zeros_(self.dec.weight)
        nn.init.zeros_(self.dec.bias)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = x.unsqueeze(1)  # [B, 1, T]
        h = F.gelu(self.enc(h))
        for norm, conv in zip(self.norms, self.hidden):
            h = F.gelu(norm(conv(h)))
        corr = self.dec(h).squeeze(1)  # [B, T]
        assert corr.shape[1] == self.length, corr.shape
        return {"corr": corr}


def build_corrector(branch: str, stft_win: int, stft_hop: int) -> nn.Module:
    if branch in ("c0", "c1"):
        return STFTCorrector(win=stft_win, hop=stft_hop, with_head=False)
    if branch in ("c2", "c3", "c4"):
        return STFTCorrector(win=stft_win, hop=stft_hop, with_head=True)
    if branch in ("d1", "d2", "d3"):
        return TemporalCorrector()
    raise ValueError(f"Unknown branch: {branch}")


def compose_output(
    model: nn.Module,
    branch: str,
    x: torch.Tensor,
    base_out: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Final wave = frozen base output + correction (C3 gates it by predicted
    activity, interpolated to the signal length; only the predicted gate is
    used at inference)."""
    res = model(x)
    corr = res["corr"]
    if branch in ("c3", "c4"):
        corr = corr * model.gate_to_samples(res["gate"])
    return base_out + corr, res
