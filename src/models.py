"""Compact, fast CPU-friendly PyTorch architectures for noise recovery & classification."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-5


def compute_stft_features(
    wav: torch.Tensor,
    input_mode: str = "full",
    n_fft: int = 512,
    hop_length: int = 128,
    win_length: int = 512,
    log_floor: float = 1e-4,
    rng_seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute STFT features (B, C, F=256, T) and raw complex STFT (B, 257, T).

    input_mode:
      - 'full': [log_mag_norm, re_comp, im_comp, cos_ph, sin_ph] (5 ch)
      - 'mag_only': [log_mag_norm] (1 ch)
      - 'mag_randphase': [log_mag_norm, cos_rand, sin_rand] (3 ch)
      - 'phase_only': [cos_ph, sin_ph] (2 ch)
    """
    window = torch.hann_window(win_length, device=wav.device, dtype=wav.dtype)
    spec = torch.stft(
        wav,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )  # (B, 257, T)

    s256 = spec[:, :256, :]
    mag = s256.abs()
    log_mag = torch.log(mag + log_floor)
    log_mag_norm = (log_mag + 5.0) / 3.0

    denom = mag + 1e-7
    cos_ph = s256.real / denom
    sin_ph = s256.imag / denom
    alive = (mag > 1e-5).to(wav.dtype)
    cos_ph = cos_ph * alive
    sin_ph = sin_ph * alive

    # Signed sqrt-compressed complex components (keeps weak floors visible linearly)
    scale = (mag.clamp(min=1e-8) ** 0.5) / (mag + 1e-8)
    re_comp = s256.real * scale
    im_comp = s256.imag * scale

    if input_mode == "full":
        feats = torch.stack([log_mag_norm, re_comp, im_comp, cos_ph, sin_ph], dim=1)
    elif input_mode == "mag_only":
        feats = log_mag_norm.unsqueeze(1)
    elif input_mode == "mag_randphase":
        if rng_seed is not None:
            g = torch.Generator(device=wav.device).manual_seed(rng_seed)
            rp = torch.rand(mag.shape, device=wav.device, dtype=wav.dtype, generator=g) * (2.0 * torch.pi) - torch.pi
        else:
            rp = torch.rand_like(mag) * (2.0 * torch.pi) - torch.pi
        feats = torch.stack([log_mag_norm, torch.cos(rp) * alive, torch.sin(rp) * alive], dim=1)
    elif input_mode == "phase_only":
        feats = torch.stack([cos_ph, sin_ph], dim=1)
    else:
        raise ValueError(f"Unknown input_mode: {input_mode}")

    return feats, spec


def input_channels_for_mode(input_mode: str) -> int:
    return {
        "full": 5,
        "mag_only": 1,
        "mag_randphase": 3,
        "phase_only": 2,
    }[input_mode]


class FastBNBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(F.silu(self.bn(self.conv(x))))


class NoiseRecoverUNet(nn.Module):
    """Fast CPU-optimized Dual-head 2D U-Net predicting BOTH:
      - log_mag_hat: (B, 256, T) log(|N| + log_floor)
      - complex_hat: (B, 2, 256, T) complex noise STFT (Re, Im)

    Includes a full-resolution skip + optional complex-gain gating head so the model
    can amplify weak phase-preserving noise floors directly AND predict additive residuals
    inside active speech bins.
    """

    def __init__(
        self,
        in_ch: int = 5,
        base_ch: int = 24,
        dropout: float = 0.05,
        use_log_gain: bool = False,
        min_log_gain: float = -6.0,
        max_log_gain: float = 4.5,
    ):
        super().__init__()
        b = base_ch
        self.use_log_gain = use_log_gain
        self.min_log_gain = float(min_log_gain)
        self.max_log_gain = float(max_log_gain)
        self.e1 = FastBNBlock(in_ch, b, stride=2)
        self.e2 = FastBNBlock(b, b * 2)
        self.e3 = FastBNBlock(b * 2, b * 4)
        self.e4 = FastBNBlock(b * 4, b * 4, dropout=dropout)
        self.pool = nn.AvgPool2d(2)

        # Temporal dilated context at bottleneck (sees across pauses & steady hums)
        self.bot1 = nn.Sequential(
            nn.Conv2d(b * 4, b * 4, 3, padding=(1, 2), dilation=(1, 2), bias=False),
            nn.BatchNorm2d(b * 4),
            nn.SiLU(),
        )
        self.bot2 = nn.Sequential(
            nn.Conv2d(b * 4, b * 4, 3, padding=(1, 4), dilation=(1, 4), bias=False),
            nn.BatchNorm2d(b * 4),
            nn.SiLU(),
        )

        self.d3 = FastBNBlock(b * 8, b * 3)
        self.d2 = FastBNBlock(b * 5, b * 2)
        self.d1 = FastBNBlock(b * 3, b)

        # Full-resolution skip preserves exact bin-level phase & quiet floor!
        self.full_skip = nn.Conv2d(in_ch, b, 1, bias=False)
        self.fuse = FastBNBlock(b * 2, b)

        self.head_mag = nn.Conv2d(b, 1, 1)
        # Predict complex residual (2 ch) + complex multiplicative gate (2 ch) + mag-aligned gate (1 ch)
        self.head_cplx_add = nn.Conv2d(b, 2, 1)
        self.head_cplx_mul = nn.Conv2d(b, 2, 1)

    def forward(
        self,
        x: torch.Tensor,
        raw_cplx_256: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, f_in, t_in = x.shape
        pad_t = (16 - (t_in % 16)) % 16
        xp = F.pad(x, (0, pad_t, 0, 0), mode="replicate") if pad_t > 0 else x

        e1 = self.e1(xp)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        bt = self.bot2(self.bot1(self.e4(self.pool(e3))))

        d3 = self.d3(torch.cat([F.interpolate(bt, size=e3.shape[-2:], mode="nearest"), e3], dim=1))
        d2 = self.d2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="nearest"), e2], dim=1))
        d1 = self.d1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="nearest"), e1], dim=1))

        up = F.interpolate(d1, size=xp.shape[-2:], mode="nearest")
        h = self.fuse(torch.cat([up, self.full_skip(xp)], dim=1))[:, :, :f_in, :t_in]

        log_mag_hat = self.head_mag(h).squeeze(1) - 4.5
        cplx_add = self.head_cplx_add(h)

        if raw_cplx_256 is not None:
            m = self.head_cplx_mul(h)
            if self.use_log_gain:
                # Smooth log-magnitude gain spanning [-52 dB, +39 dB] + phase rotation.
                # At m=(0, 0), multiplier is ~1.0 + 0j (identity).
                mid = 0.5 * (self.min_log_gain + self.max_log_gain)
                half = 0.5 * (self.max_log_gain - self.min_log_gain)
                log_g = mid + half * torch.tanh((m[:, 0] - mid) / half)
                g_mag = torch.exp(log_g)
                mr = g_mag * torch.cos(m[:, 1])
                mi = g_mag * torch.sin(m[:, 1])
            else:
                # Legacy bounded complex multiplier (kept exact for exp4/6/7/8 checkpoints)
                mr = 12.0 * torch.tanh(m[:, 0] / 4.0)
                mi = 12.0 * torch.tanh(m[:, 1] / 4.0)
            xr = raw_cplx_256[:, 0]
            xi = raw_cplx_256[:, 1]
            # Complex multiply (mr + j*mi) * (xr + j*xi)
            mul_r = mr * xr - mi * xi
            mul_i = mr * xi + mi * xr
            cplx_hat = cplx_add + torch.stack([mul_r, mul_i], dim=1)
        else:
            cplx_hat = cplx_add

        return log_mag_hat, cplx_hat


class NoiseClassifierCNN(nn.Module):
    """Compact 2D CNN with 4-band freq & temporal mean+std pooling for noise-type classification."""

    def __init__(self, in_ch: int = 5, num_classes: int = 10, base_ch: int = 20, dropout: float = 0.15):
        super().__init__()
        self.stem = FastBNBlock(in_ch, base_ch, stride=2)
        self.b1 = FastBNBlock(base_ch, base_ch * 2, stride=2)
        self.b2 = FastBNBlock(base_ch * 2, base_ch * 4, stride=2)
        self.b3 = FastBNBlock(base_ch * 4, base_ch * 6, stride=2, dropout=dropout)
        self.freq_pool = nn.AdaptiveAvgPool2d((4, None))
        in_mlp = base_ch * 6 * 4 * 2
        self.head = nn.Sequential(
            nn.Linear(in_mlp, 160),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(160, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b3(self.b2(self.b1(self.stem(x))))
        h = self.freq_pool(h)
        m = h.mean(dim=-1)
        s = h.std(dim=-1, unbiased=False)
        return self.head(torch.cat([m, s], dim=1).flatten(1))


def reconstruct_wav_from_cplx(
    cplx_256: torch.Tensor,
    length: int,
    n_fft: int = 512,
    hop_length: int = 128,
    win_length: int = 512,
) -> torch.Tensor:
    """Convert predicted (B, 2, 256, T) real/imag back to waveform via iSTFT."""
    real = cplx_256[:, 0]
    imag = cplx_256[:, 1]
    spec = torch.complex(real, imag)
    nyq = torch.zeros(spec.shape[0], 1, spec.shape[2], device=spec.device, dtype=spec.dtype)
    spec_full = torch.cat([spec, nyq], dim=1)
    win = torch.hann_window(win_length, device=spec.device, dtype=real.dtype)
    return torch.istft(
        spec_full,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=win,
        center=True,
        length=length,
    )


def _spec_to_feats(spec_256: torch.Tensor, log_floor: float = 1e-4) -> torch.Tensor:
    """Build 5-ch normalized STFT features [log_mag, re_sqrt, im_sqrt, cos_ph, sin_ph]."""
    mag = spec_256.abs()
    log_mag_norm = (torch.log(mag + log_floor) + 5.0) / 3.0
    denom = mag + 1e-7
    alive = (mag > 1e-5).to(mag.dtype)
    cos_ph = (spec_256.real / denom) * alive
    sin_ph = (spec_256.imag / denom) * alive
    scale = (mag.clamp(min=1e-8) ** 0.5) / (mag + 1e-8)
    re_comp = spec_256.real * scale
    im_comp = spec_256.imag * scale
    return torch.stack([log_mag_norm, re_comp, im_comp, cos_ph, sin_ph], dim=1)


def _apply_log_polar_mask(
    base_cplx: torch.Tensor,
    m: torch.Tensor,
    min_log_gain: float = -6.0,
    max_log_gain: float = 4.5,
) -> torch.Tensor:
    """Multiply complex STFT `(B, 2, F, T)` by smooth log-magnitude polar gain + phase shift."""
    mid = 0.5 * (min_log_gain + max_log_gain)
    half = 0.5 * (max_log_gain - min_log_gain)
    log_g = mid + half * torch.tanh((m[:, 0] - mid) / half)
    g_mag = torch.exp(log_g)
    mr = g_mag * torch.cos(m[:, 1])
    mi = g_mag * torch.sin(m[:, 1])
    xr, xi = base_cplx[:, 0], base_cplx[:, 1]
    return torch.stack([mr * xr - mi * xi, mr * xi + mi * xr], dim=1)


class DualPathTFBlock(nn.Module):
    """Lightweight Dual-Path Frequency+Time BiGRU block for global TF context on CPU."""

    def __init__(self, channels: int, hidden: int | None = None, dropout: float = 0.05):
        super().__init__()
        h = hidden or channels
        self.norm_f = nn.BatchNorm2d(channels)
        self.gru_f = nn.GRU(channels, h // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.proj_f = nn.Linear(h, channels)

        self.norm_t = nn.BatchNorm2d(channels)
        self.gru_t = nn.GRU(channels, h // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.proj_t = nn.Linear(h, channels)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, T)
        b, c, f, t = x.shape

        # Frequency BiGRU across all subbands at each frame
        xf = self.norm_f(x).permute(0, 3, 2, 1).contiguous().view(b * t, f, c)
        yf, _ = self.gru_f(xf)
        yf = self.drop(self.proj_f(yf)).view(b, t, f, c).permute(0, 3, 2, 1).contiguous()
        x = x + yf

        # Time BiGRU across full utterance duration at each subband
        xt = self.norm_t(x).permute(0, 2, 3, 1).contiguous().view(b * f, t, c)
        yt, _ = self.gru_t(xt)
        yt = self.drop(self.proj_t(yt)).view(b, f, t, c).permute(0, 3, 1, 2).contiguous()
        return x + yt


class DualPathGRUUNet(nn.Module):
    """Compact CPU-fast 2D U-Net with Dual-Path Freq/Time BiGRU bottleneck & log-polar mask.

    Can operate in:
      - `mask_mode='crm'`: bounded complex ratio mask in [-2, +2] (ideal for foreground speech)
      - `mask_mode='log_polar'`: smooth log-gain spanning [-52 dB, +39 dB] + small gated residual
    """

    def __init__(
        self,
        in_ch: int,
        base_ch: int = 16,
        dropout: float = 0.05,
        mask_mode: str = "log_polar",
        add_scale: float = 0.1,
        min_log_gain: float = -6.0,
        max_log_gain: float = 4.5,
        n_dp_blocks: int = 2,
    ):
        super().__init__()
        b = base_ch
        self.mask_mode = mask_mode
        self.add_scale = float(add_scale)
        self.min_log_gain = float(min_log_gain)
        self.max_log_gain = float(max_log_gain)

        self.e1 = FastBNBlock(in_ch, b, stride=2)      # F=128, T/2
        self.e2 = FastBNBlock(b, b * 2, stride=2)      # F=64,  T/4
        self.e3 = FastBNBlock(b * 2, b * 3, stride=2)  # F=32,  T/8
        self.e4 = FastBNBlock(b * 3, b * 4, stride=(2, 1), dropout=dropout)  # F=16, T/8

        self.bot = nn.Sequential(
            *[DualPathTFBlock(b * 4, hidden=b * 4, dropout=dropout) for _ in range(n_dp_blocks)]
        )

        self.d3 = FastBNBlock(b * 7, b * 3)
        self.d2 = FastBNBlock(b * 5, b * 2)
        self.d1 = FastBNBlock(b * 3, b)
        self.full_skip = nn.Conv2d(in_ch, b, 1, bias=False)
        self.fuse = FastBNBlock(b * 2, b)

        self.head_mag = nn.Conv2d(b, 1, 1)
        self.head_mask = nn.Conv2d(b, 2, 1)
        self.head_add = nn.Conv2d(b, 2, 1)
        # Initialize mask near identity/gentle pass and add head near zero
        nn.init.zeros_(self.head_add.weight)
        nn.init.zeros_(self.head_add.bias)
        nn.init.normal_(self.head_mask.weight, std=0.02)
        if mask_mode == "crm":
            with torch.no_grad():
                self.head_mask.bias.copy_(torch.tensor([1.0, 0.0]))
        elif in_ch == 5:
            # Single-stage log-polar starts attenuated (-13 dB) to avoid blasting raw foreground speech
            with torch.no_grad():
                self.head_mask.bias.copy_(torch.tensor([-1.5, 0.0]))
        else:
            # Stage 2 starts near identity pass-through of subtracted residual R
            nn.init.zeros_(self.head_mask.bias)

    def forward(
        self,
        x: torch.Tensor,
        base_cplx_256: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, f_in, t_in = x.shape
        pad_t = (8 - (t_in % 8)) % 8
        xp = F.pad(x, (0, pad_t, 0, 0), mode="replicate") if pad_t > 0 else x

        e1 = self.e1(xp)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        bt = self.bot(self.e4(e3))

        d3 = self.d3(torch.cat([F.interpolate(bt, size=e3.shape[-2:], mode="nearest"), e3], dim=1))
        d2 = self.d2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="nearest"), e2], dim=1))
        d1 = self.d1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="nearest"), e1], dim=1))
        up = F.interpolate(d1, size=xp.shape[-2:], mode="nearest")
        h = self.fuse(torch.cat([up, self.full_skip(xp)], dim=1))[:, :, :f_in, :t_in]

        log_mag_hat = self.head_mag(h).squeeze(1) - 4.5
        m = self.head_mask(h)
        if self.mask_mode == "crm":
            mr = 2.0 * torch.tanh(m[:, 0] / 2.0)
            mi = 2.0 * torch.tanh(m[:, 1] / 2.0)
            xr, xi = base_cplx_256[:, 0], base_cplx_256[:, 1]
            masked = torch.stack([mr * xr - mi * xi, mr * xi + mi * xr], dim=1)
            cplx_hat = masked
        else:
            masked = _apply_log_polar_mask(base_cplx_256, m, self.min_log_gain, self.max_log_gain)
            cplx_add = self.add_scale * torch.tanh(self.head_add(h))
            cplx_hat = masked + cplx_add
        return log_mag_hat, cplx_hat


class SingleStageGRUUNet(nn.Module):
    """Single-stage DualPathGRUUNet operating directly on denoised STFT (ablation vs 2-stage)."""

    def __init__(self, base_ch: int = 16, dropout: float = 0.05, n_dp_blocks: int = 2, add_scale: float = 0.05):
        super().__init__()
        self.net = DualPathGRUUNet(
            in_ch=5, base_ch=base_ch, dropout=dropout,
            mask_mode="log_polar", add_scale=add_scale, n_dp_blocks=n_dp_blocks,
        )

    def forward(self, wav_in: torch.Tensor) -> dict[str, torch.Tensor]:
        win = torch.hann_window(512, device=wav_in.device, dtype=wav_in.dtype)
        spec_x = torch.stft(wav_in, 512, 128, 512, window=win, center=True, pad_mode="reflect", return_complex=True)
        sx = spec_x[:, :256, :]
        feats = _spec_to_feats(sx)
        base_cx = torch.stack([sx.real, sx.imag], dim=1)
        log_mag_n, cplx_n = self.net(feats, base_cx)
        wav_n = reconstruct_wav_from_cplx(cplx_n, length=wav_in.shape[1])
        return {"wav_n": wav_n, "cplx_n": cplx_n, "log_mag_n": log_mag_n}


class TwoStageBGVoiceNet(nn.Module):
    """Two-stage Speech-Subtractor -> Dual-Path BiGRU Residual Cleaner.

    Stage 1 estimates foreground speech `s_hat` via complex ratio mask on denoised `X`,
    then forms the exact complex residual `R = X - S_hat` (preserving full phase).
    Stage 2 observes `(X, S_hat, R, log|R|-log|X|)` with global Freq+Time BiGRU context
    and extracts background voice/noise `n_hat` via smooth log-polar masking on `R`.
    """

    def __init__(
        self,
        base_ch: int = 16,
        dropout: float = 0.05,
        n_dp_blocks_s1: int = 1,
        n_dp_blocks_s2: int = 2,
        add_scale: float = 0.05,
        max_log_gain: float = 4.5,
    ):
        super().__init__()
        self.stage1 = DualPathGRUUNet(
            in_ch=5, base_ch=base_ch, dropout=dropout,
            mask_mode="crm", add_scale=0.0, n_dp_blocks=n_dp_blocks_s1,
        )
        # Stage 2 inputs:
        #   feats(R) [5] + feats(X) [5] + log|S_hat| [1] + (log|R| - log|X|) [1] = 12 ch
        self.stage2 = DualPathGRUUNet(
            in_ch=12, base_ch=base_ch, dropout=dropout,
            mask_mode="log_polar", add_scale=add_scale,
            min_log_gain=-6.0, max_log_gain=max_log_gain,
            n_dp_blocks=n_dp_blocks_s2,
        )

    def forward(self, wav_in: torch.Tensor) -> dict[str, torch.Tensor]:
        win = torch.hann_window(512, device=wav_in.device, dtype=wav_in.dtype)
        spec_x = torch.stft(wav_in, 512, 128, 512, window=win, center=True, pad_mode="reflect", return_complex=True)
        sx = spec_x[:, :256, :]
        cx_x = torch.stack([sx.real, sx.imag], dim=1)
        fx = _spec_to_feats(sx)

        # Stage 1: predict foreground speech S_hat -> residual R = X - S_hat
        _, cx_s = self.stage1(fx, cx_x)
        spec_s = torch.complex(cx_s[:, 0], cx_s[:, 1])
        cx_r = cx_x - cx_s
        spec_r = sx - spec_s

        fr = _spec_to_feats(spec_r)
        log_mag_s = ((torch.log(spec_s.abs() + 1e-4) + 5.0) / 3.0).unsqueeze(1)
        log_diff = (fr[:, 0:1] - fx[:, 0:1]).clamp(-4.0, 4.0)
        f2 = torch.cat([fr, fx, log_mag_s, log_diff], dim=1)  # (B, 12, 256, T)

        # Stage 2: clean residual R into background noise/voice N_hat
        log_mag_n, cx_n = self.stage2(f2, cx_r)
        wav_s = reconstruct_wav_from_cplx(cx_s, length=wav_in.shape[1])
        wav_r = reconstruct_wav_from_cplx(cx_r, length=wav_in.shape[1])
        wav_n = reconstruct_wav_from_cplx(cx_n, length=wav_in.shape[1])
        return {
            "wav_n": wav_n,
            "wav_s": wav_s,
            "wav_r": wav_r,
            "cplx_n": cx_n,
            "log_mag_n": log_mag_n,
        }


class BGVoicePITSeparator(nn.Module):
    """Dual-Path Freq/Time BiGRU 2-stem separator trained with uPIT on dry 2-talker mixes
    and ordered foreground/background supervision on reverberant / PA / babble / clean clips.

    Outputs two phase-preserving complex-masked streams `(v1, v2)` from denoised input `X`,
    where `v1` tracks foreground speech `s_fg` and `v2` tracks background voice/noise `n_bg`
    (with permutation invariance ONLY for acoustically symmetric `single_bg_speaker`).
    """

    def __init__(
        self,
        base_ch: int = 16,
        dropout: float = 0.05,
        n_dp_blocks: int = 3,
        add_scale_v2: float = 0.05,
    ):
        super().__init__()
        b = base_ch
        self.add_scale_v2 = float(add_scale_v2)
        self.e1 = FastBNBlock(5, b, stride=2)
        self.e2 = FastBNBlock(b, b * 2, stride=2)
        self.e3 = FastBNBlock(b * 2, b * 3, stride=2)
        self.e4 = FastBNBlock(b * 3, b * 4, stride=(2, 1), dropout=dropout)

        self.bot = nn.Sequential(
            *[DualPathTFBlock(b * 4, hidden=b * 4, dropout=dropout) for _ in range(n_dp_blocks)]
        )

        self.d3 = FastBNBlock(b * 7, b * 3)
        self.d2 = FastBNBlock(b * 5, b * 2)
        self.d1 = FastBNBlock(b * 3, b)
        self.full_skip = nn.Conv2d(5, b, 1, bias=False)
        self.fuse = FastBNBlock(b * 2, b)

        # Two symmetric complex-ratio masks (v1 -> fg, v2 -> bg) + small residual for suppressed PA
        self.head_m1 = nn.Conv2d(b, 2, 1)
        self.head_m2 = nn.Conv2d(b, 2, 1)
        self.head_add2 = nn.Conv2d(b, 2, 1)
        self.head_mag2 = nn.Conv2d(b, 1, 1)

        # Symmetric-ish init around 0.7 / 0.3 so gradients flow immediately to BOTH masks!
        nn.init.normal_(self.head_m1.weight, std=0.03)
        nn.init.normal_(self.head_m2.weight, std=0.03)
        nn.init.zeros_(self.head_add2.weight)
        nn.init.zeros_(self.head_add2.bias)
        with torch.no_grad():
            self.head_m1.bias.copy_(torch.tensor([0.75, 0.0]))
            self.head_m2.bias.copy_(torch.tensor([0.35, 0.0]))

    def _apply_crm(self, cx: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        mr = 2.0 * torch.tanh(m[:, 0] / 2.0)
        mi = 2.0 * torch.tanh(m[:, 1] / 2.0)
        xr, xi = cx[:, 0], cx[:, 1]
        return torch.stack([mr * xr - mi * xi, mr * xi + mi * xr], dim=1)

    def forward(self, wav_in: torch.Tensor) -> dict[str, torch.Tensor]:
        win = torch.hann_window(512, device=wav_in.device, dtype=wav_in.dtype)
        spec_x = torch.stft(wav_in, 512, 128, 512, window=win, center=True, pad_mode="reflect", return_complex=True)
        sx = spec_x[:, :256, :]
        cx_x = torch.stack([sx.real, sx.imag], dim=1)
        x = _spec_to_feats(sx)

        _, _, f_in, t_in = x.shape
        pad_t = (8 - (t_in % 8)) % 8
        xp = F.pad(x, (0, pad_t, 0, 0), mode="replicate") if pad_t > 0 else x

        e1 = self.e1(xp)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        bt = self.bot(self.e4(e3))

        d3 = self.d3(torch.cat([F.interpolate(bt, size=e3.shape[-2:], mode="nearest"), e3], dim=1))
        d2 = self.d2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="nearest"), e2], dim=1))
        d1 = self.d1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="nearest"), e1], dim=1))
        up = F.interpolate(d1, size=xp.shape[-2:], mode="nearest")
        h = self.fuse(torch.cat([up, self.full_skip(xp)], dim=1))[:, :, :f_in, :t_in]

        cx_1 = self._apply_crm(cx_x, self.head_m1(h))
        cx_2 = self._apply_crm(cx_x, self.head_m2(h)) + self.add_scale_v2 * torch.tanh(self.head_add2(h))
        log_mag_2 = self.head_mag2(h).squeeze(1) - 4.5

        w1 = reconstruct_wav_from_cplx(cx_1, length=wav_in.shape[1])
        w2 = reconstruct_wav_from_cplx(cx_2, length=wav_in.shape[1])
        return {
            "wav_1": w1,
            "wav_2": w2,
            "cplx_1": cx_1,
            "cplx_2": cx_2,
            "log_mag_2": log_mag_2,
        }
