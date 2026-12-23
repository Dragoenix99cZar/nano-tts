"""nano-edge-tts-standalone: text to speech in 3.27M parameters, with no Kokoro-82M network. Inference only.

Text to phonemes is Kokoro-82M's front end, packaged as data and plain Python (nano_frontend.py and frontend/: no kokoro,
misaki, spaCy or espeak-ng to install); Kokoro's phoneme vocabulary and voice files are used as they are. A small text side (1.52M) turns phonemes, tags and the voice into per-phoneme features, durations, pitch
and energy; a mapper (0.96M, 80 frames/s) and a renderer (0.79M, 160 frames/s) set per-frequency gains on a pulse train and
on white noise, and two inverse STFTs make the audio. No network runs at audio rate.

    from nano_tts import load
    tts = load()
    audio = tts('Hello from a very small model.', voice='af_heart')   # float32 numpy array, 24 kHz

    python nano_tts.py "Hello from a very small model." --voice af_heart --out hello.wav
"""
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 24000
HERE = os.path.dirname(os.path.abspath(__file__))
KOKORO = 'hexgrad/Kokoro-82M'
REPO = 'drmhse/nano-edge-tts-standalone'
FRONTEND_FILES = ('tokenizer.json', 'tagger.json', 'tagger.safetensors', 'lexicon-us.tsv.gz', 'lexicon-gb.tsv.gz',
                  'g2p.safetensors', 'espeak-us.tsv.gz', 'espeak-gb.tsv.gz')


def frontend_module(folder):
    """nano_frontend (Frontend, model_input) and its data folder: beside the model files, else from the model repository
    (when only nano_tts.py, config.json and the weights were downloaded)."""
    import importlib.util
    for d in dict.fromkeys((folder, HERE)):
        code, data = os.path.join(d, 'nano_frontend.py'), os.path.join(d, 'frontend')
        if os.path.exists(code) and all(os.path.exists(os.path.join(data, f)) for f in FRONTEND_FILES):
            break
    else:
        from huggingface_hub import hf_hub_download
        code = hf_hub_download(REPO, 'nano_frontend.py')
        data = os.path.dirname([hf_hub_download(REPO, f'frontend/{f}') for f in FRONTEND_FILES][0])
    spec = importlib.util.spec_from_file_location('nano_frontend', code)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, data


# ---------------------------------------------------------------- signal parts

class STFT(nn.Module):
    """STFT and inverse as matrix products (Hann window, centred, reflect padding)."""
    def __init__(self, n_fft, hop):
        super().__init__()
        self.n_fft, self.hop, self.bins = n_fft, hop, n_fft // 2 + 1
        w = torch.hann_window(n_fft, periodic=True)
        k = torch.arange(self.bins)[:, None] * torch.arange(n_fft)[None] * 2 * math.pi / n_fft
        self.register_buffer('fwd', torch.cat([torch.cos(k), -torch.sin(k)]) * w, persistent=False)
        scale = torch.full((self.bins, 1), 2.0)
        scale[0] = scale[-1] = 1.0
        self.register_buffer('inv', (torch.cat([torch.cos(k) * scale, -torch.sin(k) * scale]) / n_fft * w).T.contiguous(), persistent=False)
        self.register_buffer('win_sq', (w ** 2)[None, :, None].clone(), persistent=False)

    def forward(self, x):
        x = F.pad(x[:, None], (self.n_fft // 2, self.n_fft // 2), mode='reflect')[:, 0]
        y = self.fwd @ x.unfold(-1, self.n_fft, self.hop).transpose(1, 2)
        return y[:, :self.bins], y[:, self.bins:]

    def inverse(self, re, im, length):
        frames = self.inv @ torch.cat([re, im], 1)
        T = re.shape[-1]
        size = (1, (T - 1) * self.hop + self.n_fft)
        fold = lambda f: F.fold(f, size, (1, self.n_fft), stride=(1, self.hop)).flatten(1)
        y = fold(frames) / fold(self.win_sq.expand(1, -1, T)).clamp_min(1e-8)
        return y[:, self.n_fft // 2:self.n_fft // 2 + length]


def _dirichlet(theta, K):
    """Sum of cos(k theta) for k = 1..K in closed form: a band-limited pulse per cycle at a cost independent of K."""
    half = torch.sin(theta / 2)
    near = half.abs() < 1e-3
    d = torch.sin((K + 0.5) * theta) / (2 * torch.where(near, torch.ones_like(half), half)) - 0.5
    return torch.where(near, K, d)


def upsample(f0, hop):
    """[B, T] frame values -> [B, T * hop] samples, linear between frame centres."""
    return F.interpolate(f0[:, None], scale_factor=hop, mode='linear', align_corners=False)[:, 0]


def _hz(f):
    """Frequency in Hz -> cycles per sample in float64 (float32 drifts over a long sentence). Apple GPUs have no float64:
    there the phases are summed on the CPU (shared memory, little to copy). On CUDA they stay on the GPU, whose parallel
    sum may differ from the CPU's in the last bit (the pulse peaks magnify that to ~1e-2 at most; log-mel ~1e-3)."""
    return (f.cpu() if f.device.type == 'mps' else f).double() / SR


def _theta(phase, device):
    return (2 * math.pi * (phase - torch.floor(phase))).float().to(device)


def pulse_train(f0, hop=300):
    """f0 [B, T] at 80 frames/s -> [B, T * hop]: every harmonic of f0 below Nyquist, zero where unvoiced."""
    f = upsample(f0, hop)
    voiced = f > 10.0
    f = torch.where(voiced, f, torch.full_like(f, 100.0))
    return _dirichlet(_theta(torch.cumsum(_hz(f), 1), f.device), torch.floor(SR / 2 / f).clamp(1, 240)) * voiced * 0.1


def creak_jitter(B, L, bw=25.0):
    """creak_train's slow random curve: seeded white noise low-passed to bw Hz, [B, L]."""
    X = torch.fft.rfft(torch.randn(B, L, generator=torch.Generator().manual_seed(1)))
    X[:, int(bw * L / SR) + 1:] = 0
    return torch.fft.irfft(X, L)


def creak_train(f0, rate, hi, hop=300, jitter=300.0, x=None):
    """Slow irregular pulses (about `rate` Hz, fixed seeded jitter, harmonics up to `hi` Hz) where the pitch track is
    unvoiced, for creaky voice. x: the jitter curve (default creak_jitter's)."""
    f = upsample(f0, hop)
    un = f <= 10.0
    B, L = f.shape
    x = creak_jitter(B, L) if x is None else x
    cents = (x * jitter / (x.pow(2).mean(1, keepdim=True).sqrt() + 1e-9)).to(f.device)
    fc = rate * torch.exp2(cents / 1200)
    return _dirichlet(_theta(torch.cumsum(_hz(fc * un), 1), f.device), torch.floor(hi / fc).clamp(1, 240)) * un * 0.1


def _pool(x, k, dim):
    """Moving average over k neighbours along dim (edges average what exists)."""
    x = x.movedim(dim, -1)
    y = F.avg_pool1d(x.reshape(-1, 1, x.shape[-1]), k, 1, k // 2, count_include_pad=False).reshape(x.shape)
    return y.movedim(-1, dim)


# ---------------------------------------------------------------- decoder: mapper + renderer

class AdaLN(nn.Module):
    """Layer norm whose gain and bias come from the voice vector."""
    def __init__(self, dim, style_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.fc = nn.Linear(style_dim, 2 * dim)

    def forward(self, x, s):
        g, b = self.fc(s)[:, None].chunk(2, -1)
        return self.norm(x) * (1 + g) + b


class AdaIN(AdaLN):
    """The same with statistics over the whole utterance (m: [B, T, 1] real frames, for padded batches)."""
    def forward(self, x, s, m=None):
        g, b = self.fc(s)[:, None].chunk(2, -1)
        if m is None:
            x = (x - x.mean(1, keepdim=True)) * torch.rsqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)
        else:
            n = m.sum(1, keepdim=True).clamp_min(1)
            mu = (x * m).sum(1, keepdim=True) / n
            x = (x - mu) * torch.rsqrt(((x - mu) ** 2 * m).sum(1, keepdim=True) / n + 1e-5)
        return x * (1 + g) + b


class Block(nn.Module):
    """ConvNeXt block: depthwise convolution, voice-conditioned norm, inverted bottleneck."""
    def __init__(self, dim, style_dim, kernel=7, mult=3, instance=False):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = (AdaIN if instance else AdaLN)(dim, style_dim)
        self.up, self.down = nn.Linear(dim, mult * dim), nn.Linear(mult * dim, dim)
        self.scale = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, x, s, m=None):
        """m: [B, 1, T] real frames of a padded batch (zeroed before the convolution, as an utterance's edges are)."""
        if m is None:
            h = self.down(F.gelu(self.up(self.norm(self.dw(x).transpose(1, 2), s))))
        else:
            h = self.dw(x * m).transpose(1, 2)
            h = self.down(F.gelu(self.up(self.norm(h, s, m.transpose(1, 2)) if isinstance(self.norm, AdaIN) else self.norm(h, s))))
        return x + (self.scale * h).transpose(1, 2)


def _prosody(F0, N):
    return torch.stack([torch.log1p(F0.clamp_min(0)) / 6, (F0 > 10).float(), N / 4], 1)


class Mapper(nn.Module):
    """Per-phoneme features laid on frames, F0 and energy -> a 512-channel description of the sound at 80 frames/s."""
    def __init__(self, dim, depth, kernel, feat_dim, out_dim, style_dim):
        super().__init__()
        self.inp = nn.Conv1d(feat_dim + 3, dim, 1)
        self.blocks = nn.ModuleList([Block(dim, style_dim, kernel, instance=True) for _ in range(depth)])
        self.norm = AdaLN(dim, style_dim)
        self.head = nn.Linear(dim, out_dim)
        self.register_buffer('mean', torch.zeros(out_dim))
        self.register_buffer('std', torch.ones(out_dim))

    def forward(self, asr, F0, N, s, m=None):
        x = self.inp(torch.cat([F.interpolate(asr, size=F0.shape[-1], mode='nearest'), _prosody(F0, N)], 1))
        for b in self.blocks:
            x = b(x, s, m)
        return (self.head(self.norm(x.transpose(1, 2), s)) * self.std + self.mean).transpose(1, 2)


class Renderer(nn.Module):
    """Per frame (160/s): a gain and a phase rotation for each of 301 bins of the pulse train's STFT (25 ms window), and a gain
    for each of 61 bins of the noise's STFT (5 ms window) at five sub-steps. Two inverse STFTs, summed.
    harm_fsmooth: the log harmonic gain averaged over that many bins above 2 kHz (no single-bin tones).
    noise_sharpen (alpha, from Hz, bins, frames): post-filter; above `from` Hz the noise's log gain is pushed away from its
    local mean over `bins` bins by alpha, the push averaged over `frames` noise frames (deeper high-band formants)."""
    def __init__(self, n_fft, hop, dim, depth, feat_dim, style_dim, noise_nfft, creak, creak_hi, harm_fsmooth,
                 noise_sharpen=None, f0_bend=False):
        super().__init__()
        self.creak, self.creak_hi, self.harm_fsmooth, self.sharpen = creak, creak_hi, harm_fsmooth, noise_sharpen
        self.stft, self.nstft = STFT(n_fft, hop), STFT(noise_nfft, noise_nfft // 4)
        self.sub = hop // (noise_nfft // 4)
        self.inp = nn.Conv1d(feat_dim + self.stft.bins + 3, dim, 1)
        self.blocks = nn.ModuleList([Block(dim, style_dim) for _ in range(depth)])
        self.norm = AdaLN(dim, style_dim)
        self.head = nn.Linear(dim, 2 * self.stft.bins + self.sub * self.nstft.bins)
        self.f0_bend = nn.Conv1d(feat_dim, 1, 1) if f0_bend else None
        w = torch.hann_window(n_fft)
        self.h_scale, self.n_scale = float(0.05 * w.sum()), float(0.1 * w.pow(2).sum().sqrt())

    def _bend(self, feat, F0):
        if self.f0_bend is None:
            return F0
        sm = _pool(self.f0_bend(feat), 5, 2)[:, 0]
        return torch.where(F0 > 10.0, F0 * torch.exp(0.05 * torch.tanh(sm)), F0)

    def forward(self, feat, F0, N, s, lengths=None, seeds=None, noise=None, jitter=None):
        """lengths [B] (80 frames/s) and seeds [B]: a padded batch, each sentence with its own noise draw; else one.
        noise, jitter [1, F0 frames * 300]: given instead of drawn (an exported graph has no random draws)."""
        F0 = self._bend(feat, F0)
        L = F0.shape[-1] * 300
        pulse = pulse_train(F0)
        if noise is not None:
            pass
        elif lengths is None:
            noise = torch.randn(F0.shape[0], L).to(F0.device)  # drawn on the CPU: the same audio on every device
        else:
            noise = torch.zeros(F0.shape[0], L, device=F0.device)
            for i, (n, sd) in enumerate(zip(lengths, seeds)):
                noise[i, :n * 300] = torch.randn(n * 300, generator=torch.Generator().manual_seed(sd)).to(F0.device)
        creak = None
        if self.creak:
            if lengths is None:
                creak = creak_train(F0, self.creak, self.creak_hi, x=jitter)
            else:
                creak = torch.zeros_like(noise)
                for i, n in enumerate(lengths):
                    creak[i, :n * 300] = creak_train(F0[i:i + 1, :n], self.creak, self.creak_hi)[0]
        return self.render(feat, F0, N, s, pulse, noise, creak, lengths)

    @staticmethod
    def cond(feat, F0, N, T):
        """Features and prosody (80/s) stretched onto the T = 2 x frames + 1 STFT frames: positions depend on the
        sentence's length, so a piece takes its slice of the whole sentence's."""
        return torch.cat([F.interpolate(feat, size=T, mode='nearest'), F.interpolate(_prosody(F0, N), size=T, mode='linear')], 1)

    @torch.no_grad()
    def stream(self, feat, F0, N, s, first=16, block=96, margin=10):
        """forward() in pieces, for audio before the whole sentence is rendered: yields [1, samples] blocks (first `first`
        frames at 80/s, then `block`) whose concatenation is forward()'s output within float rounding (same noise draw:
        seed torch before calling, as for forward). Each block is rendered with `margin` frames of context on each side,
        which covers the renderer's reach (convolutions, STFT windows, smoothing)."""
        F0 = self._bend(feat, F0)
        T = F0.shape[-1]; L = T * 300
        noise = torch.randn(1, L).to(F0.device)  # forward()'s draw
        f = upsample(F0, 300); voiced = f > 10.0
        fv = torch.where(voiced, f, torch.full_like(f, 100.0))
        if self.creak:
            un = f <= 10.0; x = creak_jitter(1, L)
            fc = self.creak * torch.exp2((x * 300.0 / (x.pow(2).mean(1, keepdim=True).sqrt() + 1e-9)).to(f.device) / 1200)
        # the phases over the whole sentence at once, as forward() (summed in pieces they differ in the last bit)
        ph = [torch.cumsum(_hz(fv), 1), torch.cumsum(_hz(fc * un), 1) if self.creak else None]
        cond = self.cond(feat, F0, N, 2 * T + 1)
        a = 0
        while a < T:
            b = min(T, a + (first if a == 0 else block)); sa, sb = max(0, a - margin), min(T, b + margin)
            seg = slice(sa * 300, sb * 300)
            pulse = _dirichlet(_theta(ph[0][:, seg], f.device), torch.floor(SR / 2 / fv[:, seg]).clamp(1, 240)) * voiced[:, seg] * 0.1
            creak = (_dirichlet(_theta(ph[1][:, seg], f.device), torch.floor(self.creak_hi / fc[:, seg]).clamp(1, 240)) * un[:, seg] * 0.1
                     if self.creak else None)
            y = self.render(feat[..., sa:sb], F0[:, sa:sb], N[:, sa:sb], s, pulse, noise[:, seg], creak,
                            cond=cond[..., 2 * sa:2 * sb + 1])
            yield y[:, (a - sa) * 300:(b - sa) * 300]
            a = b

    def render(self, feat, F0, N, s, pulse, noise, creak, lengths=None, cond=None):
        """The network and the two inverse STFTs, from the excitation (pulse train, noise, creak or None). cond: the
        features and prosody already on this piece's STFT frames (stream(): taken from the whole sentence's)."""
        L, b = F0.shape[-1] * 300, self.stft.bins
        Hr, Hi = self.stft(pulse)
        Nr, Ni = self.nstft(noise * 0.1)
        T = Hr.shape[-1]
        logmag = 0.5 * torch.log(Hr ** 2 + Hi ** 2 + 1e-4) - math.log(self.h_scale)
        if creak is not None:
            Cr, Ci = self.stft(creak)
            Hr, Hi = Hr + Cr, Hi + Ci
        if cond is None:
            cond = self.cond(feat, F0, N, T)
        x = torch.cat([cond, logmag / 4], 1)
        x = self.inp(x)
        m = None if lengths is None else (torch.arange(T, device=x.device)[None] <= (lengths[:, None] * 2))[:, None].float()
        for blk in self.blocks:
            x = blk(x, s, m)
        h = self.head(self.norm(x.transpose(1, 2), s)).transpose(1, 2)
        lg = h[:, :b]
        if self.harm_fsmooth > 1:
            i0 = int(2000 * self.stft.n_fft / SR)
            lg = torch.cat([lg[:, :i0], _pool(lg[:, i0:], self.harm_fsmooth, 1)], 1)
        gh = torch.exp(lg.clamp(max=8) - 3) / self.h_scale
        gn = torch.exp(h[:, 2 * b:].clamp(max=8) - 3) / self.n_scale
        c, sn = torch.cos(h[:, b:2 * b]), torch.sin(h[:, b:2 * b])
        Hr, Hi = Hr * c - Hi * sn, Hr * sn + Hi * c
        g = gn.view(-1, self.sub, self.nstft.bins, T).permute(0, 2, 3, 1).reshape(-1, self.nstft.bins, T * self.sub)
        g = g[..., self.sub // 2:self.sub // 2 + Nr.shape[-1]]
        if self.sharpen:
            alpha, lo, width, frames = self.sharpen
            lg = torch.log(g + 1e-12)
            d = lg - _pool(lg, int(width), 1)
            if frames > 1:
                d = _pool(d, int(frames), 2)
            on = (torch.arange(self.nstft.bins, device=g.device) * SR / self.nstft.n_fft >= lo).float()[None, :, None]
            g = torch.exp(lg + on * (alpha - 1) * d)
        return self.stft.inverse(gh * Hr, gh * Hi, L) + self.nstft.inverse(g * Nr, g * Ni, L)


# ---------------------------------------------------------------- text side

class Norm(nn.Module):
    """LayerNorm modulated by one style projection shared by every norm in the model (own scale per site)."""
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.a, self.b = nn.Parameter(torch.ones(dim)), nn.Parameter(torch.zeros(dim))

    def forward(self, x, st):
        g, b = st
        return self.norm(x) * (1 + self.a * g) + self.b + b


class Conv(nn.Module):
    def __init__(self, dim, kernel=5, mult=2):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = Norm(dim)
        self.up, self.down = nn.Linear(dim, mult * dim), nn.Linear(mult * dim, dim)
        self.scale = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, x, st):
        h = self.dw(x.transpose(1, 2)).transpose(1, 2)
        return x + self.scale * self.down(F.gelu(self.up(self.norm(h, st))))


class Attention(nn.Module):
    """One attention block, run several times; a learned embedding tells it which repeat this is."""
    def __init__(self, dim, heads=4, mult=2):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = Norm(dim), Norm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, mult * dim), nn.GELU(), nn.Linear(mult * dim, dim))
        self.step = nn.Embedding(16, dim)

    def forward(self, x, st, i, keep=None):
        """keep: [B, n] positions that exist (padded batches); others are never attended to."""
        x = x + self.step.weight[i]
        q, k, v = self.qkv(self.n1(x, st)).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        mask = None if keep is None else keep[:, None, None, :]
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).flatten(2))
        return x + self.ff(self.n2(x, st))


SPACE, PUNCT = 16, (1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15)


class TextSide(nn.Module):
    """Phonemes + their words' part-of-speech tags + voice -> per-phoneme features and durations, then F0 and energy at 80
    frames/s. One attention block runs 4x over words (where accents are decided), then 2x over phonemes. Pitch and energy
    are drawn per phoneme as lines (start and end values) and a small frame network adds what lines cannot."""
    def __init__(self, n_token, n_tag, dim, convs, word_reps, phone_reps, frame_dim, frame_depth, style_dim, feat_dim):
        super().__init__()
        self.word_reps, self.phone_reps = word_reps, phone_reps
        self.emb, self.tag = nn.Embedding(n_token, dim), nn.Embedding(n_tag, dim)
        self.style = nn.Linear(style_dim, 2 * dim)
        self.convs = nn.ModuleList([Conv(dim) for _ in range(convs)])
        self.attn = Attention(dim)
        self.word_in, self.word_out = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.feat, self.dur = nn.Linear(dim, feat_dim), nn.Linear(dim, 1)
        self.lines = nn.Linear(dim, 4)
        self.fstyle = nn.Linear(style_dim, 2 * frame_dim)
        self.fin = nn.Linear(dim + 3, frame_dim)
        self.frames = nn.ModuleList([Conv(frame_dim, kernel=9) for _ in range(frame_depth)])
        self.fout = nn.Linear(frame_dim, 2)

    def forward(self, ids, tags, s, speed=1.0):
        """ids, tags [1, n]; s [1, 128] (the voice's prosody half) -> features [1, 512, T] at 40 frames/s, F0, N [1, 2T]."""
        x, feat, dur = self.encode(ids, tags, s, speed)
        return self.prosody(x, feat, dur, s)

    def encode(self, ids, tags, s, speed=1.0):
        """Per phoneme: hidden state [1, n, d], features [1, 512, n], durations [1, n] (frames at 40/s)."""
        st = self.style(s)[:, None].chunk(2, -1)
        x = self.emb(ids) + self.tag(tags)
        for c in self.convs:
            x = c(x, st)
        bnd = (ids == SPACE) | (ids[..., None] == torch.tensor(PUNCT, device=ids.device)).any(-1)  # each boundary is its own word
        wid = torch.cumsum(bnd.long(), 1) + torch.cumsum(bnd.roll(1, 1).long() * (torch.arange(ids.shape[1], device=ids.device) > 0), 1)
        B, n, d = x.shape
        idx = wid[..., None].expand(-1, -1, d)
        cnt = x.new_zeros(B, 2 * n).scatter_add_(1, wid, torch.ones_like(x[..., 0]))
        w = x.new_zeros(B, 2 * n, d).scatter_add_(1, idx, self.word_in(x)) / cnt.clamp_min(1)[..., None]
        keep = (cnt[0] > 0).nonzero()[:, 0]
        w = w.index_select(1, keep)  # words only (no empty slots), so attention needs no mask
        for i in range(self.word_reps):
            w = self.attn(w, st, i)
        full = x.new_zeros(B, 2 * n, d).index_copy(1, keep, w)
        x = x + self.word_out(torch.gather(full, 1, idx))
        for i in range(self.phone_reps):
            x = self.attn(x, st, self.word_reps + i)
        feat = self.feat(x).transpose(1, 2)
        dur = torch.round(self.dur(x).squeeze(-1).exp() / speed).clamp(min=1).long()
        return x, feat, dur

    def forward_batch(self, ids, tags, s, keep, speed, buckets=None):
        """The same over a padded batch: ids, tags, keep [B, n] (keep marks real phonemes), speed [B] -> features, F0, N and
        each row's length at 80 frames/s. Padding is zeroed before every convolution and never attended to, so each row
        matches its sentence alone."""
        st = self.style(s)[:, None].chunk(2, -1)
        k = keep[..., None].float()
        x = (self.emb(ids) + self.tag(tags)) * k
        for c in self.convs:
            x = c(x * k, st)
        x = x * k
        bnd = ((ids == SPACE) | (ids[..., None] == torch.tensor(PUNCT, device=ids.device)).any(-1)) & keep
        wid = torch.cumsum(bnd.long(), 1) + torch.cumsum(bnd.roll(1, 1).long() * (torch.arange(ids.shape[1], device=ids.device) > 0), 1)
        B, n, d = x.shape
        idx = wid[..., None].expand(-1, -1, d)
        cnt = x.new_zeros(B, 2 * n).scatter_add_(1, wid, k[..., 0])
        w = x.new_zeros(B, 2 * n, d).scatter_add_(1, idx, self.word_in(x) * k) / cnt.clamp_min(1)[..., None]
        for i in range(self.word_reps):  # empty word slots are masked (attention has no positions: same as removed)
            w = self.attn(w, st, i, cnt > 0)
        x = x + self.word_out(torch.gather(w, 1, idx))
        for i in range(self.phone_reps):
            x = self.attn(x, st, self.word_reps + i, keep)
        feat = self.feat(x).transpose(1, 2)
        dur = torch.round(self.dur(x).squeeze(-1).exp() / speed[:, None]).clamp(min=1).long() * keep
        T = int(dur.sum(1).max())
        if buckets:  # frames rounded up to a fixed length, so a run sees a handful of shapes
            T = next((b for b in buckets if b >= T), -(-T // buckets[-1]) * buckets[-1])
        return (*self.prosody(x, feat, dur, s, keep, T), 2 * dur.sum(1))

    def prosody(self, h, feat, dur, s, keep=None, T=None):
        T = int(dur.sum(1).max()) if T is None else T
        ends = dur.cumsum(1)
        t = torch.arange(T, device=h.device)
        aln = ((t[None, :, None] < ends[:, None]) & (t[None, :, None] >= (ends - dur)[:, None])).float()  # [1, T, n]
        ph = (ends[:, None, :] <= t[None, :, None]).sum(-1).repeat_interleave(2, 1)  # searchsorted(right=True), as comparisons (exportable)
        on = (ph < ends.shape[1]).float()[..., None]
        ph = ph.clamp(max=ends.shape[1] - 1)
        take = lambda v: torch.gather(v, 1, ph[..., None].expand(-1, -1, v.shape[-1])) * on
        t2 = torch.arange(2 * T, device=h.device, dtype=torch.float)
        start, length = take(2 * (ends - dur).float()[..., None]), take(2 * dur.float()[..., None])
        frac = ((t2[None, :, None] + 0.5 - start) / length.clamp_min(1)).clamp(0, 1)
        p = take(self.lines(h))
        f0 = p[..., 0:1] + (p[..., 1:2] - p[..., 0:1]) * frac
        N = p[..., 2:3] + (p[..., 3:4] - p[..., 2:3]) * frac
        st = self.fstyle(s)[:, None].chunk(2, -1)
        x = self.fin(torch.cat([take(h), f0, N, frac], -1))
        for c in self.frames:
            x = c(x if keep is None else x * on, st)
        r = self.fout(x)
        f0, N = (f0[..., 0] + r[..., 0]) * 100, N[..., 0] + r[..., 1]
        if keep is not None:
            f0, N = f0 * on[..., 0], N * on[..., 0]
        return feat @ aln.transpose(1, 2), f0, N


# ---------------------------------------------------------------- the whole model

class NanoTTS(nn.Module):
    def __init__(self, cfg=None, frontend='packaged', folder=HERE):
        super().__init__()
        if cfg is None:  # reached from a subclass's own constructor (the transformers wrapper), which builds the rest
            return
        self.cfg, self.frontend, self.folder = cfg, frontend, folder
        self.text, self.mapper, self.renderer = TextSide(**cfg['text']), Mapper(**cfg['mapper']), Renderer(**cfg['renderer'])
        self.vocab, self.tagset, self._g2p, self._voices = cfg['vocab'], cfg['tags'], {}, {}

    @torch.no_grad()
    def synth(self, ids, tags, style, speed=1.0, seed=0):
        """Phoneme ids and tags (with the 0 boundaries at both ends), a [1, 256] voice row -> waveform [samples]."""
        dev = next(self.parameters()).device
        ids, tags, style = torch.tensor([ids], device=dev), torch.tensor([tags], device=dev), style.to(dev)
        s_dec, s_pro = style[:, :128], style[:, 128:]
        feat, f0, N = self.text(ids, tags, s_pro, speed)
        torch.manual_seed(seed)  # the noise draw
        return self.renderer(self.mapper(feat, f0, N, s_dec), f0, N, s_dec)[0]

    @torch.no_grad()
    def batch(self, texts, voices='af_heart', speeds=1.0, seeds=0, max_batch=32, fixed_shapes=None):
        """Many texts at once -> [float32 numpy waveform] in order, each equal to __call__ on that text within float
        rounding. voices, speeds, seeds: one value or one per text. Chunks are grouped by length, at most max_batch each.
        fixed_shapes (default: on any GPU): phonemes padded to a multiple of 32 and frames to 2, 4, 8 or 16 s (then
        multiples of 16 s), so a GPU compiles and caches a handful of shapes instead of one per sentence."""
        n = len(texts)
        voices, speeds, seeds = ([v] * n if not isinstance(v, (list, tuple)) else list(v) for v in (voices, speeds, seeds))
        items = [(t, ids, tags, row, speeds[t], seeds[t]) for t in range(n)
                 for ids, tags, row in self.processor(texts[t], voices[t])]
        return self.synth_batch(items, n, max_batch, fixed_shapes)

    @torch.no_grad()
    def synth_batch(self, items, n, max_batch=32, fixed_shapes=None):
        """batch() from the model's input: items [(text index, ids, tags, voice row, speed, seed)] for n texts."""
        order = sorted(range(len(items)), key=lambda i: len(items[i][1]))
        out = [None] * len(items)
        dev = next(self.parameters()).device
        fixed = dev.type != 'cpu' if fixed_shapes is None else fixed_shapes
        for g in range(0, len(order), max_batch):
            grp = [items[i] for i in order[g:g + max_batch]]
            m = max(len(it[1]) for it in grp)
            m = -(-m // 32) * 32 if fixed else m
            ids = torch.zeros(len(grp), m, dtype=torch.long); tags = torch.zeros_like(ids); keep = torch.zeros_like(ids, dtype=torch.bool)
            for j, it in enumerate(grp):
                ids[j, :len(it[1])] = torch.tensor(it[1]); tags[j, :len(it[2])] = torch.tensor(it[2]); keep[j, :len(it[1])] = True
            style = torch.stack([it[3][0] for it in grp]).to(dev)
            s_dec, s_pro = style[:, :128], style[:, 128:]
            feat, f0, N, lengths = self.text.forward_batch(ids.to(dev), tags.to(dev), s_pro, keep.to(dev),
                                                           torch.tensor([it[4] for it in grp], device=dev, dtype=torch.float),
                                                           (80, 160, 320, 640) if fixed else None)
            fm = (torch.arange(f0.shape[-1], device=dev)[None] < lengths[:, None]).float()[:, None]
            y = self.renderer(self.mapper(feat, f0, N, s_dec, fm), f0, N, s_dec, lengths, [it[5] for it in grp])
            for j, it in enumerate(grp):
                out[order[g + j]] = y[j, :int(lengths[j]) * 300].cpu()
        wav = [[] for _ in range(n)]
        for it, y in zip(items, out):
            wav[it[0]].append(y)
        return [torch.cat(w).numpy() if w else torch.zeros(0).numpy() for w in wav]

    def phonemize(self, text, lang):
        """[(ids, tags)] per chunk; the tags are the part-of-speech tags misaki computes anyway. frontend 'packaged' (the
        default): nano_frontend.py and frontend/; 'kokoro': Kokoro's own (pip install kokoro; the same phonemes)."""
        if lang not in self._g2p:
            fe, data = frontend_module(self.folder)
            self._model_input = fe.model_input
            if self.frontend == 'packaged':
                self._g2p[lang] = fe.Frontend(lang, data)
            else:
                try:
                    from kokoro import KPipeline
                except ImportError as e:
                    raise ImportError("frontend='kokoro' needs the kokoro package; frontend='packaged' needs none") from e
                self._g2p[lang] = KPipeline(lang_code=lang, model=False, repo_id=KOKORO)
        return list(self._chunks(text, lang))

    def _chunks(self, text, lang):
        """phonemize() one chunk at a time (the front end is lazy: the first chunk is ready before the rest is read)."""
        if lang not in self._g2p:
            self.phonemize('', lang)
        return (x for c in self._g2p[lang](text) if (x := self._model_input(c, self.vocab, self.tagset)))

    def processor(self, text, voice='af_heart'):
        """[(ids, tags, voice_row)] per chunk: the model's whole input, for a batched or exported pipeline."""
        pack = self.voice(voice)
        return [(ids, tags, pack[min(len(ids) - 3, len(pack) - 1)]) for ids, tags in self.phonemize(text, voice[0])]

    def voice(self, name):
        if name not in self._voices:
            from huggingface_hub import hf_hub_download
            self._voices[name] = torch.load(hf_hub_download(KOKORO, f'voices/{name}.pt'), weights_only=True)
        return self._voices[name]

    @torch.no_grad()
    def stream(self, text, voice='af_heart', speed=1.0, seed=0, first=16, block=96):
        """Text -> float32 numpy blocks as soon as each is rendered: the first after `first` frames (80/s, default 0.2 s),
        then `block` (1.2 s). Their concatenation equals __call__'s output within float rounding."""
        pack = self.voice(voice); dev = next(self.parameters()).device
        for ids, tags in self._chunks(text, voice[0]):
            style = pack[min(len(ids) - 3, len(pack) - 1)].to(dev); s_dec, s_pro = style[:, :128], style[:, 128:]
            feat, f0, N = self.text(torch.tensor([ids], device=dev), torch.tensor([tags], device=dev), s_pro, speed)
            m = self.mapper(feat, f0, N, s_dec)
            torch.manual_seed(seed)  # the noise draw, as synth()
            for y in self.renderer.stream(m, f0, N, s_dec, first, block):
                yield y[0].cpu().numpy()

    def __call__(self, text, voice='af_heart', speed=1.0, seed=0):
        """Text -> float32 numpy waveform at 24 kHz. voice: a Kokoro-82M voice name; its first letter picks the accent
        (a = American, b = British English)."""
        parts = [self.synth(ids, tags, row, speed, seed) for ids, tags, row in self.processor(text, voice)]
        return torch.cat(parts).cpu().numpy() if parts else torch.zeros(0).numpy()


def load(folder=HERE, weights='nano-tts.safetensors', device='cpu', frontend='packaged'):
    from safetensors.torch import load_file
    with open(os.path.join(folder, 'config.json'), 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    sd = load_file(os.path.join(folder, weights))
    if 'renderer.f0_bend.weight' in sd:
        cfg = {**cfg, 'renderer': {**cfg['renderer'], 'f0_bend': True}}
    m = NanoTTS(cfg, frontend, folder)
    m.load_state_dict(sd)
    return m.to(device).eval()


if __name__ == '__main__':
    import argparse
    import time

    try:
        import soundfile as sf
    except ImportError:
        raise SystemExit('writing a wav needs soundfile: pip install soundfile')
    ap = argparse.ArgumentParser()
    ap.add_argument('text')
    ap.add_argument('--voice', default='af_heart')
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--weights', default='nano-tts.safetensors')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--out', default='out.wav')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tts = load(weights=a.weights)
    tts.phonemize('Warm up.', a.voice[0])
    t0 = time.perf_counter(); y = tts(a.text, a.voice, a.speed); t1 = time.perf_counter()
    sf.write(a.out, y, SR)
    print(f'{len(y) / SR:.2f} s of audio in {t1 - t0:.3f} s on {a.threads} CPU thread(s) -> {a.out}')
