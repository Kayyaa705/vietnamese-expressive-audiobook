speaker_encoder = None
SPEAKER_GRADIENT_ENABLED = False

if ENABLE_ECAPA:
    try:
        from speechbrain.inference.classifiers import EncoderClassifier
        options = dict(source=ECAPA_SOURCE, savedir=str(MODELS_DIR / "ecapa"),
                       run_opts={"device": str(DEVICE)})
        if not ALLOW_MODEL_DOWNLOADS and not Path(ECAPA_SOURCE).is_dir():
            print("Cảnh báo: Không tìm thấy thư mục model ECAPA local.")
        else:
            if "local_strategy" in inspect.signature(EncoderClassifier.from_hparams).parameters:
                from speechbrain.utils.fetching import LocalStrategy
                options["local_strategy"] = LocalStrategy.COPY
            speaker_encoder = freeze(EncoderClassifier.from_hparams(**options))
    except Exception as err:
        print(f"Không thể nạp SpeechBrain ECAPA ({err}). Speaker loss và cosine metric sẽ tắt.")
        speaker_encoder = None

def speaker_embeddings(waves):
    if speaker_encoder is None:
        raise RuntimeError("ECAPA chưa được bật/nạp.")
    # Giữ autograd theo waveform khi huấn luyện; chỉ đóng băng tham số ECAPA.
    return F.normalize(speaker_encoder.encode_batch(waves.squeeze(1), normalize=True).flatten(1), dim=-1)

if speaker_encoder is not None:
    try:
        probe = torch.randn(1, 1, TRAIN_SR, device=DEVICE, requires_grad=True) * 0.02
        check = speaker_embeddings(probe)
        grad = torch.autograd.grad(check[0, 0], probe, allow_unused=True)[0]
        if grad is not None and torch.isfinite(grad).all() and grad.abs().sum().item() > 0:
            SPEAKER_GRADIENT_ENABLED = True
            print("PASS: ECAPA hỗ trợ truyền gradient về waveform khi huấn luyện.")
        else:
            SPEAKER_GRADIENT_ENABLED = False
            print("LƯU Ý: ECAPA không truyền gradient về audio trong phiên bản SpeechBrain này. Sẽ tắt speaker_loss khi train adapter; ECAPA vẫn dùng để đánh giá speaker similarity.")
        del probe, check, grad
    except Exception as err:
        SPEAKER_GRADIENT_ENABLED = False
        print(f"LƯU Ý: Không thể tính gradient qua ECAPA ({err}). Tắt speaker loss khi train, giữ ECAPA để đánh giá.")

@lru_cache(maxsize=8)
def stft_window(size):
    return torch.hann_window(size, device=DEVICE)

def magnitude(waves, n_fft=512):
    return torch.stft(waves.squeeze(1), n_fft=n_fft, hop_length=n_fft//4,
        window=stft_window(n_fft), return_complex=True).abs().clamp_min(1e-5)

MEL_MATRIX = torch.tensor(librosa.filters.mel(sr=TRAIN_SR, n_fft=512, n_mels=64), device=DEVICE)
def style_statistics(waves):
    mel = torch.matmul(MEL_MATRIX, magnitude(waves, 512)).clamp_min(1e-5).log()
    return torch.cat([mel.mean(-1), mel.std(-1, unbiased=False)], -1)

def periodicity_signature(waves):
    # Tự tương quan khả vi, chỉ là proxy tính tuần hoàn; không gọi đây là F0 loss.
    frames = waves.squeeze(1).unfold(-1, 512, 256)
    frames = (frames - frames.mean(-1, keepdim=True)) * stft_window(512)
    spectrum = torch.fft.rfft(frames, n=1024)
    ac = torch.fft.irfft(spectrum.abs().square(), n=1024)[..., :321]
    ac = ac / ac[..., :1].clamp_min(1e-5)
    return ac[..., 32:321].mean(-2)

def audio_objective(pred, source, target, reference_speaker=None):
    content = pred.sum() * 0
    for n_fft in [256, 512, 1024]:
        a = magnitude(pred, n_fft); b = magnitude(source, n_fft)
        convergence = (a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1).clamp_min(1e-5)
        content = content + (convergence.mean() + F.l1_loss(a.log(), b.log())) / 3
    style = F.l1_loss(style_statistics(pred), style_statistics(target).detach())
    periodicity = F.l1_loss(periodicity_signature(pred), periodicity_signature(source).detach())
    speaker = pred.sum() * 0
    if speaker_encoder is not None and SPEAKER_GRADIENT_ENABLED:
        if reference_speaker is None:
            with torch.no_grad(): reference_speaker = speaker_embeddings(source)
        speaker = (1 - F.cosine_similarity(speaker_embeddings(pred), reference_speaker, dim=-1)).mean()
    losses = {"content": content, "style": style, "speaker": speaker, "periodicity": periodicity}
    total = sum(LOSS_WEIGHTS[k] * v for k, v in losses.items())
    return total, losses

print("Loss: multi-resolution STFT + mel statistics + autocorrelation proxy",
      "+ ECAPA" if (ENABLE_ECAPA and speaker_encoder is not None) else "(ECAPA tắt)")
