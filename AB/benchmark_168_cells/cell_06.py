from transformers import AutoProcessor, ClapModel

class FrozenCLAP:
    def __init__(self, source, device="cpu"):
        self.device = torch.device(device)
        print(f"Đang nạp mô hình CLAP ({source})...", flush=True)
        # Tự động ưu tiên nạp từ cache cục bộ nếu có để khởi động nhanh tức thì
        try:
            self.processor = AutoProcessor.from_pretrained(source, local_files_only=True)
            self.model = freeze(ClapModel.from_pretrained(source, local_files_only=True).to(self.device))
        except Exception:
            print("Chưa có trong cache cục bộ, đang kết nối tải mô hình...", flush=True)
            self.processor = AutoProcessor.from_pretrained(source, local_files_only=not ALLOW_MODEL_DOWNLOADS)
            self.model = freeze(ClapModel.from_pretrained(source, local_files_only=not ALLOW_MODEL_DOWNLOADS).to(self.device))
        self.dim = int(self.model.config.projection_dim)
        print(f"Đã nạp xong CLAP! Chiều embedding: {self.dim}", flush=True)

    def _tensor(self, output, kind):
        if isinstance(output, torch.Tensor):
            x = output
        elif getattr(output, kind + "_embeds", None) is not None:
            x = getattr(output, kind + "_embeds")
        elif getattr(output, "pooler_output", None) is not None:
            x = output.pooler_output
        elif isinstance(output, (tuple, list)) and isinstance(output[0], torch.Tensor):
            x = output[0]
        else:
            raise TypeError(f"Không nhận được embedding {kind} từ CLAP: {type(output)}")
        if x.ndim != 2: raise ValueError(f"Embedding {kind} sai shape {tuple(x.shape)}")
        if x.shape[-1] != self.dim:
            # Dùng ĐÚNG nhánh projection; không dùng audio_projection cho văn bản.
            projection = getattr(self.model, kind + "_projection")
            x = projection(x)
        if x.shape[-1] != self.dim or not torch.isfinite(x).all():
            raise ValueError("CLAP trả về embedding không hợp lệ.")
        return F.normalize(x.float(), dim=-1)

    @torch.no_grad()
    def audio(self, paths):
        waves = [audio_mono(p, CLAP_SR, max_seconds=8)[0] for p in paths]
        data = self.processor.feature_extractor(waves, sampling_rate=CLAP_SR, return_tensors="pt")
        data = {k:v.to(self.device) for k,v in data.items() if isinstance(v, torch.Tensor)}
        return self._tensor(self.model.get_audio_features(**data), "audio").cpu()

    @torch.no_grad()
    def text(self, prompts):
        data = self.processor.tokenizer(prompts, padding=True, truncation=True, return_tensors="pt")
        data = {k:v.to(self.device) for k,v in data.items()}
        return self._tensor(self.model.get_text_features(**data), "text").cpu()

clap = FrozenCLAP(CLAP_SOURCE, DEVICE)
CLAP_DIM = clap.dim
CLAP_KEY = digest({"model":CLAP_SOURCE, "transformers":VERSIONS["transformers"], "dim":CLAP_DIM,
                   "sr":CLAP_SR, "seconds":8, "study":STUDY_VERSION})
FEATURE_DIR = OUTPUT_DIR / "cache" / ("clap_" + CLAP_KEY)
FEATURE_DIR.mkdir(parents=True, exist_ok=True)
print("Thư mục cache đặc trưng:", FEATURE_DIR)
