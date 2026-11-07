class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = float(weight)
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad):
        return -ctx.weight * grad, None

class EmotionRepresentation(nn.Module):
    def __init__(self, input_dim, latent_dim, speakers):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim,256), nn.LayerNorm(256), nn.SiLU(), nn.Dropout(0.1))
        self.mu = nn.Linear(256,latent_dim); self.logvar = nn.Linear(256,latent_dim)
        self.emotion_head = nn.Linear(latent_dim,len(EMOTIONS))
        self.intensity_head = nn.Linear(latent_dim,1)
        self.speaker_head = nn.Sequential(nn.Linear(latent_dim,64), nn.SiLU(), nn.Linear(64,speakers))
        self.emotion_decoder = nn.Sequential(nn.Linear(latent_dim,128), nn.SiLU(), nn.Linear(128,input_dim))

    def encode(self, x, sample=False):
        h = self.encoder(x); mu = self.mu(h); logvar = self.logvar(h).clamp(-8,6)
        z = mu + torch.randn_like(mu) * torch.exp(0.5*logvar) if sample else mu
        return z, mu, logvar

    def forward(self, x, grl=0.0):
        z, mu, logvar = self.encode(x, sample=self.training)
        return {"z":z,"mu":mu,"logvar":logvar,"emotion":self.emotion_head(z),
                "intensity":self.intensity_head(z).squeeze(-1),
                "speaker":self.speaker_head(GradientReversal.apply(z,grl)),
                "semantic":self.emotion_decoder(z)}

train_speakers = sorted(df_features.loc[df_features.split.eq("train"),"speaker_id"].unique())
speaker_to_id = {s:i for i,s in enumerate(train_speakers)}
if len(train_speakers) < 2: raise ValueError("GRL cần tối thiểu hai người nói ở train.")
rep_config = {"clap_dim":CLAP_DIM,"latent_dim":LATENT_DIM,"speaker_ids":train_speakers,
              "feature_fingerprint":FEATURE_FINGERPRINT,"epochs":REP_EPOCHS,"seed":SEED,"profile":PROFILE}
REP_KEY = digest(rep_config)
REP_DIR = OUTPUT_DIR / "checkpoints" / ("representation_" + REP_KEY)
REP_DIR.mkdir(parents=True, exist_ok=True)
seed_everything(SEED)
representation = EmotionRepresentation(CLAP_DIM,LATENT_DIM,len(train_speakers)).to(DEVICE)

class RepresentationDataset(Dataset):
    def __init__(self, split): self.indices = df_features.index[df_features.split.eq(split)].to_numpy()
    def __len__(self): return len(self.indices)
    def __getitem__(self, index):
        idx = self.indices[index]; r = df_features.iloc[idx]
        value = float(r.intensity) if pd.notna(r.intensity) else -1.0
        return (torch.from_numpy(features[idx]), int(r.emotion_id), value, speaker_to_id.get(r.speaker_id,-1))

rep_loaders = {s:DataLoader(RepresentationDataset(s),batch_size=BATCH_REP,shuffle=s=="train",
                 num_workers=NUM_WORKERS,generator=torch.Generator().manual_seed(SEED)) for s in ["train","val","test"]}
