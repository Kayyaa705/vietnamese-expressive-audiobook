class FiLMBlock(nn.Module):
    def __init__(self,channels,condition_dim,dilation=1):
        super().__init__()
        self.norm=nn.GroupNorm(4,channels)
        self.film=nn.Linear(condition_dim,2*channels)
        self.conv=nn.Conv1d(channels,channels,3,padding=dilation,dilation=dilation)
    def forward(self,x,c):
        gamma,beta=self.film(c).chunk(2,-1)
        h=self.norm(x)*(1+0.25*torch.tanh(gamma)[:,:,None])+0.25*torch.tanh(beta)[:,:,None]
        return x+self.conv(F.silu(h))*0.25

class WaveEmotionAdapter(nn.Module):
    """NAR waveform residual adapter. Không thay đổi trọng số/nội bộ VieNeu-TTS."""
    def __init__(self,condition_dim):
        super().__init__()
        self.emo_emb=nn.Embedding(7,16)
        self.condition=nn.Sequential(nn.Linear(condition_dim+17,128),nn.SiLU(),nn.Linear(128,128))
        channels=[1,16,32,64,96]
        self.down=nn.ModuleList([nn.Conv1d(channels[i],channels[i+1],15,stride=4,padding=7) for i in range(4)])
        self.blocks=nn.ModuleList([FiLMBlock(96,128,d) for d in [1,2,4,8]])
        self.up=nn.ModuleList([nn.Conv1d(96+64,64,5,padding=2),nn.Conv1d(64+32,32,5,padding=2),
                               nn.Conv1d(32+16,16,5,padding=2)])
        self.output=nn.Conv1d(16,1,7,padding=3)
        nn.init.normal_(self.output.weight,std=1e-3); nn.init.zeros_(self.output.bias)
    def forward(self,x,cond,emotion,strength):
        strength=strength.to(x.dtype).reshape(-1)
        c=self.condition(torch.cat([cond,self.emo_emb(emotion),strength[:,None]],-1))
        h=x; skips=[]
        for layer in self.down:
            h=F.silu(layer(h)); skips.append(h)
        for block in self.blocks: h=block(h,c)
        for layer,skip in zip(self.up,reversed(skips[:-1])):
            h=F.interpolate(h,size=skip.shape[-1],mode="linear",align_corners=False)
            h=F.silu(layer(torch.cat([h,skip],1)))
        h=F.interpolate(h,size=x.shape[-1],mode="linear",align_corners=False)
        delta=MAX_RESIDUAL*torch.tanh(self.output(h))
        return x+strength[:,None,None]*delta

class AudioCritic(nn.Module):
    """Emotion head chỉ đọc audio; không nhận nhãn mục tiêu như một đầu vào."""
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv1d(1,16,15,4,7),nn.LeakyReLU(.2),
            nn.Conv1d(16,32,15,4,7),nn.LeakyReLU(.2),nn.Conv1d(32,64,15,4,7),nn.LeakyReLU(.2),
            nn.Conv1d(64,96,15,4,7),nn.LeakyReLU(.2))
        self.real=nn.Linear(192,1); self.emotion=nn.Linear(192,7)
    def forward(self,x):
        h=self.encoder(x)
        h=torch.cat([h.mean(-1),h.std(-1,unbiased=False)],-1)
        return self.real(h).squeeze(-1),self.emotion(h)

def model_bundle(variant):
    dim=CLAP_DIM if variant=="clap_only" else LATENT_DIM
    bundle={"G_A":WaveEmotionAdapter(dim).to(DEVICE)}
    if variant=="single_adv": bundle["D_A"]=AudioCritic().to(DEVICE)
    if variant=="dual_adv":
        bundle.update(G_B=WaveEmotionAdapter(dim).to(DEVICE),D_A=AudioCritic().to(DEVICE),D_B=AudioCritic().to(DEVICE))
    return bundle

def set_trainable(model,enabled):
    for p in model.parameters(): p.requires_grad_(enabled)

print("Đã khai báo NAR FiLM adapter và hai critic độc lập; đầu ra adapter là waveform thực.")
