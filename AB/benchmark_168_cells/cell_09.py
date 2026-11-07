def representation_validation(model, loader):
    model.eval(); actual=[]; predicted=[]; losses=[]
    with torch.no_grad():
        for x, emotion, intensity, speaker in loader:
            x=x.to(DEVICE); emotion=emotion.to(DEVICE)
            out=model(x)
            losses.append((float(F.cross_entropy(out["emotion"],emotion)),len(x)))
            actual.extend(emotion.cpu().tolist()); predicted.extend(out["emotion"].argmax(-1).cpu().tolist())
    if not actual: raise ValueError("Tập đánh giá VIB rỗng.")
    return {"loss":sum(v*n for v,n in losses)/sum(n for _,n in losses),
            "macro_f1":f1_score(actual,predicted,labels=range(7),average="macro",zero_division=0)}

rep_path=REP_DIR/"best.pt"; rep_last=REP_DIR/"last.pt"; rep_done=REP_DIR/"complete.json"
if not (rep_path.exists() and rep_done.exists()):
    optimizer=torch.optim.AdamW(representation.parameters(),lr=3e-4,weight_decay=1e-4)
    centers=torch.tensor(emotion_centroids,device=DEVICE)
    best=-float("inf"); bad=0; history=[]; start=0
    if rep_last.exists():
        state=torch.load(rep_last,map_location=DEVICE,weights_only=True)
        if state["key"]!=REP_KEY: raise RuntimeError("Checkpoint VIB không khớp dữ liệu/cấu hình.")
        representation.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
        best=state["best"]; bad=state["bad"]; start=state["epoch"]; history=state["history"]
    for epoch in range(start,REP_EPOCHS):
        if bad>=EARLY_STOP: break
        seed_everything(SEED+epoch); rep_loaders["train"].generator.manual_seed(SEED+epoch)
        representation.train(); sums=[]
        ramp=min(1.0,(epoch+1)/max(2,REP_EPOCHS//4))
        for x,emo,inten,spk in tqdm(rep_loaders["train"],desc=f"VIB {epoch+1}/{REP_EPOCHS}",leave=False):
            x=x.to(DEVICE); emo=emo.to(DEVICE); inten=inten.float().to(DEVICE); spk=spk.to(DEVICE)
            # Không tái tạo embedding nguồn chứa danh tính người nói.
            mix=torch.rand(len(x),device=DEVICE)<0.20
            prompts=torch.tensor(prompt_features,device=DEVICE)[emo]
            x=torch.where(mix[:,None],prompts,x)
            out=representation(x,grl=ramp)
            loss_emo=F.cross_entropy(out["emotion"],emo)
            loss_kl=0.5*(out["mu"].square()+out["logvar"].exp()-1-out["logvar"]).mean()
            loss_sem=(1-F.cosine_similarity(out["semantic"],centers[emo],dim=-1)).mean()
            known=(inten>=0) & ~mix
            loss_int=F.mse_loss(torch.sigmoid(out["intensity"][known]),inten[known]) if known.any() else out["z"].sum()*0
            known_spk=(spk>=0) & ~mix
            loss_spk=F.cross_entropy(out["speaker"][known_spk],spk[known_spk]) if known_spk.any() else out["z"].sum()*0
            loss=loss_emo+0.5*loss_sem+0.1*loss_int+0.1*loss_spk+0.01*ramp*loss_kl
            if not torch.isfinite(loss): raise FloatingPointError("VIB loss NaN/Inf.")
            optimizer.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(representation.parameters(),1.0); optimizer.step()
            sums.append(float(loss.detach()))
        val=representation_validation(representation,rep_loaders["val"])
        history.append({"epoch":epoch+1,"train_loss":float(np.mean(sums)),**{"val_"+k:v for k,v in val.items()}})
        print(history[-1])
        if val["macro_f1"]>best:
            best=float(val["macro_f1"]); bad=0
            torch.save({"key":REP_KEY,"model":representation.state_dict(),"epoch":epoch+1,
                        "val_macro_f1":best,"config":rep_config},rep_path)
        else: bad+=1
        torch.save({"key":REP_KEY,"model":representation.state_dict(),"optimizer":optimizer.state_dict(),
                    "epoch":epoch+1,"best":best,"bad":bad,"history":history},rep_last)
        pd.DataFrame(history).to_csv(REP_DIR/"history.csv",index=False)
    atomic_json(rep_done,{"best_macro_f1":best,"epochs_completed":len(history)})
state=torch.load(rep_path,map_location=DEVICE,weights_only=True)
if state["key"]!=REP_KEY: raise RuntimeError("Checkpoint representation không khớp dữ liệu/cấu hình.")
representation.load_state_dict(state["model"]); freeze(representation)
print("VIB test trên người nói chưa thấy:",representation_validation(representation,rep_loaders["test"]))

@torch.no_grad()
def encode_latents(X):
    chunks=[]
    for start in range(0,len(X),BATCH_REP):
        x=torch.as_tensor(X[start:start+BATCH_REP],device=DEVICE,dtype=torch.float32)
        chunks.append(representation.encode(x,sample=False)[1].cpu().numpy())
    return np.concatenate(chunks)
latent_features=encode_latents(features)
latent_prompt_features=encode_latents(prompt_features)
