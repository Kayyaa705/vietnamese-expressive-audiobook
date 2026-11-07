def check_trainable_components():
    seed_everything(SEED)
    x=torch.randn(2,1,int(CROP_SECONDS*TRAIN_SR),device=DEVICE)*0.03
    c=torch.randn(2,LATENT_DIM,device=DEVICE)
    emotion=torch.tensor([1,3],device=DEVICE)
    g=WaveEmotionAdapter(LATENT_DIM).to(DEVICE)
    d=AudioCritic().to(DEVICE)
    neutral=g(x,c,torch.zeros(2,device=DEVICE,dtype=torch.long),torch.zeros(2,device=DEVICE))
    assert torch.equal(neutral,x), "Cường độ 0 phải giữ nguyên waveform."
    y=g(x,c,emotion,torch.ones(2,device=DEVICE))
    assert y.shape==x.shape
    changed=g(x,c+1,emotion,torch.ones(2,device=DEVICE))
    assert not torch.equal(y,changed), "Condition không tác động đến đầu ra."
    real,emo=d(y)
    loss=F.binary_cross_entropy_with_logits(real,torch.ones_like(real))+F.cross_entropy(emo,emotion)
    loss.backward()
    assert g.blocks[0].film.weight.grad.abs().sum()>0, "FiLM bị ngắt gradient."
    z=torch.ones(3,device=DEVICE,requires_grad=True)
    GradientReversal.apply(z,0.7).sum().backward()
    assert torch.allclose(z.grad,torch.full_like(z,-0.7))
    frozen=freeze(g); assert all(not p.requires_grad for p in frozen.parameters())
    del g,d,x,c,y,changed,neutral,loss
    clear_device(); seed_everything(SEED)
    print("PASS: shape, điều kiện cảm xúc, FiLM gradient, GRL và cường độ 0.")

check_trainable_components()
