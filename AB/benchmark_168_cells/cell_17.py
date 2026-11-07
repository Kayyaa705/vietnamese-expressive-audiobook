def audio_config(variant):
    return {
        "study": STUDY_VERSION,
        "variant": variant,
        "rep_key": REP_KEY,
        "pair_key": PAIR_KEY,
        "feature_key": FEATURE_FINGERPRINT,
        "crop": CROP_SECONDS,
        "sr": TRAIN_SR,
        "epochs": AUDIO_EPOCHS,
        "weights": LOSS_WEIGHTS,
        "training_policy": "pilot-warmup-v2",
        "adversarial_warmup_epochs": ADVERSARIAL_WARMUP_EPOCHS,
        "early_stop": EARLY_STOP,
        "speaker_gradient_enabled": bool(
            ENABLE_ECAPA
            and speaker_encoder is not None
            and SPEAKER_GRADIENT_ENABLED
        ),
        "ecapa": ECAPA_SOURCE if ENABLE_ECAPA else None,
        "max_residual": MAX_RESIDUAL,
        "seed": SEED,
        "profile": PROFILE,
        "batch": BATCH_AUDIO,
    }


@torch.no_grad()
def audio_reference_speaker(source):
    if (
        ENABLE_ECAPA
        and speaker_encoder is not None
        and SPEAKER_GRADIENT_ENABLED
    ):
        return speaker_embeddings(source)
    return None


def move_audio_batch(batch):
    return {
        k: v.to(
            DEVICE,
            dtype=torch.long if k == "emotion" else torch.float32,
        )
        for k, v in batch.items()
    }


def opposing_critic(bundle, branch):
    if "D_B" in bundle:
        return bundle["D_B" if branch == "G_A" else "D_A"]
    return bundle.get("D_A")


@torch.no_grad()
def validate_audio_models(bundle, loader):
    for model in bundle.values():
        model.eval()

    totals = {
        k: [] for k in bundle if k.startswith("G_")
    }

    for raw in loader:
        batch = move_audio_batch(raw)
        ref = audio_reference_speaker(batch["source"])

        for name in totals:
            pred = bundle[name](
                batch["source"],
                batch["cond"],
                batch["emotion"],
                batch["strength"],
            )

            loss, _ = audio_objective(
                pred,
                batch["source"],
                batch["target"],
                ref,
            )

            totals[name].append((float(loss), len(pred)))

    return {
        k: sum(v * n for v, n in values)
        / sum(n for _, n in values)
        for k, values in totals.items()
    }


def train_audio_variant(variant):
    has_critic = variant in {"single_adv", "dual_adv"}

    if has_critic and AUDIO_EPOCHS <= ADVERSARIAL_WARMUP_EPOCHS:
        raise ValueError(
            "AUDIO_EPOCHS phải lớn hơn "
            "ADVERSARIAL_WARMUP_EPOCHS."
        )

    cfg = audio_config(variant)
    key = digest(cfg)

    directory = (
        OUTPUT_DIR / "checkpoints" / (variant + "_" + key)
    )
    directory.mkdir(exist_ok=True)

    best_path = directory / "best.pt"
    last_path = directory / "last.pt"

    if (
        (directory / "complete.json").exists()
        and best_path.exists()
    ):
        state = torch.load(
            best_path,
            map_location="cpu",
            weights_only=True,
        )
        assert state["key"] == key

        print(
            variant,
            "dùng best validation checkpoint, epoch",
            state["epoch"],
        )

        return {
            "path": str(best_path),
            "key": key,
            "branch": state["selected_branch"],
            "config": cfg,
        }

    seed_everything(SEED)
    bundle = model_bundle(variant)

    optimizers = {
        k: torch.optim.AdamW(
            model.parameters(),
            lr=2e-4,
            betas=(0.5, 0.9),
            weight_decay=1e-4,
        )
        for k, model in bundle.items()
    }

    history = []
    best = float("inf")
    bad = 0
    start = 0
    chosen = "G_A"

    if last_path.exists():
        state = torch.load(
            last_path,
            map_location=DEVICE,
            weights_only=True,
        )
        assert state["key"] == key

        for k in bundle:
            bundle[k].load_state_dict(state["models"][k])
            optimizers[k].load_state_dict(
                state["optimizers"][k]
            )

        start = state["epoch"]
        best = state["best"]
        bad = state["bad"]
        chosen = state["selected_branch"]
        history = state["history"]

    val_loader = DataLoader(
        StyleAudioDataset("val", variant),
        batch_size=BATCH_AUDIO,
        num_workers=NUM_WORKERS,
    )

    for epoch in range(start, AUDIO_EPOCHS):
        seed_everything(SEED + epoch)

        loader = DataLoader(
            StyleAudioDataset("train", variant),
            batch_size=BATCH_AUDIO,
            shuffle=True,
            num_workers=NUM_WORKERS,
            generator=torch.Generator().manual_seed(
                SEED + epoch
            ),
        )

        for model in bundle.values():
            model.train()

        logs = []

        # Critic học từ audio thật trong giai đoạn warm-up.
        adversarial_on = (
            epoch >= ADVERSARIAL_WARMUP_EPOCHS
        )

        for raw in tqdm(
            loader,
            desc=f"{variant} {epoch + 1}/{AUDIO_EPOCHS}",
            leave=False,
        ):
            batch = move_audio_batch(raw)
            row = {}
            generated = {}

            ref = audio_reference_speaker(batch["source"])

            # Huấn luyện generator.
            # Với dual_adv: G_A được D_B chấm, G_B được D_A chấm.
            for name, generator in bundle.items():
                if not name.startswith("G_"):
                    continue

                critic = opposing_critic(bundle, name)

                if critic is not None:
                    set_trainable(critic, False)

                pred = generator(
                    batch["source"],
                    batch["cond"],
                    batch["emotion"],
                    batch["strength"],
                )

                total, parts = audio_objective(
                    pred,
                    batch["source"],
                    batch["target"],
                    ref,
                )

                if critic is not None and adversarial_on:
                    logits, emotion_logits = critic(pred)

                    parts["adversarial"] = (
                        F.binary_cross_entropy_with_logits(
                            logits,
                            torch.ones_like(logits),
                        )
                    )
                    parts["emotion"] = F.cross_entropy(
                        emotion_logits,
                        batch["emotion"],
                    )

                    total = (
                        total
                        + LOSS_WEIGHTS["adversarial"]
                        * parts["adversarial"]
                        + LOSS_WEIGHTS["emotion"]
                        * parts["emotion"]
                    )

                if not torch.isfinite(total):
                    raise FloatingPointError(
                        f"{variant}/{name}: loss NaN/Inf"
                    )

                optimizers[name].zero_grad(set_to_none=True)
                total.backward()

                nn.utils.clip_grad_norm_(
                    generator.parameters(), 5.0
                )
                optimizers[name].step()

                generated[name] = pred.detach()
                row[name + "_loss"] = float(total.detach())

                row.update({
                    name + "_" + k: float(v.detach())
                    for k, v in parts.items()
                })

                if critic is not None:
                    set_trainable(critic, True)

            # Huấn luyện critic.
            # Emotion head học nhãn từ audio thật.
            for name, critic in bundle.items():
                if not name.startswith("D_"):
                    continue

                if "G_B" in bundle:
                    fake_branch = (
                        "G_B" if name == "D_A" else "G_A"
                    )
                else:
                    fake_branch = "G_A"

                real_logits, real_emotion = critic(
                    batch["target"]
                )
                fake_logits, _ = critic(
                    generated[fake_branch]
                )

                real_loss = (
                    F.binary_cross_entropy_with_logits(
                        real_logits,
                        torch.ones_like(real_logits),
                    )
                )
                fake_loss = (
                    F.binary_cross_entropy_with_logits(
                        fake_logits,
                        torch.zeros_like(fake_logits),
                    )
                )

                dloss = (
                    0.5 * (real_loss + fake_loss)
                    + F.cross_entropy(
                        real_emotion,
                        batch["emotion"],
                    )
                )

                if not torch.isfinite(dloss):
                    raise FloatingPointError(
                        "Critic loss NaN/Inf"
                    )

                optimizers[name].zero_grad(set_to_none=True)
                dloss.backward()

                nn.utils.clip_grad_norm_(
                    critic.parameters(), 5.0
                )
                optimizers[name].step()

                row[name + "_loss"] = float(dloss.detach())
                row[name + "_p_fake"] = float(
                    fake_logits.detach().sigmoid().mean()
                )

            logs.append(row)

        validation = validate_audio_models(
            bundle, val_loader
        )

        branch = min(validation, key=validation.get)
        score = validation[branch]

        epoch_record = {
            "epoch": epoch + 1,
            "adversarial_on": bool(
                has_critic and adversarial_on
            ),
            **pd.DataFrame(logs).mean().to_dict(),
            **{
                "val_" + k: v
                for k, v in validation.items()
            },
        }

        history.append(epoch_record)
        print(variant, epoch_record)

        if not np.isfinite(score):
            raise FloatingPointError(
                "Validation loss không hợp lệ."
            )

        # Cấu hình đối kháng chỉ chọn checkpoint sau khi
        # generator đã được huấn luyện bằng loss đối kháng.
        eligible = not has_critic or adversarial_on

        if eligible and score < best:
            best = score
            bad = 0
            chosen = branch

            torch.save(
                {
                    "key": key,
                    "config": cfg,
                    "epoch": epoch + 1,
                    "adversarial_on": bool(
                        has_critic and adversarial_on
                    ),
                    "selected_branch": chosen,
                    "validation": validation,
                    "models": {
                        k: model.state_dict()
                        for k, model in bundle.items()
                    },
                },
                best_path,
            )

        elif eligible:
            bad += 1

        # Vẫn lưu last.pt trong warm-up để tiếp tục khi bị ngắt.
        torch.save(
            {
                "key": key,
                "epoch": epoch + 1,
                "models": {
                    k: model.state_dict()
                    for k, model in bundle.items()
                },
                "optimizers": {
                    k: optimizer.state_dict()
                    for k, optimizer in optimizers.items()
                },
                "best": best,
                "bad": bad,
                "selected_branch": chosen,
                "history": history,
            },
            last_path,
        )

        pd.DataFrame(history).to_csv(
            directory / "history.csv",
            index=False,
        )

        if bad >= EARLY_STOP:
            break

    if not best_path.exists():
        raise RuntimeError(
            "Chưa có checkpoint hợp lệ sau huấn luyện; "
            "xem history.csv."
        )

    atomic_json(
        directory / "complete.json",
        {
            "best": best,
            "branch": chosen,
            "epochs_completed": len(history),
        },
    )

    del bundle, optimizers
    clear_device()

    return {
        "path": str(best_path),
        "key": key,
        "branch": chosen,
        "config": cfg,
    }


CHECKPOINTS = {}

for variant in VARIANTS:
    if variant != "baseline":
        CHECKPOINTS[variant] = train_audio_variant(variant)

atomic_json(
    OUTPUT_DIR / "checkpoint_manifest.json",
    CHECKPOINTS,
)

print("Đã lưu checkpoint chọn bằng validation.")


# Kiểm tra checkpoint tốt nhất trên validation.
# Style gain dương nghĩa là tiến gần thống kê âm thanh đích;
# chưa phải bằng chứng chất lượng cảm xúc.
@torch.no_grad()
def audit_adapter_style():
    rows = []

    for variant, info in CHECKPOINTS.items():
        state = torch.load(
            info["path"],
            map_location="cpu",
            weights_only=True,
        )

        dim = (
            CLAP_DIM
            if variant == "clap_only"
            else LATENT_DIM
        )

        model = freeze(
            WaveEmotionAdapter(dim).to(DEVICE)
        )
        model.load_state_dict(
            state["models"][state["selected_branch"]]
        )

        loader = DataLoader(
            StyleAudioDataset("val", variant),
            batch_size=BATCH_AUDIO,
            num_workers=NUM_WORKERS,
        )

        for raw in loader:
            batch = move_audio_batch(raw)
            source = batch["source"]

            source_rms = (
                source.square().mean((1, 2)).sqrt()
            )

            # Bỏ neutral và crop nguồn gần im lặng.
            active = (
                (batch["strength"] > 0)
                & (source_rms > 1e-5)
            )
            if not active.any():
                continue

            pred = model(
                source,
                batch["cond"],
                batch["emotion"],
                batch["strength"],
            )

            target_stats = style_statistics(
                batch["target"]
            )

            before = (
                style_statistics(source) - target_stats
            ).abs().mean(1)

            after = (
                style_statistics(pred) - target_stats
            ).abs().mean(1)

            relative = (
                100
                * (pred - source).square().mean((1, 2)).sqrt()
                / source_rms.clamp_min(1e-5)
            )

            for a, b, r in zip(
                before[active].cpu().tolist(),
                after[active].cpu().tolist(),
                relative[active].cpu().tolist(),
            ):
                rows.append({
                    "variant": variant,
                    "style_before": a,
                    "style_after": b,
                    "style_gain": a - b,
                    "relative_rms_pct": r,
                })

        del model, state
        clear_device()

    if not rows:
        raise RuntimeError(
            "Không có mẫu validation cảm xúc hợp lệ "
            "để kiểm tra."
        )

    result = pd.DataFrame(rows).groupby("variant").agg(
        n=("style_gain", "size"),
        style_before=("style_before", "mean"),
        style_after=("style_after", "mean"),
        style_gain=("style_gain", "mean"),
        relative_rms_pct=("relative_rms_pct", "mean"),
    )

    result.to_csv(
        OUTPUT_DIR / "metrics" / "adapter_style_audit.csv"
    )
    display(result)

    return result


adapter_audit = audit_adapter_style()
