def fit_linear_probe(X_train,y_train,X_test,y_test):
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1500,class_weight="balanced",C=0.1))
    model.fit(X_train,y_train); pred=model.predict(X_test)
    return {"accuracy":accuracy_score(y_test,pred),"macro_f1":f1_score(y_test,pred,average="macro",zero_division=0)}

# Độ rò rỉ speaker cần train/test có CÙNG danh sách speaker nhưng KHÁC utterance.
# Đây là probe chẩn đoán trên phần train, KHÔNG thay thế speaker-held-out test của cảm xúc.
idx=df_features.index[df_features.split.eq("train")].to_numpy()
counts=df_features.loc[idx,"speaker_id"].value_counts()
idx=np.array([i for i in idx if counts[df_features.loc[i,"speaker_id"]]>=4])
probe_rows=[]
if len(idx):
    a,b=train_test_split(idx,test_size=0.30,random_state=SEED,stratify=df_features.loc[idx,"speaker_id"])
    for name,X in [("CLAP",features),("VIB",latent_features)]:
        scores=fit_linear_probe(X[a],df_features.loc[a,"speaker_id"],X[b],df_features.loc[b,"speaker_id"])
        probe_rows.append({"representation":name,"task":"speaker_probe_train_partition",**scores})
for name,X in [("CLAP",features),("VIB",latent_features)]:
    a=df_features.index[df_features.split.eq("train")].to_numpy()
    b=df_features.index[df_features.split.eq("test")].to_numpy()
    scores=fit_linear_probe(X[a],df_features.loc[a,"emotion_id"],X[b],df_features.loc[b,"emotion_id"])
    probe_rows.append({"representation":name,"task":"emotion_unseen_speakers",**scores})
df_probes=pd.DataFrame(probe_rows)
df_probes.to_csv(OUTPUT_DIR / "metrics" / "representation_probes.csv",index=False)
display(df_probes)
print("Speaker probe giảm chỉ là một phép kiểm tra; không chứng minh đã loại bỏ hoàn toàn thông tin người nói.")
