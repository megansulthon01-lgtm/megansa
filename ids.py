"""Reimplementation of Anirudh Thatipelli's Understanding Intrusion detection.
Original notebook: https://www.kaggle.com/code/anirudh257/understanding-intrusion-detection
Source derives from Nidhi Rastogi's Intrusion Detection, Apache-2.0.
Changes: fit encoders on train only, explicit random seed, supported sklearn APIs,
separate R² and classification metrics, additional evaluation and execution timing.
"""
from pathlib import Path
import argparse
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report, r2_score

SEED = 42
LABELS = {"normal", "dos", "probe", "r2l", "u2r"}
DISCRETE = ["protocol_type","service","flag","land","logged_in","su_attempted","is_host_login","is_guest_login"]
CORRELATED = ["flag","dst_host_serror_rate","serror_rate"]
FEATURES = """duration protocol_type service flag src_bytes dst_bytes land wrong_fragment urgent hot num_failed_logins logged_in num_compromised root_shell su_attempted num_root num_file_creations num_shells num_access_files num_outbound_cmds is_host_login is_guest_login count srv_count serror_rate srv_serror_rate rerror_rate srv_rerror_rate same_srv_rate diff_srv_rate srv_diff_host_rate dst_host_count dst_host_srv_count dst_host_same_srv_rate dst_host_diff_srv_rate dst_host_same_src_port_rate dst_host_srv_diff_host_rate dst_host_serror_rate dst_host_srv_serror_rate dst_host_rerror_rate dst_host_srv_rerror_rate""".split()

def read_data(path):
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")].copy()
    missing = set(FEATURES + ["xAttack"]) - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns: {sorted(missing)}")
    df = df[FEATURES + ["xAttack"]].copy()
    df["xAttack"] = df["xAttack"].astype("string").str.strip().str.lower()
    if df.isna().any().any() or not set(df.xAttack).issubset(LABELS):
        raise ValueError(f"{path}: missing values or invalid xAttack labels")
    return df

def preprocess(train, test):
    a, b = train[FEATURES].copy(), test[FEATURES].copy()
    # Original actually integer-encodes protocol_type; keep comparable feature count.
    # If a variant of the CSV has text service or flag, encode them as well.
    categorical = [c for c in DISCRETE if not pd.api.types.is_numeric_dtype(a[c])]
    if categorical:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        a[categorical] = enc.fit_transform(a[categorical])
        b[categorical] = enc.transform(b[categorical])
    a, b = a.apply(pd.to_numeric), b.apply(pd.to_numeric)
    if not np.isfinite(a.to_numpy()).all() or not np.isfinite(b.to_numpy()).all():
        raise ValueError("Non-finite value found")
    le = LabelEncoder().fit(train.xAttack)
    if set(le.classes_) != LABELS:
        raise ValueError("Training set must contain all five labels")
    y, z = le.transform(train.xAttack), le.transform(test.xAttack)
    return a,b,y,z,le

def models(smoke=False,quick=False):
    return {
        "AdaBoost": AdaBoostClassifier(estimator=DecisionTreeClassifier(random_state=SEED),
                 n_estimators=5 if smoke else (10 if quick else 100), learning_rate=1.0, random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=10, criterion="entropy",
                 max_features="sqrt", bootstrap=True, random_state=SEED, n_jobs=1),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=10, criterion="gini",
                 max_features="sqrt", bootstrap=False, random_state=SEED, n_jobs=1),
        "GradientBoost": GradientBoostingClassifier(loss="log_loss",
                 learning_rate=.1, n_estimators=5 if smoke else (30 if quick else 200),
                 max_features="sqrt", random_state=SEED),
    }

def evaluate(name, stage, model, a, b, y, z, classes, out, rows):
    start=time.perf_counter()
    model.fit(a,y)
    fit_sec=time.perf_counter()-start
    start=time.perf_counter()
    prediction=model.predict(b)
    pred_sec=time.perf_counter()-start
    row=dict(stage=stage,model=name,features=a.shape[1],fit_seconds=fit_sec,predict_seconds=pred_sec)
    if name=="Linear Regression":
        row.update(metric="R2",score=r2_score(z,prediction),macro_f1=None)
    else:
        row.update(metric="Accuracy",score=accuracy_score(z,prediction),
                   macro_f1=f1_score(z,prediction,average="macro",labels=np.arange(len(classes)),zero_division=0))
        if stage=="Final":
            report=classification_report(z,prediction,labels=np.arange(len(classes)),target_names=classes,zero_division=0,output_dict=True)
            pd.DataFrame(report).T.to_csv(out/f"report_{name}.csv")
            cm=confusion_matrix(z,prediction,labels=np.arange(len(classes)))
            pd.DataFrame(cm,index=classes,columns=classes).to_csv(out/f"cm_{name}.csv")
    rows.append(row)
    print(f"{stage:12} | {name:18} | {row['metric']}={row['score']:.4f} | fit={fit_sec:.3f}s",flush=True)
    return model

def synthetic():
    # Deliberately artificial fixture only: verifies code, not network detection accuracy.
    rng=np.random.default_rng(SEED)
    def sample(n):
        labels=np.resize(np.array(sorted(LABELS)),n);rng.shuffle(labels)
        data={c:rng.random(n) for c in FEATURES}
        data["protocol_type"]=rng.choice(["tcp","udp","icmp"],n)
        data["service"]=rng.integers(1,71,n);data["flag"]=rng.integers(1,12,n)
        for c in DISCRETE[3:]:data[c]=rng.integers(0,2,n)
        data["num_outbound_cmds"]=np.zeros(n)
        data["xAttack"]=labels
        return pd.DataFrame(data)
    return sample(350),sample(150)

def run(train,test,out,smoke=False,validation_split=False,quick_mlp=False,quick=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    a,b,y,z,le=preprocess(train,test)
    # Constant feature removal, then nine low-standard-deviation non-discrete attributes.
    constant=[c for c in a if a[c].nunique()==1]
    a=a.drop(columns=constant);b=b.drop(columns=constant)
    std=a.drop(columns=[c for c in DISCRETE if c in a]).std().sort_values()
    low=std.head(9).index.tolist()
    std.to_csv(out/"feature_std.csv",header=["std"])
    rows=[]
    evaluate("Linear Regression","Baseline",LinearRegression(),a,b,y,z,le.classes_,out,rows)
    importance={}
    for name,model in models(smoke,quick).items():
        fitted=evaluate(name,"Baseline",model,a,b,y,z,le.classes_,out,rows)
        importance[name]=fitted.feature_importances_
    imp=pd.DataFrame(importance,index=a.columns)
    imp.to_csv(out/"feature_importance.csv")
    # Original notebook: union of top 12 features from each ensemble model.
    selected=list(dict.fromkeys(c for name in imp.columns for c in imp[name].nlargest(12).index))
    reduced=[c for c in a if c not in low]
    for name,model in models(smoke,quick).items():
        evaluate(name,"Low SD removed",model,a[reduced],b[reduced],y,z,le.classes_,out,rows)
    # Original fixed correlation-drop list; ignore if a feature is not in the union.
    corr=a[selected].corr()
    corr.to_csv(out/"correlation.csv")
    final=[c for c in selected if c not in CORRELATED]
    for name,model in models(smoke,quick).items():
        evaluate(name,"Final",model,a[final],b[final],y,z,le.classes_,out,rows)
    evaluate("Linear Regression","Final",LinearRegression(),a[final],b[final],y,z,le.classes_,out,rows)
    # Scaling for MLP improves numerical stability. Architecture matches original in full run.
    mlp=make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(12,) if smoke else ((128,64) if quick_mlp else (1000,300,300)),
                 solver="adam",shuffle=False,tol=.0001,max_iter=5 if smoke else (35 if quick_mlp else 200),random_state=SEED))
    evaluate("MLP","Final",mlp,a[final],b[final],y,z,le.classes_,out,rows)
    result=pd.DataFrame(rows)
    result.to_csv(out/"metrics.csv",index=False)
    meta={"mode":"synthetic smoke test" if smoke else ("stratified 80:20 holdout from training CSV" if validation_split else "original CSV run"),
          "quick_mlp":quick_mlp, "quick_ensemble":quick,
          "train_rows":len(train),"test_rows":len(test),"input_features":len(FEATURES),
          "labels":list(le.classes_),"train_distribution":train.xAttack.value_counts().to_dict(),
          "test_distribution":test.xAttack.value_counts().to_dict(),"constant_removed":constant,
          "low_sd_removed":low,"ensemble_selected":selected,"final_features":final,
          "seed":SEED}
    (out/"metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    cls=result[result.metric=="Accuracy"]
    pivot=cls.pivot(index="model",columns="stage",values="score").reindex(columns=["Baseline","Low SD removed","Final"])
    ax=pivot.plot.bar(figsize=(9,4.5),color=["#6b9ac4","#4c956c","#163d57"])
    ax.set_ylabel("Accuracy (0–1)");ax.set_ylim(0,1.05);ax.set_title("Accuracy by feature selection stage"+(" — SYNTHETIC" if smoke else ""))
    plt.xticks(rotation=0);plt.tight_layout();plt.savefig(out/"accuracy.png",dpi=170);plt.close()
    fig,ax=plt.subplots(figsize=(10,6))
    im=ax.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1);fig.colorbar(im,ax=ax,label="Pearson correlation")
    ax.set_xticks(range(len(corr)),corr.columns,rotation=90,fontsize=7)
    ax.set_yticks(range(len(corr)),corr.index,fontsize=7);fig.tight_layout();fig.savefig(out/"correlation.png",dpi=170);plt.close(fig)
    print(f"Done: {out.resolve()}",flush=True)
    return result,meta

def main():
    parser=argparse.ArgumentParser(description="Offline IDS classification experiment")
    parser.add_argument("--train",default="data/Train_data.csv")
    parser.add_argument("--test",default="data/test_data.csv")
    parser.add_argument("--output",default=None)
    parser.add_argument("--smoke",action="store_true",help="synthetic code verification only")
    parser.add_argument("--holdout",action="store_true",help="stratified 80:20 split from training CSV if original test CSV is unavailable")
    parser.add_argument("--quick-mlp",action="store_true",help="smaller MLP (128,64), 35 epochs; disclosed alternative to original")
    parser.add_argument("--quick",action="store_true",help="faster experiment with 10 AdaBoost and 30 GradientBoost estimators, plus small MLP")
    args=parser.parse_args()
    if args.smoke and args.holdout:
        parser.error("--smoke and --holdout cannot be combined")
    if args.smoke:
        train,test=synthetic()
    elif args.holdout:
        full=read_data(args.train)
        train,test=train_test_split(full,test_size=.2,random_state=SEED,stratify=full.xAttack)
    else:
        train,test=read_data(args.train),read_data(args.test)
    run(train,test,args.output or ("results/smoke" if args.smoke else ("results/holdout" if args.holdout else "results/full")),args.smoke,args.holdout,args.quick_mlp or args.quick,args.quick)

if __name__=="__main__":
    main()
