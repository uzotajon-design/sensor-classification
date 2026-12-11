"""
Mashinali o'qitish algoritmlari yordamida sensor ma'lumotlarini sinflashtirish
Dataset: UCI HAR (Human Activity Recognition Using Smartphones)

Ishga tushirish:
    python sensor_classification.py --data "UCI HAR Dataset" --out results

Dastur ikki xil tajriba o'tkazadi:
  A) datasetning tayyor 561 ta belgisi (feature) bilan 6 ta modelni solishtirish;
  B) xom akselerometr/giroskop signallaridan o'zimiz hisoblagan belgilar bilan
     xuddi shu modellarni o'qitish (belgilarni qo'lda ajratib olish qanchalik
     ishlashini ko'rish uchun).
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, confusion_matrix, classification_report)

RANDOM_STATE = 42
CLASS_UZ = {1: "Yurish", 2: "Zinadan chiqish", 3: "Zinadan tushish",
            4: "O'tirish", 5: "Turish", 6: "Yotish"}
SIGNALS = ["body_acc_x", "body_acc_y", "body_acc_z",
           "body_gyro_x", "body_gyro_y", "body_gyro_z",
           "total_acc_x", "total_acc_y", "total_acc_z"]


# ---------------------------------------------------------------- yuklash
def load_ready_features(root, part):
    X = np.loadtxt(os.path.join(root, part, f"X_{part}.txt"))
    y = np.loadtxt(os.path.join(root, part, f"y_{part}.txt"), dtype=int)
    subj = np.loadtxt(os.path.join(root, part, f"subject_{part}.txt"), dtype=int)
    return X, y, subj


def load_raw_signals(root, part):
    """Har bir oyna 128 ta o'lchov (2,56 s, 50 Hz). Natija: (n, 128, 9)."""
    arrs = []
    for s in SIGNALS:
        path = os.path.join(root, part, "Inertial Signals", f"{s}_{part}.txt")
        arrs.append(np.loadtxt(path))
    return np.stack(arrs, axis=-1)


# ------------------------------------------------- o'zimizning belgilarimiz
def handcrafted_features(raw):
    """Har bir kanal uchun oddiy statistik va chastota belgilari.
    9 kanal x 10 belgi + 3 ta qo'shimcha = 93 ta belgi."""
    feats, names = [], []
    for c, s in enumerate(SIGNALS):
        x = raw[:, :, c]
        spec = np.abs(np.fft.rfft(x, axis=1))[:, 1:]          # doimiy tashkil etuvchisiz
        freqs = np.fft.rfftfreq(x.shape[1], d=1 / 50)[1:]
        cols = {
            "mean": x.mean(1), "std": x.std(1), "min": x.min(1), "max": x.max(1),
            "range": x.max(1) - x.min(1),
            "energy": (x ** 2).mean(1),
            "p25": np.percentile(x, 25, axis=1), "p75": np.percentile(x, 75, axis=1),
            "zero_cross": (np.diff(np.sign(x - x.mean(1, keepdims=True)), axis=1) != 0).sum(1),
            "dom_freq": freqs[spec.argmax(1)],
        }
        for k, v in cols.items():
            feats.append(v); names.append(f"{s}_{k}")
    # tezlanish vektorining moduli (telefon qanday turishidan qat'i nazar)
    mag = np.linalg.norm(raw[:, :, 0:3], axis=2)
    for k, v in {"mean": mag.mean(1), "std": mag.std(1), "max": mag.max(1)}.items():
        feats.append(v); names.append(f"body_acc_mag_{k}")
    return np.column_stack(feats), names


# ---------------------------------------------------------------- modellar
def get_models():
    sc = StandardScaler
    return {
        "k-NN (k=7)": make_pipeline(sc(), KNeighborsClassifier(n_neighbors=7)),
        "Qaror daraxti": DecisionTreeClassifier(max_depth=12, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE),
        "Logistik regressiya": make_pipeline(sc(), LogisticRegression(max_iter=3000, C=1.0)),
        "SVM (RBF)": make_pipeline(sc(), SVC(kernel="rbf", C=10, gamma="scale")),
        "MLP (2 qatlam)": make_pipeline(sc(), MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400,
                                                            early_stopping=True, random_state=RANDOM_STATE)),
    }


def evaluate(models, Xtr, ytr, Xte, yte, tag):
    rows, preds = [], {}
    for name, m in models.items():
        t0 = time.perf_counter(); m.fit(Xtr, ytr); t_fit = time.perf_counter() - t0
        t0 = time.perf_counter(); p = m.predict(Xte); t_pred = (time.perf_counter() - t0) / len(Xte) * 1000
        preds[name] = p
        rows.append({"Tajriba": tag, "Model": name,
                     "Accuracy": accuracy_score(yte, p),
                     "Precision (macro)": precision_score(yte, p, average="macro"),
                     "Recall (macro)": recall_score(yte, p, average="macro"),
                     "F1 (macro)": f1_score(yte, p, average="macro"),
                     "O'qitish vaqti, s": t_fit, "Bashorat, ms/oyna": t_pred})
        print(f"[{tag}] {name:22s} acc={rows[-1]['Accuracy']:.4f}  f1={rows[-1]['F1 (macro)']:.4f}  fit={t_fit:.1f}s")
    return pd.DataFrame(rows), preds


# ---------------------------------------------------------------- grafiklar
def plot_class_distribution(ytr, yte, out):
    labels = [CLASS_UZ[i] for i in range(1, 7)]
    tr = [np.sum(ytr == i) for i in range(1, 7)]
    te = [np.sum(yte == i) for i in range(1, 7)]
    x = np.arange(6)
    plt.figure(figsize=(8, 4.2))
    plt.bar(x - 0.2, tr, 0.4, label="O'qitish to'plami", color="#2F5597")
    plt.bar(x + 0.2, te, 0.4, label="Test to'plami", color="#ED7D31")
    plt.xticks(x, labels, rotation=20); plt.ylabel("Oynalar soni"); plt.legend(frameon=False)
    plt.gca().spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig_classes.png"), dpi=200); plt.close()


def plot_raw_examples(raw, y, out):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5), sharey=True)
    t = np.arange(128) / 50
    for ax, cls in zip(axes.ravel(), range(1, 7)):
        idx = np.where(y == cls)[0][5]
        for c, col, lab in zip(range(6, 9), ["#2F5597", "#ED7D31", "#70AD47"], ["x", "y", "z"]):
            ax.plot(t, raw[idx, :, c], color=col, lw=1, label=lab)
        ax.set_title(CLASS_UZ[cls], fontsize=11)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.supxlabel("Vaqt, s"); fig.supylabel("To'liq tezlanish, g")
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig_raw.png"), dpi=200); plt.close()


def plot_comparison(df, out):
    pv = df.pivot(index="Model", columns="Tajriba", values="F1 (macro)")
    pv = pv.sort_values(pv.columns[0])
    ax = pv.plot.barh(figsize=(8, 4.6), color=["#2F5597", "#ED7D31"], width=0.7)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xlim(0.6, 1.02); ax.set_xlabel("F1-o'lchov (macro)"); ax.set_ylabel("")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig_compare.png"), dpi=200); plt.close()


def plot_confusion(yte, p, title, out, fname):
    cm = confusion_matrix(yte, p)
    labels = [CLASS_UZ[i] for i in range(1, 7)]
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
    ax.set_xticks(range(6), labels, rotation=35, ha="right"); ax.set_yticks(range(6), labels)
    ax.set_xlabel("Bashorat qilingan sinf"); ax.set_ylabel("Haqiqiy sinf"); ax.set_title(title, fontsize=11)
    fig.colorbar(im, fraction=0.046)
    plt.tight_layout(); plt.savefig(os.path.join(out, fname), dpi=200); plt.close()


def plot_importance(rf, names, out, top=15):
    imp = rf.feature_importances_
    idx = np.argsort(imp)[::-1][:top][::-1]
    plt.figure(figsize=(8, 5))
    plt.barh([names[i] for i in idx], imp[idx], color="#2F5597")
    plt.xlabel("Ahamiyat (Gini bo'yicha)")
    plt.gca().spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig_importance.png"), dpi=200); plt.close()


# ---------------------------------------------------------------- asosiy
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="UCI HAR Dataset")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    Xtr, ytr, str_ = load_ready_features(a.data, "train")
    Xte, yte, ste = load_ready_features(a.data, "test")
    print("Tayyor belgilar:", Xtr.shape, Xte.shape,
          "| o'qitishdagi odamlar:", len(set(str_)), "| testdagi odamlar:", len(set(ste)))

    raw_tr = load_raw_signals(a.data, "train")
    raw_te = load_raw_signals(a.data, "test")
    Htr, hnames = handcrafted_features(raw_tr)
    Hte, _ = handcrafted_features(raw_te)
    print("O'zimizning belgilar:", Htr.shape)

    plot_class_distribution(ytr, yte, a.out)
    plot_raw_examples(raw_tr, ytr, a.out)

    dfA, pA = evaluate(get_models(), Xtr, ytr, Xte, yte, "A: 561 ta tayyor belgi")
    modelsB = get_models()
    dfB, pB = evaluate(modelsB, Htr, ytr, Hte, yte, "B: 93 ta o'z belgimiz")
    df = pd.concat([dfA, dfB], ignore_index=True)
    df.round(4).to_csv(os.path.join(a.out, "metrics.csv"), index=False, encoding="utf-8-sig")
    plot_comparison(df, a.out)

    best = dfA.sort_values("F1 (macro)", ascending=False).iloc[0]["Model"]
    plot_confusion(yte, pA[best], f"{best}, 561 ta belgi", a.out, "fig_cm_best.png")
    bestB = dfB.sort_values("F1 (macro)", ascending=False).iloc[0]["Model"]
    plot_confusion(yte, pB[bestB], f"{bestB}, 93 ta o'z belgimiz", a.out, "fig_cm_own.png")
    plot_importance(modelsB["Random Forest"], hnames, a.out)

    rep = classification_report(yte, pA[best], target_names=[CLASS_UZ[i] for i in range(1, 7)], digits=3)
    with open(os.path.join(a.out, "report_best.txt"), "w", encoding="utf-8") as f:
        f.write(f"Eng yaxshi model: {best}\n\n{rep}")
    print(rep)

    # SVM uchun C parametrini odamlar bo'yicha 5 foldli kross-validatsiya bilan tanlash
    cv = []
    for C in [0.1, 1, 10, 100]:
        m = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma="scale"))
        s = cross_val_score(m, Xtr, ytr, groups=str_, cv=GroupKFold(n_splits=5), scoring="f1_macro", n_jobs=-1)
        cv.append({"C": C, "F1 o'rtacha": s.mean(), "F1 std": s.std()})
        print(f"SVM C={C}: {s.mean():.4f} ± {s.std():.4f}")
    pd.DataFrame(cv).round(4).to_csv(os.path.join(a.out, "svm_cv.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
