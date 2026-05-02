import os, time, warnings
import numpy as np
import cv2
import matplotlib.pyplot as plt
import pandas as pd

from skimage.feature import hog, local_binary_pattern
from skimage.filters import gabor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, accuracy_score)
import xgboost as xgb
import joblib

warnings.filterwarnings("ignore")

DATASET_ROOT = "/home/mo/faculty_study/4.2-grade/computer_vision/v4_traffic_sign/GTSRB"

CONFIG = {
    "train_csv":  os.path.join(DATASET_ROOT, "Train.csv"),
    "test_csv":   os.path.join(DATASET_ROOT, "Test.csv"),
    "dataset_root": DATASET_ROOT,

    "image_size": (40, 40),       # paper uses 40×40
    "use_hog":   True,
    "use_lss":   True,
    "use_lbp":   True,
    "use_gabor": False,
    "hog_orientations":    9,
    "hog_pixels_per_cell": (5, 5),
    "hog_cells_per_block": (2, 2),
    "lbp_radius":   3,
    "lbp_n_points": 24,
    "lss_patch_size":    3,
    "lss_window_radius": 10,
    "lss_n_angles":      20,
    "lss_n_radial":       4,
    "gabor_frequencies":  [0.1, 0.3],
    "gabor_orientations": 8,
    "shape_n_samples": 64,
    "shape_xgb": dict(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="mlogloss", random_state=42, n_jobs=-1,
    ),
    "recog_xgb": dict(
        n_estimators=600, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.7,
        eval_metric="mlogloss", random_state=42, n_jobs=-1,
    ),

    "max_samples_per_class": None, 
    "show_plots": True,
    "save_dir": ".",  
}
GTSRB_CLASSES = {
     0: "Speed limit 20",      1: "Speed limit 30",
     2: "Speed limit 50",      3: "Speed limit 60",
     4: "Speed limit 70",      5: "Speed limit 80",
     6: "End speed limit 80",  7: "Speed limit 100",
     8: "Speed limit 120",     9: "No passing",
    10: "No passing >3.5t",   11: "Right of way",
    12: "Priority road",      13: "Yield",
    14: "Stop",               15: "No vehicles",
    16: "No vehicles >3.5t",  17: "No entry",
    18: "General caution",    19: "Curve left",
    20: "Curve right",        21: "Double curve",
    22: "Bumpy road",         23: "Slippery road",
    24: "Road narrows",       25: "Road work",
    26: "Traffic signals",    27: "Pedestrians",
    28: "Children crossing",  29: "Bicycles",
    30: "Ice/Snow",           31: "Wild animals",
    32: "End restrictions",   33: "Turn right ahead",
    34: "Turn left ahead",    35: "Ahead only",
    36: "Straight or right",  37: "Straight or left",
    38: "Keep right",         39: "Keep left",
    40: "Roundabout",         41: "End no passing",
    42: "End no passing >3.5t",
}
GTSRB_SHAPES = {
    **{i: "circle"    for i in [0,1,2,3,4,5,6,7,8,9,10,15,16,17,32,41,42]},
    **{i: "triangle"  for i in [11,13,18,19,20,21,22,23,24,25,26,27,28,29,30,31]},
    **{i: "rectangle" for i in [12,33,34,35,36,37,38,39,40]},
    14: "octagon", 
}

def load_gtsrb(cfg):
    root = cfg["dataset_root"]
    limit = cfg["max_samples_per_class"]

    def read_csv(csv_path, split_name):
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        images, labels = [], []
        per_class = {}
        for _, row in df.iterrows():
            cls = int(row["ClassId"])
            if limit:
                per_class.setdefault(cls, 0)
                if per_class[cls] >= limit:
                    continue
                per_class[cls] += 1
            rel_path = str(row["Path"]).replace("\\", "/")
            img_path = os.path.join(root, rel_path)
            img = cv2.imread(img_path)
            if img is None:
                alt = os.path.join(root, os.path.basename(rel_path))
                img = cv2.imread(alt)
            if img is None:
                continue
            try:
                x1,y1,x2,y2 = int(row["Roi.X1"]),int(row["Roi.Y1"]),\
                               int(row["Roi.X2"]),int(row["Roi.Y2"])
                img = img[y1:y2, x1:x2]
            except Exception:
                pass

            img = cv2.resize(img, cfg["image_size"])
            images.append(img)
            labels.append(cls)

        print(f"  [{split_name}] Loaded {len(images)} images, "
              f"{len(set(labels))} classes.")
        return images, np.array(labels, dtype=np.int32)

    X_train, y_train = read_csv(cfg["train_csv"], "Train")
    X_test,  y_test  = read_csv(cfg["test_csv"],  "Test")
    return X_train, X_test, y_train, y_test

def hsv_segment(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    m_r1 = cv2.inRange(hsv, (0,  25, 30), (12,  250, 200))
    m_r2 = cv2.inRange(hsv, (150,25, 30), (180, 250, 200))
    m_red  = cv2.bitwise_or(m_r1, m_r2)
    m_blue = cv2.inRange(hsv, (95, 70, 56), (130, 250, 128))

    img_f = img_bgr.astype(np.float32)
    R,G,B = img_f[:,:,2], img_f[:,:,1], img_f[:,:,0]
    achromatic = (np.abs(R-G)+np.abs(G-B)+np.abs(B-R)) / 60.0  # D=20
    m_white = (achromatic < 1).astype(np.uint8) * 255

    mask = cv2.bitwise_or(m_red, cv2.bitwise_or(m_blue, m_white))
    k = np.ones((3,3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
    return mask

def distance_to_borders(mask, n=64):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.zeros(n)
    cnt = max(cnts, key=cv2.contourArea).squeeze()
    if cnt.ndim == 1:
        cnt = cnt[np.newaxis,:]
    idx = np.linspace(0, len(cnt)-1, n, dtype=int)
    pts = cnt[idx]
    x,y,w,h = cv2.boundingRect(cnt)
    if w==0 or h==0:
        return np.zeros(n)
    dx = np.minimum(pts[:,0]-x, (x+w)-pts[:,0]) / w
    dy = np.minimum(pts[:,1]-y, (y+h)-pts[:,1]) / h
    return np.minimum(dx, dy)

def shape_feature(img_bgr, n=64):
    mask = hsv_segment(img_bgr)
    return distance_to_borders(mask, n)

def feat_hog(img, cfg):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return hog(gray,
               orientations=cfg["hog_orientations"],
               pixels_per_cell=cfg["hog_pixels_per_cell"],
               cells_per_block=cfg["hog_cells_per_block"],
               block_norm="L2-Hys", feature_vector=True)

def feat_lbp(img, cfg):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lbp  = local_binary_pattern(gray, cfg["lbp_n_points"],
                                 cfg["lbp_radius"], method="uniform")
    n_bins = cfg["lbp_n_points"] + 2
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins,
                           range=(0, n_bins), density=True)
    return hist

def feat_lss(img, cfg):
    gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w   = gray.shape
    pr, wr = cfg["lss_patch_size"], cfg["lss_window_radius"]
    na, nr = cfg["lss_n_angles"],   cfg["lss_n_radial"]
    cy, cx = h//2, w//2

    p = gray[max(0,cy-pr):min(h,cy+pr+1),
             max(0,cx-pr):min(w,cx+pr+1)]
    win = gray[max(0,cy-wr):min(h,cy+wr+1),
               max(0,cx-wr):min(w,cx+wr+1)]

    if p.size == 0 or win.size < p.size:
        return np.zeros(na * nr)

    res = cv2.matchTemplate(win, p, cv2.TM_CCOEFF_NORMED)
    if res.size == 0:
        return np.zeros(na * nr)

    rh, rw = res.shape
    ys, xs = np.mgrid[0:rh, 0:rw]
    dy, dx = ys - rh//2, xs - rw//2
    angles = (np.arctan2(dy, dx) + np.pi) / (2*np.pi)
    radii  = np.sqrt(dx**2+dy**2) / (np.sqrt((rh//2)**2+(rw//2)**2)+1e-6)

    feat   = np.zeros(na * nr)
    ab = np.floor(angles * na).astype(int).clip(0, na-1)
    rb = np.floor(radii  * nr).astype(int).clip(0, nr-1)
    for a,r,v in zip(ab.ravel(), rb.ravel(), res.ravel()):
        idx = r*na + a
        feat[idx] = max(feat[idx], v)
    return feat

def feat_gabor(img, cfg):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)/255.
    out  = []
    for freq in cfg["gabor_frequencies"]:
        for k in range(cfg["gabor_orientations"]):
            theta = k * np.pi / cfg["gabor_orientations"]
            fr, _ = gabor(gray, frequency=freq, theta=theta)
            out += [fr.mean(), fr.std()]
    return np.array(out)

def extract_features(img, cfg):
    parts = []
    if cfg["use_hog"]:   parts.append(feat_hog(img, cfg))
    if cfg["use_lss"]:   parts.append(feat_lss(img, cfg))
    if cfg["use_lbp"]:   parts.append(feat_lbp(img, cfg))
    if cfg["use_gabor"]: parts.append(feat_gabor(img, cfg))
    return np.concatenate(parts)


def build_matrix(images, cfg, stage="recog"):
    out, n = [], len(images)
    for i, img in enumerate(images):
        if (i+1) % 500 == 0 or i == n-1:
            print(f"  {stage}: {i+1}/{n}", end="\r")
        if stage == "shape":
            out.append(shape_feature(img, cfg["shape_n_samples"]))
        else:
            out.append(extract_features(img, cfg))
    print()
    return np.array(out, dtype=np.float32)

def train_xgb(X, y, params, tag):
    n_cls = len(np.unique(y))
    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=n_cls,
        **params
    )
    t0 = time.time()
    model.fit(X, y)
    print(f"  [{tag}] trained in {time.time()-t0:.1f}s")
    return model

def evaluate(model, X, y, class_names, title):
    t0 = time.time()
    pred = model.predict(X)
    ms   = (time.time()-t0)*1000/len(X)
    acc  = accuracy_score(y, pred)

    print(f"\n{'═'*58}")
    print(f"  {title}")
    print(f"{'═'*58}")
    print(f"  Accuracy              : {acc*100:.2f}%")
    print(f"  Avg inference / image : {ms:.2f} ms")
    print()
    shown = list(range(min(15, len(class_names))))
    shown_names = [class_names[i] for i in shown]
    mask = np.isin(y, shown) & np.isin(pred, shown)
    if mask.sum() > 0:
        print(classification_report(y[mask], pred[mask],
                                    labels=shown,
                                    target_names=shown_names,
                                    zero_division=0))
    return pred, acc

def plot_cm(y_true, y_pred, class_names, title, top_n=20):
    from collections import Counter
    top_ids = [c for c,_ in Counter(y_true).most_common(top_n)]
    mask = np.isin(y_true, top_ids)
    names = [class_names[i] for i in sorted(top_ids)]

    cm   = confusion_matrix(y_true[mask], y_pred[mask], labels=sorted(top_ids))
    fig, ax = plt.subplots(figsize=(14, 11))
    disp = ConfusionMatrixDisplay(cm, display_labels=names)
    disp.plot(ax=ax, colorbar=True, xticks_rotation=45)
    ax.set_title(f"{title} (top {top_n} classes)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(CONFIG["save_dir"], f"cm_{title.replace(' ','_')}.png")
    plt.savefig(out, dpi=150); plt.show()
    print(f"  Saved → {out}")

def plot_importance(model, n=20, title="Feature Importance"):
    imp = model.feature_importances_
    idx = np.argsort(imp)[-n:]
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(idx)), imp[idx], color="steelblue")
    plt.yticks(range(len(idx)), [f"f{i}" for i in idx], fontsize=8)
    plt.xlabel("Importance"); plt.title(title, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(CONFIG["save_dir"], "feature_importance.png")
    plt.savefig(out, dpi=150); plt.show()
    print(f"  Saved → {out}")

def plot_samples(images, y_true, y_pred, class_names, n=15):
    wrong_idx = np.where(y_true != y_pred)[0]
    right_idx = np.where(y_true == y_pred)[0]

    sample = (list(np.random.choice(right_idx, min(8, len(right_idx)), replace=False)) +
              list(np.random.choice(wrong_idx, min(7, len(wrong_idx)), replace=False)))
    np.random.shuffle(sample)

    cols = 5; rows = (len(sample) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
    axes = axes.ravel()
    for i, ax in enumerate(axes):
        if i < len(sample):
            j  = sample[i]
            rgb = cv2.cvtColor(images[j], cv2.COLOR_BGR2RGB)
            ax.imshow(rgb)
            ok    = y_true[j] == y_pred[j]
            color = "green" if ok else "red"
            ax.set_title(
                f"T:{class_names[y_true[j]][:12]}\nP:{class_names[y_pred[j]][:12]}",
                fontsize=7, color=color)
        ax.axis("off")
    plt.suptitle("Sample Predictions — green=✓  red=✗", fontsize=11)
    plt.tight_layout()
    out = os.path.join(CONFIG["save_dir"], "sample_predictions.png")
    plt.savefig(out, dpi=150); plt.show()
    print(f"  Saved → {out}")

def plot_class_accuracy(y_true, y_pred, class_names):
    accs = {}
    for cls in np.unique(y_true):
        mask = y_true == cls
        accs[cls] = accuracy_score(y_true[mask], y_pred[mask])
    sorted_ids  = sorted(accs, key=accs.get)
    sorted_accs = [accs[i] for i in sorted_ids]
    sorted_names= [class_names[i][:20] for i in sorted_ids]

    plt.figure(figsize=(12, 10))
    bars = plt.barh(range(len(sorted_ids)), sorted_accs,
                    color=["#d9534f" if a < 0.8 else "#5cb85c" for a in sorted_accs])
    plt.yticks(range(len(sorted_ids)), sorted_names, fontsize=8)
    plt.xlabel("Accuracy"); plt.xlim(0, 1.05)
    plt.axvline(x=0.9, color="orange", linestyle="--", label="90% threshold")
    plt.legend(); plt.title("Per-Class Accuracy", fontweight="bold")
    plt.tight_layout()
    out = os.path.join(CONFIG["save_dir"], "per_class_accuracy.png")
    plt.savefig(out, dpi=150); plt.show()
    print(f"  Saved → {out}")

class TrafficSignSystem:
    def __init__(self, shape_model, recog_model, scaler, cfg):
        self.shape_model = shape_model
        self.recog_model = recog_model
        self.scaler      = scaler
        self.cfg         = cfg

    def predict(self, img_bgr):
        img   = cv2.resize(img_bgr, self.cfg["image_size"])
        # Shape
        sf    = shape_feature(img, self.cfg["shape_n_samples"])
        shape_id = self.shape_model.predict([sf])[0]
        shape_lbl= ["circle","triangle","rectangle","octagon"][shape_id]
        # Recognition
        rf    = extract_features(img, self.cfg)
        rf    = self.scaler.transform([rf])
        cls_id= self.recog_model.predict(rf)[0]
        proba = self.recog_model.predict_proba(rf)[0]
        return shape_lbl, GTSRB_CLASSES[cls_id], float(proba[cls_id])

# ═══════════════════════════════════════════════════════════
#  9. MAIN
# ═══════════════════════════════════════════════════════════

def main():
    cfg = CONFIG
    class_names = [GTSRB_CLASSES[i] for i in range(43)]

    print("\n" + "═"*58)
    print("  Traffic Sign Detection & Recognition — GTSRB + XGBoost")
    print("═"*58)

    # ── 1. Load ────────────────────────────────────────────────
    print("\n[1/7] Loading GTSRB dataset...")
    X_tr, X_te, y_tr, y_te = load_gtsrb(cfg)

    # ── 2. Shape stage ─────────────────────────────────────────
    print("\n[2/7] Shape classification (DtB + XGBoost)...")
    shape_tr = np.array([GTSRB_SHAPES.get(y, 0) for y in y_tr])
    shape_te = np.array([GTSRB_SHAPES.get(y, 0) for y in y_te])
    shape_le = LabelEncoder()
    shape_le.fit(["circle","triangle","rectangle","octagon"])
    sy_tr = shape_le.transform(shape_tr)
    sy_te = shape_le.transform(shape_te)

    print("  Extracting DtB features (train)...")
    X_sh_tr = build_matrix(X_tr, cfg, "Shape-train")
    print("  Extracting DtB features (test)...")
    X_sh_te = build_matrix(X_te, cfg, "Shape-test")

    shape_model = train_xgb(X_sh_tr, sy_tr, cfg["shape_xgb"], "Shape")
    sh_pred, sh_acc = evaluate(shape_model, X_sh_te, sy_te,
                               list(shape_le.classes_), "Shape Classification")

    # ── 3. Recognition features ────────────────────────────────
    active = [f for f,k in [("HOG","use_hog"),("LSS","use_lss"),
                              ("LBP","use_lbp"),("Gabor","use_gabor")] if cfg[k]]
    print(f"\n[3/7] Extracting recognition features: {' + '.join(active)}...")
    print("  Train set:")
    X_rec_tr = build_matrix(X_tr, cfg, "Recog-train")
    print("  Test set:")
    X_rec_te = build_matrix(X_te, cfg, "Recog-test")
    print(f"  Feature vector size: {X_rec_tr.shape[1]}")

    # ── 4. Scale ───────────────────────────────────────────────
    print("\n[4/7] Scaling features...")
    scaler = StandardScaler()
    X_rec_tr = scaler.fit_transform(X_rec_tr)
    X_rec_te = scaler.transform(X_rec_te)

    # ── 5. Train recognition XGBoost ──────────────────────────
    print("\n[5/7] Training recognition XGBoost (43 classes)...")
    recog_model = train_xgb(X_rec_tr, y_tr, cfg["recog_xgb"], "Recognition")
    y_pred, acc = evaluate(recog_model, X_rec_te, y_te,
                           class_names, "Recognition Results")

    # ── 6. Save models ─────────────────────────────────────────
    print("\n[6/7] Saving models...")
    joblib.dump(recog_model,  os.path.join(cfg["save_dir"], "recog_model.pkl"))
    joblib.dump(shape_model,  os.path.join(cfg["save_dir"], "shape_model.pkl"))
    joblib.dump(scaler,       os.path.join(cfg["save_dir"], "scaler.pkl"))
    print("  Saved: recog_model.pkl, shape_model.pkl, scaler.pkl")

    # ── 7. Plots ───────────────────────────────────────────────
    if cfg["show_plots"]:
        print("\n[7/7] Generating plots...")
        plot_cm(y_te, y_pred, class_names, "Traffic Sign Recognition", top_n=20)
        plot_importance(recog_model, n=25,
                        title=f"Feature Importance ({'+'.join(active)})")
        plot_samples(X_te, y_te, y_pred, class_names)
        plot_class_accuracy(y_te, y_pred, class_names)

    print(f"\n  ✅  Final Recognition Accuracy: {acc*100:.2f}%")
    print(f"  ✅  Shape Classification Accuracy: {sh_acc*100:.2f}%\n")

    return TrafficSignSystem(shape_model, recog_model, scaler, cfg)


if __name__ == "__main__":
    system = main()

    # ── Quick test on a single image ──────────────────────────
    # img = cv2.imread("my_sign.jpg")
    # shape, label, conf = system.predict(img)
    # print(f"Shape: {shape} | Class: {label} | Confidence: {conf:.2%}")
