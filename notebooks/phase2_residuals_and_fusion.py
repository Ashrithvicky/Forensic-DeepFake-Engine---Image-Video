import os
import cv2
import numpy as np
import glob
from tqdm.auto import tqdm
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

# --- Helpers: residual and DCT features ---

def highpass_residual(img_bgr):
    # img_bgr: HxWx3 uint8
    blur = cv2.GaussianBlur(img_bgr, (5,5), 0)
    res = cv2.subtract(img_bgr, blur)
    return res


def dct_block_stats(gray_img, block_size=8):
    h, w = gray_img.shape
    h = (h // block_size) * block_size
    w = (w // block_size) * block_size
    gray_img = gray_img[:h, :w]
    stats = []
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            block = gray_img[i:i+block_size, j:j+block_size].astype(np.float32)
            # perform DCT
            d = cv2.dct(block)
            # take a few low/mid frequency coeffs
            # flatten and compute stats
            stats.append(np.mean(d))
            stats.append(np.std(d))
            stats.append(np.mean(np.abs(d)))
    return np.array(stats)


def extract_features_from_image(path):
    img = cv2.imread(path)
    if img is None:
        raise RuntimeError('Cannot read '+path)
    res = highpass_residual(img)
    gray = cv2.cvtColor(res, cv2.COLOR_BGR2GRAY)
    # global residual energy
    energy = float(np.mean(np.abs(res)))
    # dct stats
    dct_stats = dct_block_stats(gray, block_size=8)
    # reduce dct stats to fixed length (mean, std)
    dct_feat = np.array([dct_stats.mean(), dct_stats.std()])
    # color histogram features (normalized)
    chans = cv2.split(img)
    hist_feats = []
    for c in chans:
        h = cv2.calcHist([c], [0], None, [16], [0,256]).flatten()
        h = h / (h.sum()+1e-9)
        hist_feats.extend(h.tolist())
    feat = np.concatenate(([energy], dct_feat, hist_feats))
    return feat

# paths
real_paths = glob.glob('data/phase1_faces/real/*.jpg')
fake_paths = glob.glob('data/phase1_faces/fake/*.jpg')

# quick sanity
print('Found', len(real_paths), 'real and', len(fake_paths), 'fake')

# build features
X = []
y = []
for p in tqdm(real_paths):
    try:
        f = extract_features_from_image(p)
        X.append(f)
        y.append(0)
    except Exception as e:
        print('err', p, e)
for p in tqdm(fake_paths):
    try:
        f = extract_features_from_image(p)
        X.append(f)
        y.append(1)
    except Exception as e:
        print('err', p, e)

X = np.vstack(X)
y = np.array(y)

# split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# train a small tree-based model (GradientBoosting as simple option)
clf = GradientBoostingClassifier(n_estimators=100, max_depth=5)
clf.fit(X_train, y_train)

# eval
p_val = clf.predict_proba(X_val)[:,1]
print('Residuals-only AUC:', roc_auc_score(y_val, p_val))

# save residuals classifier
os.makedirs('models', exist_ok=True)
joblib.dump(clf, 'models/residuals_gb.pkl')

# --- Fusion: combine baseline CNN scores with residuals classifier score ---
# Assumption: baseline scores are available in a CSV mapping filename->score
# Example CSV format: filename,baseline_fake_prob

import csv
baseline_scores = {}
if os.path.exists('data/baseline_scores.csv'):
    with open('data/baseline_scores.csv','r') as fh:
        reader = csv.reader(fh)
        for row in reader:
            baseline_scores[row[0]] = float(row[1])

# build fusion dataset where baseline score exists
X_fusion = []
y_fusion = []
for idx, path in enumerate(real_paths+fake_paths):
    fname = os.path.basename(path)
    if fname not in baseline_scores:
        continue
    feat = extract_features_from_image(path)
    resid_score = clf.predict_proba(feat.reshape(1,-1))[0,1]
    baseline_score = baseline_scores[fname]
    X_fusion.append([resid_score, baseline_score])
    y_fusion.append(0 if idx < len(real_paths) else 1)

if len(X_fusion) > 0:
    X_fusion = np.array(X_fusion)
    y_fusion = np.array(y_fusion)
    X_trf, X_vlf, y_trf, y_vlf = train_test_split(X_fusion, y_fusion, test_size=0.2, random_state=42, stratify=y_fusion)
    fusion = LogisticRegression()
    fusion.fit(X_trf, y_trf)
    p_f = fusion.predict_proba(X_vlf)[:,1]
    print('Fusion AUC:', roc_auc_score(y_vlf, p_f))
    joblib.dump(fusion, 'models/fusion_lr.pkl')
else:
    print('No baseline scores found. Fusion step skipped. Create data/baseline_scores.csv with frame-level baseline predictions to enable fusion.')

print('Done Phase 2 notebook')