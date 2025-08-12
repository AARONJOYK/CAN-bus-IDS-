
# requirments

!pip install -q tensorflow scikit-learn pandas matplotlib seaborn joblib

import os, re, joblib, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
warnings.filterwarnings("ignore")

from google.colab import files
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, Dropout, LayerNormalization, Add, MultiHeadAttention,
    GlobalAveragePooling1D, Embedding
)
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical
tf.get_logger().setLevel('ERROR')

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# 1) Upload training CSVs
uploaded = files.upload()

dataset_files = {
    "Accelerated attack D": "Accelerated attack D.csv",
    "Accelerated attack R": "Accelerated attack R.csv",
    "Fuzzy attack": "Fuzzy attack.csv",
    "Multinode attack": "Multinode attack.csv",
    "Normal": "Normal.csv",
    "Speedometer MA": "Speedometer MA.csv"
}

# Load
datasets = []
for name, fname in dataset_files.items():
    if os.path.exists(fname):
        df_part = pd.read_csv(fname)
        datasets.append(df_part)
    else:
        print(f"Skipping missing file: {fname}")

df = pd.concat(datasets, ignore_index=True)
print("Merged training shape:", df.shape)


# 2) Feature engineering

def parse_data(data_str):
    hex_bytes = re.findall(r'[0-9A-Fa-f]{2}', str(data_str))
    return [int(b, 16) for b in hex_bytes[:8]] + [0] * (8 - len(hex_bytes[:8]))

def extract_can_id(data_str):
    hex_bytes = re.findall(r'[0-9A-Fa-f]{2}', str(data_str))
    return int(hex_bytes[0], 16) if hex_bytes else 0

if "Timestamps" in df.columns and "Timestamp" not in df.columns:
    df = df.rename(columns={"Timestamps": "Timestamp"})

df["Parsed_Data"] = df["Data"].apply(parse_data)
df["CAN_ID"] = df["Data"].apply(extract_can_id).astype(float)

# Make sure Timestamp exists and numeric
df["Timestamp"] = pd.to_numeric(df["Timestamp"], errors="coerce").fillna(method="ffill").fillna(0.0)

# Δt and normalizations (train stats)
df["Time_Delta"] = df["Timestamp"].diff().fillna(0.0)
train_delta_max = df["Time_Delta"].abs().max() if df["Time_Delta"].abs().max() > 0 else 1.0
df["Time_Delta"] = df["Time_Delta"] / train_delta_max

# Normalize CAN_ID
df["CAN_ID"] = df["CAN_ID"] / 2047.0

#window length
SEQ_LEN = 200
df["CAN_ID_Entropy"] = (
    df["CAN_ID"].rolling(window=SEQ_LEN, min_periods=1)
      .apply(lambda x: len(set(x)) / max(len(x), 1), raw=True)
      .fillna(0.0)
)

# Labels
le = LabelEncoder()
df["Label"] = le.fit_transform(df["Type"])
num_classes = len(le.classes_)
print("Classes:", list(le.classes_))

# 3) Build sequences (X, y)
features = np.column_stack([
    np.array(df["Parsed_Data"].tolist()), 
    df["CAN_ID"].to_numpy().reshape(-1, 1), 
    df["Time_Delta"].to_numpy().reshape(-1, 1), 
    df["CAN_ID_Entropy"].to_numpy().reshape(-1, 1) 
])  

labels = df["Label"].to_numpy()

X, y = [], []
for i in range(len(features) - SEQ_LEN):
    X.append(features[i:i+SEQ_LEN])
    y.append(labels[i+SEQ_LEN])  
X = np.array(X, dtype=np.float32) 
y = to_categorical(np.array(y), num_classes=num_classes) 

print("Sequence data shape:", X.shape, y.shape)


# 4) Split & oversample

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)

def oversample_class(Xa, ya, class_idx, factor=2):
    if class_idx is None or class_idx < 0 or factor <= 1:
        return Xa, ya
    mask = (np.argmax(ya, axis=1) == class_idx)
    cnt = np.sum(mask)
    if cnt == 0:
        return Xa, ya
    X_extra = np.repeat(Xa[mask], repeats=factor-1, axis=0)
    y_extra = np.repeat(ya[mask], repeats=factor-1, axis=0)
    return np.concatenate([Xa, X_extra], axis=0), np.concatenate([ya, y_extra], axis=0)

class_to_idx = {name: i for i, name in enumerate(le.classes_)}
X_train, y_train = oversample_class(X_train, y_train, class_to_idx.get("Multinode attack", -1), factor=4)
X_train, y_train = oversample_class(X_train, y_train, class_to_idx.get("Accelerated attack D", -1), factor=2)

# Recompute class weights after oversampling
y_train_int = np.argmax(y_train, axis=1)
cls_weights = compute_class_weight(
    class_weight="balanced", classes=np.unique(y_train_int), y=y_train_int
)
class_weights = dict(enumerate(cls_weights))


# 5) Model: Positional Emb + Transformer + Focal Loss

class PositionalEmbedding(tf.keras.layers.Layer):
    def __init__(self, seq_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.d_model = d_model
        self.pos_emb = Embedding(input_dim=seq_len, output_dim=d_model)

    def call(self, x):
        positions = tf.range(start=0, limit=self.seq_len, delta=1)
        pos = self.pos_emb(positions)             
        pos = tf.expand_dims(pos, axis=0)         
        return x + pos

def transformer_encoder(inputs, head_size=128, num_heads=8, ff_dim=256, dropout=0.3):

    x = MultiHeadAttention(num_heads=num_heads, key_dim=head_size)(inputs, inputs)
    x = Dropout(dropout)(x)
    x = Add()([x, inputs])
    x = LayerNormalization(epsilon=1e-6)(x)
    ff = Dense(ff_dim, activation="relu")(x)
    ff = Dense(head_size)(ff)
    ff = Dropout(dropout)(ff)
    x = Add()([x, ff])
    x = LayerNormalization(epsilon=1e-6)(x)
    return x

def categorical_focal_loss(gamma=2.0, alpha=None, epsilon=1e-7):
    alpha = tf.constant(alpha, dtype=tf.float32) if alpha is not None else None
    def loss(y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        ce = -y_true * tf.math.log(y_pred)
        if alpha is not None:
            ce = ce * alpha
        modulating = tf.pow(1.0 - y_pred, gamma)
        fl = modulating * ce
        return tf.reduce_sum(fl, axis=-1)
    return loss


alpha_vec = np.ones(num_classes, dtype=np.float32)
for k, v in class_weights.items():
    alpha_vec[k] = v
alpha_vec = alpha_vec / np.mean(alpha_vec)

d_model = 128
inp = Input(shape=(SEQ_LEN, 11))
x = Dense(d_model)(inp)
x = PositionalEmbedding(seq_len=SEQ_LEN, d_model=d_model)(x)
x = transformer_encoder(x, head_size=d_model, num_heads=8, ff_dim=256, dropout=0.3)
x = transformer_encoder(x, head_size=d_model, num_heads=8, ff_dim=256, dropout=0.3)
x = transformer_encoder(x, head_size=d_model, num_heads=8, ff_dim=256, dropout=0.3)
x = GlobalAveragePooling1D()(x)
x = Dropout(0.4)(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.4)(x)
out = Dense(num_classes, activation="softmax")(x)

model = Model(inputs=inp, outputs=out)
model.compile(optimizer="adam",
              loss=categorical_focal_loss(gamma=2.0, alpha=alpha_vec),
              metrics=["accuracy"])
model.summary()


# 6) Train

early_stop = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=60,
    batch_size=64,
    callbacks=[early_stop],
    verbose=2
)

# Plot accuracy
plt.plot(history.history["accuracy"], label="Train Acc")
plt.plot(history.history["val_accuracy"], label="Val Acc")
plt.title("Transformer IDS (Acc)")
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.legend(); plt.grid(True); plt.show()

# 7)Evaluate on test

print("Upload test.csv for evaluation…")
uploaded = files.upload()
test_df = pd.read_csv("test.csv")

if "Timestamps" in test_df.columns and "Timestamp" not in test_df.columns:
    test_df = test_df.rename(columns={"Timestamps": "Timestamp"})
test_df = test_df[test_df["Type"].isin(le.classes_)].reset_index(drop=True)


test_df["Parsed_Data"]  = test_df["Data"].apply(parse_data)
test_df["CAN_ID"]       = test_df["Data"].apply(extract_can_id).astype(float) / 2047.0
test_df["Timestamp"]    = pd.to_numeric(test_df["Timestamp"], errors="coerce").fillna(method="ffill").fillna(0.0)
test_df["Time_Delta"]   = test_df["Timestamp"].diff().fillna(0.0) / train_delta_max
test_df["CAN_ID_Entropy"] = (
    test_df["CAN_ID"].rolling(window=SEQ_LEN, min_periods=1)
    .apply(lambda x: len(set(x)) / max(len(x), 1), raw=True)
    .fillna(0.0)
)

test_features = np.column_stack([
    np.array(test_df["Parsed_Data"].tolist()),
    test_df["CAN_ID"].to_numpy().reshape(-1, 1),
    test_df["Time_Delta"].to_numpy().reshape(-1, 1),
    test_df["CAN_ID_Entropy"].to_numpy().reshape(-1, 1)
])

test_labels = le.transform(test_df["Type"].to_numpy())

X_test, y_test = [], []
for i in range(len(test_features) - SEQ_LEN):
    X_test.append(test_features[i:i+SEQ_LEN])
    y_test.append(test_labels[i+SEQ_LEN])

X_test = np.array(X_test, dtype=np.float32)
y_test = np.array(y_test)
y_test_cat = to_categorical(y_test, num_classes=num_classes)

# Evaluate
test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\nTest Accuracy: {test_acc:.4f}")

y_pred_proba = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_proba, axis=1)

print("\n Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_, digits=4))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=le.classes_, yticklabels=le.classes_, cmap="Blues")
plt.title("Confusion Matrix (Transformer IDS)")
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.show()


