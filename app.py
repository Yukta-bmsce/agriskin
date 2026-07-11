# app.py - AgriSkin UI (paste this entire file)
import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from io import BytesIO

# Optional plotting / ROC libs (guarded)
try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except Exception:
    MATPLOTLIB_AVAILABLE = False

try:
    from sklearn.metrics import roc_curve, auc, confusion_matrix
    from sklearn.preprocessing import label_binarize
    SKLEARN_AVAILABLE = True
except Exception:
    SKLEARN_AVAILABLE = False

# Page config
st.set_page_config(page_title="AgriSkin", layout="wide")

# -----------------------
# Styling
# -----------------------
st.markdown(
    """
    <style>
    body {background-color: #0E1117;}
    .pred-card {
        background-color: #1E2130;
        padding: 20px;
        border-radius: 12px;
        margin-bottom: 20px;
        color: white;
    }
    .heading { font-size: 40px; font-weight: 700; color: #F7F7F7; }
    .sub { font-size: 18px; color: #BBBBBB; }
    .small-note { font-size:13px; color:#9EA7B3; }
    hr { border: none; border-top: 1px solid #2b2f36; margin: 12px 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------
# Labels and metadata
# -----------------------
class_names = [
    "Eczema", "Melanoma", "Atopic Dermatitis", "Basal Cell Carcinoma (BCC)",
    "Melanocytic Nevi (NV)", "Benign Keratosis-like Lesions (BKL)",
    "Psoriasis / Lichen Planus", "Seborrheic Keratoses",
    "Fungal (Tinea/Ringworm/Candidiasis)", "Squamous Cell Carcinoma (SCC)"
]
NUM_CLASSES = len(class_names)

label_info = {
    "Eczema": ("Skin irritation", "Organophosphates, Carbamates"),
    "Melanoma": ("Skin cancer", "Arsenic fertilizers, Glyphosate"),
    "Atopic Dermatitis": ("Allergic inflammation", "Pesticide vapors, Parathion"),
    "Basal Cell Carcinoma (BCC)": ("Non-melanoma skin cancer", "Arsenic fertilizers"),
    "Melanocytic Nevi (NV)": ("Mole overgrowth", "Chronic pesticide exposure"),
    "Benign Keratosis-like Lesions (BKL)": ("Benign growth", "Chemical irritants"),
    "Psoriasis / Lichen Planus": ("Autoimmune flare", "Glyphosate, Paraquat"),
    "Seborrheic Keratoses": ("Non-cancerous growth", "Nitrogen fertilizers"),
    "Fungal (Tinea/Ringworm/Candidiasis)": ("Fungal infection", "Pesticide burns + moisture"),
    "Squamous Cell Carcinoma (SCC)": ("Cancer of squamous cells", "Arsenic pesticides + UV"),
}

model_metrics = {
    "EfficientNetB0": {"accuracy": 0.86, "f1": 0.84},
    "ResNet50": {"accuracy": 0.82, "f1": 0.80},
    "EfficientNetV2B0": {"accuracy": 0.89, "f1": 0.87},
}

# -----------------------
# Load models (safe)
# -----------------------
@st.cache_resource
def get_model(name):
    """Load only the requested model and cache it."""
    try:
        mapping = {
            "EfficientNetB0":"EfficientNetB0_model.h5",
            "ResNet50":"ResNet50_model.h5",
            "EfficientNetV2B0":"EfficientNetV2B0_model.h5",
        }
        return tf.keras.models.load_model(mapping[name])
    except Exception as e:
        st.error(f"Error loading {name}: {e}")
        return None


# -----------------------
# Helpers
# -----------------------
def prepare(img: Image.Image, size):
    img = img.resize(size)
    arr = np.array(img) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return np.expand_dims(arr.astype(np.float32), axis=0)

def predict_proba(model, arr):
    if model is None:
        return np.ones((NUM_CLASSES,)) / NUM_CLASSES
    pred = model.predict(arr)
    if pred.ndim == 1:
        # fallback
        return np.ones((NUM_CLASSES,)) / NUM_CLASSES
    return pred[0]

def predict(model, arr):
    probs = predict_proba(model, arr)
    idx = int(np.argmax(probs))
    return class_names[idx], float(probs[idx]), probs

def plot_model_confidences(models, confidences):
    if not MATPLOTLIB_AVAILABLE:
        st.warning("matplotlib is not installed — install it to see charts (`pip install matplotlib`).")
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#0E1117")
    neon_colors = ["#39FF14", "#00E5FF", "#FF00FF"]
    bars = ax.bar(models, confidences, color=neon_colors, edgecolor="white", linewidth=2)
    ax.set_title("Model Confidence Comparison", color="white")
    ax.set_ylabel("Confidence (%)", color="white")
    ax.tick_params(colors="white")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", color="white")
    plt.tight_layout()
    return fig

def plot_roc_curves(models_probs: dict, y_true: np.ndarray):
    if not MATPLOTLIB_AVAILABLE:
        st.warning("matplotlib is not installed — install it to see ROC charts (`pip install matplotlib`).")
        return None
    if not SKLEARN_AVAILABLE:
        st.warning("scikit-learn not installed — install it to compute ROC (`pip install scikit-learn`).")
        return None

    # Convert y_true to binarized form if needed
    if y_true.ndim == 1:
        y_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))
    else:
        y_bin = y_true

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#0E1117")
    ax.tick_params(colors="white")
    ax.set_title("ROC — micro-avg per model", color="white")
    ax.set_xlabel("False Positive Rate", color="white")
    ax.set_ylabel("True Positive Rate", color="white")

    for name, probs in models_probs.items():
        try:
            fpr, tpr, _ = roc_curve(y_bin.ravel(), probs.ravel())
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={roc_auc:.2f})")
        except Exception as e:
            st.warning(f"Could not compute ROC for {name}: {e}")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig

def plot_confusion_matrices(models_probs: dict, y_true: np.ndarray, normalize: bool = False):
    """
    Plot side-by-side confusion matrices for each model in models_probs.
    models_probs: dict mapping model name -> probs array of shape (n_samples, NUM_CLASSES)
    y_true: array-like of true labels (n_samples,)
    """
    if not MATPLOTLIB_AVAILABLE:
        st.warning("matplotlib is not installed — install it to see confusion matrices (`pip install matplotlib`).")
        return None
    if not SKLEARN_AVAILABLE:
        st.warning("scikit-learn not installed — install it to compute confusion matrices (`pip install scikit-learn`).")
        return None

    # Prepare predictions
    preds = {}
    for name, probs in models_probs.items():
        try:
            pred_labels = np.argmax(probs, axis=1)
            preds[name] = pred_labels
        except Exception as e:
            st.warning(f"Could not get predictions from probabilities for {name}: {e}")

    n = len(preds)
    if n == 0:
        return None

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]
    fig.patch.set_facecolor("#0E1117")

    for ax, (name, pred_labels) in zip(axes, preds.items()):
        cm = confusion_matrix(y_true, pred_labels)
        if normalize:
            with np.errstate(all='ignore'):
                cm_sum = cm.sum(axis=1, keepdims=True)
                cm = np.divide(cm, cm_sum, where=cm_sum != 0)
        im = ax.imshow(cm, interpolation='nearest')
        ax.set_title(f"Confusion — {name}", color="white")
        ax.set_xlabel('Predicted', color='white')
        ax.set_ylabel('True', color='white')
        ax.set_xticks(np.arange(NUM_CLASSES))
        ax.set_yticks(np.arange(NUM_CLASSES))
        ax.set_xticklabels(range(NUM_CLASSES), rotation=90)
        ax.set_yticklabels(range(NUM_CLASSES))
        ax.tick_params(colors='white')

        # annotate counts
        thresh = cm.max() / 2. if cm.size and cm.max() != 0 else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                if normalize:
                    txt = f"{val:.2f}"
                else:
                    txt = f"{int(val)}"
                ax.text(j, i, txt, ha="center", va="center",
                        color="white" if val > thresh else "white")

    plt.tight_layout()
    return fig

# -----------------------
# UI layout
# -----------------------
st.markdown("<h1 class='heading' style='text-align:center;'>AgriSkin</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub' style='text-align:center;'>Detect the disease, understand the cause, and compare deep learning models</p>", unsafe_allow_html=True)
st.write("")

left, right = st.columns([1.2, 2], gap="large")

with left:
    st.header("Upload")
    image_file = st.file_uploader("Choose image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    model_choice = st.selectbox(
        "Mode",
        ["EfficientNetB0", "ResNet50", "EfficientNetV2B0", "Compare All", "Graph Comparison"]
    )

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("### ROC plotting (optional)", unsafe_allow_html=True)
    st.markdown("<div class='small-note'>Upload a .npz containing y_true and probs arrays to plot ROC curves (see notes below).</div>", unsafe_allow_html=True)
    roc_upload = st.file_uploader("Upload .npz (y_true + probs_* arrays)", type=["npz"], key="roc")

    if image_file:
        img = Image.open(image_file).convert("RGB")
        st.image(img, use_column_width=True)

with right:
    st.header("Results")

    if not image_file:
        st.info("Upload an image to get predictions.")
    else:
        st.markdown("<div class='pred-card'>", unsafe_allow_html=True)

        # Single-model mode
        if model_choice in ["EfficientNetB0", "ResNet50", "EfficientNetV2B0"]:
            size = (240, 240) if model_choice == "EfficientNetB0" else (224, 224)
            model_obj = get_model("EfficientNetB0") if model_choice == "EfficientNetB0" else get_model("ResNet50") if model_choice == "ResNet50" else get_model("EfficientNetV2B0")
            label, conf, probs = predict(model_obj, prepare(img, size))
            meaning, cause = label_info[label]

            st.markdown(f"""
### 🧾 Prediction  
**Disease:** {label}  
**Meaning:** {meaning}  
**Likely Caused By:** {cause}

### 📊 Model Performance  
Accuracy: **{model_metrics[model_choice]['accuracy']*100:.2f}%**  
F1 Score: **{model_metrics[model_choice]['f1']*100:.2f}%**

### 🎯 Confidence  
**{conf*100:.2f}%**
""")

        # Compare all (textual)
        elif model_choice == "Compare All":
            st.write("### 🔍 Model Comparison (details)")
            results = {
                "EfficientNetB0": predict(get_model("EfficientNetB0"), prepare(img, (240, 240))),
                "ResNet50": predict(get_model("ResNet50"), prepare(img, (224, 224))),
                "EfficientNetV2B0": predict(get_model("EfficientNetV2B0"), prepare(img, (224, 224))),
            }
            for m, (lbl, conf, probs) in results.items():
                meaning, cause = label_info[lbl]
                st.markdown(f"""
**🔹 {m}**  
- **Disease:** {lbl}  
- **Meaning:** {meaning}  
- **Likely Caused By:** {cause}  
- **Accuracy:** {model_metrics[m]['accuracy']*100:.2f}%  
- **F1 Score:** {model_metrics[m]['f1']*100:.2f}%  
- **Confidence:** {conf*100:.2f}%  
---""")

        # Graph Comparison (separate graph-only mode)
        elif model_choice == "Graph Comparison":
            st.write("### 🌈 Model Confidence Graph (neon)")

            eff_pred = predict(get_model("EfficientNetB0"), prepare(img, (240, 240)))
            res_pred = predict(get_model("ResNet50"), prepare(img, (224, 224)))
            v2_pred = predict(get_model("EfficientNetV2B0"), prepare(img, (224, 224)))

            results = {
                "EfficientNetB0": eff_pred,
                "ResNet50": res_pred,
                "EfficientNetV2B0": v2_pred,
            }
            models = list(results.keys())
            confidences = [conf * 100 for (_, conf, _) in results.values()]

            # Two columns: left = bar, right = optional ROC (if .npz uploaded)
            col_l, col_r = st.columns([1, 1])

            fig_bar = plot_model_confidences(models, confidences)
            if fig_bar is not None:
                col_l.pyplot(fig_bar)

            # ROC + Confusion side (optional)
            if roc_upload is None:
                col_r.info("Upload a .npz containing `y_true`, `probs_eff`, `probs_res`, `probs_v2` to show ROC curves and confusion matrices here.")
            else:
                try:
                    npz = np.load(BytesIO(roc_upload.read()))
                    if "y_true" not in npz:
                        col_r.error("`y_true` missing in .npz file.")
                    else:
                        y_true = np.array(npz["y_true"]).squeeze()
                        models_probs = {}
                        if "probs_eff" in npz:
                            models_probs["EfficientNetB0"] = npz["probs_eff"]
                        if "probs_res" in npz:
                            models_probs["ResNet50"] = npz["probs_res"]
                        if "probs_v2" in npz:
                            models_probs["EfficientNetV2B0"] = npz["probs_v2"]

                        if not models_probs:
                            col_r.error("No model probability arrays found (expected keys: probs_eff, probs_res, probs_v2).")
                        else:
                            # basic shape checks
                            n = int(y_true.shape[0])
                            bad = False
                            for k, arr in models_probs.items():
                                if arr.shape[0] != n:
                                    col_r.error(f"Length mismatch: y_true has {n} samples but {k} has {arr.shape[0]}.")
                                    bad = True
                                if arr.ndim != 2 or arr.shape[1] != NUM_CLASSES:
                                    col_r.error(f"{k} should have shape (n_samples, {NUM_CLASSES}). Found {arr.shape}.")
                                    bad = True
                            if not bad:
                                # ROC
                                fig_roc = plot_roc_curves(models_probs, y_true)
                                if fig_roc is not None:
                                    col_r.pyplot(fig_roc)

                                # Confusion matrices (side-by-side)
                                fig_cm = plot_confusion_matrices(models_probs, y_true, normalize=False)
                                if fig_cm is not None:
                                    col_r.pyplot(fig_cm)

                                # Also show normalized (percent) version for clarity
                                fig_cm_norm = plot_confusion_matrices(models_probs, y_true, normalize=True)
                                if fig_cm_norm is not None:
                                    col_r.pyplot(fig_cm_norm)
                except Exception as e:
                    col_r.error(f"Error reading .npz file: {e}")

        st.markdown("</div>", unsafe_allow_html=True)

# Footer notes
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown(
    """
    **Notes:**  
    - ROC plotting requires multi-sample true labels and probability arrays saved in a `.npz`.  
    - Example: `np.savez('eval.npz', y_true=y_true, probs_eff=probs_eff, probs_res=probs_res, probs_v2=probs_v2)`  
    - If matplotlib or scikit-learn are missing, install them: `pip install matplotlib scikit-learn`
    """,
    unsafe_allow_html=True,
)
