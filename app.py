"""
WLT Demo — Wildlife Re-ID with MegaDescriptor-S-224

Drag and drop a query image to find the most similar individuals
in the gallery.

Usage:
    streamlit run app.py
"""

import os

import pandas as pd
import streamlit as st
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

# ---------------------------------------------------------------------------
# Config — edit these paths to match your local setup
# ---------------------------------------------------------------------------
WEIGHTS_PATH  = "weights/megadescriptor_s224_finetuned.pt"
GALLERY_EMB   = "gallery/embeddings.pt"
GALLERY_META  = "gallery/metadata.csv"
TOP_K         = 5
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Wildlife Re-ID Demo", layout="wide")

TRANSFORM = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


@st.cache_resource(show_spinner="Loading model…")
def load_model():
    model = timm.create_model("hf-hub:BVRA/MegaDescriptor-S-224",
                               num_classes=0, pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu"))
    model.eval()
    return model


@st.cache_resource(show_spinner="Loading gallery…")
def load_gallery():
    embeddings = torch.load(GALLERY_EMB, map_location="cpu")  # (N, 768)
    metadata   = pd.read_csv(GALLERY_META)
    return embeddings, metadata


@torch.no_grad()
def embed_image(model, pil_img):
    tensor = TRANSFORM(pil_img.convert("RGB")).unsqueeze(0)
    emb = model(tensor)
    return F.normalize(emb, dim=1).squeeze(0)


def retrieve(query_emb, gallery_emb, metadata, top_k):
    sims = (gallery_emb @ query_emb).numpy()          # cosine similarity
    top_idx = sims.argsort()[::-1][:top_k]
    results = metadata.iloc[top_idx].copy()
    results["similarity"] = sims[top_idx]
    return results


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.title("🦁 Wildlife Re-ID Demo")
st.caption("Powered by MegaDescriptor-S-224 · fine-tuned weights")

model         = load_model()
gallery_emb, gallery_meta = load_gallery()

uploaded = st.file_uploader(
    "Drop a query image here", type=["jpg", "jpeg", "png"]
)

if uploaded is not None:
    query_img = Image.open(uploaded)
    query_emb = embed_image(model, query_img)
    results   = retrieve(query_emb, gallery_emb, gallery_meta, TOP_K)

    top1 = results.iloc[0]

    # --- Top-1 prediction banner ---
    st.divider()
    col_img, col_info = st.columns([1, 2])
    with col_img:
        st.image(query_img, caption="Query image", use_container_width=True)
    with col_info:
        st.markdown("### Top-1 Prediction")
        st.markdown(f"**Identity:** `{top1['identity']}`")
        st.markdown(f"**Similarity:** `{top1['similarity']*100:.1f}%`")

    # --- Top-K gallery ---
    st.divider()
    st.markdown(f"### Top {TOP_K} most similar gallery images")
    cols = st.columns(TOP_K)
    for col, (_, row) in zip(cols, results.iterrows()):
        with col:
            img_path = row["path"]
            if os.path.exists(img_path):
                st.image(Image.open(img_path), use_container_width=True)
            else:
                st.warning("Image not found")
            st.caption(f"**{row['identity']}**\n{row['similarity']*100:.1f}%")
else:
    st.info("Upload an image above to run re-identification.")
