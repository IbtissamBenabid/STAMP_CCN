import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Optional imports for postprocessing
try:
    from scipy import ndimage
    SCIPY_AVAILABLE = True
except Exception:
    ndimage = None
    SCIPY_AVAILABLE = False

# Load the model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('stamp_model.h5')

model = load_model()

st.title("Stamp Detection App")
st.write("Upload a document image to detect the stamp location.")

uploaded_file = st.file_uploader("Choose an image...", type=["png", "jpg", "jpeg"])


def postprocess_mask_binary(mask, min_size=50):
    """Remove small connected components from binary mask.
    Falls back to a simple numpy-area filter if scipy isn't available.
    mask: 2D uint8 array (0/1)
    """
    if SCIPY_AVAILABLE:
        labeled, n = ndimage.label(mask)
        sizes = ndimage.sum(mask, labeled, range(1, n + 1))
        keep = np.zeros(n + 1, dtype=bool)
        for i, s in enumerate(sizes, start=1):
            if s >= min_size:
                keep[i] = True
        cleaned = keep[labeled]
        return cleaned.astype(np.uint8)
    else:
        # simple fallback: remove components smaller than min_size via scanning
        out = np.zeros_like(mask, dtype=np.uint8)
        visited = np.zeros_like(mask, dtype=bool)
        h, w = mask.shape
        for y in range(h):
            for x in range(w):
                if mask[y, x] and not visited[y, x]:
                    # BFS to get component
                    stack = [(y, x)]
                    comp = []
                    visited[y, x] = True
                    while stack:
                        cy, cx = stack.pop()
                        comp.append((cy, cx))
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                ny, nx = cy + dy, cx + dx
                                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and mask[ny, nx]:
                                    visited[ny, nx] = True
                                    stack.append((ny, nx))
                    if len(comp) >= min_size:
                        for (cy, cx) in comp:
                            out[cy, cx] = 1
        return out


def overlay_mask_on_image(image_arr, mask_binary, color=(255, 0, 0), alpha=0.5):
    """Alpha-blend mask into image array (uint8).
    image_arr: HxWx3 uint8
    mask_binary: HxW (0/1)
    """
    img = image_arr.astype(np.float32)
    overlay = img.copy()
    color_arr = np.array(color, dtype=np.float32)
    mask3 = np.stack([mask_binary] * 3, axis=-1)
    overlay = np.where(mask3, img * (1 - alpha) + color_arr * alpha, img)
    return overlay.astype(np.uint8)


if uploaded_file is not None:
    # Load and display the original image
    image = Image.open(uploaded_file).convert('RGB')
    img_array = np.array(image)
    st.image(image, caption='Uploaded Image', use_column_width=True)

    # Detection parameter controls (grouped)
    with st.expander('Detection Parameters', expanded=True):
        threshold = st.slider("Prediction Threshold", min_value=0.01, max_value=0.9, value=0.5, step=0.01)
        use_auto = st.checkbox("Auto-threshold (mean + k * std)", value=False)
        k_std = st.slider("Auto threshold k (std multiplier)", min_value=0.0, max_value=3.0, value=0.5, step=0.1)
        post_process = st.checkbox("Post-process mask (remove small components)", value=True)
        min_area = st.slider("Min component area (pixels)", min_value=10, max_value=20000, value=100, step=10)
        keep_largest = st.slider("Keep largest N components (0 = all)", min_value=0, max_value=10, value=1, step=1)
        do_closing = st.checkbox("Apply morphological closing", value=False)
        closing_size = st.slider("Closing kernel size", min_value=1, max_value=31, value=5, step=2)
        show_overlay = st.checkbox("Show overlay", value=True)

    # Preprocess the image (match training pipeline)
    img_resized = tf.image.resize(img_array, [512, 512]) / 255.0
    img_batch = np.expand_dims(img_resized, axis=0)

    # Make prediction
    with st.spinner('Detecting stamp...'):
        pred = model.predict(img_batch)

    prob_map = pred[0].squeeze()  # 2D float array in [0,1]

    # Auto-threshold option
    if use_auto:
        auto_thr = float(np.mean(prob_map) + k_std * np.std(prob_map))
        thr_used = float(auto_thr)
    else:
        thr_used = float(threshold)

    pred_mask = (prob_map > thr_used).astype(np.uint8)

    # Post-process mask: first remove small components
    if post_process:
        pred_mask = postprocess_mask_binary(pred_mask, min_size=min_area)

    # If scipy is available we can keep largest N components and do morphological closing
    if SCIPY_AVAILABLE:
        if keep_largest > 0:
            labeled, n = ndimage.label(pred_mask)
            if n > 0:
                sizes = np.array(ndimage.sum(pred_mask, labeled, range(1, n + 1)))
                order = np.argsort(sizes)[::-1]
                keep_idx = order[:keep_largest]
                keep_mask = np.zeros_like(pred_mask, dtype=bool)
                for idx in keep_idx:
                    comp_label = idx + 1
                    keep_mask |= (labeled == comp_label)
                pred_mask = keep_mask.astype(np.uint8)
        if do_closing:
            structure = np.ones((closing_size, closing_size), dtype=bool)
            pred_mask = ndimage.binary_closing(pred_mask.astype(bool), structure=structure).astype(np.uint8)
    else:
        # If user requested advanced ops but scipy missing, show a small warning
        if keep_largest > 1 or do_closing:
            st.warning('Install `scipy` to enable "keep largest" and morphological closing features.')

    # Resize mask back to original image size
    mask_resized = tf.image.resize(pred_mask.astype(np.float32)[..., np.newaxis], img_array.shape[:2], method='nearest')
    mask_binary = (mask_resized[..., 0] > 0.5).numpy().astype(np.uint8)

    # Overlay with alpha
    overlay = overlay_mask_on_image(img_array, mask_binary, color=(255, 0, 0), alpha=0.45)

    # Compute simple stats for debugging
    n_pixels = mask_binary.sum()
    area_ratio = n_pixels / (mask_binary.shape[0] * mask_binary.shape[1])
    min_p, max_p, mean_p = float(prob_map.min()), float(prob_map.max()), float(prob_map.mean())

    # Show only overlay (user requested to remove prediction panels)
    st.markdown(f"**Threshold used:** {thr_used:.3f} — **Pixels detected:** {n_pixels} — **Area ratio:** {area_ratio:.4f}")
    st.image(overlay, caption='Image with Stamp Overlay (red = detected)', use_column_width=True)

    # Show bounding boxes of connected components (if any)
    if mask_binary.sum() > 0:
        # simple bounding box extraction using numpy
        ys, xs = np.where(mask_binary == 1)
        y0, y1 = int(ys.min()), int(ys.max())
        x0, x1 = int(xs.min()), int(xs.max())
        st.markdown(f"**Bounding box:** x=[{x0},{x1}] y=[{y0},{y1}] (w={x1-x0}, h={y1-y0})")
    else:
        st.markdown("**No connected region detected.** Try lowering the threshold or enabling post-processing adjustments.")

    if not SCIPY_AVAILABLE:
        st.info('For better post-processing install `scipy` (optional).')