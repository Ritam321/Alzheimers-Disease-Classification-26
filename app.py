import os
import glob
import importlib.util
import streamlit as st
import numpy as np
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt

# Import functions cleanly from external gradcam.py
from gradcam import get_last_spatial_layer_name, make_gradcam_heatmap, generate_gradcam_figure

# ----------- This Code is sending signal to the Arduino Chip ----------------
import serial
import time

def send_signal(index):
    predicted_class = index
    try:
        ser = serial.Serial('COM3', 9600, timeout=1) 
        time.sleep(2)  # Give time for the connection to establish
        ser.write(str(predicted_class).encode())
        ser.close()
        print(f"Sent command for class: {predicted_class}")
    except Exception as e:
        print(f"Serial communication failed: {e}")
# ----------------------------------------------------------------------------------

# Define classes & folders
alzheimer_classes = ['MildDemented', 'ModerateDemented', 'NonDemented', 'VeryMildDemented']
MODELS_DIR = "models"

# --- Educational Markdown Content ---
markdown_content = """
---
### Alzheimer's Disease Classification: Breakdown and Comparison

Medical image classification of Alzheimer's disease is often performed by analyzing brain MRI scans and categorizing them into four distinct stages. This comparative analysis highlights the key differences between these classes.

---

#### 1. Non-Demented (ND)

* **Characteristics:** This is the baseline, representing a healthy brain with no cognitive impairment.
* **Cognitive State:** Individuals are cognitively normal and show no signs of memory loss or confusion.
* **MRI Findings:** Brain structure and volume appear normal for the individual's age. There is no significant atrophy in key regions like the hippocampus or cerebral cortex.

#### 2. Very Mild Demented (VMD)

* **Characteristics:** This is the earliest stage of cognitive decline, sometimes referred to as Subjective Cognitive Decline (SCD) or Mild Cognitive Impairment (MCI).
* **Cognitive State:** Individuals may experience subtle, occasional memory lapses or difficulty finding words, but these do not significantly impact daily life.
* **MRI Findings:** Subtle or no visible signs of atrophy. Neuroimaging may show very early, subtle changes in brain volume that are often detectable only through advanced computational analysis.

#### 3. Mild Demented (MD)

* **Characteristics:** Memory loss and cognitive issues become more noticeable and begin to affect daily living.
* **Cognitive State:** Individuals may get lost in familiar places, have trouble with complex tasks (like managing finances), and exhibit personality changes.
* **MRI Findings:** Detectable brain atrophy, particularly in the hippocampus and medial temporal lobes. This shrinkage is a key indicator of the disease's progression.

#### 4. Moderate Demented (MOD)

* **Characteristics:** This is a more severe stage where cognitive decline is significant, and individuals require substantial assistance.
* **Cognitive State:** Individuals experience significant confusion, poor judgment, and may forget personal history or names of close family members. They cannot live independently.
* **MRI Findings:** Widespread, noticeable atrophy across multiple brain regions, including the cerebral cortex. The ventricles (fluid-filled cavities) of the brain often appear enlarged as the surrounding brain tissue shrinks.

---

#### Comparative Analysis

| Feature | Non-Demented (ND) | Very Mild Demented (VMD) | Mild Demented (MD) | Moderate Demented (MOD) |
| :--- | :--- | :--- | :--- | :--- |
| **Cognitive Decline** | None | Minimal, subjective | Noticeable, affecting daily life | Significant, requiring assistance |
| **Independence** | Fully independent | Fully independent | Independent with some difficulty | Requires significant assistance |
| **Brain Atrophy on MRI** | Not present | Not visible with the naked eye | Mild to moderate, localized to hippocampus | Widespread and severe |
| **Symptoms** | No symptoms | Occasional memory lapses | Trouble with complex tasks, spatial disorientation | Severe confusion, behavioral changes |
"""

# --- Dynamic Model & Preprocessor Loading ---
def get_available_models():
    """Scans the models directory for valid subfolders."""
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)
        return []
    # Using sorted() guarantees 1_, 2_, 3_, 4_, 5_ order on any operating system
    return sorted([d for d in os.listdir(MODELS_DIR) if os.path.isdir(os.path.join(MODELS_DIR, d))])

@st.cache_resource
def load_selected_model(model_name):
    """Loads model weights and imports its dedicated preprocess module dynamically."""
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from tensorflow.keras.layers import Dense
    
    # Monkey-patch to prevent quantization_config errors from saved Keras 3 layers
    original_dense_init = Dense.__init__
    def patched_dense_init(self, *args, **kwargs):
        kwargs.pop('quantization_config', None)
        original_dense_init(self, *args, **kwargs)
    Dense.__init__ = patched_dense_init
    
    model_folder = os.path.join(MODELS_DIR, model_name)
    model_files = glob.glob(os.path.join(model_folder, "*.keras")) + \
                  glob.glob(os.path.join(model_folder, "*.h5")) + \
                  glob.glob(os.path.join(model_folder, "*.hdf5"))
                  
    if not model_files:
        raise FileNotFoundError(f"No model weight file found in {model_folder}")
        
    model = load_model(model_files[0])
    
    preprocess_path = os.path.join(model_folder, "preprocess.py")
    if not os.path.exists(preprocess_path):
        raise FileNotFoundError(f"Missing preprocess.py in {model_folder}")
        
    spec = importlib.util.spec_from_file_location("model_preprocess", preprocess_path)
    preprocess_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preprocess_module)
    
    return model, preprocess_module.preprocess

def ensure_rgb(image):
    """Ensures input image has exactly 3 channels (RGB). Converts RGBA/Grayscale."""
    if image.mode != "RGB":
        return image.convert("RGB")
    return image

def classify_image(image, model, preprocess_func):
    """Processes image and runs inference using the dynamically loaded preprocessor."""
    import tensorflow as tf
    target_height, target_width = model.input_shape[1], model.input_shape[2]
    resized_image = image.resize((target_width, target_height))
    
    img_array = tf.keras.preprocessing.image.img_to_array(resized_image)
    batched_image = np.expand_dims(img_array, axis=0)
    preprocessed_image = preprocess_func(batched_image)
    
    prediction = model.predict(preprocessed_image)
    predicted_class_index = np.argmax(prediction[0])
    predicted_label = alzheimer_classes[predicted_class_index]

    prob_df = pd.DataFrame({
        "Class": alzheimer_classes,
        "Probability": prediction[0]
    }).sort_values(by="Probability", ascending=False)

    return predicted_label, prob_df, preprocessed_image

# --- Streamlit Page Setup ---
st.set_page_config(
    page_title="Alzheimer's Medical Image Classifier",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Alzheimer's Disease Image Classifier")
st.write(
    "Upload a medical image to classify it into one of four categories: "
    "Non Demented, Very Mild Demented, Mild Demented, or Moderate Demented."
)

# --- Layout Containers ---
# Decouple top interactivity from the bottom static footer
interactive_section = st.container()
footer_section = st.container()

# Populate footer immediately so it NEVER disappears during long loads or UI reruns
with footer_section:
    st.markdown(markdown_content)

# Populate interactive components in the upper container
with interactive_section:
    available_models = get_available_models()
    if not available_models:
        st.error(f"No model directories found in `./{MODELS_DIR}`. Please add model folders containing weights and a `preprocess.py` file.")
        st.stop()

    selected_model_name = st.selectbox("Select ML Architecture:", available_models)

    # Load model and handle errors gracefully inside container
    try:
        model, preprocess_func = load_selected_model(selected_model_name)
    except Exception as e:
        st.error(f"Error loading model environment: {e}")
        st.stop()

    uploaded_file = st.file_uploader(
        "Choose a brain MRI image...",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        raw_image = Image.open(uploaded_file)
        image = ensure_rgb(raw_image)
        
        st.image(image, caption="Uploaded Image (Converted to 3-Channel RGB)", width=300)
        st.write("")
        
        if st.button("Classify Image"):
            with st.spinner(f"Running inference using **{selected_model_name}**..."):
                result, prob_df, preprocessed_batch = classify_image(image, model, preprocess_func)
                
                st.session_state["classified"] = True
                st.session_state["result"] = result
                st.session_state["prob_df"] = prob_df
                st.session_state["preprocessed_batch"] = preprocessed_batch

        # Render stored classification output
        if st.session_state.get("classified", False):
            result = st.session_state["result"]
            prob_df = st.session_state["prob_df"]
            
            if result == "NonDemented":
                st.success(f"The image is classified as: **{result}**")
                st.balloons()
            elif result == "VeryMildDemented":
                st.warning(f"The image is classified as: **{result}**")
            else:
                st.error(f"The image is classified as: **{result}**")

            st.subheader("Class Probabilities")
            st.table(prob_df)

            st.subheader("Explainability Analysis (Grad-CAM)")
            gradcam_placeholder = st.empty()
            
            if st.button("Generate Grad-CAM Overlay"):
                with st.spinner("Calculating spatial activation gradients and rendering plot..."):
                    preprocessed_batch = st.session_state["preprocessed_batch"]
                    layer_name = get_last_spatial_layer_name(model)
                    heatmap, pred_idx, confidence = make_gradcam_heatmap(preprocessed_batch, model, layer_name)
                    
                    # Generate the complete matplotlib figure matching your screenshot
                    fig = generate_gradcam_figure(
                        orig_img_pil=image, 
                        heatmap=heatmap, 
                        pred_idx=pred_idx, 
                        confidence=confidence, 
                        class_names=alzheimer_classes, 
                        alpha=0.5
                    )
                    
                    with gradcam_placeholder.container():
                        col1, col2 = st.columns([1, 1.3]) # Give slightly more width for colorbar padding
                        with col1:
                            st.image(image, caption="Original Input", width='stretch')
                        with col2:
                            st.pyplot(fig, width='stretch')
                            plt.close(fig) # Prevent Matplotlib memory leakage on re-runs