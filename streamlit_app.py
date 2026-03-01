import streamlit as st
import cv2
import numpy as np
from PIL import Image
from io import BytesIO
import os
import json
import time
import matplotlib
import keras
from keras_preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model
from skimage import transform, img_as_float, exposure, morphology
import tensorflow as tf


train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=1,
    shear_range=0.02,
    zoom_range=0.02,
    samplewise_center=True,
    samplewise_std_normalization=True,
)


def loadDataGeneral(image, im_shape):
    """Function for loading arbitrary data in standard formats"""
    X = []

    img = img_as_float(image)

    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    img = transform.resize(img, im_shape)

    if len(img.shape) == 3 and img.shape[2] >= 3:
        for channel in range(img.shape[2]):
            img[:, :, channel] = exposure.equalize_hist(img[:, :, channel])
    else:
        img = exposure.equalize_hist(img)

    img = np.expand_dims(img, -1)

    X.append(img)
    X = np.array(X)
    X -= X.mean()
    X /= X.std()

    return X, img


def remove_small_regions(img, size):
    """Morphologically removes small (less than size) connected regions of 0s or 1s."""
    img = morphology.remove_small_objects(img, size)
    img = morphology.remove_small_holes(img, size)
    return img


def preprocess(image):
    """
    Preprocess the image for segmentation using UNet model.
    Handles both grayscale and color images.
    """
    try:
        UNet = load_model('UNet_model.keras', compile=False)

        im_shape = (256, 256)
        X, img_org = loadDataGeneral(image, im_shape)
        img = exposure.rescale_intensity(np.squeeze(X), out_range=(0, 1))

        if len(img.shape) < 3:
            img_input = img[None, :, :, None]
        else:
            img_input = np.sum(img, axis=2)[None, :, :, None]

        pred = UNet.predict(img_input, verbose=0)

        pr = pred > 0.5
        pr = remove_small_regions(pr, 0.02 * np.prod(im_shape))
        pr2 = np.squeeze(pr)

        if len(pr2.shape) == 2 and len(img_org.shape) == 3:
            seg_img = np.squeeze(img_org) * pr2[:, :, None]
        else:
            seg_img = np.squeeze(img_org) * pr2

        return seg_img

    except Exception as e:
        print(f"Error in preprocess: {e}")
        return np.zeros((256, 256, 3), dtype=np.float32)


def predict_from_image(image_data, is_path=True):
    """
    Predicts the class of a single image using the CheXNet model.

    Args:
        image_data: Either a path to the image file or image data as a numpy array or PIL Image.
        is_path: Boolean indicating if image_data is a file path (True) or image data (False).

    Returns:
        Predicted class probability as a numpy array.
    """
    try:
        chexnet_model = load_model('chexnet_model.keras', compile=False)

        if is_path:
            img = segmented_images_from_path(image_data)
        else:
            if isinstance(image_data, Image.Image):
                image_data = np.array(image_data)
            img = preprocess(image_data)

        if img is None or img.size == 0:
            print("Error: Empty image returned from preprocessing")
            return np.array([[0.5]])

        img = cv2.resize(img, (150, 150))
        x = np.expand_dims(img, axis=0)
        x = train_datagen.standardize(x)

        prediction = chexnet_model.predict(x, verbose=0)
        prediction = np.round(prediction, 2)

        return prediction

    except Exception as e:
        print(f"Error in predict_from_image: {e}")
        return np.array([[0.5]])


def segmented_images_from_path(path):
    try:
        image = cv2.imread(path)
        if image is None:
            print(f"Error: OpenCV could not read image from {path}")
            try:
                pil_image = Image.open(path)
                image = np.array(pil_image)
                if len(image.shape) == 3 and image.shape[2] == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                print("Successfully read image with PIL instead")
            except Exception as pil_error:
                print(f"Error: PIL also failed to read image: {pil_error}")
                return np.zeros((256, 256, 3), dtype=np.uint8)

        return preprocess(image)

    except Exception as e:
        print(f"Error in segmented_images_from_path: {e}")
        return np.zeros((256, 256, 3), dtype=np.uint8)


def display_aug_images(image_data, is_path=True):
    """
    Generate augmented images (Grad-CAM and segmentation) from an image.

    Args:
        image_data: Either a path to the image file or image data as a numpy array or PIL Image.
        is_path: Boolean indicating if image_data is a file path (True) or image data (False).

    Returns:
        Tuple of (superimposed_img, seg_img) - the Grad-CAM visualization and segmented image.
    """
    try:
        chexnet_model = load_model('chexnet_model.keras', compile=False)
        cnn_model = chexnet_model.get_layer('functional_2')
        last_conv_layer_name = cnn_model.layers[-2].name

        if is_path:
            img = cv2.imread(image_data)
            if img is None:
                print(f"Error: OpenCV could not read image from {image_data}")
                try:
                    pil_image = Image.open(image_data)
                    img = np.array(pil_image)
                    if len(img.shape) == 3 and img.shape[2] == 3:
                        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    print("Successfully read image with PIL instead")
                except Exception as pil_error:
                    print(f"Error: PIL also failed to read image: {pil_error}")
                    placeholder = np.zeros((150, 150, 3), dtype=np.uint8)
                    return keras.preprocessing.image.array_to_img(placeholder), placeholder
        else:
            if isinstance(image_data, Image.Image):
                img = np.array(image_data)
                if len(img.shape) == 3 and img.shape[2] == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            else:
                img = image_data.copy()

        if img is None or img.size == 0:
            print("Error: Empty image data")
            placeholder = np.zeros((150, 150, 3), dtype=np.uint8)
            return keras.preprocessing.image.array_to_img(placeholder), placeholder

        img = cv2.resize(img, (150, 150))
        x = np.expand_dims(img, axis=0)
        x = x.astype('float32') / 255.0
        x = train_datagen.standardize(x)

        heatmap = make_gradcam_heatmap(x, cnn_model, last_conv_layer_name)
        superimposed_img = load_and_display_gradcam(img, heatmap, alpha=0.5)

        if is_path:
            seg_img = segmented_images_from_path(image_data)
        else:
            seg_img = preprocess(img)

        return superimposed_img, seg_img

    except Exception as e:
        print(f"Error in display_aug_images: {e}")
        placeholder = np.zeros((150, 150, 3), dtype=np.uint8)
        return keras.preprocessing.image.array_to_img(placeholder), placeholder


def save_test_patient_data(image_path, patient_id, save_dir="cached_results"):
    """
    Run inference on a test image and save prediction result and visualizations locally.
    Skips processing if all cached files already exist.
    """
    os.makedirs(save_dir, exist_ok=True)

    pred_path = os.path.join(save_dir, f"pred_{patient_id}.json")
    gradcam_path = os.path.join(save_dir, f"{patient_id}_gradcam.jpg")
    seg_path = os.path.join(save_dir, f"{patient_id}_seg.jpg")

    if os.path.exists(pred_path) and os.path.exists(gradcam_path) and os.path.exists(seg_path):
        print(f"[INFO] Cached results for {patient_id} already exist. Skipping.")
        return

    print(f"[INFO] Processing and saving results for {patient_id}...")

    prediction_result = predict_from_image(image_path)[0][0]

    with open(pred_path, "w") as f:
        json.dump({"score": float(prediction_result)}, f)

    superimposed_img, seg_img = display_aug_images(image_path)
    superimposed_img.save(gradcam_path)

    seg_img_uint8 = (seg_img * 255).astype(np.uint8)
    Image.fromarray(seg_img_uint8).save(seg_path)

    print(f"[INFO] Saved all results in '{save_dir}' for {patient_id}.")


def load_cached_result(patient_id, save_dir="cached_results"):
    pred_path = os.path.join(save_dir, f"pred_{patient_id}.json")
    gradcam_path = os.path.join(save_dir, f"{patient_id}_gradcam.jpg")
    seg_path = os.path.join(save_dir, f"{patient_id}_seg.jpg")

    with open(pred_path, "r") as f:
        pred = json.load(f)["score"]
    gradcam = Image.open(gradcam_path)
    seg = Image.open(seg_path)
    return pred, gradcam, seg


def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()


def load_and_display_gradcam(img, heatmap, alpha=0.4):
    heatmap = np.uint8(255 * heatmap)

    jet = matplotlib.colormaps.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]

    jet_heatmap = keras.preprocessing.image.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = keras.preprocessing.image.img_to_array(jet_heatmap)

    superimposed_img = jet_heatmap * alpha + img
    superimposed_img = keras.preprocessing.image.array_to_img(superimposed_img)

    return superimposed_img


# Verify model files exist at startup
for _model_file in ["chexnet_model.keras", "UNet_model.keras"]:
    if not os.path.exists(_model_file):
        print(f"WARNING: Model file not found: {_model_file}")


# --- Streamlit App ---

st.set_page_config(page_title="Chest X-ray Interpreter", page_icon=":camera:")

footer = """
    <style>
        .footer {
            position: fixed;
            left: 0;
            bottom: 0;
            width: 100%;
            background-color: white;
            color: black;
            text-align: center;
        }
    </style>
    <div class="footer">
        Developed with ❤️ by Pengyao Li | <a href="mailto:PEL131@pitt.edu">Email Me</a>
    </div>
"""
st.markdown(footer, unsafe_allow_html=True)

st.title("🩺 Chest X-rays AI Interpreter 🫁")
uploaded_file = st.file_uploader("Upload an Image:", type=["jpg", "jpeg", "png"])

prediction_result = None

with st.expander("👉Load Test Images", expanded=False):
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Patient 1"):
            try:
                with open("patient_1.jpeg", "rb") as f:
                    uploaded_file = BytesIO(f.read())
                save_test_patient_data("patient_1.jpeg", "patient_1")
                prediction_result, superimposed_img, seg_img = load_cached_result("patient_1")
            except FileNotFoundError:
                st.error("Patient 1 image not found. Please ensure it's in the correct directory.")
            except Exception as e:
                st.error(f"Error loading Patient 1: {e}")

        if st.button("Patient 3"):
            try:
                with open("patient_3.jpeg", "rb") as f:
                    uploaded_file = BytesIO(f.read())
                save_test_patient_data("patient_3.jpeg", "patient_3")
                prediction_result, superimposed_img, seg_img = load_cached_result("patient_3")
            except FileNotFoundError:
                st.error("Patient 3 image not found.")
            except Exception as e:
                st.error(f"Error loading Patient 3: {e}")

    with col2:
        if st.button("Patient 2"):
            try:
                with open("patient_2.jpeg", "rb") as f:
                    uploaded_file = BytesIO(f.read())
                save_test_patient_data("patient_2.jpeg", "patient_2")
                prediction_result, superimposed_img, seg_img = load_cached_result("patient_2")
            except FileNotFoundError:
                st.error("Patient 2 image not found.")
            except Exception as e:
                st.error(f"Error loading Patient 2: {e}")

        if st.button("Patient 4"):
            try:
                with open("patient_4.jpeg", "rb") as f:
                    uploaded_file = BytesIO(f.read())
                save_test_patient_data("patient_4.jpeg", "patient_4")
                prediction_result, superimposed_img, seg_img = load_cached_result("patient_4")
            except FileNotFoundError:
                st.error("Patient 4 image not found.")
            except Exception as e:
                st.error(f"Error loading Patient 4: {e}")


if uploaded_file is not None:
    image = Image.open(BytesIO(uploaded_file.getvalue()))
    placeholder_image = st.empty()
    placeholder_result = st.empty()

    with st.spinner("Loading the uploaded image, please wait..."):
        placeholder_image.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Analyzing..."):
        if prediction_result is None:
            prediction_result = predict_from_image(image, is_path=False)[0][0]
            superimposed_img, seg_img = display_aug_images(image, is_path=False)
        else:
            time.sleep(5)

        if prediction_result > 0.8:
            placeholder_result.success(f"I am {prediction_result:.0%} confident this is a pneumonia patient.")
        elif prediction_result > 0.5:
            placeholder_result.info(f"I think this might be a pneumonia patient, and I am {prediction_result:.0%} confident.")
        else:
            placeholder_result.warning(f"I think this is a normal patient, and I am {1 - prediction_result:.0%} confident.")

    with st.expander("👉 Click here to see how the prediction was made", expanded=False):
        with st.spinner("Generating visualizations, please wait..."):
            img = np.array(image)
            if len(img.shape) == 3 and img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif len(img.shape) == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            img = cv2.resize(img, (150, 150))

        if superimposed_img is not None and seg_img is not None:
            st.header("Model Prediction:")
            st.write(f"Score: **{prediction_result:.2}**")
            st.header("Image Augmentation:")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(img, caption="Original Image", use_container_width=True)
            with col2:
                st.image(superimposed_img, caption="Grad-CAM Image", use_container_width=True)
            with col3:
                st.image(seg_img, caption="Segmentation Image", use_container_width=True)

            st.markdown("💡**Grad-CAM Visualization**")
            st.markdown(
                """
                Grad-CAM (Gradient-weighted Class Activation Mapping) highlights the regions of the input image
                that are most important for the model's prediction. The brighter areas indicate higher
                influence on the classification decision.
                """
            )

            st.markdown("💡**Image Segmentation**")
            st.markdown(
                """
                Image segmentation divides the image into multiple segments or regions, often based on
                pixel similarity (e.g., color, texture). In this context, it may be used to isolate
                potentially affected areas in the X-ray.
                """
            )
        else:
            st.error("Could not generate visualization. Please check the image or the visualization process.")
