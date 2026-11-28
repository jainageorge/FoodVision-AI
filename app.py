import json
import os
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st
import tensorflow as tf
from google import genai
from PIL import Image, ImageOps

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "foodvision_final.keras"
CLASSES_PATH = APP_DIR / "class_names.json"
IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.50
GEMINI_MODEL = "gemini-flash-lite-latest"

st.set_page_config(page_title="FoodVision AI", page_icon="🍽️", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_resources():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    class_names = json.loads(CLASSES_PATH.read_text())
    return model, class_names


def pretty(name):
    return name.replace("_", " ").title()


def prepare_image(file):
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    array = np.array(image, dtype="float32")
    return tf.image.resize(array, (IMG_SIZE, IMG_SIZE)).numpy()[None]  # same as training


def make_gradcam_overlay(model, img_array):
    base = next(l for l in model.layers if l.name.startswith("mobilenetv2"))
    position = model.layers.index(base)

    x = tf.convert_to_tensor(img_array)
    for layer in model.layers[:position]:
        if not isinstance(layer, tf.keras.layers.InputLayer):
            x = layer(x, training=False)

    with tf.GradientTape() as tape:
        features = base(x, training=False)
        tape.watch(features)
        predictions = features
        for layer in model.layers[position + 1:]:
            predictions = layer(predictions, training=False)
        score = tf.reduce_max(predictions[0])

    grads = tape.gradient(score, features)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.maximum(tf.reduce_sum(features[0] * weights, axis=-1), 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-10)
    heatmap = tf.image.resize(heatmap[..., None], (IMG_SIZE, IMG_SIZE)).numpy()[..., 0]

    colored = matplotlib.colormaps["jet"](heatmap)[..., :3] * 255
    return np.clip(0.6 * img_array[0] + 0.4 * colored, 0, 255).astype("uint8")


def get_api_key():
    try:
        return st.secrets["GEMINI_API_KEY"]
    except (KeyError, FileNotFoundError):
        return os.environ.get("GEMINI_API_KEY")


def build_prompt(food, prefs):
    return f"""
You are FoodVision AI, a food analysis and recipe assistant.
Dish: {food}

User preferences:
- Servings: {prefs['servings']}
- Diet: {prefs['diet']}
- Allergies / ingredients to avoid: {prefs['allergies'] or 'none'}
- Cuisine style: {prefs['cuisine'] or 'original'}
- Spice level: {prefs['spice']}
- Cooking skill: {prefs['skill']}
- Maximum total time: {prefs['max_time']}
- Health goal: {prefs['goal'] or 'none'}

Rules:
- Never include an ingredient the user is allergic to or wants to avoid.
- Follow the diet. If the usual dish conflicts with it, substitute and say what you changed.
- If a preference cannot be met, say so clearly.

Use simple English and these headings:
## 1. Food Description
## 2. Ingredients (for {prefs['servings']} servings, with quantities)
## 3. Preparation Steps
## 4. Preparation Time and Cooking Time
## 5. Estimated Nutrition per Serving (calories, protein, carbohydrates, fat)
## 6. Health Benefits
## 7. Serving Suggestions
## 8. How This Recipe Was Personalized

State that nutritional values are approximate.
"""


st.title("🍽️ FoodVision AI")
st.caption("Food recognition and personalized recipe generation")

missing = [p.name for p in (MODEL_PATH, CLASSES_PATH) if not p.exists()]
if missing:
    st.error(f"Missing file(s) next to app.py: {', '.join(missing)}")
    st.stop()
model, class_names = load_resources()

with st.sidebar:
    st.header("Your preferences")
    prefs = {
        "servings": st.number_input("Servings", 1, 20, 2),
        "diet": st.selectbox("Diet", ["No restriction", "Vegetarian", "Vegan", "Eggless", "Keto"]),
        "allergies": st.text_input("Allergies or ingredients to avoid"),
        "cuisine": st.text_input("Preferred cuisine style"),
        "spice": st.select_slider("Spice level", ["Mild", "Medium", "Hot"], value="Medium"),
        "skill": st.selectbox("Cooking skill", ["Beginner", "Intermediate", "Expert"]),
        "max_time": st.selectbox("Maximum total time", ["No limit", "30 minutes", "60 minutes"]),
        "goal": st.text_input("Health goal (e.g. high protein)"),
    }

uploaded = st.file_uploader("Upload a food image", type=["jpg", "jpeg", "png", "webp"])
if uploaded is None:
    st.info("Upload a photo to begin.")
    st.stop()

try:
    img_array = prepare_image(uploaded)
except OSError:
    st.error("This file could not be read as an image.")
    st.stop()

probs = model.predict(img_array, verbose=0)[0]
top = np.argsort(probs)[::-1][:3]

left, middle, right = st.columns(3)
left.subheader("Your image")
left.image(img_array[0].astype("uint8"))
middle.subheader("Grad-CAM")
middle.image(make_gradcam_overlay(model, img_array))
right.subheader("Top predictions")
for i in top:
    right.progress(float(probs[i]), text=f"{pretty(class_names[i])}: {probs[i]:.1%}")

if probs[top[0]] < CONFIDENCE_THRESHOLD:
    st.warning("The model is not confident. Please confirm or correct the dish.")

choice = st.radio("Which dish is it?", [pretty(class_names[i]) for i in top] + ["Other"])
food = st.text_input("Type the dish name").strip() if choice == "Other" else choice

# A saved recipe is shown only while the image, dish and preferences are unchanged
request = (uploaded.file_id, food, tuple(prefs.values()))

if st.button("Generate recipe", type="primary", disabled=not food):
    api_key = get_api_key()
    if not api_key:
        st.error("GEMINI_API_KEY is not set. See the README.")
    else:
        try:
            with st.spinner("Creating your recipe..."):
                client = genai.Client(api_key=api_key)
                response = client.models.generate_content(
                    model=GEMINI_MODEL, contents=build_prompt(food, prefs)
                )
            st.session_state.recipe = (request, response.text)
        except Exception as error:
            st.error(f"Gemini is temporarily unavailable: {error}")

saved = st.session_state.get("recipe")
if saved and saved[0] == request and saved[1]:
    st.markdown(saved[1])
    st.warning("AI-generated. Nutrition values are estimates. "
               "Check every ingredient and label if you have an allergy.")
    st.download_button("Download recipe", saved[1], file_name="recipe.md")
