import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

# Load the model
try:
    model = load_model("face_regonizer.h5")
except Exception as e:
    st.error(f"Error loading the model: {e}")
    st.stop()

class_names = ["virat", "rohit"]
THRESHOLD = 0.5   # set a threshold for unknown faces

# Function for prediction
def predict(pil_img):
   
    img = pil_img.convert("RGB")
    img = img.resize((64, 64))   # same size as training
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    preds = model.predict(img_array)
    class_id = np.argmax(preds)
    confidence = np.max(preds)

    if confidence >= THRESHOLD:
        return f"Prediction: {class_names[class_id]} ({confidence*100:.2f}%)"
    else:
        return f"Unknown ({confidence*100:.2f}%)"
    
# Streamlit UI
st.title("Face Recognition using CNN")
st.write("Upload an image to classify")

file = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])

if file is not None:
    img = Image.open(file)
    st.image(img, caption="Uploaded Image", width=150)

    # Prediction button
    if st.button("Predict Now"):
        prediction = predict(img)
        st.success(prediction)
