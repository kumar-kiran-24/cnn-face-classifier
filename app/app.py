import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
import tensorflow as tf


#load the model
try:
    model=load_model("face_regonizer.h5")
except Exception as e:
    st.error(f"Error to  loading the model{e}")
    st.stop()


class_names=["rohit","virat"]

#fuction for prediction set the images as input image
def predict(image):
    img = image.convert("RGB")

    img=img.size((64,64))

    #normalize
    img=np.array(img)/255.0

    #shape the image for input to model
    img = np.expand_dims(img, axis=0)

    #prediction by the model
    result=model.predict(img)
    pre_result=np.argmax(result)
    confidence = np.max(pre_result)

    #if the predicat the any image with more than 50% identify else not him
    if confidence>=0.5:
        return class_names[result]
    else:
        return "unknown"
    
st.title("Face reconigation using the cnn")
st.write("upload the image ")

file=st.file_uploader("chosse an image ",type=["png","jpg","jpeg"])

if file is not None:
    img=Image.open(file)
    st.image(img,caption="uploaded image",width=80)

    #prediction button
    if st.button("Predict now"):
        prediction=predict(img)

        st.success("predicted image:",prediction)
