import os
import requests
import streamlit as st
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

# API configuration
# API_URL = st.secrets.get(
#     "API_URL",
#     os.getenv("API_URL", "http://127.0.0.1:8000")
# ).rstrip("/")
API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)

try:
    API_URL = st.secrets.get("API_URL", API_URL)
except (FileNotFoundError, KeyError):
    pass

API_URL = API_URL.rstrip("/")

PREDICTION_URL = f"{API_URL}/predict"

# Page styling
st.title("🌿 Plant Disease Detection")
st.write(
    "Upload an upclose image of a plant leaf to identify "
    "possible diseases using our CNN model."
)

st.divider()

# Image uploader
uploaded_file = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Supported formats: JPG, JPEG, PNG and WEBP."
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.subheader("Uploaded Image")
    st.image(
        image,
        caption="Image submitted for classification",
        use_container_width=True
    )

    st.write(f"Image dimensions: {image.width} × {image.height}")

    # Prediction
    if st.button("Detect Plant Disease", type="primary"):
        with st.spinner("Analyzing image..."):
            try:
                uploaded_file.seek(0)

                files = {
                    "file": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type
                    )
                }

                response = requests.post(
                    PREDICTION_URL,
                    files=files,
                    timeout=120
                )

                if response.status_code == 200:

                    result = response.json()

                    predicted_class = result["predicted_class"]
                    confidence = result["confidence"]
                    top_predictions = result["top_predictions"]

                    st.success("Analysis completed!")

                    st.subheader("Prediction Result")

                    st.markdown(
                        f"### 🌱 {predicted_class.replace('_', ' ')}"
                    )

                    st.metric(
                        label="Prediction Confidence",
                        value=f"{confidence * 100:.2f}%"
                    )

                    st.progress(
                        max(0.0, min(float(confidence), 1.0))
                    )

                    st.subheader("Top 3 Predictions")

                    for prediction in top_predictions:
                        class_name = prediction["class_name"]
                        score = prediction["confidence"]

                        st.write(
                            f"**{class_name.replace('_', ' ')}**"
                        )

                        st.progress(
                            max(0.0, min(float(score), 1.0))
                        )

                        st.caption(f"{score * 100:.2f}%")

                else:
                    try:
                        error_detail = response.json().get(
                            "detail",
                            response.text
                        )
                    except ValueError:
                        error_detail = response.text

                    st.error(
                        f"API Error ({response.status_code}): "
                        f"{error_detail}"
                    )

            except requests.exceptions.Timeout:
                st.error(
                    "The request timed out. The API may be starting "
                    "up or processing the image. Please try again."
                )

            except requests.exceptions.ConnectionError:
                st.error(
                    "Could not connect to the prediction API. "
                    "Please check that the backend is running."
                )

            except requests.exceptions.RequestException as error:
                st.error(f"An unexpected request error occurred: {error}")

            except (KeyError, ValueError, TypeError):
                st.error(
                    "The API returned an unexpected response. "
                    "Please check the backend."
                )

st.divider()

st.caption(
    "Plant Disease Detection | CNN-powered image classification"
)

st.caption(
    "This tool provides model predictions for educational purposes. "
    "It should not replace expert agricultural diagnosis."
)