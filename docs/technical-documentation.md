# Technical Documentation — Plant Disease Detection Using CNN

## 1. Project Overview

This project implements a Convolutional Neural Network (CNN) for classifying plant leaf images into 15 categories covering four crops: cassava, cocoa, cowpea, and maize.

The project consists of three main components:

1. **Model Development:** A Jupyter Notebook containing dataset preparation, preprocessing, model construction, training, and evaluation.
2. **Backend:** A FastAPI application that loads the trained CNN and exposes an image-classification API.
3. **Frontend:** A Streamlit application that allows users to upload leaf images and view classification results.

The application returns the predicted class, its confidence score, and the three highest-probability predictions.

## 2. Project Structure

```text
plant_disease_detection/
├── backend/
│   ├── models/
│   │   ├── class_names.json
│   │   └── plant_disease_model.keras
│   ├── main.py
│   └── requirements.txt
├── docs/
│   └── technical-documentation.md
├── frontend/
│   ├── app.py
│   └── requirements.txt
├── plant_disease_detection.ipynb
└── README.md
```

### Important Files

| File | Description |
|---|---|
| `plant_disease_detection.ipynb` | Notebook containing model development and evaluation. |
| `backend/main.py` | FastAPI backend and prediction logic. |
| `backend/models/plant_disease_model.keras` | Saved trained CNN model. |
| `backend/models/class_names.json` | Class-name mapping used to interpret model predictions. |
| `frontend/app.py` | Streamlit user interface. |
| `backend/requirements.txt` | Backend dependencies. |
| `frontend/requirements.txt` | Frontend dependencies. |

The dataset is not included in the repository and must be obtained separately.

## 3. Dataset

The dataset contains leaf images belonging to 15 categories across four crops.

### 3.1 Dataset Organization

The notebook expects the dataset to follow this directory structure:

```text
dataset/
├── train/
│   ├── Cassava_Bacterial_Blight/
│   ├── Cassava_Brown_Streak_Disease/
│   └── ...
├── validation/
│   ├── Cassava_Bacterial_Blight/
│   ├── Cassava_Brown_Streak_Disease/
│   └── ...
└── test/
    ├── Cassava_Bacterial_Blight/
    ├── Cassava_Brown_Streak_Disease/
    └── ...
```

Each split contains subdirectories corresponding to the 15 classes.

The notebook uses the training directory to establish the class-name mapping, which is saved as `class_names.json`. The same mapping is used when loading the validation and test datasets.

### 3.2 Dataset Distribution

| Dataset Split | Number of Images |
|---|---:|
| Training | 14,166 |
| Validation | 2,500 |
| Testing | 513 |
| **Total** | **17,179** |

The training dataset is used to learn model parameters, the validation dataset is used to monitor training performance, and the test dataset is reserved for final evaluation.

### 3.3 Data Loading and Preprocessing

The images are loaded using TensorFlow's image dataset utilities.

The preprocessing pipeline includes:

- Resizing images to 128 × 128 pixels.
- Loading images in RGB format.
- Encoding class labels as integer values.
- Shuffling the training dataset with a fixed seed.
- Keeping validation and test datasets unshuffled.
- Using batch processing with a batch size of 32.
- Applying dataset prefetching with `tf.data.AUTOTUNE`.

The validation and test datasets are not shuffled so that their labels remain aligned with their corresponding predictions during evaluation.

## 4. Model Architecture

The project uses a Sequential CNN developed with TensorFlow and Keras.

### 4.1 Input Configuration

| Parameter | Value |
|---|---|
| Input shape | 128 × 128 × 3 |
| Image dimensions | 128 × 128 |
| Colour channels | 3 (RGB) |
| Number of output classes | 15 |

### 4.2 Architecture

The model consists of the following layers:

| Layer | Configuration | Purpose |
|---|---|---|
| Input | 128 × 128 × 3 | Receives RGB images. |
| Rescaling | 1/255 | Normalizes pixel values. |
| RandomFlip | Horizontal | Applies data augmentation. |
| RandomRotation | 0.1 | Applies rotational augmentation. |
| Conv2D | 32 filters, ReLU | Extracts initial image features. |
| MaxPooling2D | Default pool size | Reduces spatial dimensions. |
| Conv2D | 64 filters, ReLU | Extracts more complex features. |
| MaxPooling2D | Default pool size | Reduces spatial dimensions. |
| Conv2D | 128 filters, ReLU | Extracts higher-level features. |
| MaxPooling2D | Default pool size | Reduces spatial dimensions. |
| Flatten | — | Converts feature maps into a vector. |
| Dense | 128 units, ReLU | Learns higher-level representations. |
| Dropout | 0.5 | Helps reduce overfitting. |
| Dense | 15 units, Softmax | Produces class probabilities. |

### 4.3 Model Parameters

| Parameter | Count |
|---|---:|
| Optimizer parameters | 8,579,232 |
| Trainable parameters | 4,289,615 |
| Non-trainable parameters | 0 |
| Total model parameters | 12,868,847 |

The final Softmax layer produces a probability distribution over the 15 classes. The class with the highest predicted probability is selected as the model's prediction.

## 5. Model Training

### 5.1 Training Configuration

The model was compiled using:

| Configuration | Value |
|---|---|
| Optimizer | Adam |
| Loss function | Sparse Categorical Crossentropy |
| Evaluation metric | Accuracy |
| Maximum epochs | 20 |
| Batch size | 32 |
| Input resolution | 128 × 128 |

Sparse Categorical Crossentropy is appropriate because the class labels are represented as integer values rather than one-hot encoded vectors.

### 5.2 Training Callbacks

Two callbacks were used during training:

**EarlyStopping**

- Monitors validation loss.
- Uses a patience value of 3 epochs.
- Restores the best model weights when training stops.

**ModelCheckpoint**

- Monitors validation loss.
- Saves the model with the best validation performance.
- Uses `best_plant_disease_model.keras` as its output file.

### 5.3 Saved Artifacts

The notebook produces the following artifacts:

| Artifact | Description |
|---|---|
| `plant_disease_model.keras` | Final trained model. |
| `best_plant_disease_model.keras` | Model checkpoint with the best monitored validation loss. |
| `plant_disease_history.pkl` | Saved training history. |
| `class_names.json` | Mapping of output indices to class names. |

The deployed backend currently loads `plant_disease_model.keras` and `class_names.json`.

## 6. Model Evaluation

The final model was evaluated on the reserved test dataset containing 513 images.

### 6.1 Overall Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 59.84% |
| Weighted Precision | 61.85% |
| Weighted Recall | 59.84% |
| Weighted F1-Score | Approximately 0.59 |
| Macro Precision | 0.62 |
| Macro Recall | 0.60 |
| Macro F1-Score | 0.60 |

The model correctly classified 307 out of the 513 test images.

### 6.2 Per-Class Performance

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Cassava Bacterial Blight | 0.20 | 0.25 | 0.22 |
| Cassava Brown Streak Disease | 0.33 | 0.41 | 0.37 |
| Cassava Green Mottle | 0.33 | 0.47 | 0.39 |
| Cassava Healthy | 0.36 | 0.17 | 0.24 |
| Cassava Mosaic Disease | 0.47 | 0.47 | 0.47 |
| Cocoa Anthracnose | 0.82 | 0.82 | 0.82 |
| Cocoa CSSVD | 0.76 | 0.78 | 0.77 |
| Cocoa Healthy | 0.71 | 0.71 | 0.71 |
| Cowpea Angular Leaf Spot | 0.89 | 0.55 | 0.68 |
| Cowpea Bean Rust | 0.71 | 0.84 | 0.77 |
| Cowpea Healthy | 0.95 | 0.95 | 0.95 |
| Maize Blight | 0.57 | 0.91 | 0.70 |
| Maize Common Rust | 0.71 | 0.28 | 0.40 |
| Maize Gray Leaf Spot | 0.70 | 0.50 | 0.58 |
| Maize Healthy | 0.85 | 0.92 | 0.88 |

### 6.3 Evaluation Observations

Performance varies considerably across the 15 categories.

Cowpea Healthy achieved particularly strong results, while several cassava categories performed less effectively.

Some possible contributing factors include:

- Differences in image quality and lighting.
- Visual similarities between certain disease symptoms.
- Images where leaves occupy only a small portion of the frame.
- Differences in the number of training examples across classes.

These are potential areas for further investigation rather than confirmed explanations for every classification error.

## 7. Backend Implementation

### 7.1 Technology

The backend uses:

- FastAPI for API development.
- TensorFlow/Keras for model loading and inference.
- NumPy for image-array manipulation.
- Pillow for image decoding and processing.

### 7.2 Model Loading

The backend loads the saved CNN and class mapping from the `backend/models/` directory.

It also verifies that both files exist and checks that the class mapping contains exactly 15 entries before starting the API.

### 7.3 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Returns a message confirming that the API is running. |
| `/health` | GET | Returns basic health information, model status, and the number of classes. |
| `/predict` | POST | Accepts an uploaded image and returns classification results. |

### 7.4 Prediction Endpoint

The `/predict` endpoint accepts an image through a multipart file upload.

**Supported image formats:**

- JPEG
- PNG
- WEBP

**Maximum file size:** 10 MB.

The endpoint performs the following operations:

1. Validates the uploaded file's content type.
2. Reads the uploaded image.
3. Rejects empty files and files exceeding the size limit.
4. Opens the image using Pillow.
5. Converts the image to RGB.
6. Resizes the image to 128 × 128 pixels.
7. Converts it into a NumPy array.
8. Adds a batch dimension.
9. Passes the resulting image to the trained CNN.
10. Identifies the predicted class and the three highest-probability classes.

The backend does not perform an additional division by 255 because the saved model contains its own Rescaling layer.

### 7.5 Prediction Response

A successful prediction returns a JSON response with the following structure:

```json
{
  "predicted_class": "Cocoa_Anthracnose",
  "confidence": 0.95,
  "top_predictions": [
    {
      "class_name": "Cocoa_Anthracnose",
      "confidence": 0.95
    },
    {
      "class_name": "Cocoa_CSSVD",
      "confidence": 0.03
    },
    {
      "class_name": "Cocoa_Healthy",
      "confidence": 0.02
    }
  ]
}
```

The values above are illustrative and do not represent a recorded model prediction.

The `confidence` field represents the highest Softmax output. It should not be interpreted as a guarantee that the prediction is correct or as a calibrated probability of correctness.

### 7.6 Error Handling

The backend handles several invalid-request conditions:

| HTTP Status | Condition |
|---|---|
| 400 | Unsupported file type. |
| 400 | Empty uploaded file. |
| 400 | Invalid or unreadable image. |
| 413 | Image exceeds the 10 MB limit. |

## 8. Frontend Implementation

### 8.1 Technology

The frontend is built with:

- Streamlit for the user interface.
- Requests for communicating with the backend.
- Pillow for displaying uploaded images.

### 8.2 Application Workflow

The frontend provides an image uploader that accepts JPG, JPEG, PNG, and WEBP files.

After an image is uploaded:

1. The image is displayed to the user.
2. Its dimensions are displayed.
3. The user selects the **Detect Plant Disease** button.
4. The frontend sends the image to the backend's `/predict` endpoint.
5. The backend processes the image and returns its predictions.
6. The frontend displays the predicted class, prediction confidence, and top three predictions.

### 8.3 API Configuration

The frontend obtains the backend URL using the following priority:

1. Streamlit secrets (`API_URL`).
2. The `API_URL` environment variable.
3. The default local address `http://127.0.0.1:8000`.

The application appends `/predict` to the configured API URL.

### 8.4 Request Handling

The frontend uses a request timeout of 120 seconds.

It also handles connection failures, request timeouts, unsuccessful API responses, and unexpected response formats by displaying appropriate error messages.

## 9. Installation and Execution

### 9.1 Requirements

Python must be installed, and the required packages must be installed separately for the backend and frontend.

The repository contains separate dependency files:

- `backend/requirements.txt`
- `frontend/requirements.txt`

### 9.2 Backend Setup

From the repository root:

```bash
cd backend
python -m venv venv
```

Activate the environment on Windows Command Prompt:

```cmd
venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the API:

```bash
python -m uvicorn main:app --reload
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

### 9.3 Frontend Setup

Open a separate terminal from the repository root:

```bash
cd frontend
python -m venv venv
```

Activate the environment:

```cmd
venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the Streamlit application:

```bash
python -m streamlit run app.py
```

The frontend will display its local access URL in the terminal.

### 9.4 Running the Notebook

The notebook is located in the repository root.

The dataset must first be placed in the expected `./dataset` directory structure. Install the notebook's required dependencies, open `plant_disease_detection.ipynb` in Jupyter Notebook or VS Code, and execute the cells in order.

The notebook is used for model development and evaluation; the deployed application uses the saved model artifacts.

## 10. Limitations

The current implementation has several limitations:

- Overall test accuracy is still limited.
- Performance varies significantly between plant categories.
- Some image samples have poor lighting or unclear visual features.
- Similar disease symptoms may be difficult to distinguish.
- The model uses a fixed input resolution of 128 × 128 pixels, which may limit the detail available for classification.
- Softmax confidence values are not necessarily calibrated measures of prediction reliability.

The application is an experimental educational project and should not be used as a substitute for professional agricultural diagnosis.

## 11. Future Improvements

Potential improvements include:

- Reviewing and improving the quality of cassava images.
- Investigating questionable dataset labels.
- Exploring transfer learning with pretrained CNN architectures.
- Experimenting with higher input resolutions.
- Improving data augmentation strategies.
- Addressing class imbalance and improving performance across all categories.
- Exploring model calibration and more reliable confidence estimates.

## 12. Conclusion

This project demonstrates an end-to-end application of deep learning to plant leaf classification.

It combines CNN development and evaluation with a FastAPI backend and Streamlit frontend, providing a working interface for image-based predictions across 15 plant categories.

Although the current model has room for improvement, the project establishes a foundation for further experimentation with computer vision and agricultural machine learning applications.