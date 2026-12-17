# Plant Disease Detection Using CNN

A deep learning project that uses a Convolutional Neural Network (CNN) to classify plant leaf images into 15 categories covering cassava, cocoa, cowpea, and maize.

## Overview

The project includes:

- A Jupyter Notebook for data preprocessing, model development, training, and evaluation.
- A FastAPI backend that loads the trained CNN and exposes an image-classification API.
- A frontend application for uploading leaf images and viewing prediction results.

The backend accepts JPEG, PNG, and WEBP images up to 10 MB and returns the predicted class, its confidence score, and the three highest-probability classes.

## Supported Classes

**Cassava**
- Cassava Bacterial Blight
- Cassava Brown Streak Disease
- Cassava Green Mottle
- Cassava Healthy
- Cassava Mosaic Disease

**Cocoa**
- Cocoa Anthracnose
- Cocoa CSSVD
- Cocoa Healthy

**Cowpea**
- Cowpea Angular Leaf Spot
- Cowpea Bean Rust
- Cowpea Healthy

**Maize**
- Maize Blight
- Maize Common Rust
- Maize Gray Leaf Spot
- Maize Healthy

## Model Architecture

The model is a Sequential CNN built with TensorFlow/Keras. Its main components include:

- Image rescaling and data augmentation.
- Three convolutional layers with 32, 64, and 128 filters.
- Max-pooling layers.
- A Flatten layer.
- A 128-unit Dense layer.
- Dropout regularisation.
- A 15-unit Softmax output layer.

Input images are resized to 128 × 128 pixels.

## Dataset

The dataset is organised into three directories:

```text
dataset/
├── train/
├── validation/
└── test/
```

The current dataset contains:

| Split | Images |
|---|---:|
| Training | 14,166 |
| Validation | 2,500 |
| Testing | 513 |
| **Total** | **17,179** |

The dataset is not included in this repository. It must be obtained separately and placed in the expected directory structure before running the notebook.

## Current Performance

The current model achieved **59.84% test accuracy** on 513 test images.

Performance varies across the 15 categories. Some categories, particularly cowpea and certain cocoa and maize classes, achieved stronger results than several cassava categories.

See the [Technical Documentation](docs/technical-documentation.md) for the architecture, training procedure, detailed evaluation results, and limitations.

## Technologies Used

- Python
- TensorFlow
- Keras
- FastAPI
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Repository Structure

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

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/Munachi-Obaregwu/Plant-Disease-Detection
cd plant_disease_detection
```

### 2. Set up the backend

```bash
cd backend
python -m venv venv
```

Activate the virtual environment and install the dependencies:

**Windows (Command Prompt):**

```cmd
venv\Scripts\activate
```

```bash
python -m pip install -r requirements.txt
```

### 3. Set up the frontend

Open another terminal from the repository root:

```bash
cd frontend
python -m venv venv
```

Activate the environment and install its dependencies:

```cmd
venv\Scripts\activate
```

```bash
python -m pip install -r requirements.txt
```

### 4. Prepare the dataset

Place the dataset in the expected `dataset/` directory at the repository root, following the structure described above.

### 5. Run the notebook

Open `plant_disease_detection.ipynb` in Jupyter Notebook or VS Code and execute the cells in order.

### 6. Start the backend

From the `backend/` directory, activate its virtual environment and run:

```bash
python -m uvicorn main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

FastAPI's interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

### 7. Start the frontend

From the `frontend/` directory, activate its virtual environment, install the frontend dependencies, and run the frontend using its appropriate launch command.

Please refer to the technical documentation for further details on frontend configuration and additional setup details.

## Limitations and Future Improvements

The current model is an experimental implementation and should not be treated as a reliable substitute for professional plant disease diagnosis.

Future improvements will focus on:

- Reviewing and improving the quality of the cassava images.
- Checking questionable dataset labels.
- Exploring transfer learning and alternative CNN architectures.
- Experimenting with higher image resolutions and improved data augmentation.
- Improving performance across all 15 classes.

## Author

**Obaregwu Munachi David**

Aspiring Computer Science student and AI/ML enthusiast with an interest in machine learning, deep learning, and software development.

These projects represent part of my ongoing journey in exploring artificial intelligence and building practical applications with Python.

**Areas of Interest:**
- Artificial Intelligence and Machine Learning
- Deep Learning and Neural Networks
- Software Development
- Data Science

**Email:** [My Email](mailto:mdobaregwu@gmail.com)
**LinkedIn:** [Munachi Obaregwu](https://linkedin.com/in/munachi-obaregwu)
**GitHub:** [Munachi-Obaregwu](https://github.com/Munachi-Obaregwu)