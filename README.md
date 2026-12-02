# Food Image Classification Using Deep Learning Models

A deep learning-based web application that classifies food images using three optimized TensorFlow Lite models: **Custom CNN, VGG16, and ResNet50**.

The application allows users to upload food images, select a classification model, view predicted food categories and confidence scores, and compare predictions with actual classes.

It also provides nutritional information and model evaluation metrics for 34 food categories through an interactive Flask web interface.

## ✨ Features

- Food image classification across 34 categories.
- Three deep learning models: Custom CNN, VGG16, and ResNet50.
- Optimized TensorFlow Lite models for lightweight inference.
- Image upload and prediction confidence scores.
- Actual versus predicted class comparison.
- Nutritional information including calories, protein, carbohydrates, fats, and fiber.
- Model evaluation metrics: precision, recall, F1-score, and confusion matrix.
- Redis integration for storing nutritional information and model metrics.
- Responsive web interface.

## 🧠 Deep Learning Models

| Model | Description |
|---|---|
| Custom CNN | Custom convolutional neural network trained for food classification. |
| VGG16 | Pretrained CNN architecture adapted using transfer learning. |
| ResNet50 | Residual neural network adapted using transfer learning. |

### Model Optimization

All three trained models were converted into TensorFlow Lite format using dynamic-range quantization to reduce model storage requirements.

| Model | Optimized Size |
|---|---:|
| Custom CNN | 6 MB |
| VGG16 | 14 MB |
| ResNet50 | 23 MB |
| **Total** | **43 MB** |

## 🛠️ Technologies Used

- **Programming:** Python
- **Deep Learning:** TensorFlow, Keras, TensorFlow Lite
- **Backend:** Flask
- **Database:** Redis, Upstash
- **Image Processing:** Pillow, NumPy
- **Frontend:** HTML, CSS, JavaScript
- **Deployment:** Render
- **Version Control:** Git, GitHub

## 📁 Project Structure

```text
Food-Classification-using-DL-Models/
│
├── app.py
├── seed_redis.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models_tflite/
│   ├── custom_cnn.tflite
│   ├── vgg16.tflite
│   └── resnet50.tflite
│
├── data/
│   ├── nutritional_facts.json
│   ├── class_indices.json
│   ├── metrics_custom_cnn.json
│   ├── metrics_vgg16.json
│   └── metrics_resnet50.json
│
├── templates/
│   └── index.html
│
└── static/
    ├── css/
    │   └── style.css
    └── js/
        └── script.js
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Tejasri0/Food-Classification-using-DL-Models.git

cd Food-Classification-using-DL-Models
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Configure your Upstash Redis connection:

```env
REDIS_URL=your_upstash_redis_connection_url
REDIS_KEY_PREFIX=food_classifier
```

Keep your credentials private. Never commit secrets to GitHub.

### 5. Initialize Redis

Run the following command to load nutritional information, class indices, and model evaluation metrics into Redis:

```bash
python seed_redis.py
```

Run this initially or whenever the JSON data is updated.

### 6. Run the Application

```bash
python app.py
```

Open your browser:

```text
http://127.0.0.1:5002
```

## 🔄 Application Workflow

1. User uploads a food image.
2. User selects the actual food category.
3. User chooses a classification model.
4. Flask receives the uploaded image.
5. The image is preprocessed and resized to the required input dimensions.
6. The selected TensorFlow Lite model performs inference.
7. The predicted food category and confidence score are generated.
8. Nutritional information and model metrics are retrieved from Redis.
9. The application displays prediction results and performance details.

## 📊 Model Evaluation

The application provides:

- **Accuracy:** Overall correctness of predictions.
- **Precision:** Correct positive predictions among all positive predictions.
- **Recall:** Correctly identified positive samples.
- **F1-score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** True positives, true negatives, false positives, and false negatives.

## 🌐 Deployment Architecture

The application uses:

- **GitHub:** Source code hosting and version control.
- **Upstash Redis:** Cloud-hosted database for nutritional information and model metrics.
- **Render:** Hosting the Flask web application.

## 🔮 Future Enhancements

- Improve classification accuracy.
- Support additional food categories.
- Further optimize inference speed and memory usage.
- Enhance nutritional analysis and food recommendations.
- Improve the user interface and model comparison features.

## 👩‍💻 Author

**K. Tejasri**

GitHub: [Tejasri0](https://github.com/Tejasri0)

---

⭐ If you find this project interesting, feel free to explore the repository and share your feedback!
