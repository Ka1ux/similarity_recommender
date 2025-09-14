# Similarity-Based Recommendation System with Fashion-MNIST

This project demonstrates how to build a simple **classification and recommendation system** using the **Fashion-MNIST dataset**.  
The system classifies an input image (such as a shoe or shirt) and then recommends similar images from the dataset based on the predicted label.

## 📌 Features
- Train a **SGDClassifier** on the Fashion-MNIST dataset.  
- Preprocess external images to match dataset format (28x28 grayscale).  
- Predict the class of an external image (e.g., T-shirt, trouser, bag, shoe).  
- Retrieve and display up to 10 similar images from the dataset.  

## 🛠️ Technologies
- Python 3  
- Scikit-learn  
- OpenCV  
- NumPy  
- Matplotlib  
- Pandas  

## 📂 Dataset
We use the **Fashion-MNIST** dataset, which contains:
- 70,000 grayscale images (28x28 pixels).  
- 10 categories of fashion items (e.g., shirts, shoes, bags).  

Loaded directly via:
```python
from sklearn.datasets import fetch_openml
fashion = fetch_openml('fashion-mnist', version=1)
```

## 🚀 How It Works
1. Load and preprocess the Fashion-MNIST dataset.  
2. Train an `SGDClassifier` model with 20,000 samples.  
3. Load an external image, resize it to **28x28 pixels**, and normalize values.  
4. Predict the class of the external image.  
5. Recommend and display up to **10 similar images** from the dataset.  

## 📷 Example Workflow
- Input: external shoe image.  
- Model predicts label = **"Ankle Boot"**.  
- System displays 10 random "Ankle Boot" samples from the dataset.  

## ▶️ Running the Project
1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/similarity-recommender.git
   cd similarity-recommender
   ```
2. Install dependencies:
   ```bash
   pip install scikit-learn opencv-python numpy matplotlib pandas
   ```
3. Run the notebook or Python script in Google Colab / Jupyter.  
4. Upload an external image and get predictions + similar recommendations.  

## 🔮 Future Improvements
- Replace SGDClassifier with deep learning models (CNNs).  
- Improve similarity search using embeddings (e.g., cosine similarity).  
- Build a web interface for uploading images and getting recommendations.  

## 📜 License
This project is licensed under the MIT License.
