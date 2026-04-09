\# 🚦 Traffic Sign Classification with CNN (CS50 AI)



\## 📌 Overview

This project implements a \*\*Convolutional Neural Network (CNN)\*\* to classify traffic signs from images.



The model is trained on labeled image data and learns to recognize different categories of traffic signs based on visual features.



\---



\## 🧠 Problem Formulation



This is a \*\*multi-class classification problem\*\*:



\- \*\*Input (X)\*\* → Images of traffic signs (30×30 RGB)

\- \*\*Output (y)\*\* → One of `NUM\_CATEGORIES` classes



\---



\## 🧩 Approach



A CNN is used to automatically learn spatial features from images.



\### Why CNNs?

Unlike traditional models, CNNs:

\- Preserve spatial relationships

\- Detect patterns such as edges, shapes, and textures

\- Scale well to image data



\---



\## ⚙️ Model Architecture



The final model includes multiple improvements over a basic baseline:



```

Input (30×30×3)

&#x20;   ↓

Conv2D (32 filters, 3×3) + ReLU

&#x20;   ↓

Batch Normalization

&#x20;   ↓

MaxPooling (2×2)

&#x20;   ↓

Conv2D (64 filters, 3×3) + ReLU

&#x20;   ↓

Batch Normalization

&#x20;   ↓

MaxPooling (2×2)

&#x20;   ↓

Flatten

&#x20;   ↓

Dense (256 units) + ReLU

&#x20;   ↓

Dropout (0.3)

&#x20;   ↓

Dense (NUM\_CATEGORIES) + Softmax

```



\---



\## 🚀 Key Improvements \& Reasoning



\### 🔹 1. Deeper Convolutional Layers



\*\*Change:\*\*

\- Added a second Conv2D layer (32 → 64 filters)



\*\*Why:\*\*

\- Early layers detect simple features (edges)

\- Deeper layers detect complex patterns (shapes, objects)



👉 Improves feature extraction and model accuracy



\---



\### 🔹 2. Batch Normalization



\*\*Change:\*\*

\- Added `BatchNormalization()` after convolution layers



\*\*Why:\*\*

\- Stabilizes training by normalizing activations

\- Reduces internal covariate shift

\- Allows higher learning rates



👉 Leads to faster convergence and better performance



\---



\### 🔹 3. Increased Model Capacity



\*\*Change:\*\*

\- Dense layer increased from 128 → 256 units



\*\*Why:\*\*

\- More neurons allow the model to learn more complex relationships



👉 Improves representation power



\---



\### 🔹 4. Dropout Regularization



\*\*Change:\*\*

\- Added `Dropout(0.3)`



\*\*Why:\*\*

\- Prevents overfitting by randomly disabling neurons during training



👉 Improves generalization to unseen data



\---



\## 📊 Training Strategy



\- Optimizer: \*\*Adam\*\*

\- Loss: \*\*Categorical Crossentropy\*\*

\- Metrics: \*\*Accuracy\*\*

\- Validation split: \*\*20%\*\*

\- Early stopping with patience



\---



\## ▶️ Usage



Run the training script:



```bash

python3 traffic.py gtsrb

```



\---



\## 📈 Results



The improved model achieves:



\- Higher validation accuracy  

\- Faster convergence  

\- Reduced overfitting  



\---



\## 🧩 Key Concepts



\- Convolutional Neural Networks (CNNs)  

\- Feature extraction in images  

\- Batch normalization  

\- Regularization (Dropout)  

\- Early stopping  

\- Overfitting vs underfitting  



\---



\## 💡 What Makes This Interesting



This project demonstrates how incremental architectural improvements can significantly impact model performance.



It highlights:

\- The importance of \*\*feature hierarchy in CNNs\*\*

\- The role of \*\*stability techniques (BatchNorm)\*\*

\- The need for \*\*regularization in deep learning\*\*



\---



\## 🚀 Possible Improvements



\- Add more convolutional blocks  

\- Use transfer learning (e.g., pretrained models)  

\- Hyperparameter tuning (learning rate, batch size)  

\- Implement learning rate scheduling  

\- Visualize feature maps  



\---



\## 📚 Acknowledgements



This project is part of Harvard's \*\*CS50: Introduction to Artificial Intelligence with Python\*\*.



\---



\## 👨‍💻 Author



Karl Henrik May  

https://github.com/khmmay

