# House Price Prediction using PyTorch

A regression-based machine learning project that predicts house prices using a Feed Forward Neural Network (FNN) implemented in PyTorch.

## Overview

This project demonstrates the end-to-end machine learning workflow:

- Data preprocessing
- Feature scaling
- Train/Test split
- Neural network implementation using PyTorch
- Model training and evaluation
- Saving trained model weights

The model is trained to learn relationships between housing features and property prices and generate price predictions for unseen data.

---

## Technologies Used

- Python
- PyTorch
- Scikit-Learn
- NumPy
- Pandas
- Google Colab

---

## Machine Learning Pipeline

### 1. Data Preparation

- Loaded housing dataset
- Separated features and target variable
- Split data into training and testing sets using an 80/20 ratio

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=15
)
```

### 2. Feature Scaling

Standardized input features using StandardScaler.

```python
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train_raw)
X_test = scaler.transform(X_test_raw)
```

### 3. Neural Network Architecture

The model consists of:

Input Layer

↓

Fully Connected Layer (64 neurons)

↓

ReLU Activation

↓

Fully Connected Layer (32 neurons)

↓

ReLU Activation

↓

Output Layer (1 neuron)

```python
class Model(nn.Module):
```

### Network Structure

```text
Input Features
      ↓
Linear Layer (64)
      ↓
ReLU
      ↓
Linear Layer (32)
      ↓
ReLU
      ↓
Output Layer
```

---

## Training Configuration

| Parameter | Value |
|------------|---------|
| Optimizer | Adam |
| Learning Rate | 0.01 |
| Loss Function | MSELoss |
| Epochs | 100 |

Training loop:

```python
loss.backward()
optimizer.step()
```

---

## Model Evaluation

Metrics used:

- Mean Squared Error (MSE)
- R² Score

Example Results:

```text
Mean Squared Error: 483736289280.00
R-squared: 0.80
```

An R² score of 0.80 indicates that the model explains approximately 80% of the variance in house prices.

---

## Saving the Model

```python
torch.save(
    model.state_dict(),
    "model_weights.pth"
)
```

---

## Future Improvements

- Hyperparameter tuning
- Cross-validation
- Feature engineering
- Model deployment using FastAPI
- Integration with a React frontend
- Docker containerization
- Cloud deployment (AWS)

---

## How to Run

Clone the repository:

```bash
git clone https://github.com/yourusername/house-price-prediction-pytorch.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the notebook:

```bash
jupyter notebook
```

---

## Learning Outcomes

This project helped develop practical experience in:

- PyTorch tensors
- Neural network design
- Backpropagation
- Optimizers
- Model evaluation
- Regression analysis
- Machine learning workflows

---

## Author

Raiyan Rahman

Software Engineer| Full Stack Developer | Aspiring Data Engineer & AI Engineer
