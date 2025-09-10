from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import numpy as np

# بارگذاری مجموعه داده MNIST digits
digits = load_digits()
X = digits.data
y = digits.target

# تقسیم داده‌ها به مجموعه آموزش و تست
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ارزیابی مدل با هایپرپارامترهای مختلف
hyperparameters = [
    {'C': 1.0, 'gamma': 'scale'},  # تنظیم پیش‌فرض
    {'C': 0.1, 'gamma': 'auto'},   # C کوچک، gamma خودکار
    {'C': 10.0, 'gamma': 0.001},   # C بزرگ، gamma کوچک
    {'C': 100.0, 'gamma': 0.0001}  # C خیلی بزرگ، gamma خیلی کوچک
]

for params in hyperparameters:
    # ایجاد و آموزش مدل
    svm = SVC(kernel='rbf', **params, random_state=42)
    svm.fit(X_train, y_train)
    
    # پیش‌بینی و محاسبه دقت
    y_pred = svm.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Hyperparameters: C={params['C']}, gamma={params['gamma']}")
    print(f"Accuracy: {accuracy:.4f}\n")