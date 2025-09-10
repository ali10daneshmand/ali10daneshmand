from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

# بارگذاری داده‌ها
max_features = 10000  # تعداد کلمات حداکثر
max_len = 200  # طول حداکثر دنباله
(x_train, y_train), (x_test, y_test) = imdb.load_data(num_words=max_features)
x_train = pad_sequences(x_train, maxlen=max_len)
x_test = pad_sequences(x_test, maxlen=max_len)

# تعریف و ارزیابی مدل با هایپرپارامترهای مختلف
hyperparameters = [
    {'units': 64, 'learning_rate': 0.01, 'epochs': 5},  # تنظیم پیش‌فرض
    {'units': 128, 'learning_rate': 0.001, 'epochs': 3},  # واحد بیشتر، نرخ یادگیری کمتر
    {'units': 32, 'learning_rate': 0.1, 'epochs': 7}     # واحد کمتر، نرخ یادگیری بالاتر
]

for params in hyperparameters:
    # ساخت مدل
    model = Sequential()
    model.add(Embedding(max_features, 32))
    model.add(LSTM(params['units']))
    model.add(Dense(1, activation='sigmoid'))
    
    # کامپایل مدل
    optimizer = Adam(learning_rate=params['learning_rate'])
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    
    # آموزش مدل
    model.fit(x_train, y_train, epochs=params['epochs'], batch_size=32, validation_split=0.2, verbose=0)
    
    # ارزیابی مدل
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    
    print(f"Hyperparameters: units={params['units']}, learning_rate={params['learning_rate']}, epochs={params['epochs']}")
    print(f"Test Accuracy: {accuracy:.4f}\n")