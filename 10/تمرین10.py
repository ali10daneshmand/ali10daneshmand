from tensorflow.keras.datasets import reuters
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

# بارگذاری داده‌ها
max_words = 10000
(x_train, y_train), (x_test, y_test) = reuters.load_data(num_words=max_words, test_split=0.2)
max_len = 200
x_train = pad_sequences(x_train, maxlen=max_len)
x_test = pad_sequences(x_test, maxlen=max_len)
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

# تعریف و ارزیابی مدل با ترکیب‌های مختلف لایه‌ها و واحد‌ها
configurations = [
    {'layers': 1, 'units': 32},    # یک لایه با 32 واحد
    {'layers': 2, 'units': 64},    # دو لایه با 64 واحد
    {'layers': 3, 'units': 128}    # سه لایه با 128 واحد
]

for config in configurations:
    # ساخت مدل
    model = Sequential()
    model.add(Dense(config['units'], activation='relu', input_shape=(max_len,)))
    if config['layers'] >= 2:
        model.add(Dense(config['units'], activation='relu'))
    if config['layers'] >= 3:
        model.add(Dense(config['units'], activation='relu'))
    model.add(Dense(y_train.shape[1], activation='softmax'))  # لایه خروجی
    
    # کامپایل مدل
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # آموزش مدل
    model.fit(x_train, y_train, epochs=5, batch_size=32, validation_split=0.2, verbose=0)
    
    # ارزیابی مدل
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    
    print(f"Configuration: layers={config['layers']}, units={config['units']}")
    print(f"Test Accuracy: {accuracy:.4f}\n")
    