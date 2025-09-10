# تبدیل تصویر RGB به Grayscale بدون استفاده از کتابخانه‌های پردازش تصویر
def rgb_to_grayscale(rgb_image):
    height, width, _ = len(rgb_image), len(rgb_image[0]), 3
    grayscale = [[0 for _ in range(width)] for _ in range(height)]
    for i in range(height):
        for j in range(width):
            r, g, b = rgb_image[i][j]
            grayscale[i][j] = int(0.299 * r + 0.587 * g + 0.114 * b)
    return grayscale

# فرض: خواندن داده‌های تصویر RGB به صورت دستی (باید پیکسل‌ها رو جایگذاری کنید)
# اینجا یک نمونه کوچک از تصویر RGB فرضی قرار می‌دیم (باید با داده‌های واقعی جایگزین شود)
test_image = [
    [[255, 0, 0], [0, 255, 0], [0, 0, 255]],  # قرمز، سبز، آبی
    [[128, 128, 128], [255, 255, 255], [0, 0, 0]]  # خاکستری، سفید، سیاه
]

# تبدیل به Grayscale
grayscale_image = rgb_to_grayscale(test_image)

# ذخیره تصویر خاکستری به صورت متنی
with open('grayscale_image.txt', 'w') as f:
    for row in grayscale_image:
        f.write(str(row) + '\n')

# تبدیل به آرایه NumPy برای محاسبه BCE Loss
import numpy as np

original_image = np.array(test_image) / 255.0  # نرمال‌سازی

# فرض: تصویر بازسازی‌شده توسط ابزار AI (باید بعد از استفاده از ابزار آنلاین جایگذاری شود)
# اینجا یک نمونه فرضی قرار می‌دیم (باید با داده‌های واقعی جایگزین شود)
reconstructed_image = np.array([
    [[250, 10, 5], [10, 245, 10], [5, 10, 245]],
    [[130, 130, 130], [250, 250, 250], [10, 10, 10]]
]) / 255.0

# محاسبه BCE Loss
def bce_loss(y_true, y_pred):
    return -np.mean(y_true * np.log(y_pred + 1e-10) + (1 - y_true) * np.log(1 - y_pred + 1e-10))

loss_r = bce_loss(original_image[:,:,0], reconstructed_image[:,:,0])
loss_g = bce_loss(original_image[:,:,1], reconstructed_image[:,:,1])
loss_b = bce_loss(original_image[:,:,2], reconstructed_image[:,:,2])
total_loss = (loss_r + loss_g + loss_b) / 3

# نمایش نتایج
print("Grayscale Image:")
for row in grayscale_image:
    print(row)
print(f"\nBCE Loss for Red channel: {loss_r:.6f}")
print(f"BCE Loss for Green channel: {loss_g:.6f}")
print(f"BCE Loss for Blue channel: {loss_b:.6f}")
print(f"Total BCE Loss: {total_loss:.6f}")


##reconstructed_image = np.array([
  #  [[r1, g1, b1], [r2, g2, b2], [r3, g3, b3]],  # ردیف 1 پیکسل‌ها
   # [[r4, g4, b4], [r5, g5, b5], [r6, g6, b6]]   # ردیف 2 پیکسل‌ها
#]) / 255.0  # مقادیر رو با پیکسل‌های واقعی جایگزین کنید