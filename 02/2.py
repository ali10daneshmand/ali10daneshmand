# تعریف تابع و گرادیان
def f(x):
    return (x - 1)**2 + 2

def gradient(x):
    return 2 * (x - 1)

# پارامترها
x = 3.0  # نقطه شروع
learning_rate = 0.1  # نرخ یادگیری
max_iterations = 100  # حداکثر تعداد تکرار
tolerance = 1e-6  # تحمل برای همگرایی

# الگوریتم گرادیان نزولی
for i in range(max_iterations):
    grad = gradient(x)
    new_x = x - learning_rate * grad
    if abs(new_x - x) < tolerance:
        break
    x = new_x

# نمایش نتیجه
print(f"Minimum found at x = {x:.6f}")
print(f"Function value at minimum = {f(x):.6f}")