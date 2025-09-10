import numpy as np
import time

# ایجاد ماتریس 1000x1000 با اعداد تصادفی
matrix = np.random.rand(1000, 1000)

# اندازه‌گیری زمان برای جمع ردیف‌ها
start_time = time.time()
row_sums = np.sum(matrix, axis=1)  # جمع ردیف‌ها
row_time = time.time() - start_time

# اندازه‌گیری زمان برای جمع ستون‌ها
start_time = time.time()
col_sums = np.sum(matrix, axis=0)  # جمع ستون‌ها
col_time = time.time() - start_time

# نمایش نتایج
print(f"Time for row sums: {row_time:.6f} seconds")
print(f"Time for column sums: {col_time:.6f} seconds")