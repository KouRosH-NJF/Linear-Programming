import numpy as np

def simplex(c, A, b, show_tableau=True):
    """
    پیاده‌سازی الگوریتم Simplex برای مسائل حداکثرسازی
    max z = c^T x
    subject to A x <= b , x >= 0
    
    ورودی‌ها:
        c : بردار ضرایب تابع هدف (لیست یا np.array)
        A : ماتریس ضرایب محدودیت‌ها
        b : بردار سمت راست محدودیت‌ها
        show_tableau : اگر True باشد، در هر مرحله جدول simplex چاپ می‌شود
    
    خروجی:
        (z_opt, x_opt) : مقدار بهینه و بردار جواب
    """
    
    # تبدیل به آرایه numpy
    c = np.array(c, dtype=float)
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    m, n = A.shape  # m = تعداد محدودیت‌ها , n = تعداد متغیرها

    # ساخت tableau اولیه
    tableau = np.zeros((m+1, n+m+1))
    tableau[:m, :n] = A
    tableau[:m, n:n+m] = np.eye(m)  # متغیرهای کمکی (slack)
    tableau[:m, -1] = b
    tableau[-1, :n] = -c  # تابع هدف (با علامت منفی برای ماکزیمم)

    basis = list(range(n, n+m))  # متغیرهای پایه اولیه

    if show_tableau:
        print("first table:")
        print(tableau)

    # شروع تکرار
    while True:
        # پیدا کردن ستونی با ضریب منفی در ردیف آخر (بهترین بهبود)
        col = np.argmin(tableau[-1, :-1])
        if tableau[-1, col] >= 0:
            break  # همه ضرایب >= 0 ⇒ جواب بهینه

        # پیدا کردن سطر خروجی (نسبت حداقل مثبت)
        ratios = []
        for i in range(m):
            if tableau[i, col] > 0:
                ratios.append(tableau[i, -1] / tableau[i, col])
            else:
                ratios.append(np.inf)
        row = np.argmin(ratios)
        if ratios[row] == np.inf:
            raise Exception("(unbounded)")

        # pivot کردن
        pivot = tableau[row, col]
        tableau[row, :] /= pivot
        for i in range(m+1):
            if i != row:
                tableau[i, :] -= tableau[i, col] * tableau[row, :]

        basis[row] = col

        if show_tableau:
            print("\nPivot in row", row, "col", col)
            print(tableau)

    # استخراج جواب
    x = np.zeros(n)
    for i in range(m):
        if basis[i] < n:
            x[basis[i]] = tableau[i, -1]

    z = tableau[-1, -1]
    return z, x


# ================== تست روی یک مثال ==================
if __name__ == "__main__":
    c = [1, -2, 1]   # ضرایب تابع هدف: a - 2b + c
    A = [
        [1, 2, 3],
        [2, 1, -1],
        [-1, 0, 3]
    ]
    b = [12, 6, 9]

    z_opt, x_opt = simplex(c, A, b, show_tableau=True)
    print("\nanswer:")
    print("x =", x_opt)
    print("z =", z_opt)
