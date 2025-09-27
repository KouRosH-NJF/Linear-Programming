import numpy as np
from scipy.optimize import linprog

# Costs of each food (Toman)
cost = [120000, 110000, 100000, 90000, 80000, 130000, 90000, 70000, 100000]

# Nutritional values: Protein, Carbs, Fat, Calories
nutrition = [
    [30, 28, 25, 20, 25, 20, 22, 18, 20],   # Protein
    [60, 60, 65, 50, 20, 25, 55, 45, 55],   # Carbs
    [25, 20, 18, 22, 15, 25, 15, 20, 18],   # Fat
    [650,600,580,550,400,500,520,500,500]   # Calories
]

# Total requirements for 27 servings (scale daily needs by factor 27/7 ~ 3.857)
factor = 27 / 7
min_req = [70*factor, 250*factor, 50*factor, 2200*factor]

# Convert >= to <= for linprog
A_ub = np.multiply(-1, nutrition)
b_ub = np.multiply(-1, min_req)

# Solve LP
bounds = [(1,6)] * 9
A_eq = [[1]*9]   # 1 for each food
b_eq = [27]

res = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method='highs')

# Display results
if res.success:
    foods = ["Chelo Kebab","Chelo Joojeh Kebab","Zereshk Polo with Chicken",
             "Pizza","Fried Chicken","Fesenjoon","Sabzi Polo with Fish",
             "Doner Sandwich","Tahchin"]
    print("Optimal solution found:")
    for i, x in enumerate(res.x):
        if x > 0.01:
            print(f"{foods[i]}: {x:.2f} servings")
    print("Minimum total cost:", round(res.fun,0), "Toman")
else:
    print("No solution found")
