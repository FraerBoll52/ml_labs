import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


x1 = np.linspace(-5, 5, 501)
x2 = np.linspace(-10, 10, 501)

X1, X2 = np.meshgrid(x1, x2)


#  y = 2*x1^2 + 3*x2^2
def calculate_y(x1, x2):
    return 2 * x1**2 + 3 * x2**2


Y = calculate_y(X1, X2)

df = pd.DataFrame({
    'x1': X1.ravel(),
    'x2': X2.ravel(),
    'y': Y.ravel()
})

df.to_csv('data.csv', index=False)
print(f"CSV-файл создан. Строк: {len(df)}")
print(df.head())


df = pd.read_csv('data.csv')

# --- График y(x1), при x2 = 2 ---

x2_const = 2.0
df_x2const = df[np.isclose(df['x2'], x2_const)].sort_values('x1')
print(f"\nСтрок с x2 = {x2_const}: {len(df_x2const)}")

plt.figure(figsize=(10, 5))
plt.plot(
    df_x2const['x1'].to_numpy(),
    df_x2const['y'].to_numpy(),
    color='blue', linewidth=2, label='y(x1)'
)
plt.scatter(
    df_x2const['x1'].to_numpy(),
    df_x2const['y'].to_numpy(),
    color='red', s=8, label='точки'
)
plt.title(f'Зависимость y от x1 (x2 = {x2_const})')
plt.xlabel('x1')
plt.ylabel('y')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# при x1 = 1 ---
#  y = 2 + 3*x2^2
x1_const = 1.0
df_x1const = df[np.isclose(df['x1'], x1_const)].sort_values('x2')
print(f"Строк с x1 = {x1_const}: {len(df_x1const)}")

plt.figure(figsize=(10, 5))
plt.plot(
    df_x1const['x2'].to_numpy(),
    df_x1const['y'].to_numpy(),
    color='green', linewidth=2, label='y(x2)'
)
plt.scatter(
    df_x1const['x2'].to_numpy(),
    df_x1const['y'].to_numpy(),
    color='orange', s=8, label='точки'
)
plt.title(f'Зависимость y от x2 (x1 = {x1_const})')
plt.xlabel('x2')
plt.ylabel('y')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


stats = pd.DataFrame({
    'mean': df[['x1', 'x2', 'y']].mean(),
    'min': df[['x1', 'x2', 'y']].min(),
    'max': df[['x1', 'x2', 'y']].max()
})

print("\nСтатистика по столбцам:")
print(stats.to_string(float_format=lambda v: f"{v:.6f}"))


mean_x1 = df['x1'].mean()
mean_x2 = df['x2'].mean()


if np.isclose(mean_x1, 0, atol=1e-12):
    mean_x1 = 0.0
if np.isclose(mean_x2, 0, atol=1e-12):
    mean_x2 = 0.0

filtered = df[(df['x1'] < mean_x1) | (df['x2'] < mean_x2)]
filtered.to_csv('filtered.csv', index=False)

print(f"\nОтфильтровано строк: {len(filtered)} (из {len(df)})")
print(f"Среднее x1 = {mean_x1:.4f}, среднее x2 = {mean_x2:.4f}")


fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

x1_uniq = np.sort(df['x1'].unique())
x2_uniq = np.sort(df['x2'].unique())

X1g, X2g = np.meshgrid(x1_uniq, x2_uniq)
Yg = calculate_y(X1g, X2g)

surf = ax.plot_surface(
    X1g, X2g, Yg,
    cmap='viridis',
    edgecolor='none',
    alpha=0.9
)
fig.colorbar(surf, shrink=0.5, aspect=10, label='y')

ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_zlabel('y')
ax.set_title(r'3D-график функции $y = 2x_1^2 + 3x_2^2$')

plt.tight_layout()
plt.show()

