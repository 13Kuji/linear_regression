"""
Скрипт для обучения модели линейной регрессии на данных о зарплатах.

Этот скрипт:
1. Загружает данные из CSV файла
2. Подготавливает данные (разделяет на признаки X и целевую переменную Y)
3. Обучает модель линейной регрессии
4. Делает предсказания и выводит результаты
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from linear_regression import LinearRegression


def load_data(file_path):
    """
    Загружает данные из CSV файла.
    
    Параметры:
    ----------
    file_path : str
        Путь к CSV файлу с данными
    
    Возвращает:
    -----------
    X : numpy.ndarray
        Матрица признаков (YearsExperience)
    Y : numpy.ndarray
        Вектор целевых значений (Salary)
    """
    print("=" * 60)
    print("ШАГ 1: Загрузка данных")
    print("=" * 60)
    
    # Загружаем данные с помощью pandas
    df = pd.read_csv(file_path)
    
    print(f"Загружено строк: {len(df)}")
    print(f"\nПервые 5 строк данных:")
    print(df.head())
    
    # Извлекаем признаки (X) и целевую переменную (Y)
    # В нашем случае:
    # - X (признак): YearsExperience - годы опыта работы
    # - Y (цель): Salary - зарплата
    X = df['YearsExperience'].values.reshape(-1, 1)  # reshape(-1, 1) преобразует в столбец
    Y = df['Salary'].values
    
    print(f"\nФорма X (признаки): {X.shape}")
    print(f"Форма Y (целевая переменная): {Y.shape}")
    print(f"\nПримеры данных:")
    print(f"Опыт работы: {X[:3].flatten()}")
    print(f"Зарплата: {Y[:3]}")
    
    return X, Y


def train_model(X, Y, learning_rate=0.01, iterations=1000):
    """
    Обучает модель линейной регрессии.
    
    Параметры:
    ----------
    X : numpy.ndarray
        Матрица признаков
    Y : numpy.ndarray
        Вектор целевых значений
    learning_rate : float
        Скорость обучения
    iterations : int
        Количество итераций
    
    Возвращает:
    -----------
    model : LinearRegression
        Обученная модель
    """
    print("\n" + "=" * 60)
    print("ШАГ 2: Обучение модели")
    print("=" * 60)
    
    # Создаем экземпляр модели
    model = LinearRegression(learning_rate=learning_rate, iterations=iterations)
    
    print(f"Параметры модели:")
    print(f"  - Скорость обучения (learning_rate): {learning_rate}")
    print(f"  - Количество итераций: {iterations}")
    print(f"\nНачинаем обучение...")
    print("-" * 60)
    
    # Обучаем модель
    model.fit(X, Y)
    
    print("-" * 60)
    print("Обучение завершено!")
    
    # Получаем обученные параметры
    params = model.get_parameters()
    print(f"\nОбученные параметры:")
    print(f"  - Вес (weight): {params['weights'][0]:.2f}")
    print(f"  - Свободный член (bias): {params['bias']:.2f}")
    
    # Интерпретация:
    # Уравнение модели: Salary = bias + weight * YearsExperience
    print(f"\nУравнение модели:")
    print(f"  Salary = {params['bias']:.2f} + {params['weights'][0]:.2f} * YearsExperience")
    
    return model


def evaluate_model(model, X, Y):
    """
    Оценивает качество модели и делает предсказания.
    
    Параметры:
    ----------
    model : LinearRegression
        Обученная модель
    X : numpy.ndarray
        Матрица признаков
    Y : numpy.ndarray
        Вектор реальных значений
    """
    print("\n" + "=" * 60)
    print("ШАГ 3: Оценка модели и предсказания")
    print("=" * 60)
    
    # Делаем предсказания на обучающих данных
    Y_pred = model.predict(X)
    
    # Вычисляем метрики качества
    # Mean Squared Error (MSE) - среднее квадратичное отклонение
    mse = np.mean((Y_pred - Y) ** 2)
    
    # Root Mean Squared Error (RMSE) - корень из MSE
    rmse = np.sqrt(mse)
    
    # Mean Absolute Error (MAE) - среднее абсолютное отклонение
    mae = np.mean(np.abs(Y_pred - Y))
    
    # R-squared (коэффициент детерминации) - показывает, насколько хорошо модель объясняет данные
    # R² = 1 - (SS_res / SS_tot)
    # где SS_res - сумма квадратов остатков, SS_tot - общая сумма квадратов
    ss_res = np.sum((Y - Y_pred) ** 2)
    ss_tot = np.sum((Y - np.mean(Y)) ** 2)
    r_squared = 1 - (ss_res / ss_tot)
    
    print(f"\nМетрики качества модели:")
    print(f"  - MSE (Mean Squared Error): {mse:.2f}")
    print(f"  - RMSE (Root Mean Squared Error): {rmse:.2f}")
    print(f"  - MAE (Mean Absolute Error): {mae:.2f}")
    print(f"  - R² (коэффициент детерминации): {r_squared:.4f}")
    
    # Показываем несколько примеров предсказаний
    print(f"\nПримеры предсказаний:")
    print(f"{'Опыт (лет)':<15} {'Реальная зарплата':<20} {'Предсказанная зарплата':<25} {'Ошибка':<15}")
    print("-" * 75)
    for i in range(min(10, len(X))):
        error = abs(Y[i] - Y_pred[i])
        print(f"{X[i][0]:<15.1f} {Y[i]:<20.0f} {Y_pred[i]:<25.2f} {error:<15.2f}")
    
    return Y_pred, mse, rmse, mae, r_squared


def make_predictions(model, years_experience_list):
    """
    Делает предсказания для новых данных.
    
    Параметры:
    ----------
    model : LinearRegression
        Обученная модель
    years_experience_list : list
        Список лет опыта для предсказания
    """
    print("\n" + "=" * 60)
    print("ШАГ 4: Предсказания для новых данных")
    print("=" * 60)
    
    # Преобразуем в нужный формат
    X_new = np.array(years_experience_list).reshape(-1, 1)
    
    # Делаем предсказания
    predictions = model.predict(X_new)
    
    print(f"\nПредсказания зарплаты:")
    print(f"{'Опыт (лет)':<15} {'Предсказанная зарплата':<25}")
    print("-" * 40)
    for years, salary in zip(years_experience_list, predictions):
        print(f"{years:<15.1f} {salary:<25.2f}")
    
    return predictions


def plot_results(X, Y, Y_pred, model):
    """
    Визуализирует результаты обучения модели.
    
    Параметры:
    ----------
    X : numpy.ndarray
        Матрица признаков
    Y : numpy.ndarray
        Вектор реальных значений
    Y_pred : numpy.ndarray
        Вектор предсказанных значений
    model : LinearRegression
        Обученная модель
    """
    print("\n" + "=" * 60)
    print("ШАГ 5: Визуализация результатов")
    print("=" * 60)
    
    # Создаем график
    plt.figure(figsize=(12, 5))
    
    # График 1: Данные и линия регрессии
    plt.subplot(1, 2, 1)
    plt.scatter(X, Y, color='blue', alpha=0.6, label='Реальные данные')
    plt.plot(X, Y_pred, color='red', linewidth=2, label='Линия регрессии')
    plt.xlabel('Годы опыта работы (YearsExperience)')
    plt.ylabel('Зарплата (Salary)')
    plt.title('Линейная регрессия: Зарплата vs Опыт работы')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # График 2: История стоимости (cost history)
    plt.subplot(1, 2, 2)
    plt.plot(model.cost_history, color='green')
    plt.xlabel('Итерация')
    plt.ylabel('Стоимость (MSE)')
    plt.title('История обучения (снижение стоимости)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('regression_results.png', dpi=150, bbox_inches='tight')
    print("\nГрафик сохранен в файл 'regression_results.png'")
    plt.show()


def main():
    """
    Главная функция, которая объединяет все этапы.
    """
    # Путь к файлу с данными
    data_file = 'salary_data.csv'
    
    # ШАГ 1: Загружаем данные
    X, Y = load_data(data_file)
    
    # ШАГ 2: Обучаем модель
    # Параметры можно настроить:
    # - learning_rate: скорость обучения (рекомендуется 0.01-0.1)
    # - iterations: количество итераций (рекомендуется 1000-10000)
    model = train_model(X, Y, learning_rate=0.01, iterations=1000)
    
    # ШАГ 3: Оцениваем модель
    Y_pred, mse, rmse, mae, r_squared = evaluate_model(model, X, Y)
    
    # ШАГ 4: Делаем предсказания для новых данных
    new_years = [0.5, 2.5, 5.0, 7.5, 10.0, 12.0, 15.0]
    make_predictions(model, new_years)
    
    # ШАГ 5: Визуализируем результаты
    plot_results(X, Y, Y_pred, model)
    
    print("\n" + "=" * 60)
    print("ВСЕ ЭТАПЫ ЗАВЕРШЕНЫ!")
    print("=" * 60)


if __name__ == "__main__":
    main()

