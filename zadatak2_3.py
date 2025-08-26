import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
import matplotlib.pyplot as plt
from util import load_data, prepare_single_feature, prepare_all_features, train_test_split_data, save_plot

pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

def train_and_evaluate_model(X: np.ndarray, y: np.ndarray, train_size: float, model_type: str):
    X_train, X_test, y_train, y_test = train_test_split_data(X, y, train_size)

    print(f"Veličina trening skupa: {len(X_train)}, veličina testnog skupa: {len(X_test)}")

    if model_type == 'linear':
        model = LinearRegression()
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        # zaokruzi predikcije jer su ocjene cijeli brojevi
        y_pred_rounded = np.round(predictions)
        y_pred_clipped = np.clip(y_pred_rounded, 5, 10)

        errors = np.sum(np.where(y_test != y_pred_clipped, 1, 0))
        accuracy = model.score(X_test, y_test)

        rounded_pred = y_pred_clipped

    elif model_type == 'logistic':
        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        errors = np.sum(np.where(y_test != predictions, 1, 0))
        accuracy = model.score(X_test, y_test)
        rounded_pred = predictions

    else: # ne bi se trebalo desiti ali sprecava upozorenja 'local variable might be referenced before assignment'
        raise ValueError(f"model_type must be 'linear' or 'logistic', got '{model_type}'")


    if X.shape[1] == 1: # ulazni podaci iz jedne kolone
        results_df = pd.DataFrame(X_test, columns=['Vrijednost kolone'])
    else: # ulazni podaci iz vise kolona
        feature_names = [f'Vrijednost kolone_{i + 1}' for i in range(X.shape[1])]
        results_df = pd.DataFrame(X_test, columns=feature_names)

    results_df['Predikcija'] = rounded_pred.astype(int)
    results_df['Stvarna vrijednost'] = y_test

    print(results_df.head(10))

    return model, rounded_pred, accuracy, errors, X_test, y_test


def plot_regression_results(X: np.ndarray, y: np.ndarray, model, predictions: np.ndarray,
                            feature_name: str, train_size: float, model_type: str, target_name: str):
    # sortiraj po X vrijednostima
    sort_idx = X.ravel().argsort()
    X_sorted = X[sort_idx]
    y_sorted = y[sort_idx]

    plt.scatter(X_sorted, y_sorted, color='blue', label='Stvarna vrijednost')

    if model_type == 'linear':
        pred_sorted = predictions[sort_idx]
        plt.plot(X_sorted, pred_sorted, color='red', label='Predikcija')
        ylabel = target_name
        title_suffix = target_name
    else:
        # dobij vjerojatnnost za klasu 1
        y_pred_proba = model.predict_proba(X_sorted)[:, 1]
        plt.plot(X_sorted, y_pred_proba, color='red', label='Vjerojatnost polaganja')
        ylabel = f'{target_name} (Vjerojatnost)'
        title_suffix = target_name

    plt.xlabel(feature_name)
    plt.ylabel(ylabel)

    model_name = 'Linearna' if model_type == 'linear' else 'Logistička'
    plt.title(f'{model_name} regresija: {feature_name} → {title_suffix}\n(Trening skup: {train_size * 100}%)')
    plt.legend()
    plt.grid(True, alpha=0.3)


def print_model_metrics(model, accuracy: float, errors: int, model_type: str):
    print(f"Preciznost (R²): {accuracy:.4f}")
    print(f"Broj grešaka: {errors}")
    print(f"Koeficijenti: {model.coef_}")

    if model_type == 'linear':
        print(f"Odsječak: {model.intercept_:.4f}")
    else:
        print(f"Odsječak: {model.intercept_[0]:.4f}")


def evaluate_regression_scenario(df: pd.DataFrame, scenario_number: int, scenario_description: str,
                                 target_column: str, model_type: str, feature_name: str = None):
    print(f"\n{scenario_number}. {scenario_description}:")

    if feature_name:
        X, y = prepare_single_feature(df, feature_name, target_column)
        create_plots = True
    else:
        X, y = prepare_all_features(df, target_column)
        create_plots = False

    if create_plots:
        plt.figure(figsize=(12, 5))

    for i, train_size in enumerate([0.75, 0.90]):
        print(f"\nTreniram nad {train_size * 100}% podataka:")

        model, predictions, accuracy, errors, X_test, y_test = train_and_evaluate_model(X, y, train_size, model_type)

        print_model_metrics(model, accuracy, errors, model_type)

        # grafikon crtaj samo kad su ulazni podaci u jednoj koloni
        if create_plots:
            plt.subplot(1, 2, i + 1)
            plot_regression_results(X_test, y_test, model, predictions, feature_name, train_size, model_type,
                                    target_column)

    if create_plots:
        save_plot(plt.gcf(), f'{model_type}_regression_{feature_name}.png')


def zadatak_2():
    df = load_data('dataset.csv')

    print("Usporedba modela linearne regresije")
    print("=" * 50)

    evaluate_regression_scenario(df, 1, "Koristeći samo cs_101_ocena", 'cs_115_ocena', 'linear',
                                 feature_name='cs_101_ocena')
    evaluate_regression_scenario(df, 2, "Koristeći samo cs_115_izostanci", 'cs_115_ocena', 'linear',
                                 feature_name='cs_115_izostanci')
    evaluate_regression_scenario(df, 3, "Koristeći sve kolone (osim cs_115_ocena i cs_115_polozen)", 'cs_115_ocena',
                                 'linear')

def zadatak_3():
    df = load_data('dataset.csv')

    print("Usporedba modela logističke regresije")
    print("=" * 50)

    evaluate_regression_scenario(df, 1, "Koristeći samo cs_101_ocena", 'cs_115_polozen', 'logistic',
                                 feature_name='cs_101_ocena')
    evaluate_regression_scenario(df, 2, "Koristeći samo cs_115_izostanci", 'cs_115_polozen', 'logistic',
                                 feature_name='cs_115_izostanci')
    evaluate_regression_scenario(df, 3, "Koristeći sve kolone (osim cs_115_ocena i cs_115_polozen)", 'cs_115_polozen',
                                 'logistic')


if __name__ == "__main__":
    print("=== LINEARNA REGRESIJA ===")
    zadatak_2()
    print("\n=== LOGISTIČKA REGRESIJA ===")
    zadatak_3()