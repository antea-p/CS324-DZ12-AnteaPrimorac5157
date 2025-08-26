import warnings

import numpy as np
import pandas as pd

# seed se podesi na neku konstantnu vrijednost radi mogucnosti reprodukcije rezultata
SEED = 143
warnings.filterwarnings('ignore', category=FutureWarning)


def generate_initial_data(n_rows: int, random_seed: int = SEED) -> pd.DataFrame:
    #np.random.seed(random_seed)

    data = {
        'cs_101_ocena': np.random.randint(5, 11, n_rows),
        'it_101_ocena': np.random.randint(5, 11, n_rows),
        'ma_101_ocena': np.random.randint(5, 11, n_rows),
        'cs_115_izostanci': np.random.randint(0, 16, n_rows),
        'cs_115_polozen': np.random.randint(0, 2, n_rows),
        'cs_115_ocena': np.random.randint(5, 11, n_rows)
    }

    return pd.DataFrame(data)


def apply_grade_modifications(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # prvo provjeri da li je CS115 polozen
    mask_fail = (df['cs_115_polozen'] == 0)
    mask_pass = (df['cs_115_polozen'] == 1)

    # nepolozen ispit -> ocjena 5, polozen ispit -> min ocjena 6
    df.loc[mask_fail, 'cs_115_ocena'] = 5
    df.loc[mask_pass & (df['cs_115_ocena'] < 6), 'cs_115_ocena'] = 6

    # maske za modifikaciju ocjena (ako je ispit položen)
    mask_cs101 = mask_pass & (df['cs_101_ocena'] >= 8) & (df['cs_101_ocena'] <= 10)
    mask_izostanci_1 = mask_pass & (df['cs_115_izostanci'] >= 5) & (df['cs_115_izostanci'] <= 12)
    mask_izostanci_2 = mask_pass & (df['cs_115_izostanci'] >= 13) & (df['cs_115_izostanci'] <= 15)
    mask_ma101 = mask_pass & (df['ma_101_ocena'] >= 9) & (df['ma_101_ocena'] <= 10)

    # pomocna funkcija koja osigurava da smo uvijek unutar intervala mogucih ocjena
    def modify_grade(x: int, increment: int) -> int:
        if x == 5:  # ocjena 5 ce uvijek ostati ista
            return 5
        new_grade = x + increment
        return max(min(new_grade, 10), 6)  # ako je ispit polozen, ocjena je 6 <= x <= 10

    # primjena svakog pravila
    df.loc[mask_cs101, 'cs_115_ocena'] = df.loc[mask_cs101, 'cs_115_ocena'].apply(
        lambda x: modify_grade(x, 1))

    df.loc[mask_izostanci_1, 'cs_115_ocena'] = df.loc[mask_izostanci_1, 'cs_115_ocena'].apply(
        lambda x: modify_grade(x, -1))

    df.loc[mask_izostanci_2, 'cs_115_ocena'] = df.loc[mask_izostanci_2, 'cs_115_ocena'].apply(
        lambda x: modify_grade(x, -2))

    df.loc[mask_ma101, 'cs_115_ocena'] = df.loc[mask_ma101, 'cs_115_ocena'].apply(
        lambda x: modify_grade(x, 1))

    # u slučaju nepoloženog CS115 ocjena je UVIJEK 5
    df.loc[mask_fail, 'cs_115_ocena'] = 5

    return df

def main():
    try:
        df = generate_initial_data(n_rows=500)

        df_modified = apply_grade_modifications(df)

        df_modified.to_csv('dataset.csv', index=False)
        print("\nPodaci sačuvani u dataset.csv")

    except Exception as e:
        print(f"Desila se greška: {str(e)}")


if __name__ == "__main__":
    main()