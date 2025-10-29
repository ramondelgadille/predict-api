import numpy as np
import pandas as pd

def generate_dataset(num_users=20, days_per_user=25, random_state=42):
    """
    Genera un dataset sintético con variables:
    - estado_n: estado de ánimo (0 = buen ánimo, 1 = mal ánimo)
    - calidad_n: calidad de sueño (0 = buena, 1 = mala)
    - deficit_n: déficit de sueño (0 = duerme bien >=8h, 1 = duerme <2h)
    - malestares_n: malestares físicos relacionados al estrés
    - desequilibrio: índice continuo (0-1)
    - status: categoría interpretada ('estable', 'riesgo', 'alerta')
    """
    rng = np.random.default_rng(random_state)
    rows = []

    for user_id in range(1, num_users + 1):
        baseline_mood = rng.uniform(0.1, 0.5)
        baseline_sleep_hours = rng.normal(7.5, 0.7)
        baseline_sleep_hours = np.clip(baseline_sleep_hours, 5, 9.5)
        baseline_stress = rng.uniform(0.1, 0.5)

        for day in range(days_per_user):
            sleep_hours = baseline_sleep_hours + rng.normal(0, 0.8)
            sleep_hours = float(np.clip(sleep_hours, 2, 10))

            # déficit de sueño
            if sleep_hours >= 8:
                deficit_n = 0.0
            elif sleep_hours <= 2:
                deficit_n = 1.0
            else:
                deficit_n = (8 - sleep_hours) / 6
            deficit_n = float(np.clip(deficit_n, 0, 1))

            # calidad del sueño
            calidad_n = (
                0.6 * deficit_n +
                0.2 * baseline_stress +
                rng.normal(0, 0.08)
            )
            calidad_n = float(np.clip(calidad_n, 0, 1))

            # estado de ánimo
            estado_n = (
                baseline_mood +
                0.4 * calidad_n +
                0.2 * deficit_n +
                rng.normal(0, 0.08)
            )
            estado_n = float(np.clip(estado_n, 0, 1))

            # malestares físicos
            malestar_latent = (
                baseline_stress +
                0.5 * calidad_n +
                0.5 * deficit_n +
                0.5 * estado_n +
                rng.normal(0, 0.1)
            )
            malestar_latent = float(np.clip(malestar_latent, 0, 1))

            if malestar_latent < 0.1:
                malestares_n = 0.0
            elif malestar_latent < 0.3:
                malestares_n = 0.25
            elif malestar_latent < 0.5:
                malestares_n = 0.5
            elif malestar_latent < 0.7:
                malestares_n = 0.75
            else:
                malestares_n = 1.0

            # índice continuo
            desequilibrio = (
                0.35 * estado_n +
                0.25 * calidad_n +
                0.20 * deficit_n +
                0.20 * malestares_n +
                rng.normal(0, 0.05)
            )
            desequilibrio = float(np.clip(desequilibrio, 0, 1))

            # status categórico
            if desequilibrio < 0.4:
                status = "estable"
            elif desequilibrio < 0.75:
                status = "riesgo"
            else:
                status = "alerta"

            rows.append({
                "user_id": user_id,
                "day_index": day,
                "estado_n": estado_n,
                "calidad_n": calidad_n,
                "deficit_n": deficit_n,
                "malestares_n": malestares_n,
                "desequilibrio": desequilibrio,
                "status": status
            })

    df = pd.DataFrame(rows)
    return df

if __name__ == "__main__":
    df = generate_dataset()
    df.to_csv("dataset_desequilibrio.csv", index=False)
    print("Dataset generado: dataset_desequilibrio.csv")
