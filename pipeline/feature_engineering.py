import pandas as pd


def create_features(df):

    df = df.sort_values("timestamp").copy()

    # =====================================
    # FEATURES TEMPORAIS
    # =====================================

    df["hora"] = df["timestamp"].dt.hour
    df["dia_semana"] = df["timestamp"].dt.dayofweek
    df["mes"] = df["timestamp"].dt.month

    estacoes = {
        12: "verao",
        1: "verao",
        2: "verao",
        3: "outono",
        4: "outono",
        5: "outono",
        6: "inverno",
        7: "inverno",
        8: "inverno",
        9: "primavera",
        10: "primavera",
        11: "primavera"
    }

    df["estacao"] = df["mes"].map(estacoes)

    # =====================================
    # REINDEXA PARA FREQUÊNCIA HORÁRIA
    # =====================================

    df = (
        df.set_index("timestamp")
        .asfreq("h")
        .reset_index()
    )

    # Recria as temporais depois do reindex
    df["hora"] = df["timestamp"].dt.hour
    df["dia_semana"] = df["timestamp"].dt.dayofweek
    df["mes"] = df["timestamp"].dt.month
    df["estacao"] = df["mes"].map(estacoes)

    # =====================================
    # TEMPERATURA
    # =====================================

    if "temperatura_ar_c" in df.columns:

        df["temperatura_1h_atras"] = (
            df["temperatura_ar_c"].shift(1)
        )

        df["temperatura_3h_atras"] = (
            df["temperatura_ar_c"].shift(3)
        )

        df["variacao_temperatura_3h"] = (
            df["temperatura_ar_c"]
            - df["temperatura_3h_atras"]
        )

        df["media_temperatura_6h"] = (
            df["temperatura_ar_c"]
            .shift(1)
            .rolling(6, min_periods=6)
            .mean()
        )

    # =====================================
    # PRESSÃO
    # =====================================

    if "pressao_estacao_hpa" in df.columns:

        df["pressao_1h_atras"] = (
            df["pressao_estacao_hpa"].shift(1)
        )

        df["pressao_3h_atras"] = (
            df["pressao_estacao_hpa"].shift(3)
        )

        df["variacao_pressao_3h"] = (
            df["pressao_estacao_hpa"]
            - df["pressao_3h_atras"]
        )

        df["media_pressao_6h"] = (
            df["pressao_estacao_hpa"]
            .shift(1)
            .rolling(6, min_periods=6)
            .mean()
        )

    # =====================================
    # PRECIPITAÇÃO
    # =====================================

    if "precipitacao_mm" in df.columns:

        df["precipitacao_1h_atras"] = (
            df["precipitacao_mm"].shift(1)
        )

        df["precipitacao_acumulada_3h"] = (
            df["precipitacao_mm"]
            .shift(1)
            .rolling(3, min_periods=3)
            .sum()
        )

        df["precipitacao_acumulada_6h"] = (
            df["precipitacao_mm"]
            .shift(1)
            .rolling(6, min_periods=6)
            .sum()
        )

        df["precipitacao_acumulada_24h"] = (
            df["precipitacao_mm"]
            .shift(1)
            .rolling(24, min_periods=24)
            .sum()
        )

    # =====================================
    # UMIDADE
    # =====================================

    if "umidade_relativa_pct" in df.columns:

        df["umidade_1h_atras"] = (
            df["umidade_relativa_pct"].shift(1)
        )

        df["variacao_umidade_1h"] = (
            df["umidade_relativa_pct"]
            - df["umidade_1h_atras"]
        )

        df["media_umidade_6h"] = (
            df["umidade_relativa_pct"]
            .shift(1)
            .rolling(6, min_periods=6)
            .mean()
        )

    # =====================================
    # VENTO
    # =====================================

    if "velocidade_vento_ms" in df.columns:

        df["vento_1h_atras"] = (
            df["velocidade_vento_ms"].shift(1)
        )

        df["variacao_vento_1h"] = (
            df["velocidade_vento_ms"]
            - df["vento_1h_atras"]
        )

        df["vento_maximo_6h"] = (
            df["velocidade_vento_ms"]
            .shift(1)
            .rolling(6, min_periods=6)
            .max()
        )

    if "rajada_vento_ms" in df.columns:

        df["rajada_maxima_6h"] = (
            df["rajada_vento_ms"]
            .shift(1)
            .rolling(6, min_periods=6)
            .max()
        )

    print("Engenharia de atributos concluída.")

    return df