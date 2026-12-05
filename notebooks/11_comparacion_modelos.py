# %%
# COMPARACIÓN DE ALTERNATIVAS DE CLUSTERING
# Reto Corona - The Crown Lab
#
# Objetivo:
# Comparar K-Means, Gaussian Mixture Model (GMM) y BIRCH
# bajo exactamente las mismas condiciones.
#
# Consumidor final: K = 5
# Empresa: K = 4

from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, Birch
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
)

# %%
# RUTAS

DATA = Path("../data")
RESULTADOS = Path("../resultados")
RESULTADOS.mkdir(exist_ok=True)

features = pd.read_parquet(DATA / "features_clientes.parquet")

print("Tamaño base:", features.shape)

print("\nTipos de cliente:")
print(features["Tipo Cliente"].value_counts())


# %%
# MISMAS VARIABLES UTILIZADAS EN LA SEGMENTACIÓN FINAL

VARIABLES = [
    "recencia_dias",
    "frecuencia",
    "valor_total",
    "n_categorias_distintas",
]

K_POR_TIPO = {
    "Consumidor final": 5,
    "Empresa": 4,
}


# %%
# PREPARACIÓN
#
# Repetimos exactamente la lógica del modelo final:
# - log1p en frecuencia
# - log1p en valor_total
# - StandardScaler
# - escalamiento independiente por tipo de cliente

def preparar_datos(df_tipo):

    X_original = df_tipo[VARIABLES].copy()

    X = X_original.copy()

    X["frecuencia"] = np.log1p(X["frecuencia"])
    X["valor_total"] = np.log1p(X["valor_total"])

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_original, X_scaled


# %%
# FUNCIÓN PARA ENTRENAR LOS TRES MODELOS

def entrenar_modelo(nombre, X, k, semilla=42):

    if nombre == "K-Means":

        modelo = KMeans(
            n_clusters=k,
            random_state=semilla,
            n_init=10
        )

        etiquetas = modelo.fit_predict(X)


    elif nombre == "GMM":

        modelo = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=semilla,
            n_init=3,
            max_iter=200,
            reg_covar=1e-6
        )

        etiquetas = modelo.fit_predict(X)


    elif nombre == "BIRCH":

        modelo = Birch(
            n_clusters=k
        )

        etiquetas = modelo.fit_predict(X)


    else:

        raise ValueError("Modelo no reconocido")

    return modelo, etiquetas


# %%
# MÉTRICAS INTERNAS

def evaluar_modelo(
    tipo_cliente,
    nombre_modelo,
    X,
    etiquetas,
    tiempo_ajuste
):

    # Silhouette sobre la misma muestra para todos los métodos
    n_muestra = min(10000, len(X))

    silhouette = silhouette_score(
        X,
        etiquetas,
        sample_size=n_muestra,
        random_state=42
    )

    davies = davies_bouldin_score(
        X,
        etiquetas
    )

    # distribución de tamaños
    conteos = pd.Series(etiquetas).value_counts()

    porcentaje_min = (
        conteos.min() /
        conteos.sum() *
        100
    )

    porcentaje_max = (
        conteos.max() /
        conteos.sum() *
        100
    )

    return {
        "Tipo Cliente": tipo_cliente,
        "Modelo": nombre_modelo,
        "K": len(np.unique(etiquetas)),
        "Silhouette": silhouette,
        "Davies_Bouldin": davies,
        "Cluster_min_%": porcentaje_min,
        "Cluster_max_%": porcentaje_max,
        "Tiempo_ajuste_seg": tiempo_ajuste,
    }


# %%
# ESTABILIDAD
#
# Repetimos K-Means y GMM con varias semillas
# y comparamos con Adjusted Rand Index.
#
# BIRCH no usa inicialización aleatoria,
# por lo que esta prueba por semillas no aplica.

def evaluar_estabilidad(
    nombre_modelo,
    X,
    k,
    semillas=(0, 1, 7, 21, 100)
):

    if nombre_modelo == "BIRCH":

        return np.nan

    # referencia
    _, referencia = entrenar_modelo(
        nombre_modelo,
        X,
        k,
        semilla=42
    )

    valores_ari = []

    for semilla in semillas:

        _, etiquetas = entrenar_modelo(
            nombre_modelo,
            X,
            k,
            semilla=semilla
        )

        ari = adjusted_rand_score(
            referencia,
            etiquetas
        )

        valores_ari.append(ari)

    return np.mean(valores_ari)


# %%
# COMPARACIÓN PRINCIPAL

resultados = []
asignaciones = {}

MODELOS = [
    "K-Means",
    "GMM",
    "BIRCH"
]

for tipo_cliente, k in K_POR_TIPO.items():

    print("\n")
    print("=" * 70)
    print(tipo_cliente.upper())
    print("=" * 70)

    df_tipo = features[
        features["Tipo Cliente"] == tipo_cliente
    ].copy()

    X_original, X_scaled = preparar_datos(df_tipo)

    asignaciones[tipo_cliente] = df_tipo[
        ["Cliente"]
    ].copy()

    for nombre_modelo in MODELOS:

        print(
            f"\nEntrenando {nombre_modelo} "
            f"con K={k}"
        )

        inicio = time.perf_counter()

        modelo, etiquetas = entrenar_modelo(
            nombre_modelo,
            X_scaled,
            k,
            semilla=42
        )

        tiempo = time.perf_counter() - inicio

        metricas = evaluar_modelo(
            tipo_cliente,
            nombre_modelo,
            X_scaled,
            etiquetas,
            tiempo
        )

        print("Evaluando estabilidad...")

        estabilidad = evaluar_estabilidad(
            nombre_modelo,
            X_scaled,
            k
        )

        metricas["ARI_estabilidad"] = estabilidad

        resultados.append(metricas)

        # Guardamos etiquetas para analizarlas después
        asignaciones[tipo_cliente][
            f"cluster_{nombre_modelo}"
        ] = etiquetas

        print(
            pd.Series(metricas)
        )


# %%
# TABLA FINAL DE MÉTRICAS

comparacion = pd.DataFrame(resultados)

print("\n")
print("=" * 90)
print("COMPARACIÓN FINAL")
print("=" * 90)

print(
    comparacion
    .round(4)
    .to_string(index=False)
)


# %%
# GUARDAR RESULTADOS

comparacion.to_csv(
    RESULTADOS /
    "comparacion_modelos_clustering.csv",
    index=False,
    encoding="utf-8-sig"
)

for tipo, df_asignaciones in asignaciones.items():

    nombre = (
        tipo.lower()
        .replace(" ", "_")
    )

    df_asignaciones.to_csv(
        RESULTADOS /
        f"asignaciones_comparacion_{nombre}.csv",
        index=False,
        encoding="utf-8-sig"
    )


# %%
# PERFILES DE CADA MODELO
#
# Aquí revisamos si los segmentos realmente
# producen perfiles comercialmente distinguibles.

perfiles = []

for tipo_cliente, k in K_POR_TIPO.items():

    df_tipo = features[
        features["Tipo Cliente"] == tipo_cliente
    ].copy()

    asignacion_tipo = asignaciones[tipo_cliente]

    df_tipo = df_tipo.merge(
        asignacion_tipo,
        on="Cliente",
        how="left"
    )

    for nombre_modelo in MODELOS:

        col_cluster = f"cluster_{nombre_modelo}"

        perfil = (
            df_tipo
            .groupby(col_cluster)
            .agg(
                clientes=("Cliente", "nunique"),
                recencia_mediana=(
                    "recencia_dias",
                    "median"
                ),
                frecuencia_mediana=(
                    "frecuencia",
                    "median"
                ),
                valor_mediano=(
                    "valor_total",
                    "median"
                ),
                categorias_medianas=(
                    "n_categorias_distintas",
                    "median"
                ),
                negocios_medianos=(
                    "n_negocios_distintos",
                    "median"
                ),
            )
            .reset_index()
        )

        perfil["porcentaje"] = (
            perfil["clientes"] /
            perfil["clientes"].sum() *
            100
        )

        perfil["Tipo Cliente"] = tipo_cliente
        perfil["Modelo"] = nombre_modelo

        perfiles.append(perfil)


perfiles = pd.concat(
    perfiles,
    ignore_index=True
)

perfiles.to_csv(
    RESULTADOS /
    "perfiles_comparacion_modelos.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nPERFILES GENERADOS")
print(
    perfiles.round(2).to_string(index=False)
)


# %%
# GRÁFICA SIMPLE: SILHOUETTE

for tipo_cliente in K_POR_TIPO:

    tabla = comparacion[
        comparacion["Tipo Cliente"]
        == tipo_cliente
    ]

    plt.figure(figsize=(7, 5))

    plt.bar(
        tabla["Modelo"],
        tabla["Silhouette"]
    )

    plt.ylabel("Silhouette Score")
    plt.title(
        f"Comparación de clustering - {tipo_cliente}"
    )

    plt.tight_layout()
    plt.show()


# %%
# GRÁFICA SIMPLE: DAVIES-BOULDIN

for tipo_cliente in K_POR_TIPO:

    tabla = comparacion[
        comparacion["Tipo Cliente"]
        == tipo_cliente
    ]

    plt.figure(figsize=(7, 5))

    plt.bar(
        tabla["Modelo"],
        tabla["Davies_Bouldin"]
    )

    plt.ylabel("Davies-Bouldin Index")
    plt.title(
        f"Comparación de clustering - {tipo_cliente}"
    )

    plt.tight_layout()
    plt.show()

# %%
# VALIDACIÓN FUERA DE TIEMPO - COMPARACIÓN DE MODELOS


from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, Birch
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score


# ============================================================
# 1. RUTAS Y CONSTANTES
# ============================================================

CWD = Path.cwd()

if (CWD / "data").exists():
    ROOT = CWD
elif (CWD.parent / "data").exists():
    ROOT = CWD.parent
else:
    raise FileNotFoundError(
        "No encontré la carpeta 'data'. "
        "Ejecuta el archivo desde la raíz del proyecto "
        "o desde la carpeta notebooks."
    )

DATA = ROOT / "data"
RESULTADOS = ROOT / "resultados"
RESULTADOS.mkdir(parents=True, exist_ok=True)

VARIABLES = [
    "recencia_dias",
    "frecuencia",
    "valor_total",
    "n_categorias_distintas",
]

K_POR_TIPO = {
    "Consumidor final": 5,
    "Empresa": 4,
}

FECHA_CORTE = pd.Timestamp("2024-12-31")

print("ROOT:", ROOT)
print("DATA:", DATA)
print("RESULTADOS:", RESULTADOS)


# ============================================================
# 2. FUNCIONES
# ============================================================

def preparar_datos(df_tipo):

    X = df_tipo[VARIABLES].copy()

    if X.isna().any().any():
        raise ValueError(
            "Hay valores faltantes en las variables de clustering. "
            "Revisa features_2024."
        )

    if (X["frecuencia"] < 0).any():
        raise ValueError(
            "Hay frecuencias negativas."
        )

    if (X["valor_total"] < 0).any():
        raise ValueError(
            "Hay valores totales negativos; "
            "no se puede aplicar log1p."
        )

    X["frecuencia"] = np.log1p(
        X["frecuencia"]
    )

    X["valor_total"] = np.log1p(
        X["valor_total"]
    )

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled


def entrenar_modelo(
    nombre,
    X,
    k,
    semilla=42
):

    if nombre == "K-Means":

        modelo = KMeans(
            n_clusters=k,
            random_state=semilla,
            n_init=10,
        )

    elif nombre == "GMM":

        modelo = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=semilla,
            n_init=3,
            max_iter=200,
            reg_covar=1e-6,
        )

    elif nombre == "BIRCH":

        modelo = Birch(
            n_clusters=k,
        )

    else:

        raise ValueError(
            f"Modelo no reconocido: {nombre}"
        )

    etiquetas = modelo.fit_predict(X)

    return modelo, etiquetas


def auc_por_segmento(
    etiquetas,
    y
):

    etiquetas = np.asarray(
        etiquetas
    )

    y = np.asarray(
        y
    ).astype(int)

    if len(np.unique(y)) < 2:
        return np.nan

    conteos = np.bincount(y)

    n_splits = min(
        5,
        int(conteos.min())
    )

    if n_splits < 2:
        return np.nan

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42,
    )

    predicciones = np.zeros(
        len(y),
        dtype=float
    )

    for train_idx, test_idx in cv.split(
        np.zeros(len(y)),
        y,
    ):

        train = pd.DataFrame({
            "cluster": etiquetas[train_idx],
            "recompra": y[train_idx],
        })

        tasas = (
            train
            .groupby("cluster")[
                "recompra"
            ]
            .mean()
        )

        tasa_global = (
            y[train_idx].mean()
        )

        predicciones[test_idx] = (
            pd.Series(
                etiquetas[test_idx]
            )
            .map(tasas)
            .fillna(tasa_global)
            .to_numpy()
        )

    return roc_auc_score(
        y,
        predicciones
    )


def eta2_recompra(
    etiquetas,
    y
):

    tabla = pd.DataFrame({
        "cluster": np.asarray(
            etiquetas
        ),
        "recompra": np.asarray(
            y
        ).astype(float),
    })

    tasa_global = (
        tabla["recompra"].mean()
    )

    resumen = (
        tabla
        .groupby("cluster")[
            "recompra"
        ]
        .agg([
            "count",
            "mean"
        ])
    )

    varianza_entre = (
        resumen["count"]
        * (
            resumen["mean"]
            - tasa_global
        ) ** 2
    ).sum()

    varianza_total = (
        len(tabla)
        * tasa_global
        * (1 - tasa_global)
    )

    if varianza_total <= 0:
        return np.nan

    return float(
        varianza_entre
        / varianza_total
    )


def evaluar_recompra(
    tipo_cliente,
    nombre_modelo,
    etiquetas,
    y
):

    tabla = pd.DataFrame({
        "cluster": etiquetas,
        "recompra": y,
    })

    resumen = (
        tabla
        .groupby("cluster")
        .agg(
            clientes=(
                "recompra",
                "size"
            ),
            tasa_recompra=(
                "recompra",
                "mean"
            ),
        )
        .reset_index()
    )

    resumen[
        "pct_clientes"
    ] = (
        resumen["clientes"]
        / resumen[
            "clientes"
        ].sum()
        * 100
    )

    minimo = (
        resumen[
            "tasa_recompra"
        ].min()
    )

    maximo = (
        resumen[
            "tasa_recompra"
        ].max()
    )

    resultado = {

        "Tipo Cliente":
            tipo_cliente,

        "Modelo":
            nombre_modelo,

        "Clusters":
            resumen[
                "cluster"
            ].nunique(),

        "Recompra_global_%":
            y.mean() * 100,

        "Recompra_min_%":
            minimo * 100,

        "Recompra_max_%":
            maximo * 100,

        "Spread_recompra_pp":
            (
                maximo
                - minimo
            ) * 100,

        "Eta2_recompra":
            eta2_recompra(
                etiquetas,
                y
            ),

        "AUC_segmento":
            auc_por_segmento(
                etiquetas,
                y
            ),

        "Cluster_min_%":
            resumen[
                "pct_clientes"
            ].min(),

        "Cluster_max_%":
            resumen[
                "pct_clientes"
            ].max(),
    }

    resumen[
        "Tipo Cliente"
    ] = tipo_cliente

    resumen[
        "Modelo"
    ] = nombre_modelo

    resumen[
        "tasa_recompra_%"
    ] = (
        resumen[
            "tasa_recompra"
        ]
        * 100
    )

    return (
        resultado,
        resumen
    )


# ============================================================
# 3. CARGAR BASES
# ============================================================

archivo_features = (
    DATA
    / "features_clientes.parquet"
)

archivo_datos = (
    DATA
    / "dataset_limpio.parquet"
)

if not archivo_features.exists():
    raise FileNotFoundError(
        f"No existe {archivo_features}"
    )

if not archivo_datos.exists():
    raise FileNotFoundError(
        f"No existe {archivo_datos}"
    )

features = pd.read_parquet(
    archivo_features,
    columns=[
        "Cliente",
        "Tipo Cliente"
    ],
)

datos = pd.read_parquet(
    archivo_datos,
    columns=[
        "Cliente",
        "Fecha Pedido",
        "ID Pedido",
        "Valor",
        "Categoria",
    ],
)

datos[
    "Fecha Pedido"
] = pd.to_datetime(
    datos[
        "Fecha Pedido"
    ],
    errors="coerce",
)

datos = datos.dropna(
    subset=[
        "Cliente",
        "Fecha Pedido"
    ]
).copy()

print(
    "\nRANGO DE FECHAS"
)

print(
    "Mínima:",
    datos[
        "Fecha Pedido"
    ].min()
)

print(
    "Máxima:",
    datos[
        "Fecha Pedido"
    ].max()
)

if (
    datos[
        "Fecha Pedido"
    ].max()
    <= FECHA_CORTE
):
    raise ValueError(
        "La base no tiene fechas posteriores "
        "al 31-dic-2024. Necesitas la versión "
        "final con fechas 2024-2026."
    )


# ============================================================
# 4. PASADO Y FUTURO
# ============================================================

historico = datos[
    datos[
        "Fecha Pedido"
    ]
    <= FECHA_CORTE
].copy()

futuro = datos[
    datos[
        "Fecha Pedido"
    ]
    > FECHA_CORTE
].copy()

print(
    "\nTRANSACCIONES"
)

print(
    "Hasta 2024:",
    len(historico)
)

print(
    "Después de 2024:",
    len(futuro)
)

print(
    "\nCLIENTES"
)

print(
    "Hasta 2024:",
    historico[
        "Cliente"
    ].nunique()
)

print(
    "Después de 2024:",
    futuro[
        "Cliente"
    ].nunique()
)


# ============================================================
# 5. FEATURES SOLO HASTA 2024
# ============================================================

features_2024 = (
    historico
    .groupby(
        "Cliente"
    )
    .agg(
        ultima_compra=(
            "Fecha Pedido",
            "max"
        ),
        frecuencia=(
            "ID Pedido",
            "nunique"
        ),
        valor_total=(
            "Valor",
            "sum"
        ),
        n_categorias_distintas=(
            "Categoria",
            "nunique"
        ),
    )
    .reset_index()
)

features_2024[
    "recencia_dias"
] = (
    FECHA_CORTE
    - features_2024[
        "ultima_compra"
    ]
).dt.days

meta_clientes = (
    features
    .drop_duplicates(
        "Cliente"
    )
)

features_2024 = (
    features_2024
    .merge(
        meta_clientes,
        on="Cliente",
        how="left",
    )
)

features_2024 = (
    features_2024[
        features_2024[
            "Tipo Cliente"
        ].isin(
            [
                "Consumidor final",
                "Empresa"
            ]
        )
    ]
    .copy()
)

print(
    "\nBASE 2024 POR TIPO"
)

print(
    features_2024[
        "Tipo Cliente"
    ]
    .value_counts()
)


# ============================================================
# 6. VARIABLE FUTURA: RECOMPRA
# ============================================================

clientes_futuro = set(
    futuro[
        "Cliente"
    ]
    .dropna()
    .unique()
)

features_2024[
    "recompra_futura"
] = (
    features_2024[
        "Cliente"
    ]
    .isin(
        clientes_futuro
    )
    .astype(int)
)

print(
    "\nRECOMPRA FUTURA GLOBAL (%)"
)

print(
    features_2024
    .groupby(
        "Tipo Cliente"
    )[
        "recompra_futura"
    ]
    .mean()
    .mul(100)
    .round(2)
)


# ============================================================
# 7. COMPARAR MODELOS FUERA DE TIEMPO
# ============================================================

resultados = []
detalles = []

for tipo_cliente in [
    "Consumidor final",
    "Empresa",
]:

    print(
        "\n"
        + "=" * 80
    )

    print(
        "VALIDACIÓN FUTURA -",
        tipo_cliente.upper()
    )

    print(
        "=" * 80
    )

    df_tipo = (
        features_2024[
            features_2024[
                "Tipo Cliente"
            ]
            == tipo_cliente
        ]
        .copy()
    )

    X_scaled = (
        preparar_datos(
            df_tipo
        )
    )

    y = (
        df_tipo[
            "recompra_futura"
        ]
        .to_numpy()
    )

    k_final = (
        K_POR_TIPO[
            tipo_cliente
        ]
    )

    configuraciones = [

        (
            "K-Means final",
            "K-Means",
            k_final
        ),

        (
            "GMM",
            "GMM",
            k_final
        ),

        (
            "BIRCH",
            "BIRCH",
            k_final
        ),

        (
            "K-Means K=2",
            "K-Means",
            2
        ),
    ]

    for (
        nombre_salida,
        algoritmo,
        k
    ) in configuraciones:

        print(
            f"\n{nombre_salida} "
            f"(K={k})"
        )

        _, etiquetas = (
            entrenar_modelo(
                algoritmo,
                X_scaled,
                k,
                semilla=42,
            )
        )

        (
            resultado,
            detalle
        ) = evaluar_recompra(
            tipo_cliente,
            nombre_salida,
            etiquetas,
            y,
        )

        resultados.append(
            resultado
        )

        detalles.append(
            detalle
        )

        print(
            pd.Series(
                resultado
            )
        )

        print(
            "\nRecompra por cluster:"
        )

        print(
            detalle[
                [
                    "cluster",
                    "clientes",
                    "pct_clientes",
                    "tasa_recompra_%",
                ]
            ]
            .sort_values(
                "tasa_recompra_%",
                ascending=False,
            )
            .round(2)
            .to_string(
                index=False
            )
        )


# ============================================================
# 8. TABLA FINAL
# ============================================================

comparacion_futuro = (
    pd.DataFrame(
        resultados
    )
)

print(
    "\n"
    + "=" * 120
)

print(
    "COMPARACIÓN FUERA DE TIEMPO"
)

print(
    "=" * 120
)

print(
    comparacion_futuro
    .round(4)
    .to_string(
        index=False
    )
)


# ============================================================
# 9. CONTROL K-MEANS FINAL vs K=2
# ============================================================

print(
    "\n"
    + "=" * 80
)

print(
    "CONTROL K-MEANS FINAL vs K=2"
)

print(
    "=" * 80
)

for tipo_cliente in [
    "Consumidor final",
    "Empresa",
]:

    tabla = (
        comparacion_futuro[
            comparacion_futuro[
                "Tipo Cliente"
            ]
            == tipo_cliente
        ]
        .set_index(
            "Modelo"
        )
    )

    spread_final = float(
        tabla.loc[
            "K-Means final",
            "Spread_recompra_pp",
        ]
    )

    spread_k2 = float(
        tabla.loc[
            "K-Means K=2",
            "Spread_recompra_pp",
        ]
    )

    if spread_k2 == 0:

        mejora = np.nan

    else:

        mejora = (
            spread_final
            / spread_k2
            - 1
        ) * 100

    print(
        f"\n{tipo_cliente}"
    )

    print(
        "Spread K-Means final:",
        round(
            spread_final,
            2
        ),
        "pp",
    )

    print(
        "Spread K=2:",
        round(
            spread_k2,
            2
        ),
        "pp",
    )

    print(
        "Mejora relativa:",
        (
            "N/A"
            if pd.isna(
                mejora
            )
            else
            f"{mejora:.2f}%"
        ),
    )


# ============================================================
# 10. GUARDAR RESULTADOS
# ============================================================

comparacion_futuro.to_csv(
    RESULTADOS
    / "comparacion_modelos_recompra_futura.csv",
    index=False,
    encoding="utf-8-sig",
)

detalle_futuro = pd.concat(
    detalles,
    ignore_index=True,
)

detalle_futuro.to_csv(
    RESULTADOS
    / "detalle_recompra_por_modelo_cluster.csv",
    index=False,
    encoding="utf-8-sig",
)

print(
    "\nGuardado:"
)

print(
    RESULTADOS
    / "comparacion_modelos_recompra_futura.csv"
)

print(
    RESULTADOS
    / "detalle_recompra_por_modelo_cluster.csv"
)


# ============================================================
# 11. GRÁFICAS
# ============================================================

for tipo_cliente in [
    "Consumidor final",
    "Empresa",
]:

    tabla = (
        comparacion_futuro[
            comparacion_futuro[
                "Tipo Cliente"
            ]
            == tipo_cliente
        ]
    )

    plt.figure(
        figsize=(8, 5)
    )

    plt.bar(
        tabla[
            "Modelo"
        ],
        tabla[
            "AUC_segmento"
        ],
    )

    plt.axhline(
        0.5,
        linestyle="--",
    )

    plt.ylabel(
        "AUC usando únicamente el segmento"
    )

    plt.title(
        "Diferenciación de recompra futura - "
        + tipo_cliente
    )

    plt.xticks(
        rotation=15
    )

    plt.tight_layout()
    plt.show()

    plt.figure(
        figsize=(8, 5)
    )

    plt.bar(
        tabla[
            "Modelo"
        ],
        tabla[
            "Eta2_recompra"
        ],
    )

    plt.ylabel(
        "Eta² de recompra"
    )

    plt.title(
        "Diferenciación ponderada de recompra - "
        + tipo_cliente
    )

    plt.xticks(
        rotation=15
    )

    plt.tight_layout()
    plt.show()


print(
    "\nLISTO: "
    "validación fuera de tiempo terminada."
)
# %%
