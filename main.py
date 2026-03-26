import pandas as pd
import numpy as np

# --- REGRESIÓN LINEAL  ---
def ejecutar_regresion():
    print("\n" + "="*65)
    print("1. REGRESIÓN LINEAL - ANÁLISIS DE RENDIMIENTO ESCOLAR")
    print("="*65)
    
    try:
        # Carga del archivo (Asegúrate de que se llame datos.xlsx)
        df = pd.read_excel("datos.xlsx", header=1)
        
        # Renombrar columnas para el procesamiento
        df.columns = ["Alumno", "Trabajos_Encargados", "Trabajos_entregados", "Faltas_alumnos",
                      "Examenes_realizados", "Faltas_profesor", "Promedio", "Materia", "Docente"]
        
        # Aplicar aleatorio a los datos
        df = df.sample(frac=1).reset_index(drop=True) 
        
        # Limpieza de datos y conversión numérica
        cols_num = ["Alumno", "Trabajos_Encargados", "Trabajos_entregados", "Faltas_alumnos", 
                    "Examenes_realizados", "Faltas_profesor", "Promedio"]
        
        for col in cols_num:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        
        df = df.dropna(subset=["Promedio"])
        df = df[df["Promedio"] > 0].reset_index(drop=True)

        # Codificación de variables categóricas (Materia y Docente)
        materias = {v: i for i, v in enumerate(df["Materia"].str.strip().unique())}
        docentes = {v: i for i, v in enumerate(df["Docente"].str.strip().unique())}
        df["Materia_cod"] = df["Materia"].str.strip().map(materias)
        df["Docente_cod"] = df["Docente"].str.strip().map(docentes)

        # DataFrame
        pd.set_option('display.max_rows', 10)
        print(df.drop(columns=['Materia_cod', 'Docente_cod']).to_string(max_rows=10))
        print(f"[{len(df)} rows x 9 columns]")

        # Preparación de matrices para entrenamiento
        X = df[["Trabajos_entregados", "Faltas_alumnos", "Examenes_realizados", "Materia_cod", "Docente_cod"]].values
        y = df["Promedio"].values.reshape(-1, 1)
        
        # Normalización
        X_norm = (X - np.mean(X, axis=0)) / np.std(X, axis=0)
        X_final = np.c_[np.ones(X_norm.shape[0]), X_norm] # Agregar Bias (Columna de 1s)
        
        # Algoritmo de Gradiente Descendiente
        theta = np.zeros((X_final.shape[1], 1))
        lr = 0.01
        for _ in range(1500):
            error = X_final.dot(theta) - y
            theta = theta - (lr/len(y)) * (X_final.T.dot(error))

        # Impresión de resultados de la regresión
        y_pred = X_final.dot(theta)
        print(f"\nMSE (Error Cuadrático Medio): {np.mean((y_pred - y)**2):.14f}")
        print("Primeras 5 predicciones:")
        for p in y_pred[:5]: print(f"[[{p[0]:.8f}]]")
        print("Primeros 5 valores reales:")
        for r in y[:5]: print(f"[[{int(r[0])}.]]")
        
    except FileNotFoundError:
        print("\nERROR CRÍTICO: No se encontró el archivo 'datos.xlsx'.")
        print("Verifica que el nombre sea exacto y esté en la misma carpeta que este script.")

# --- SECCIÓN 2: PERCEPTRÓN (COMPUERTA NAND) ---
def ejecutar_perceptron_nand():
    print("\n" + "="*65)
    print("2. MODELO DE PERCEPTRÓN - COMPUERTA LÓGICA NAND")
    print("="*65)
    
    # DATOS EN FORMATO VERTICAL (Según tabla de examen)
    # Entrada A y Entrada B
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    
    # Salida NAND esperada
    y_target = np.array([
        1, 
        1, 
        1, 
        0
    ])
    
    # Inicialización del modelo
    np.random.seed(42)
    weights = np.random.rand(2)
    bias = np.random.rand(1)
    lr = 0.1
    
    # Proceso de Entrenamiento
    print("Entrenando...")
    for epoch in range(100):
        errores_en_epoca = 0
        for i in range(len(X)):
            # Cálculo de la salida (Suma ponderada + Activación escalón)
            suma = np.dot(X[i], weights) + bias
            y_pred = 1 if suma >= 0 else 0
            
            # Ajuste de pesos si hay error
            error = y_target[i] - y_pred
            if error != 0:
                weights += lr * error * X[i]
                bias += lr * error
                errores_en_epoca += 1
        
        if errores_en_epoca == 0:
            print(f"Entrenamiento completado exitosamente  {epoch}.")
            break
            
    # PRUEBA FINAL Y SALIDA DE RESULTADOS
    print("\nRESULTADOS FINALES:")
    print("-" * 52)
    print("| Entrada A | Entrada B | Predicción | Valor Real |")
    print("-" * 52)
    for i in range(len(X)):
        suma_final = np.dot(X[i], weights) + bias
        pred_final = 1 if suma_final >= 0 else 0
        print(f"|     {X[i][0]}     |     {X[i][1]}     |      {pred_final}     |      {y_target[i]}     |")
    print("-" * 52)

# --- EJECUCIÓN DEL PROGRAMA ---
if __name__ == "__main__":
    ejecutar_regresion()
    ejecutar_perceptron_nand()