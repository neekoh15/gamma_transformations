import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

class ExperimentVisualizer:
    def __init__(self, df, output_dir="images"):
        """
        Inicializa el visualizador.
        Args:
            df (pd.DataFrame): Dataframe con los resultados crudos (todas las gammas).
            output_dir (str): Directorio donde guardar las imágenes.
        """
        self.df = df
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Configuración de estilo para gráficos académicos
        sns.set_theme(style="whitegrid")
        plt.rcParams.update({'figure.max_open_warning': 0})

    def plot_performance_curves(self):
        """Genera un gráfico de líneas por cada dataset comparando modelos."""
        datasets = self.df["Dataset"].unique()

        for ds in datasets:
            ds_data = self.df[self.df["Dataset"] == ds]
            
            plt.figure(figsize=(10, 6))
            
            # Graficar líneas
            sns.lineplot(data=ds_data, x="Gamma", y="P@1", hue="Model", 
                         marker="o", markersize=4, linewidth=2)
            
            # Línea vertical en Gamma=1.0 (Baseline)
            plt.axvline(x=1.0, color='gray', linestyle='--', label="Vanilla (Gamma=1.0)", alpha=0.7)
            
            plt.title(f"Gamma sensibility: {ds.upper()}", fontsize=14)
            plt.xlabel("Gamma (Smoothing < 1.0 < Sharpening)", fontsize=12)
            plt.ylabel("Precision@1", fontsize=12)
            plt.legend(title="Model")
            plt.tight_layout()
            
            # Guardar
            filename = os.path.join(self.output_dir, f"curve_{ds.replace('/', '_')}.png")
            plt.savefig(filename, dpi=300)
            plt.close()
            print(f"📊 Gráfico guardado: {filename}")

    def plot_gain_heatmap(self):
        """Genera un heatmap mostrando la ganancia porcentual máxima por par Dataset-Modelo."""
        summary_data = []

        # Calcular ganancias
        for (ds, mod), group in self.df.groupby(["Dataset", "Model"]):
            # Encontrar valor en Gamma=1.0
            idx_vanilla = (np.abs(group["Gamma"] - 1.0)).argmin()
            vanilla_score = group.iloc[idx_vanilla]["P@1"]
            
            # Encontrar mejor valor
            best_score = group["P@1"].max()
            
            # Ganancia %
            gain = (best_score - vanilla_score) / vanilla_score * 100
            summary_data.append({"Dataset": ds, "Model": mod, "Gain": gain})

        heatmap_df = pd.DataFrame(summary_data)
        pivot_table = heatmap_df.pivot(index="Model", columns="Dataset", values="Gain")

        plt.figure(figsize=(8, 6))
        sns.heatmap(pivot_table, annot=True, fmt=".2f", cmap="RdYlGn", center=0,
                    cbar_kws={'label': 'Ganancia Relativa (%)'})
        
        plt.title("Mapa de Calor: Ganancia Máxima por Smoothing/Sharpening")
        plt.tight_layout()
        
        filename = os.path.join(self.output_dir, "heatmap_gains.png")
        plt.savefig(filename, dpi=300)
        plt.close()
        print(f"🔥 Heatmap guardado: {filename}")

    def save_summary_csv(self):
        """Genera y guarda una tabla resumen limpia."""
        summary_rows = []

        for (ds, mod), group in self.df.groupby(["Dataset", "Model"]):
            # Vanilla
            idx_vanilla = (np.abs(group["Gamma"] - 1.0)).argmin()
            vanilla_row = group.iloc[idx_vanilla]
            
            # Best
            best_idx = group["P@1"].idxmax()
            best_row = group.loc[best_idx]
            
            gain = (best_row["P@1"] - vanilla_row["P@1"]) / vanilla_row["P@1"] * 100
            
            summary_rows.append({
                "Dataset": ds,
                "Model": mod,
                "Vanilla_P@1": round(vanilla_row["P@1"], 4),
                "Best_Gamma": round(best_row["Gamma"], 4),
                "Best_P@1": round(best_row["P@1"], 4),
                "Gain_Pct": round(gain, 2)
            })

        summary_df = pd.DataFrame(summary_rows)
        filename = os.path.join(self.output_dir, "summary_table.csv")
        summary_df.to_csv(filename, index=False)
        print(f"💾 Tabla resumen guardada: {filename}")
        return summary_df

    def generate_all(self):
        """Ejecuta todas las visualizaciones."""
        print("\n🎨 Generando visualizaciones...")
        self.plot_performance_curves()
        self.plot_gain_heatmap()
        return self.save_summary_csv()