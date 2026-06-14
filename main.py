"""
Interfaz Gráfica de Usuario (GUI) para el Modelo Predictivo de Fútbol.
Permite ingresar equipos, árbitro, cuotas de apuestas y ver las predicciones en tiempo real.
Ejecuta la predicción en segundo plano de forma asíncrona para no congelar la GUI.
"""

import sys
import os
import threading
import tkinter as tk
from tkinter import ttk
from tkinter import messagebox
from tkinter import scrolledtext

# Importar el pipeline y las funciones desde predictive_model
try:
    from predictive_model import FootballPredictivePipeline, predecir_partido
except ImportError:
    messagebox.showerror(
        "Error de Importación",
        "No se pudo encontrar 'predictive_model.py'. Asegúrese de que ambos archivos estén en la misma carpeta."
    )
    sys.exit(1)


class TextRedirector:
    """Redirige sys.stdout a un widget de texto scrolledtext de forma segura entre hilos."""
    def __init__(self, text_widget):
        self.text_widget = text_widget

    def write(self, string):
        # Utilizar .after para garantizar actualizaciones de interfaz seguras desde hilos secundarios
        self.text_widget.after(0, self._append_text, string)

    def _append_text(self, string):
        self.text_widget.configure(state="normal")
        self.text_widget.insert("end", string)
        self.text_widget.see("end")
        self.text_widget.configure(state="disabled")

    def flush(self):
        pass


class PredictiveApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Predictor de Fútbol Pro - Mundial 2026")
        self.root.geometry("900x700")
        self.root.minsize(800, 600)
        
        # Paleta de Colores Oscuro Premium
        self.bg_main = "#1e1e2e"       # Fondo general
        self.bg_frame = "#252538"      # Fondo de secciones
        self.fg_text = "#cdd6f4"       # Texto claro
        self.fg_label = "#a6adc8"      # Texto de etiquetas secundarias
        self.accent_color = "#89b4fa"   # Azul premium para botones y foco
        self.button_hover = "#b4befe"  # Color de hover en botones
        self.bg_entry = "#313244"      # Fondo de inputs
        
        self.root.configure(bg=self.bg_main)
        
        # Lista de selecciones por defecto (Mundialistas)
        self.default_teams = [
            "Netherlands", "Japan", "Argentina", "France", "Brazil", 
            "Germany", "Spain", "England", "Morocco", "Croatia", 
            "Uruguay", "USA", "Mexico", "Portugal", "Italy", "Belgium"
        ]
        
        # Variables de control
        self.is_running = False
        
        # Crear estilos personalizados para ttk
        self._setup_styles()
        
        # Construir Interfaz
        self._build_ui()

    def _setup_styles(self):
        """Configura los estilos de la librería ttk para acoplarse al tema oscuro."""
        style = ttk.Style()
        style.theme_use("clam")
        
        # Estilo para Combobox
        style.configure("TCombobox", 
                        fieldbackground=self.bg_entry, 
                        background=self.accent_color,
                        foreground=self.fg_text,
                        arrowcolor=self.fg_text)
        style.map("TCombobox", 
                  fieldbackground=[("readonly", self.bg_entry)],
                  foreground=[("readonly", self.fg_text)])
        
        # Estilo para LabelFrames
        style.configure("TLabelframe", 
                        background=self.bg_frame, 
                        foreground=self.accent_color,
                        bordercolor=self.bg_entry)
        style.configure("TLabelframe.Label", 
                        background=self.bg_frame, 
                        foreground=self.accent_color,
                        font=("Segoe UI", 10, "bold"))

    def _build_ui(self):
        # 1. Cabecera Banner
        header_frame = tk.Frame(self.root, bg=self.bg_frame, height=70, bd=1, relief="raised")
        header_frame.pack(fill="x", padx=15, pady=10)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(
            header_frame, 
            text="PREDICTOR DE FÚTBOL & DETECCIÓN DE VALUE BETTING", 
            font=("Segoe UI", 16, "bold"), 
            bg=self.bg_frame, 
            fg=self.accent_color
        )
        title_label.pack(side="left", padx=15, pady=15)
        
        subtitle_label = tk.Label(
            header_frame, 
            text="Mundial 2026 (Poisson & XGBoost)", 
            font=("Segoe UI", 9, "italic"), 
            bg=self.bg_frame, 
            fg=self.fg_label
        )
        subtitle_label.pack(side="right", padx=15, pady=20)
        
        # Contenedor central (Inputs a la izquierda, Consola a la derecha)
        main_container = tk.Frame(self.root, bg=self.bg_main)
        main_container.pack(fill="both", expand=True, padx=15, pady=5)
        
        # --- PANEL IZQUIERDO: INPUTS ---
        input_pane = tk.Frame(main_container, bg=self.bg_main, width=320)
        input_pane.pack(side="left", fill="y", padx=(0, 10))
        
        # Sección Equipos
        teams_frame = ttk.LabelFrame(input_pane, text=" Equipos & Árbitro ")
        teams_frame.pack(fill="x", pady=(0, 10), ipady=5)
        
        tk.Label(teams_frame, text="Equipo Local:", bg=self.bg_frame, fg=self.fg_label, font=("Segoe UI", 9)).pack(anchor="w", padx=10, pady=(5, 2))
        self.combo_local = ttk.Combobox(teams_frame, values=self.default_teams)
        self.combo_local.pack(fill="x", padx=10, pady=(0, 5))
        self.combo_local.set("Netherlands")
        
        tk.Label(teams_frame, text="Equipo Visitante:", bg=self.bg_frame, fg=self.fg_label, font=("Segoe UI", 9)).pack(anchor="w", padx=10, pady=(5, 2))
        self.combo_away = ttk.Combobox(teams_frame, values=self.default_teams)
        self.combo_away.pack(fill="x", padx=10, pady=(0, 5))
        self.combo_away.set("Japan")
        
        tk.Label(teams_frame, text="Árbitro Designado:", bg=self.bg_frame, fg=self.fg_label, font=("Segoe UI", 9)).pack(anchor="w", padx=10, pady=(5, 2))
        self.entry_ref = tk.Entry(teams_frame, bg=self.bg_entry, fg=self.fg_text, insertbackground=self.fg_text, relief="flat", font=("Segoe UI", 10))
        self.entry_ref.pack(fill="x", padx=10, pady=(0, 5))
        self.entry_ref.insert(0, "Anthony Taylor")
        
        # Sección Cuotas
        odds_frame = ttk.LabelFrame(input_pane, text=" Cuotas de la Casa de Apuestas ")
        odds_frame.pack(fill="x", pady=5, ipady=5)
        
        # Helper para crear labels e inputs en grid
        def add_odd_row(frame, text, row, default_val):
            lbl = tk.Label(frame, text=text, bg=self.bg_frame, fg=self.fg_label, font=("Segoe UI", 9))
            lbl.grid(row=row, column=0, sticky="w", padx=10, pady=5)
            
            entry = tk.Entry(frame, width=12, bg=self.bg_entry, fg=self.fg_text, insertbackground=self.fg_text, relief="flat", font=("Segoe UI", 10))
            entry.grid(row=row, column=1, sticky="ew", padx=10, pady=5)
            entry.insert(0, default_val)
            return entry
            
        odds_frame.grid_columnconfigure(1, weight=1)
        self.odd_1 = add_odd_row(odds_frame, "Victoria Local '1':", 0, "1.91")
        self.odd_x = add_odd_row(odds_frame, "Empate 'X':", 1, "3.40")
        self.odd_2 = add_odd_row(odds_frame, "Victoria Visitante '2':", 2, "4.00")
        self.odd_over = add_odd_row(odds_frame, "Más de 2.5 Goles (Over):", 3, "1.95")
        self.odd_under = add_odd_row(odds_frame, "Menos de 2.5 Goles (Under):", 4, "1.78")
        
        # Botón Prominente
        self.btn_predict = tk.Button(
            input_pane, 
            text="Calcular Predicción y Buscar Valor", 
            font=("Segoe UI", 10, "bold"), 
            bg=self.accent_color, 
            fg="#11111b", 
            activebackground=self.button_hover, 
            activeforeground="#11111b",
            relief="flat", 
            command=self.start_prediction
        )
        self.btn_predict.pack(fill="x", pady=15, ipady=8)
        
        # Barra de estado
        self.lbl_status = tk.Label(
            input_pane, 
            text="Listo para analizar", 
            font=("Segoe UI", 9), 
            bg=self.bg_main, 
            fg=self.fg_label
        )
        self.lbl_status.pack(fill="x", pady=5)
        
        # --- PANEL DERECHO: CONSOLA DE SALIDA ---
        output_pane = tk.Frame(main_container, bg=self.bg_main)
        output_pane.pack(side="right", fill="both", expand=True)
        
        console_label = tk.Label(
            output_pane, 
            text="CONSOLA DE ANÁLISIS EN TIEMPO REAL:", 
            font=("Segoe UI", 10, "bold"), 
            bg=self.bg_main, 
            fg=self.fg_label
        )
        console_label.pack(anchor="w", pady=(0, 5))
        
        self.txt_console = scrolledtext.ScrolledText(
            output_pane, 
            bg="#11111b", 
            fg="#a6e3a1",  # Texto verde estilo terminal hacker
            insertbackground="#a6e3a1", 
            font=("Consolas", 10), 
            relief="flat"
        )
        self.txt_console.pack(fill="both", expand=True)
        self.txt_console.configure(state="disabled")
        
        # Redireccionar consola
        self.redirector = TextRedirector(self.txt_console)

    def set_status(self, text, color=None):
        """Actualiza el texto y color del label de estado de forma segura."""
        if not color:
            color = self.fg_label
        self.lbl_status.configure(text=text, fg=color)

    def start_prediction(self):
        """Valida entradas y lanza el hilo de ejecución para no congelar la GUI."""
        if self.is_running:
            return
            
        local = self.combo_local.get().strip()
        away = self.combo_away.get().strip()
        referee = self.entry_ref.get().strip()
        
        # 1. Validar Nombres de Equipos idénticos
        if not local or not away:
            messagebox.showerror("Error de Validación", "Debe seleccionar o escribir los nombres de ambos equipos.")
            return
            
        if local.lower() == away.lower():
            messagebox.showerror("Error de Validación", "El equipo Local y el Visitante no pueden ser el mismo.")
            return
            
        if not referee:
            messagebox.showerror("Error de Validación", "Por favor ingrese el nombre del árbitro.")
            return
            
        # 2. Validar Cuotas de Apuestas numéricas obligatorias
        odds_dict = {}
        try:
            odds_dict['1'] = float(self.odd_1.get())
            odds_dict['X'] = float(self.odd_x.get())
            odds_dict['2'] = float(self.odd_2.get())
            odds_dict['over_2.5'] = float(self.odd_over.get())
            odds_dict['under_2.5'] = float(self.odd_under.get())
            
            # Comprobar que sean valores positivos
            for k, val in odds_dict.items():
                if val <= 1.0:
                    raise ValueError(f"La cuota '{k}' debe ser mayor a 1.0.")
        except ValueError as ex:
            messagebox.showerror("Error de Cuotas", f"Entrada de cuota inválida: {ex}\nAsegúrese de usar formato numérico (ej: 1.91).")
            return
            
        # Limpiar consola anterior
        self.txt_console.configure(state="normal")
        self.txt_console.delete("1.0", "end")
        self.txt_console.configure(state="disabled")
        
        # Bloquear botón y arrancar hilo
        self.is_running = True
        self.btn_predict.configure(state="disabled")
        self.set_status("Analizando datos... Por favor espere", self.accent_color)
        
        # Ejecutar en segundo plano
        prediction_thread = threading.Thread(
            target=self.run_pipeline_thread,
            args=(local, away, referee, odds_dict)
        )
        prediction_thread.daemon = True
        prediction_thread.start()

    def run_pipeline_thread(self, local, away, referee, odds):
        """Ejecuta toda la lógica del pipeline. Corre en un hilo secundario."""
        # Redirigir stdout de forma segura
        old_stdout = sys.stdout
        sys.stdout = self.redirector
        
        try:
            # Instanciar el pipeline con los valores solicitados
            print("=========================================================")
            print(" INICIANDO PIPELINE DE TRADING DEPORTIVO (MUNDIAL 2026)")
            print("=========================================================")
            
            # Usamos la liga internacional Mundial y temporada 2026 como se pidió
            pipeline = FootballPredictivePipeline(league="INT-World Cup", season="2026")
            
            # Cargar datos (con timeout de 20s en driver + fallbacks robustos)
            pipeline.load_data()
            
            # Entrenar modelo XGBoost
            pipeline.train_xgboost_corners()
            
            # Ejecutar modelo predictivo final y detección de valor
            predecir_partido(
                pipeline=pipeline, 
                equipo_local=local, 
                equipo_visitante=away, 
                arbitro=referee, 
                cuota_casa_apuestas=odds
            )
            
            print("\n[OK] Pipeline finalizado con éxito.")
            self.root.after(0, lambda: self.set_status("Análisis finalizado con éxito", "#a6e3a1"))
            
        except Exception as e:
            # Imprimir traza de error en consola
            import traceback
            traceback.print_exc()
            
            # Mostrar alerta en hilo principal
            self.root.after(
                0, 
                lambda err=e: messagebox.showerror("Error de Pipeline", f"Ocurrió un error al ejecutar el modelo:\n{err}")
            )
            self.root.after(0, lambda: self.set_status("Error en el análisis", "#f38ba8"))
            
        finally:
            # Restaurar stdout y habilitar botón
            sys.stdout = old_stdout
            self.root.after(0, self._enable_button)

    def _enable_button(self):
        self.is_running = False
        self.btn_predict.configure(state="normal")


if __name__ == "__main__":
    # Asegurar soporte para multiprocessing en empaquetados Windows
    import multiprocessing
    multiprocessing.freeze_support()
    
    root = tk.Tk()
    app = PredictiveApp(root)
    root.mainloop()
