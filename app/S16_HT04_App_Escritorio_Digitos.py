"""Reconocimiento de dígitos manuscritos con el modelo int8 de HT-04."""

import argparse
from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk


RAIZ = Path(__file__).resolve().parents[1]
MODELO = RAIZ / "models" / "mnist_int8.tflite"
RESULTADO = RAIZ / "results" / "desktop-local" / "resultado.jpg"
FONDO = "#10151f"
PANEL = "#1a2332"
VISTA = "#0b1018"
TEXTO = "#edf3ff"
SECUNDARIO = "#a9b8cc"
ACENTO = "#65e4cd"


def leer_imagen(ruta):
    datos = ruta.read_bytes()
    imagen = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR) if datos else None
    if imagen is None:
        raise ValueError(f"OpenCV no pudo leer la imagen: {ruta.name}")
    return imagen


def preprocesar(imagen):
    """Aplica el encuadre 20 × 20 del cuaderno en un lienzo MNIST de 28 × 28."""
    gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    if int(np.ptp(gris)) < 8:
        raise ValueError("No se distingue un dígito. Usa una imagen con más contraste.")
    suave = cv2.GaussianBlur(gris, (5, 5), 0)
    umbral, trazo = cv2.threshold(suave, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    borde = np.concatenate((suave[0], suave[-1], suave[:, 0], suave[:, -1]))
    if np.median(borde) > umbral:
        trazo = cv2.bitwise_not(trazo)

    puntos = cv2.findNonZero(trazo)
    if puntos is None:
        raise ValueError("No se encontró un trazo para clasificar.")
    x, y, ancho, alto = cv2.boundingRect(puntos)
    escala = 20 / max(ancho, alto)
    recorte = cv2.resize(
        trazo[y:y + alto, x:x + ancho],
        (max(1, int(ancho * escala)), max(1, int(alto * escala))),
        interpolation=cv2.INTER_AREA,
    )
    alto, ancho = recorte.shape
    arriba, izquierda = (28 - alto) // 2, (28 - ancho) // 2
    entrada = np.zeros((28, 28), dtype=np.uint8)
    entrada[arriba:arriba + alto, izquierda:izquierda + ancho] = recorte
    return entrada


class Reconocedor:
    def __init__(self, ruta):
        if not ruta.is_file():
            raise FileNotFoundError(f"No se encontró el modelo: {ruta}")
        from tensorflow import lite

        self.interprete = lite.Interpreter(model_path=str(ruta), num_threads=1)
        self.interprete.allocate_tensors()
        entradas = self.interprete.get_input_details()
        salidas = self.interprete.get_output_details()
        if len(entradas) != 1 or len(salidas) != 1:
            raise ValueError("El modelo debe tener una entrada y una salida.")
        self.entrada, self.salida = entradas[0], salidas[0]
        for tensor, forma in ((self.entrada, (1, 28, 28, 1)), (self.salida, (1, 10))):
            escala, _ = tensor["quantization"]
            if tuple(tensor["shape"]) != forma or tensor["dtype"] != np.int8 or escala <= 0:
                raise ValueError("Se requiere un modelo MNIST int8 con entrada 28 × 28 y 10 salidas.")

    def predecir(self, imagen):
        procesada = preprocesar(imagen)
        escala, cero = self.entrada["quantization"]
        flotante = procesada.astype(np.float32) / 255
        limites = np.iinfo(np.int8)
        cuantizada = np.clip(np.rint(flotante / escala + cero), limites.min, limites.max)
        tensor = cuantizada.astype(np.int8)[None, :, :, None]

        inicio = time.perf_counter()
        self.interprete.set_tensor(self.entrada["index"], tensor)
        self.interprete.invoke()
        salida = self.interprete.get_tensor(self.salida["index"])[0]
        latencia_ms = (time.perf_counter() - inicio) * 1000

        escala, cero = self.salida["quantization"]
        probabilidades = (salida.astype(np.float32) - cero) * escala
        digito = int(np.argmax(probabilidades))
        return procesada, digito, float(probabilidades[digito]), latencia_ms


def guardar_resultado(ruta, imagen, procesada, digito, confianza, latencia_ms):
    alto, ancho = imagen.shape[:2]
    factor = min(520 / ancho, 380 / alto)
    vista = cv2.resize(imagen, (max(1, round(ancho * factor)), max(1, round(alto * factor))))
    miniatura = cv2.resize(procesada, (168, 168), interpolation=cv2.INTER_NEAREST)
    alto, ancho = vista.shape[:2]
    lienzo = np.full((max(alto, 200) + 104, max(580, ancho + 224), 3), (32, 23, 16), np.uint8)
    lienzo[80:80 + alto, 20:20 + ancho] = vista
    x = ancho + 40
    lienzo[80:248, x:x + 168] = cv2.cvtColor(miniatura, cv2.COLOR_GRAY2BGR)
    cv2.putText(lienzo, f"Digito {digito} | {confianza:.1%} | {latencia_ms:.2f} ms",
                (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (215, 237, 101), 2, cv2.LINE_AA)
    for texto, x_texto in (("Original", 20), ("Entrada 28 x 28", x)):
        cv2.putText(lienzo, texto, (x_texto, 69), cv2.FONT_HERSHEY_SIMPLEX,
                    0.54, (233, 229, 220), 1, cv2.LINE_AA)
    ok, datos = cv2.imencode(ruta.suffix.lower() or ".jpg", lienzo)
    if not ok:
        raise OSError("No se pudo codificar el resultado.")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(datos.tobytes())


class Aplicacion:
    def __init__(self, ventana, reconocedor):
        self.ventana = ventana
        self.reconocedor = reconocedor
        self.camara = None
        self.fotograma = None
        self.actualizacion = None
        self.resultado = None

        ventana.title("EdgeAI Lab · Reconocimiento de dígitos")
        ventana.geometry("960x670")
        ventana.minsize(770, 610)
        ventana.configure(bg=FONDO)
        ventana.protocol("WM_DELETE_WINDOW", self.cerrar)
        ventana.bind("<q>", lambda _: self.cerrar())

        estilo = ttk.Style(ventana)
        estilo.theme_use("clam")
        estilo.configure("TButton", background=PANEL, foreground=TEXTO, borderwidth=0,
                         padding=(14, 9), font=("Segoe UI", 10, "bold"))
        estilo.map("TButton", background=[("active", "#30435b")],
                   foreground=[("disabled", "#687b94")])
        estilo.configure("Accion.TButton", background=ACENTO, foreground=FONDO)
        estilo.map("Accion.TButton", background=[("active", "#a4ffec")])

        cuerpo = tk.Frame(ventana, bg=FONDO, padx=28, pady=24)
        cuerpo.pack(fill="both", expand=True)
        tk.Label(cuerpo, text="Reconocimiento de dígitos", bg=FONDO, fg=TEXTO,
                 font=("Segoe UI", 25, "bold")).pack(anchor="w")

        acciones = tk.Frame(cuerpo, bg=FONDO, pady=14)
        acciones.pack(fill="x")
        ttk.Button(acciones, text="Abrir imagen", style="Accion.TButton",
                   command=self.abrir_archivo).pack(side="left", padx=(0, 8))
        self.boton_camara = ttk.Button(acciones, text="Abrir cámara", command=self.alternar_camara)
        self.boton_camara.pack(side="left", padx=(0, 8))
        self.boton_captura = ttk.Button(acciones, text="Reconocer captura", command=self.reconocer_captura)
        self.boton_captura.pack(side="left")
        self.boton_guardar = ttk.Button(acciones, text="Guardar resultado", command=self.guardar)
        self.boton_guardar.pack(side="right")
        self.boton_guardar.state(["disabled"])
        self.boton_captura.state(["disabled"])

        vistas = tk.Frame(cuerpo, bg=FONDO)
        vistas.pack(fill="both", expand=True)
        vistas.columnconfigure((0, 1), weight=1, uniform="vistas")
        vistas.rowconfigure(0, weight=1)
        self.original = self.crear_vista(vistas, 0, "Imagen original")
        self.procesada = self.crear_vista(vistas, 1, "Entrada del modelo · 28 × 28")

        metricas = tk.Frame(cuerpo, bg=PANEL, pady=12)
        metricas.pack(fill="x", pady=(16, 10))
        self.digito = self.crear_metrica(metricas, "Dígito")
        self.confianza = self.crear_metrica(metricas, "Confianza")
        self.latencia = self.crear_metrica(metricas, "Latencia TFLite")
        self.estado = tk.StringVar(value="Abre una imagen o inicia la cámara.")
        tk.Label(cuerpo, textvariable=self.estado, bg=FONDO, fg=SECUNDARIO,
                 anchor="w", justify="left", wraplength=720).pack(fill="x")

    @staticmethod
    def crear_vista(padre, columna, titulo):
        panel = tk.Frame(padre, bg=PANEL, padx=14, pady=12)
        panel.grid(row=0, column=columna, sticky="nsew", padx=5)
        tk.Label(panel, text=titulo, bg=PANEL, fg=TEXTO, font=("Segoe UI", 11, "bold")).pack(anchor="w")
        marco = tk.Frame(panel, width=320, height=240, bg=VISTA)
        marco.pack(fill="both", expand=True, pady=(8, 0))
        marco.pack_propagate(False)
        vista = tk.Label(marco, text="Sin imagen", bg=VISTA, fg=SECUNDARIO)
        vista.pack(fill="both", expand=True)
        return vista

    @staticmethod
    def crear_metrica(padre, titulo):
        bloque = tk.Frame(padre, bg=PANEL)
        bloque.pack(side="left", fill="x", expand=True, padx=20)
        tk.Label(bloque, text=titulo, bg=PANEL, fg=SECUNDARIO).pack(anchor="w")
        valor = tk.Label(bloque, text="—", bg=PANEL, fg=ACENTO, font=("Segoe UI", 20, "bold"))
        valor.pack(anchor="w")
        return valor

    @staticmethod
    def mostrar(etiqueta, imagen):
        gris = imagen.ndim == 2
        rgb = imagen if gris else cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
        vista = Image.fromarray(rgb)
        ancho = max(180, etiqueta.winfo_width() - 12)
        alto = max(160, etiqueta.winfo_height() - 12)
        filtro = Image.Resampling.NEAREST if gris else Image.Resampling.LANCZOS
        if gris:
            lado = min(ancho, alto)
            vista = vista.resize((lado, lado), filtro)
        else:
            vista.thumbnail((ancho, alto), filtro)
        etiqueta.foto = ImageTk.PhotoImage(vista)
        etiqueta.configure(image=etiqueta.foto, text="")

    def limpiar_resultado(self):
        self.resultado = None
        self.boton_guardar.state(["disabled"])
        self.procesada.configure(image="", text="Sin imagen")
        for metrica in (self.digito, self.confianza, self.latencia):
            metrica.configure(text="—")

    def clasificar(self, imagen):
        self.limpiar_resultado()
        self.mostrar(self.original, imagen)
        procesada, digito, confianza, latencia = self.reconocedor.predecir(imagen)
        self.resultado = imagen, procesada, digito, confianza, latencia
        self.mostrar(self.procesada, procesada)
        self.digito.configure(text=str(digito))
        self.confianza.configure(text=f"{confianza:.1%}")
        self.latencia.configure(text=f"{latencia:.2f} ms")
        self.boton_guardar.state(["!disabled"])
        self.estado.set("Reconocimiento completado.")

    def abrir_archivo(self):
        ruta = filedialog.askopenfilename(
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
                       ("Todos los archivos", "*.*")],
        )
        if ruta:
            self.cargar(Path(ruta))

    def cargar(self, ruta):
        self.detener_camara()
        self.limpiar_resultado()
        self.original.configure(image="", text="Sin imagen")
        try:
            self.clasificar(leer_imagen(ruta))
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            self.estado.set(str(error))
            return
        try:
            guardar_resultado(RESULTADO, *self.resultado)
            self.estado.set(f"Resultado guardado en {RESULTADO.relative_to(RAIZ)}")
        except (OSError, cv2.error) as error:
            self.estado.set(f"Reconocimiento completado. No se pudo guardar automáticamente: {error}")

    def alternar_camara(self):
        if self.camara is not None:
            self.detener_camara()
            self.estado.set("Cámara cerrada.")
            return
        try:
            self.camara = cv2.VideoCapture(0)
            if not self.camara.isOpened():
                raise OSError("No se pudo abrir la cámara. Comprueba permisos y conexión.")
            self.limpiar_resultado()
            self.boton_camara.configure(text="Cerrar cámara")
            self.estado.set("Coloca el dígito dentro del recuadro verde y pulsa Reconocer captura.")
            self.actualizar_camara()
        except (OSError, cv2.error) as error:
            self.detener_camara()
            self.estado.set(str(error))

    @staticmethod
    def recuadro_captura(imagen):
        alto, ancho = imagen.shape[:2]
        if min(alto, ancho) < 5:
            raise ValueError("El fotograma es demasiado pequeño para encuadrar un dígito.")
        lado = max(5, int(min(alto, ancho) * 0.60))
        return (ancho - lado) // 2, (alto - lado) // 2, lado

    def actualizar_camara(self):
        self.actualizacion = None
        try:
            ok, self.fotograma = self.camara.read()
            if not ok or self.fotograma is None or self.fotograma.size == 0:
                raise OSError("La cámara no devolvió una imagen.")
            x, y, lado = self.recuadro_captura(self.fotograma)
            vista = self.fotograma.copy()
            cv2.rectangle(vista, (x, y), (x + lado - 1, y + lado - 1), (0, 255, 0), 2)
            self.mostrar(self.original, vista)
            self.boton_captura.state(["!disabled"])
            self.actualizacion = self.ventana.after(40, self.actualizar_camara)
        except (OSError, ValueError, cv2.error) as error:
            self.detener_camara()
            self.estado.set(str(error))

    def reconocer_captura(self):
        if self.fotograma is None:
            return
        fotograma = self.fotograma
        self.detener_camara()
        try:
            x, y, lado = self.recuadro_captura(fotograma)
            self.clasificar(fotograma[y + 2:y + lado - 2, x + 2:x + lado - 2])
        except (ValueError, RuntimeError, cv2.error) as error:
            self.estado.set(str(error))

    def detener_camara(self):
        if self.actualizacion is not None:
            self.ventana.after_cancel(self.actualizacion)
            self.actualizacion = None
        if self.camara is not None:
            self.camara.release()
            self.camara = None
        self.fotograma = None
        self.boton_camara.configure(text="Abrir cámara")
        self.boton_captura.state(["disabled"])

    def guardar(self):
        if self.resultado is None:
            return
        ruta = filedialog.asksaveasfilename(
            defaultextension=".jpg", initialfile="resultado.jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")],
        )
        if ruta:
            try:
                guardar_resultado(Path(ruta), *self.resultado)
                self.estado.set(f"Resultado guardado en {ruta}")
            except (OSError, cv2.error) as error:
                self.estado.set(f"No se pudo guardar: {error}")

    def cerrar(self):
        self.detener_camara()
        self.ventana.destroy()


def main():
    opciones = argparse.ArgumentParser(description=__doc__)
    opciones.add_argument("--modelo", type=Path, default=MODELO, help="Modelo MNIST int8 local")
    opciones.add_argument("--imagen", type=Path, help="Imagen que se abrirá al iniciar")
    args = opciones.parse_args()

    try:
        ventana = tk.Tk()
    except tk.TclError as error:
        print(f"No se pudo abrir Tkinter: {error}", file=sys.stderr)
        return 1

    ventana.withdraw()
    try:
        reconocedor = Reconocedor(args.modelo)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        messagebox.showerror("No se pudo iniciar el reconocimiento", str(error), parent=ventana)
        ventana.destroy()
        return 1

    app = Aplicacion(ventana, reconocedor)
    ventana.deiconify()
    if args.imagen:
        ventana.after_idle(app.cargar, args.imagen)
    ventana.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
