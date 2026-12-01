Simulación Monte Carlo del decaimiento radiactivo

Descripción

Este proyecto estudia el fenómeno de la desintegración radiactiva mediante simulaciones computacionales basadas en el método de Monte Carlo.

Se analizan las fluctuaciones estadísticas, los efectos de la discretización temporal y la evolución de cadenas de desintegración radiactiva. Los resultados numéricos se comparan con las predicciones teóricas.

Estructura del proyecto

- "datos/": parámetros y datos de entrada.
- "src/": programas Python del modelo, simulación y generación de gráficas.
- "resultados/": archivos con los resultados numéricos.
- "figuras/": gráficas generadas en formatos PNG y PDF.
- "informe/": informe científico en LaTeX y PDF.
- "poster/": póster científico final.

Requisitos

- Python 3.
- NumPy.
- Matplotlib.
- Pandas (si se utiliza en los programas).

Instrucciones de ejecución

1. Descargar o clonar el repositorio

git clone 
https://github.com/OrugaPepe/Proyecto_decaimiento_radiactivo.git

2. Entrar en la carpeta del proyecto

cd Proyecto_decaimiento_radioactivo

3. Instalar las bibliotecas necesarias

pip install numpy matplotlib pandas

4. Ejecutar la simulación

Desde la carpeta principal del proyecto:

python3 -m src.simulacion

5. Generar las gráficas

python3 -m src.graficas

Los resultados numéricos y las gráficas generadas se almacenan en las carpetas correspondientes del proyecto.

Autores

Proyecto académico desarrollado en el Departamento de Física de la Universidad de Nariño.

Institución

Universidad de Nariño
Facultad de Ciencias Exactas y Naturales
Departamento de Física
