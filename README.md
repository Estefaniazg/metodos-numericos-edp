# Métodos numéricos para problemas de valor en la frontera

Proyecto de **Métodos Numéricos Avanzados** (Actuaría y Ciencia de Datos, UMSNH).
Compara cuatro técnicas —**diferencias finitas**, **Rayleigh-Ritz**, **elemento finito 1D** y **splines cúbicos**— con teoría, pseudocódigo, implementación y estudio de convergencia.

## Contenido
```
├── README.md
├── requirements.txt
├── docs/informe_teorico.pdf            # fundamento, calidad, utilidad y desventajas de cada método
├── src/metodos_numericos.py            # implementación y experimentos de convergencia
└── results/salida_consola.txt          # salida de referencia
```

## Requisitos
Python 3.10+ · `numpy`, `scipy`, `matplotlib`.

## Ejecución
```bash
pip install -r requirements.txt
python src/metodos_numericos.py
```
No requiere datos externos: el problema de prueba es **−u'' = π² sin(πx), u(0)=u(1)=0**, con solución exacta `sin(πx)`.

## Resultados verificados
| Método | Resultado | Orden observado |
|---|---|---|
| Diferencias finitas | error 8.3e-3 (N=10) → 3.2e-5 (N=160) | 2.00 |
| FEM 1D lineal | error nodal 4.1e-3 (N=10) → 1.6e-5 (N=160) | 2.00 |
| Rayleigh-Ritz (f=1) | error 5.3e-3 (N=1) → 6.2e-5 (N=19) | — |
| Spline cúbico natural (sin x, [0,5]) | 5.4e-2 (6 nodos) → 7.4e-4 (41 nodos) | — |

## Autoría
Estefanía Zarco García · Profesor: Emmanuel Alfredo Rodríguez Ortiz
