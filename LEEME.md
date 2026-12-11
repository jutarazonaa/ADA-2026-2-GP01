# Proyecto Oráculo — Grupo G04 (ADA, UNAL 2026-2)

Búsqueda de la configuración de prompt óptima bajo presupuesto de consultas.

## Qué hay en cada carpeta

| Carpeta / archivo | Qué es |
|---|---|
| `informe/Informe_tecnico_G04.docx` (y `.pdf`) | Informe técnico completo: formalización, NP-dificultad (reducción desde Cobertura Máxima), deducción de T(n) de los 4 algoritmos, cotas citadas, variante con temperatura, validación experimental (sintética y con el modelo real). |
| `entrega.json` | **Entrega final**: (3,6,0,0,3), temperatura 0.0 — 21.8 % en validación (15 % en búsqueda) con Qwen3-1.7B. Se eligió por validación sobre (1,2,0,0,3), que tuvo 18 % en búsqueda pero 17.2 % en validación. |
| `notebooks/proyecto_oraculo_colab.ipynb` | El notebook del curso con nuestra heurística en la celda 4 (backtracking con poda + descenso por coordenadas). |
| `notebooks/complemento_G04.ipynb` | Mediciones complementarias con el modelo real (paso A, temperatura, tiempo contra n, validación). |
| `notebooks/proyecto_oraculo_kaggle.ipynb` | La misma búsqueda adaptada a Kaggle (es la que está corriendo). |
| `codigo/busqueda.py` | **Versión corta para la sustentación**: backtracking con poda + descenso por coordenadas (~110 líneas, misma lógica y mismos resultados que `algoritmos.py`). |
| `codigo/algoritmos.py` | Backtracking con poda, Successive Halving, descenso por coordenadas, reparto uniforme, UCB1, fuerza bruta y contador de consultas. |
| `codigo/oraculo_sintetico.py` | Oráculo de CPU con la misma interfaz que `oraculo.py`, para medir tiempos sin GPU. |
| `codigo/experimentos.py` | Experimentos E1–E5 (tiempos, consultas, gráficas). |
| `resultados_sinteticos/` | Gráficas (`figuras/`) y números (`resultados.json`) de los experimentos E1–E5. |
| `resultados_modelo_real/` | Resultados con el modelo real: la corrida de búsqueda (`corrida_kaggle_10dic.json`), el paso A, la temperatura, la medición de tiempo para 5 tamaños de M, la validación de las finalistas y sus gráficas (`figuras/`). |

## Cómo reproducir

1. Experimentos sintéticos: copiar `datos_visibles.json` del repositorio del curso junto a `codigo/` y correr `python experimentos.py` (≈4 min en CPU; necesita numpy y matplotlib).
2. Búsqueda real: abrir `proyecto_oraculo_kaggle.ipynb` en Kaggle (GPU T4 + Internet) y usar *Save & Run All*, o `proyecto_oraculo_colab.ipynb` en Colab con GPU T4.

Ningún algoritmo usa `LIMPIA` ni `PESADA` de `oraculo.py`: solo consultan el oráculo con `evaluar`.

## Presentación

La presentación de la sustentación está en línea: https://claude.ai/artifact/DHc6L77xFDdsnAcZgoAz6L (se puede descargar como PowerPoint o PDF desde Compartir ▸ Exportar).

