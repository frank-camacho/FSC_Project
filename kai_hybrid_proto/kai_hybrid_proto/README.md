# Kai Hybrid Prototype (Datos estáticos + Información dinámica)
Este prototipo demuestra una capa de **información dinámica (Φ)** que acelera consultas *top-k*
sobre datos estáticos usando un índice aproximado tipo **LSH** + activación por **hot paths**.

## Objetivo
Reducir la latencia p95 manteniendo un **recall@k** alto, con *fallback* seguro al método clásico.

## Métricas objetivo (por defecto en `config.py`)
- SLO p95: 20 ms
- recall@10 mínimo: 0.90
- Umbral de activación de hot path: 20 consultas/ventana
- TTL de flujo/caché: 60 s

## Cómo correr (en este entorno)
```bash
python /mnt/data/kai_hybrid_proto/run_demo.py
```
Genera métricas de latencia y calidad y muestra una comparación A/B.
También guarda resultados en `outputs/metrics.json` y `outputs/latencies.csv`.

## Componentes
- `classic_engine.py`: búsqueda exacta (cosine) → baseline.
- `phi_opt.py`: índice LSH (random hyperplanes) + candidatos → top-k aproximado rápido.
- `alpha.py`: activador de hot paths por frecuencia (distribución Zipf simulada).
- `omega.py`: decisor: usa Φ si cumple SLO y confianza, si no hace *fallback*.
- `metrics.py`: p95, p99, recall@k, win-rate.
- `data.py`: generación de embeddings y consultas con popularidad.

## Notas
- Sin dependencias externas pesadas (solo NumPy/Pandas).
- El LSH aquí es educativo, no de producción.
- Se simula una carga de 5k documentos, 1k consultas, dim=128.
