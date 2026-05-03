# Capa Experimental de Unificación Dinámica

## Objetivo

Esta capa extiende FSC / Fluxtrónica con una arquitectura compartida donde:

- la traducción se modela como evolución hacia attractores de salida,
- la compresión se modela como colapso hacia fingerprints o prototipos estables,
- la interpretación runas ↔ clásico reutiliza el mismo motor dinámico,
- y el audio usa únicamente frecuencias audibles para verificación física.

## Módulos

- `src/fsc/experimental/encoders.py`
  - convierte matrices binarias o secuencias cortas en `EncodedPattern`.
- `src/fsc/experimental/field_core.py`
  - ejecuta la dinámica compartida con `FieldIntegrator`.
- `src/fsc/experimental/translator.py`
  - implementa traducción dinámica `input -> runes -> field -> output`.
- `src/fsc/experimental/compressor.py`
  - implementa compresión por attractor fingerprint y por prototipo.
- `src/fsc/experimental/interpreter.py`
  - implementa puente clásico ↔ runas/Fids con roundtrip medible.
- `src/fsc/experimental/audio.py`
  - sintetiza y registra trazas audibles entre `150 Hz` y `5000 Hz`.
- `src/fsc/experimental/experiment_runner.py`
  - ejecuta una suite integrada y genera artefactos JSON/PNG/WAV.

## Artefactos

La suite integrada genera:

- `translator_results.json`
- `compressor_results.json`
- `interpreter_results.json`
- `audio_trace.json`
- `experiment_summary.json`
- visualizaciones de patrones / reconstrucciones
- `audible_trace.wav`
- espectrograma audible

## Ejecución

```bash
python -m fsc.cli run-dynamic-unification --output outputs/dynamic_unification
```

Audio físico opcional:

```bash
python -m fsc.cli run-dynamic-unification --output outputs/dynamic_unification --play-audio
python -m fsc.cli run-dynamic-unification --output outputs/dynamic_unification --play-audio --monitor-mic
```
