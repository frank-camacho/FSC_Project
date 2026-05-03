# Arquitectura FSC Project

## 1. Árbol de archivos

```text
FSC_Project/
├── config.yaml
├── pyproject.toml
├── requirements.txt
├── README.md
├── assets/
│   ├── runes/known/
│   ├── fids/known/
│   ├── grammar/rules/
│   ├── semantics/runes/
│   ├── semantics/fids/
│   └── programs/
├── data/
│   ├── raw/R_IMP ... R_OSC/
│   ├── processed/
│   ├── proto_runas/
│   └── models/
├── dictionary/
│   ├── observations/
│   ├── proto_runes/
│   ├── runes/
│   ├── variants/
│   ├── proto_fids/
│   ├── fids/
│   └── fid_variants/
├── examples/
├── outputs/
├── src/fsc/
│   ├── cli.py
│   ├── config.py
│   ├── logging_utils.py
│   ├── acoustic/
│   │   ├── models.py
│   │   ├── segmentation.py
│   │   ├── features.py
│   │   ├── discretization.py
│   │   ├── scoring.py
│   │   ├── classifier.py
│   │   ├── dataset.py
│   │   └── inference.py
│   ├── knowledge/
│   │   ├── models.py
│   │   ├── dictionary.py
│   │   ├── fids.py
│   │   ├── grammar.py
│   │   └── semantics.py
│   ├── fluxtronics/
│   │   ├── models.py
│   │   ├── field.py
│   │   ├── primitives.py
│   │   ├── program.py
│   │   ├── translator.py
│   │   ├── renderer.py
│   │   ├── metrics.py
│   │   ├── output_manager.py
│   │   ├── global_summary.py
│   │   ├── experiment_runner.py
│   │   └── engine.py
│   └── utils/
│       ├── audio.py
│       └── serialization.py
├── run.py
└── tests/
    ├── test_features.py
    ├── test_grammar.py
    └── test_fluxtronics.py
```

## 2. Arquitectura del sistema

### 2.1 Subsistema acústico

Responsabilidad:

- capturar o cargar audio,
- segmentar en ventanas,
- calcular rasgos continuos,
- discretizar rasgos,
- derivar relaciones FSC,
- puntuar estructura y novedad,
- decidir `known_rune`, `proto_rune`, `structured_event` o `noise`.

Pipeline:

`audio -> ventanas -> ContinuousFeatures -> DiscreteFeatures -> RelationalFeatures -> structure_score + novelty_score -> decisión`

### 2.2 Subsistema de conocimiento FSC

Responsabilidad:

- registrar observaciones,
- mantener proto-runas y runas validadas,
- distinguir nueva runa vs variante,
- detectar Fids desde `RuneEvent`,
- validar gramática mínima FSC,
- resolver semántica visual declarativa.

Capas:

- `dictionary.py`: persistencia híbrida YAML + SQLite.
- `fids.py`: detectores relacionales y `fid_score`.
- `grammar.py`: reglas estructurales G1..G9 y `grammar_score`.
- `semantics.py`: runa/Fid -> intención visual -> parámetros de campo.

### 2.3 Subsistema fluxtrónico

Responsabilidad:

- cargar programa fluxtrónico YAML/JSON,
- expandir runas y Fids a mapas de inyección `S_t(x,y)`,
- integrar el campo dinámico 2D,
- renderizar frames,
- registrar métricas por frame.

Separación explícita:

- `program.py`: parser de programa.
- `translator.py`: programa -> secuencia de inyección.
- `field.py`: Laplaciano y actualización del campo.
- `renderer.py`: `u(x,y,t) -> imagen`.
- `metrics.py`: energía, varianza, regiones activas, estabilidad.
- `output_manager.py`: carpeta única por run bajo `outputs/run_*`.
- `global_summary.py`: acumulación automática en `outputs/global_summary.json` y `outputs/global_summary.csv`.
- `experiment_runner.py`: experimentos reproducibles, repeticiones y sweeps limitados.
- `rune_dictionary.py`: extracciÃ³n de features, clustering no supervisado y diccionario automÃ¡tico de runas.

## 3. Flujo de datos extremo a extremo

### Flujo acústico

1. Entrada desde micrófono o WAV.
2. Segmentación configurable (`window_size`, `hop_length`, `subwindows`).
3. Extracción de rasgos continuos.
4. Discretización de rasgos.
5. Construcción de tabla relacional FSC v0.1.
6. `structure_score`.
7. Clasificación interpretable y `novelty_score`.
8. Decisión final.
9. Registro en diccionario.
10. Detección de Fids y evaluación gramatical si hay eventos conocidos.

### Flujo fluxtrónico

1. Carga de programa YAML.
2. Traducción de runas/Fids a eventos de inyección.
3. Cálculo de `S_t(x,y)`.
4. Integración del campo.
5. Render a PNG/GIF.
6. Métricas por frame.
7. Registro de la corrida en `outputs/run_*`.
8. Append automático al summary global.

### Flujo puente acústico -> fluxtrónico

1. El traductor acústico produce `RuneEvent`.
2. El diccionario y la gramática añaden estructura.
3. La semántica visual convierte `rune_id` o `fid_id` en una intención visual canónica.
4. El motor fluxtrónico puede ejecutar esa intención como programa o preview.

## 4. Estructuras de datos principales

### Tabla relacional acústica

- `WindowMetadata`
- `ContinuousFeatures`
- `DiscreteFeatures`
- `RelationalFeatures`
- `RuneTranslationResult`
- `AudioObservation`

Campos continuos implementados:

- `rms_energy`
- `peak_amplitude`
- `crest_factor`
- `zero_crossing_rate`
- `dominant_frequency`
- `spectral_centroid`
- `spectral_bandwidth`
- `spectral_rolloff`
- `spectral_flatness`
- `effective_duration`
- `energy_slope`
- `frequency_slope`
- `peak_count`
- `peak_interval`
- `energy_stability`
- `frequency_stability`
- `periodicity_score`

Campos discretos implementados:

- `energy_level`
- `duration_class`
- `attack_class`
- `freq_stability_class`
- `energy_stability_class`
- `freq_trend_class`
- `spectrum_width_class`
- `peak_pattern_class`
- `periodicity_class`

Relaciones derivadas implementadas:

- `peak_gt_rms`
- `sustained_energy`
- `abrupt_attack`
- `stable_frequency`
- `rising_frequency`
- `double_pulse_detected`
- `oscillation_detected`
- `monotonic_energy_increase`
- `monotonic_frequency_increase`
- `internal_repetition_detected`

### Diccionario

- `ObservationRecord`
- `ProtoRuneCandidate`
- `KnownRune`
- `RuneVariant`

### Fids

- `RuneEvent`
- `ProtoFidCandidate`
- `KnownFid`

### Gramática

- `GrammarRule`
- `GrammarExpression`

### Fluxtrónica

- `FieldConfig`
- `RenderConfig`
- `FluxEvent`
- `FluxProgram`

## 5. Matemática implementada

### 5.1 Rasgos acústicos

RMS:

`E_rms = sqrt(mean(x^2))`

Peak amplitude:

`A_max = max(abs(x))`

Crest factor:

`CF = A_max / (E_rms + eps)`

Zero-crossing rate:

proporción de cambios de signo en la ventana.

Dominant frequency:

magnitud máxima del espectro `|FFT(x)|`.

Spectral centroid:

`sum(f_k * |X_k|) / sum(|X_k|)`

Spectral bandwidth:

`sqrt(sum((f_k - c)^2 * |X_k|) / sum(|X_k|))`

Spectral rolloff:

frecuencia acumulada al 85% de la masa espectral.

Spectral flatness:

`geometric_mean(|X_k|) / arithmetic_mean(|X_k|)`

Effective duration:

duración donde `|x| >= threshold_relative * peak_amplitude`.

Energy slope y frequency slope:

pendiente lineal sobre series por subventanas.

Peak count y peak interval:

calculados sobre la envolvente de energía por subventanas con `scipy.signal.find_peaks`.

Energy stability y frequency stability:

desviación estándar inter-subventanas.

Periodicity score:

máximo de autocorrelación normalizada en lags válidos.

### 5.2 Structure score

Se implementó:

`S = wE*sE + wT*sT + wF*sF + wP*sP + wR*sR`

donde:

- `sE`: energía significativa basada en RMS y pico.
- `sT`: presencia de evento temporal, duración efectiva y ataque/sustain.
- `sF`: presencia frecuencial, estabilidad y tendencia.
- `sP`: periodicidad o patrón temporal distinguible.
- `sR`: coherencia relacional frente a prototipos de runa.

Todos los pesos están en [`config.yaml`](../config.yaml).

### 5.3 Novelty score

Si existe modelo entrenado:

- distancia euclídea al centroide de clase en espacio escalado,
- normalizada como `distance / (distance + novelty_distance_scale)`.

Sin modelo:

- heurística basada en distancia a la runa conocida más cercana.

### 5.4 Regla de decisión

- `structure_score < noise_threshold` -> `noise`
- `structure_score >= structure_threshold` y `confidence >= class_threshold` -> `known_rune`
- `structure_score >= structure_threshold` y `confidence < class_threshold` -> `proto_rune`
- en caso intermedio -> `structured_event`

## 6. Diccionario, proto-runas y variantes

Persistencia híbrida:

- YAML legible para runas, proto-runas, variantes, Fids y proto-Fids.
- SQLite para observaciones y logs relacionales.

Operaciones implementadas:

- `register_observation`
- `compare_to_known_runes`
- `compare_to_proto_runes`
- `create_or_update_proto_rune`
- `evaluate_promotion`
- `promote_proto_rune`
- `create_variant`
- `deprecate_rune`
- `list_dictionary_status`
- `export_rune_card`

Criterio nueva runa vs variante:

- baja distancia relacional + deriva moderada en rasgos continuos -> variante,
- cambio fuerte de firma relacional -> nueva runa.

Ejemplos disponibles:

- runas conocidas: [`assets/runes/known`](../assets/runes/known)
- proto-runas generadas: [`dictionary/proto_runes`](../dictionary/proto_runes)
- variante generada: [`dictionary/variants/RV_R_OSC_0001.yaml`](../dictionary/variants/RV_R_OSC_0001.yaml)

## 7. Fids y gramática mínima FSC

Fids iniciales:

- `F_AUD_0001`: `R_IMP -> R_SUS`
- `F_AUD_0002`: `R_ASC => R_OSC`
- `F_AUD_0003`: `R_SUS + R_OSC`
- `F_AUD_0004`: `R_DBL -> R_DBL`

`fid_score` combina:

- coherencia temporal,
- coherencia relacional,
- estabilidad estadística,
- recurrencia.

Reglas gramaticales iniciales:

- G1 `INIT -> STAB`
- G2 `TRANS -> MOD`
- G3 `INIT -> TRANS`
- G4 `MARK -> INIT`
- G5 `STAB + MOD`
- G6 `TRANS + MOD`
- G7 `INIT + INIT` restringido
- G8 cierre correcto en `STAB`
- G9 `INIT -> TRANS` queda abierto

Salida gramatical:

- `well_formed`
- `weakly_formed`
- `ambiguous`
- `malformed`
- `illegible`

## 8. Motor fluxtrónico

### 8.1 Ecuación base

Se implementó la forma configurable:

`u_{t+1} = alpha*u_t + dt*beta*L(u_t) + dt*gamma*N(u_t) + dt*eta*S_t`

Con `dt = 1.0` por defecto, coincide con la forma pedida en v0.1.

No linealidades implementadas:

- `identity`
- `tanh(u)`
- `u - u^3`

Interpretación:

- `identity`: respuesta lineal y propagación suave.
- `tanh`: saturación controlada, estabiliza amplitudes.
- `u - u^3`: competencia no lineal, favorece estructuras más contrastadas.

### 8.2 Laplaciano discreto

Von Neumann:

`L(u)[i,j] = u[i+1,j] + u[i-1,j] + u[i,j+1] + u[i,j-1] - 4*u[i,j]`

Moore:

usa los 8 vecinos con término central `-8*u[i,j]`.

Condiciones de frontera:

- `clamp`
- `wrap`
- `zero`

### 8.3 Runas como primitivas de inyección

- `R_IMP`: gaussiana breve.
- `R_SUS`: gaussiana sostenida.
- `R_ASC`: amplitud creciente.
- `R_OSC`: amplitud sinusoidal.
- `R_DBL`: dos impulsos separados por gap.

### 8.4 Fids como composiciones programáticas

El traductor expande:

- `F_IMP_SUS`
- `F_ASC_OSC`
- `F_SUS_OSC`
- `F_DBL_DBL`

a secuencias explícitas de eventos runales.

### 8.5 Render y contraste

Modos implementados:

- `off`
- `per_frame`
- `global`
- `percentile_clip`

Controles implementados:

- `auto_scale`
- `vmin`
- `vmax`
- `percentile_low`
- `percentile_high`
- `contrast_gain`
- `visual_gamma`

La iteración expresiva usa por defecto `percentile_clip` con ganancia de contraste y gamma visual suave para no esconder diferencias de amplitud.

## 9. Semántica visual mínima

Cada runa/Fid tiene una ficha exportable con:

- identidad,
- roles funcionales,
- semántica operativa,
- firma visual,
- firma temporal,
- parámetros relevantes,
- efectos primarios/secundarios,
- visualización canónica.

Archivos:

- runas: [`assets/semantics/runes`](../assets/semantics/runes)
- Fids: [`assets/semantics/fids`](../assets/semantics/fids)

Previews renderizados:

- [`outputs/previews/R_IMP/animation.gif`](../outputs/previews/R_IMP/animation.gif)
- [`outputs/previews/F_IMP_SUS/animation.gif`](../outputs/previews/F_IMP_SUS/animation.gif)

## 10. Programas y casos de prueba incluidos

Programas principales:

- [`assets/programs/P_VIS_0001.yaml`](../assets/programs/P_VIS_0001.yaml)
- [`assets/programs/P_VIS_0002.yaml`](../assets/programs/P_VIS_0002.yaml)

Casos A-E:

- [`assets/programs/expressive_case_a_r_imp.yaml`](../assets/programs/expressive_case_a_r_imp.yaml)
- [`assets/programs/expressive_case_b_r_sus.yaml`](../assets/programs/expressive_case_b_r_sus.yaml)
- [`assets/programs/expressive_case_c_r_osc.yaml`](../assets/programs/expressive_case_c_r_osc.yaml)
- [`assets/programs/expressive_case_d_imp_sus.yaml`](../assets/programs/expressive_case_d_imp_sus.yaml)
- [`assets/programs/expressive_case_e_asc_osc.yaml`](../assets/programs/expressive_case_e_asc_osc.yaml)

Ejecución de referencia ya producida:

- [`outputs/test_case_e/animation.gif`](../outputs/test_case_e/animation.gif)
- [`outputs/test_case_e/metrics.csv`](../outputs/test_case_e/metrics.csv)
- [`outputs/expressive_cases`](../outputs/expressive_cases)
- [`outputs/parameter_sweep/summary.csv`](../outputs/parameter_sweep/summary.csv)
- [`outputs/parameter_sweep/representatives.json`](../outputs/parameter_sweep/representatives.json)

## 11. Correspondencia GPU-like

### Qué sí se reproduce

- actualización paralela sobre una grilla 2D,
- dependencia explícita del estado anterior,
- inyección programática sobre un campo,
- traducción de estado numérico a framebuffer renderizable,
- noción de microshader dinámico sobre campo.

### Qué no se reproduce todavía

- pipeline gráfico clásico completo,
- rasterización de geometría,
- shading programable general,
- memoria jerárquica de GPU,
- scheduling masivo real de hardware.

### Por qué sí cuenta como primer núcleo gráfico fluxtrónico

Porque ya existe una correspondencia ejecutable y verificable entre:

- programa fluxtrónico,
- runas/Fids,
- mapa de inyección `S_t(x,y)`,
- ecuación de evolución del campo,
- resultado visual observable y medible.

No es una animación arbitraria: es un bloque de cómputo de campo explícito, programable y reproducible.

## 12. Instalación y uso

Ver [`README.md`](../README.md).

## 13. Experimentos y summary global

Archivos agregados automáticamente:

- [`outputs/global_summary.json`](../outputs/global_summary.json)
- [`outputs/global_summary.csv`](../outputs/global_summary.csv)
- [`outputs/rune_dictionary.json`](../outputs/rune_dictionary.json)
- [`outputs/rune_dictionary_pca.png`](../outputs/rune_dictionary_pca.png)

Cada entrada contiene:

- `run_id`
- `timestamp`
- `program_id`
- parámetros del campo
- evento primario y lista de eventos
- métricas agregadas
- rutas visuales

Experimentos listos:

- `imp_repro`
- `amplitude_sweep`
- `interaction_test`
- `duration_test`
- `generic_sweep`

AnÃ¡lisis automÃ¡tico:

- `python -m fsc.cli build-rune-dictionary --summary outputs/global_summary.json`

## 14. Limitaciones y siguientes mejoras

Limitaciones:

- promoción de runas/Fids aún heurística,
- dataset no incluido; solo estructura para construirlo,
- inferencia en vivo por bloques y no por callback continuo,
- gramática mínima centrada en secuencias cortas,
- sin composición jerárquica profunda ni Fids de orden superior,
- sin acoplamiento automático audio -> programa fluxtrónico persistente.

Siguientes mejoras:

- clustering incremental de proto-runas y proto-Fids,
- embeddings relacionales más robustos,
- statements FSC multi-Fid,
- feedback acústico cerrado,
- campos vectoriales o multimodales,
- detección futura de Fids y medios FSC cerrados.
