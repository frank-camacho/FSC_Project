# FSC Project v0.1

Prototipo modular en Python para experimentos FSC, traduccion acustica,
diccionarios de runas/Fids, motor fluxtronico 2D y una consola local integrada
con KaiOS y PhantASM.

## Estado Actual

El proyecto integra tres capas:

- **FSC Core**: traductor acustico, diccionario, gramatica, motor fluxtronico,
  calculadora y toolchain.
- **KaiOS local**: capa conversacional para disparar acciones FSC desde texto.
- **PhantASM**: backend experimental adaptado desde `kai_hybrid_proto` para
  ejecutar programas `.phi` y compilar/ejecutar PASM.

La documentacion tecnica principal esta en:

- [`docs/architecture.md`](./docs/architecture.md)
- [`docs/dashboard.md`](./docs/dashboard.md)
- [`docs/dynamic_unification.md`](./docs/dynamic_unification.md)
- [`docs/integration.md`](./docs/integration.md)

## Instalacion

```bash
cd C:\FSC_Project
python -m pip install -r requirements.txt
python -m pip install -e .
```

Notas:

- `sounddevice` es necesario para captura por microfono y diagnosticos de audio.
- Si la captura por microfono falla, el resto del sistema funciona con WAV
  offline y simulaciones.
- La integracion PhantASM usa codigo local de `kai_hybrid_proto` y no requiere
  empaquetar ese proyecto por separado para la primera fase.

## Consola Integrada

Arrancar la UI local:

```bash
python -m fsc.cli serve-dashboard --host 127.0.0.1 --port 8765
```

Abrir:

```text
http://127.0.0.1:8765
```

La consola incluye pestañas para:

- **FSC**: calculadora fluxtronica, campo en vivo, microfono y pasos FSC.
- **KaiOS**: chat local para comandos como `calcula 2+3`, `estado`,
  `diagnostico de audio` o `ejecuta phantasm`.
- **PhantASM**: editor/runner para programas `.phi` y PASM.
- **Diagnostics**: diagnosticos de audio y del traductor experimental.

Endpoints locales principales:

- `GET /api/health`
- `GET /api/state`
- `POST /api/calculate`
- `POST /api/assistant/query`
- `POST /api/phantasm/run-phi`
- `POST /api/phantasm/run-pasm`
- `POST /api/audio/diagnostics`
- `POST /api/audio/tone-test`
- `POST /api/translator/diagnostics`

## Uso CLI

Procesar dataset:

```bash
python -m fsc.cli process-dataset --raw-dir data/raw --output data/processed/dataset.jsonl
```

Entrenar clasificador:

```bash
python -m fsc.cli train --dataset data/processed/dataset.jsonl --model-out data/models/rune_classifier.joblib
```

Inferencia sobre archivo:

```bash
python -m fsc.cli infer-file --input path\to\sample.wav --model data/models/rune_classifier.joblib
```

Inferencia en vivo:

```bash
python -m fsc.cli infer-live --model data/models/rune_classifier.joblib --iterations 10
```

Inspeccionar proto-runas:

```bash
python -m fsc.cli inspect-proto-runas
```

Ejecutar programa fluxtronico:

```bash
python -m fsc.cli render-program --program assets/programs/P_VIS_0001.yaml --output outputs/p_vis_0001
```

Ejecutar la suite expresiva A-E:

```bash
python -m fsc.cli run-case-suite --output outputs/expressive_cases
```

Explorar parametros:

```bash
python -m fsc.cli explore-parameters --output outputs/parameter_sweep --render-top-n 1
```

Ejecutar experimentos controlados:

```bash
python run.py --experiment imp_repro --repeats 5 --seed 123
python run.py --experiment amplitude_sweep --seed 123
python run.py --experiment interaction_test --seed 123
python run.py --experiment duration_test --seed 123
```

Calibrar la calculadora fluxtronica minima:

```bash
python -m fsc.cli calibrate-flux-calculator --repeats 3
```

Ejecutar una operacion aritmetica fluxtronica:

```bash
python -m fsc.cli flux-calc --expr 2+3
```

Ejecutar dos operaciones simultaneas:

```bash
python -m fsc.cli flux-calc-parallel --expr-a 2+3 --expr-b 4+1 --rebuild-dictionary
```

Compilar programa FSC de alto nivel a IR + schedule + backend:

```bash
python -m fsc.cli compile-fsc-toolchain --source examples/toolchain/example_a.fsc --output outputs/toolchain_example_a
```

Ejecutar programa FSC completo:

```bash
python -m fsc.cli run-fsc-toolchain --source examples/toolchain/example_b.fsc --output outputs/toolchain_example_b
```

Renderizar preview semantico:

```bash
python -m fsc.cli preview-semantic --entity F_IMP_SUS --output outputs/previews
```

## Archivos Clave

- CLI: [`src/fsc/cli.py`](./src/fsc/cli.py)
- Nucleo acustico: [`src/fsc/acoustic`](./src/fsc/acoustic)
- Diccionario, Fids y gramatica: [`src/fsc/knowledge`](./src/fsc/knowledge)
- Motor fluxtronico: [`src/fsc/fluxtronics`](./src/fsc/fluxtronics)
- Toolchain FSC: [`src/fsc/toolchain`](./src/fsc/toolchain)
- Dashboard/UI: [`src/fsc/dashboard`](./src/fsc/dashboard)
- Integracion KaiOS/PhantASM: [`src/fsc/integration`](./src/fsc/integration)
- Runner simple: [`run.py`](./run.py)
- Configuracion base: [`config.yaml`](./config.yaml)
- Programas ejemplo: [`assets/programs`](./assets/programs)

## Verificacion

Pruebas focalizadas de la integracion:

```bash
python -m py_compile src\fsc\integration\__init__.py src\fsc\integration\kaios.py src\fsc\integration\phantasm.py src\fsc\dashboard\state.py src\fsc\dashboard\server.py
python -m pytest tests\test_integration_adapters.py tests\test_dashboard.py -q
```

Verificaciones historicas del nucleo:

- `python -m compileall C:\FSC_Project\src`
- `python -m pytest C:\FSC_Project\tests -q`
- ejecucion real de la suite expresiva A-E
- experimentos `imp_repro`, `amplitude_sweep`, `interaction_test`,
  `duration_test`
- previews semanticos de `R_IMP` y `F_IMP_SUS`

## Limitaciones Actuales

- El clasificador acustico necesita dataset etiquetado para confianza alta.
- La inferencia en vivo usa captura por bloques, no streaming callback fino.
- La promocion automatica de proto-runas/Fids sigue siendo conservadora.
- La gramatica minima no implementa conversacion FSC completa.
- PhantASM esta integrado como backend experimental, no como IR comun estable.
- KaiOS local cubre comandos FSC basicos; el servicio FastAPI/JWT/MQTT completo
  queda para una fase posterior si se necesita.

## Proximas Mejoras

- Definir un IR comun FSC -> Phi.
- Persistir historial de sesiones KaiOS/PhantASM.
- Empaquetar KaiOS completo como modulo opcional con FastAPI.
- Agregar tests de contrato HTTP para la consola integrada.
- Extender el campo a medios cerrados FSC con feedback acustico.
