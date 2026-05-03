# Integracion FSC + KaiOS + PhantASM

## Objetivo

La integracion inicial mantiene `FSC_Project` como nucleo Python, adapta KaiOS como capa conversacional local y adapta `kai_hybrid_proto` como backend experimental PhantASM.

## Capas

- `fsc.integration.kaios`: parser/dispatcher conversacional local compatible con la idea de skills de KaiOS.
- `fsc.integration.phantasm`: wrapper importable para ejecutar programas `.phi` y transpilar/ejecutar PASM desde `kai_hybrid_proto`.
- `fsc.dashboard`: consola HTML local que expone FSC, KaiOS, PhantASM y diagnosticos desde un unico servidor HTTP.

## Endpoints locales

- `GET /api/health`
- `GET /api/state`
- `POST /api/calculate`
- `POST /api/assistant/query`
- `POST /api/phantasm/run-phi`
- `POST /api/phantasm/run-pasm`
- `POST /api/audio/diagnostics`
- `POST /api/audio/tone-test`
- `POST /api/translator/diagnostics`

## UI

La consola se sirve con:

```powershell
python -m fsc.cli serve-dashboard --host 127.0.0.1 --port 8765
```

Vista local:

```text
http://127.0.0.1:8765
```

## Estado actual

La integracion es funcional como primer puente:

- FSC sigue operando con sus comandos y dashboard.
- KaiOS puede iniciar calculos, diagnosticos y ejecuciones PhantASM desde texto.
- PhantASM ejecuta programas Phi en memoria y devuelve registros, KV y observables.

Pendiente para una segunda fase:

- mover KaiOS completo a un paquete instalable si se desea conservar FastAPI/JWT/MQTT;
- definir un IR comun FSC -> Phi;
- persistir historial de sesiones y resultados PhantASM;
- agregar tests de contrato HTTP para la UI integrada.
