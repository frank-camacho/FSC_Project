# Dashboard FSC en Tiempo Real

## Objetivo

Panel HTML local para comparar:

- resultado clásico,
- traducción FSC a runas,
- evolución del campo fluxtrónico,
- lectura final FSC,
- comparación entre ambos resultados,
- y telemetría del micrófono en tiempo real.

## Comando

```bash
python -m fsc.cli serve-dashboard --host 127.0.0.1 --port 8765
```

Abrir navegador automáticamente:

```bash
python -m fsc.cli serve-dashboard --open-browser
```

## Operaciones soportadas en el dashboard v1

- `+` directa por primitiva FSC
- `-` por suma complementaria acotada
- `*` por suma repetida FSC
- `/` por resta complementaria repetida con división exacta

## Restricciones v1

- operandos de entrada `0..6`
- división exacta solamente
- resultados acotados por la capacidad actual del campo

## Componentes

- `src/fsc/arithmetic/service.py`
  - traza observable del cálculo FSC
- `src/fsc/dashboard/state.py`
  - estado compartido entre cálculo, micrófono y UI
- `src/fsc/dashboard/server.py`
  - servidor HTTP local
- `src/fsc/dashboard/static/index.html`
- `src/fsc/dashboard/static/app.js`
- `src/fsc/dashboard/static/styles.css`
