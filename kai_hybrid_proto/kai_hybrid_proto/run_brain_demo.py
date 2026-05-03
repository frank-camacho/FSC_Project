import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
sys.path.append(os.path.join(os.path.dirname(__file__), "src", "ai_core"))
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

from src.ai_core.ingest import SlidingWindow
from src.ai_core.models import EWMAAnomalyModel
from src.ai_core.phi_neuro import EarlyExit, EarlyCfg
from src.ai_core.brain import Brain, Policy
from src.ai_core.pipelines import simulate_series

def _load_env_report(base_dir):
    # corre el escaneo si no existe aún
    outdir = os.path.join(base_dir, "outputs")
    json_path = os.path.join(outdir, "env_report.json")
    txt_path = os.path.join(outdir, "env_report.txt")
    if not os.path.exists(json_path):
        try:
            import run_env_scan as res
            res.main()
        except Exception:
            pass
    rep = None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            rep = json.load(f)
    except Exception:
        rep = None
    tips_html = ""
    if rep and "tips" in rep:
        tips_html = "<ul>" + "".join(f"<li>{t}</li>" for t in rep["tips"]) + "</ul>"
    # resumen de estados
    def _flag(sec): 
        return ("OK", "green") if (rep and rep.get(sec,{}).get("ok", False)) else ("FAIL","red")
    rows = []
    for sec,name in [
        ("wifi","Wi-Fi"), ("bluetooth","Bluetooth"), ("serial_ports","Serial (COM)"),
        ("usb","USB"), ("hid","HID"), ("cameras","Cámaras"), ("microphones","Micrófonos"),
    ]:
        label,color = _flag(sec)
        rows.append(f"<tr><td>{name}</td><td style='color:{color};font-weight:bold'>{label}</td></tr>")
    table_html = "<table border='1' cellspacing='0' cellpadding='4'>" + "".join(rows) + "</table>"
    # interfaces
    ifaces_html = ""
    try:
        nis = rep["network_interfaces"]["detail"]
        li = "".join(f"<li>{d['name']} — up={d.get('isup')} — ips={[i['address'] for i in d.get('ips',[])]}</li>" for d in nis)
        ifaces_html = f"<ul>{li}</ul>"
    except Exception:
        pass
    return table_html, ifaces_html, tips_html, json_path, txt_path

def _render_ble_section(outdir, base_dir):
    """
    Si existe outputs/ble_energy.csv, vuelve a dibujar el gráfico en el dashboard (overwrite).
    Devuelve (ble_present, rel_csv_path) para el HTML.
    """
    import pandas as pd
    import matplotlib.pyplot as plt

    root_csv = os.path.join(base_dir, "outputs", "ble_energy.csv")
    if not os.path.exists(root_csv):
        return False, None

    try:
        df = pd.read_csv(root_csv)
        if df.empty or "energy" not in df.columns:
            return False, None
        # Redibuja SIEMPRE en la carpeta del dashboard
        png_path = os.path.join(outdir, "ble_energy.png")
        csv_path = os.path.join(outdir, "ble_energy.csv")
        # Copia CSV al dashboard para que el enlace funcione
        df.to_csv(csv_path, index=False, encoding="utf-8")

        fig = plt.figure(figsize=(8,3))
        plt.plot(df["energy"].values)
        plt.title("BLE wave-band energy")
        plt.xlabel("window index"); plt.ylabel("energy (norm.)")
        fig.tight_layout(); fig.savefig(png_path, dpi=120)
        return True, os.path.basename(csv_path)
    except Exception:
        return False, None

def try_add_routing(base, outdir):
    # genera o reutiliza el gráfico de routing si run_routing_demo.py está presente
    try:
        import run_routing_demo as rrd
        rrd.simulate_routing(outdir=os.path.join(base, "outputs"))
        src = os.path.join(base, "outputs", "active_route.png")
        if os.path.exists(src):
            dst = os.path.join(outdir, "active_route.png")
            import shutil; shutil.copyfile(src, dst)
            return True
    except Exception:
        pass
    return False

def _render_ble_inventory(outdir, base_dir):
    import pandas as pd
    root_csv = os.path.join(base_dir, "outputs", "ble_devices.csv")
    if not os.path.exists(root_csv):
        return False, "", ""
    df = pd.read_csv(root_csv)
    # copia CSV al dashboard
    dash_csv = os.path.join(outdir, "ble_devices.csv")
    df.to_csv(dash_csv, index=False, encoding="utf-8")
    # tabla HTML pequeña (top 10 por 'seen')
    df = df.sort_values("seen", ascending=False).head(10)
    rows = []
    for _, r in df.iterrows():
        rows.append(f"<tr><td>{r['address']}</td><td>{r['name']}</td><td>{int(r['seen'])}</td><td>{r['avg_rssi']:.1f}</td><td>{r.get('tx_power', '')}</td></tr>")
    table = "<table border='1' cellspacing='0' cellpadding='4'><tr><th>Address</th><th>Name</th><th>Seen</th><th>avg RSSI</th><th>TxPower</th></tr>" + "".join(rows) + "</table>"
    return True, table, "ble_devices.csv"

def run_dashboard(outdir, scenario="anomalies"):
    os.makedirs(outdir, exist_ok=True)
    df = simulate_series(n=1500, seed=11, scenario=scenario)
    train = df["value"].iloc[:300].values
    model = EWMAAnomalyModel(alpha=0.2); model.fit(train)

    win = SlidingWindow(size=64)
    early = EarlyExit(cfg=EarlyCfg(prefix_ratio=0.5, tau_conf=0.70, hi_thresh=1.80))
    brain = Brain(win, model, early, Policy(slo_ms=20.0, conf_tau=0.70))

    logs = []
    values = df["value"].values.copy()
    corrected_series = values.copy()
    for i, row in df.iterrows():
        res = brain.step(row["value"], ts=str(row["ts"]), index=i)
        if res: logs.append(brain.logs[-1])
        # escribir corrección si existe
        if brain.logs and brain.logs[-1].get("corrected") is not None:
            corrected_series[i] = brain.logs[-1]["corrected"]

    logs_df = pd.DataFrame(logs)
    logs_df.to_csv(os.path.join(outdir, "brain_logs.csv"), index=False, encoding="utf-8")
    # también dump de correcciones
    pd.DataFrame({"orig": values, "corrected": corrected_series}).to_csv(
        os.path.join(outdir, "corrected_series.csv"), index=False, encoding="utf-8")

    # --- plots ---
    fig1 = plt.figure(figsize=(10,3))
    plt.plot(values, label="orig")
    plt.plot(corrected_series, alpha=0.8, label="corrected")
    if "anomaly" in logs_df:
        idxs = logs_df.index[logs_df["anomaly"]==True]
        plt.scatter(idxs, values[idxs], s=10)
    plt.legend()
    plt.title("Signal with anomaly decisions (and corrections)")
    plt.xlabel("t (sample index)"); plt.ylabel("value")
    fig1.tight_layout(); fig1.savefig(os.path.join(outdir, "signal_anomalies.png"), dpi=120)

    fig2 = plt.figure(figsize=(6,3))
    plt.hist(logs_df["lat_ms"].values, bins=30)
    plt.title("Decision latency (ms)"); plt.xlabel("ms"); plt.ylabel("count")
    fig2.tight_layout(); fig2.savefig(os.path.join(outdir, "latency_hist.png"), dpi=120)

    fig3 = plt.figure(figsize=(8,3))
    modes = (logs_df["mode"]=="phi_neuro").astype(int).values
    plt.plot(modes); plt.title("Mode usage over time (1=Φ_neuro, 0=full)")
    plt.xlabel("t (decision index)"); plt.ylabel("mode flag")
    fig3.tight_layout(); fig3.savefig(os.path.join(outdir, "mode_usage.png"), dpi=120)

    fig4 = plt.figure(figsize=(8,3))
    plt.plot(logs_df["wave_energy"].fillna(0).values)
    plt.title("Wave-band energy over decisions")
    plt.xlabel("t (decision index)"); plt.ylabel("energy (norm.)")
    fig4.tight_layout(); fig4.savefig(os.path.join(outdir, "wave_energy.png"), dpi=120)

    fig5 = plt.figure(figsize=(6,3))
    plt.hist(logs_df["wave_lat_ms"].fillna(0).values, bins=30)
    plt.title("Wave processor latency (ms)"); plt.xlabel("ms"); plt.ylabel("count")
    fig5.tight_layout(); fig5.savefig(os.path.join(outdir, "wave_latency_hist.png"), dpi=120)

    fig6 = plt.figure(figsize=(8,3))
    phi_lat = logs_df.loc[logs_df["mode"]=="phi_neuro", "lat_ms"].values
    full_lat = logs_df.loc[logs_df["mode"]=="full", "lat_ms"].values
    if len(phi_lat)>0: plt.hist(phi_lat, alpha=0.6, bins=30, label="Φ")
    if len(full_lat)>0: plt.hist(full_lat, alpha=0.6, bins=30, label="full")
    plt.legend(); plt.title("Latency by mode (Φ vs full)")
    plt.xlabel("ms"); plt.ylabel("count")
    fig6.tight_layout(); fig6.savefig(os.path.join(outdir, "latency_by_mode.png"), dpi=120)
    
    def _load_ble_devices(base_dir, outdir):
        import pandas as pd
        dev_csv = os.path.join(base_dir, "outputs", "ble_devices.csv")
        if not os.path.exists(dev_csv):
            return "", None
        try:
            df = pd.read_csv(dev_csv)
            df = df.sort_values("adv_count", ascending=False).head(10)
            # copia csv al dashboard
            dash_csv = os.path.join(outdir, "ble_devices.csv")
            df.to_csv(dash_csv, index=False, encoding="utf-8")
            rows = []
            for _,r in df.iterrows():
                rows.append(f"<tr><td>{r.get('name','')}</td><td>{r.get('address','')}</td><td>{int(r.get('adv_count',0))}</td><td>{int(r.get('rssi_last',0))}</td><td>{str(r.get('service_uuids',''))}</td></tr>")
            table = "<table border='1' cellspacing='0' cellpadding='4'><tr><th>name</th><th>address</th><th>advs</th><th>RSSI</th><th>services</th></tr>"+ "".join(rows) +"</table>"
            return table, "ble_devices.csv"
        except Exception:
            return "", None

    # --- sección opcional BLE en dashboard ---
    ble_png = os.path.join(outdir, "ble_energy.png")
    # si el escaneo se ejecutó desde otra carpeta, intenta copiar el PNG desde outputs raíz
    if not os.path.exists(ble_png):
        root_ble_png = os.path.join(os.path.dirname(__file__), "outputs", "ble_energy.png")
        if os.path.exists(root_ble_png):
            import shutil; shutil.copyfile(root_ble_png, ble_png)

    ble_csv = os.path.join(outdir, "ble_energy.csv")
    if not os.path.exists(ble_csv):
        root_ble_csv = os.path.join(os.path.dirname(__file__), "outputs", "ble_energy.csv")
        if os.path.exists(root_ble_csv):
            import shutil; shutil.copyfile(root_ble_csv, ble_csv)

    def _render_ble_rtt(outdir, base_dir):
        import pandas as pd, matplotlib.pyplot as plt
        csv_root = os.path.join(base_dir, "outputs", "ble_rtt.csv")
        png_root = os.path.join(base_dir, "outputs", "ble_rtt_hist.png")
        if not os.path.exists(csv_root):
            return False, None
        # copia archivos al dashboard
        import shutil
        csv_dst = os.path.join(outdir, "ble_rtt.csv")
        shutil.copyfile(csv_root, csv_dst)
        if os.path.exists(png_root):
            shutil.copyfile(png_root, os.path.join(outdir, "ble_rtt_hist.png"))
        return True, "ble_rtt.csv"

    def _render_ble_rtt(outdir, base_dir):
        import pandas as pd, matplotlib.pyplot as plt, numpy as np
        src = os.path.join(base_dir, "outputs", "ble_rtt.csv")
        if not os.path.exists(src): return False, None, None
        df = pd.read_csv(src)
        if df.empty or "rtt_ms" not in df.columns: return False, None, None
        df = df.dropna(subset=["rtt_ms"])
        if df.empty: return False, None, None

        # Copia CSV al dashboard
        dash_csv = os.path.join(outdir, "ble_rtt.csv")
        df.to_csv(dash_csv, index=False, encoding="utf-8")

        # Serie temporal
        fig1 = plt.figure(figsize=(8,3))
        plt.plot(df["rtt_ms"].values)
        plt.title("BLE GATT timing (ms)")
        plt.xlabel("seq"); plt.ylabel("ms")
        fig1.tight_layout(); fig1.savefig(os.path.join(outdir, "ble_rtt_series.png"), dpi=120)

        # Histograma
        fig2 = plt.figure(figsize=(6,3))
        plt.hist(df["rtt_ms"].values, bins=30)
        plt.title("BLE GATT RTT histogram")
        plt.xlabel("ms"); plt.ylabel("count")
        fig2.tight_layout(); fig2.savefig(os.path.join(outdir, "ble_rtt_hist.png"), dpi=120)
        return True, "ble_rtt_series.png", "ble_rtt.csv"


    # BLE: redibuja desde CSV (si existe)
    ble_present, ble_csv_name = _render_ble_section(outdir, os.path.dirname(__file__))
    ble_inv_present, ble_inv_table, ble_inv_csv = _render_ble_inventory(outdir, os.path.dirname(__file__))
    ble_table, ble_table_csv = _load_ble_devices(os.path.dirname(__file__), outdir)
    routing_ok = try_add_routing(os.path.dirname(__file__), outdir)
    env_table, env_ifaces, env_tips, env_json, env_txt = _load_env_report(os.path.dirname(__file__))
    rtt_ok, rtt_png, rtt_csv = _render_ble_rtt(outdir, os.path.dirname(__file__))

    # HTML
    html = f"""<html><head><meta charset='utf-8'><title>Kai-Turm AI Dashboard</title></head>
    <body>
    <h1>Kai-Turm AI — Dashboard (Local Simulation)</h1>
    <p>Status: OK. scenario={scenario}. Model: EWMA + Φ_neuro early-exit + WaveProcessor.</p>

    <h2>Anomaly Detection</h2>
    <img src='signal_anomalies.png' width='950'/>
    <img src='latency_hist.png' width='570'/>
    <img src='mode_usage.png' width='760'/>

    <h2>Wave Processor</h2>
    <img src='wave_energy.png' width='760'/>
    <img src='wave_latency_hist.png' width='570'/>
    <img src='latency_by_mode.png' width='760'/>

    <h2>Environment (discovery)</h2>
    {f"<h2>Bluetooth (live)</h2><img src='ble_energy.png' width='760'/><p><a href='{ble_csv_name}'>ble_energy.csv</a></p>" if ble_present else ""}
    {f"<h3>BLE devices (top)</h3>{ble_table}<p><a href='{ble_table_csv}'>ble_devices.csv</a></p>" if ble_table else ""}
    {("<h3>BLE RTT</h3><img src='ble_rtt_hist.png' width='570'/><p><a href='"+ble_rtt_csv+"'>ble_rtt.csv</a></p>") if ble_rtt_present else ""}
    {env_table}
    {f"<h3>BLE devices (top 10 by seen)</h3>{ble_inv_table}<p><a href='{ble_inv_csv}'>ble_devices.csv</a></p>" if ble_inv_present else ""}
    <h3>Network interfaces</h3>
    {f"<h3>BLE GATT RTT</h3><img src='ble_rtt_series.png' width='760'/><img src='ble_rtt_hist.png' width='570'/><p><a href='{rtt_csv}'>ble_rtt.csv</a></p>" if rtt_ok else ""}
    {env_ifaces}
    <h3>Tips</h3>
    {env_tips}
    <p>Reports: <a href='{os.path.relpath(env_json, outdir)}'>env_report.json</a> — <a href='{os.path.relpath(env_txt, outdir)}'>env_report.txt</a></p>

    {"<h2>Routing (Φ_net)</h2><img src='active_route.png' width='760'/>" if routing_ok else ""}

    <h3>Logs</h3>
    <ul>
    <li><a href='brain_logs.csv'>brain_logs.csv</a></li>
    <li><a href='corrected_series.csv'>corrected_series.csv</a></li>
    </ul>
    </body></html>
    """

    with open(os.path.join(outdir, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=["anomalies","connectivity","mixed"], default="anomalies")
    args = parser.parse_args()
    base = os.path.dirname(os.path.abspath(__file__))
    outdir = os.path.join(base, "outputs", "dashboard")
    run_dashboard(outdir, scenario=args.scenario)
