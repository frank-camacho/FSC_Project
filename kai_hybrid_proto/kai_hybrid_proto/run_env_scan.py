import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from sysenv.env_discovery import write_report

def main():
    base = os.path.dirname(os.path.abspath(__file__))
    outdir = os.path.join(base, "outputs")
    os.makedirs(outdir, exist_ok=True)
    write_report(
        out_path_json=os.path.join(outdir, "env_report.json"),
        out_path_txt=os.path.join(outdir, "env_report.txt")
    )
    print(f"[OK] Reportes generados en: {outdir}\\env_report.json y env_report.txt")

if __name__ == "__main__":
    main()
