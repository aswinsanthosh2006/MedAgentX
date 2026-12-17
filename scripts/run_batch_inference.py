import sys
import json
from pathlib import Path
import subprocess

def main():
    # If case IDs are provided as arguments, use them; otherwise run on a default list.
    cases = sys.argv[1:] if len(sys.argv) > 1 else ["DUKE_001", "DUKE_002", "DUKE_005"]
    
    ROOT = Path(__file__).resolve().parent.parent
    python_exe = ROOT / ".venv" / "Scripts" / "python.exe"
    demo_script = ROOT / "scripts" / "run_real_inference_demo.py"
    
    results = {}
    
    for case_id in cases:
        print(f"\n{'='*60}\n🚀 Running Batch Inference for {case_id}\n{'='*60}")
        try:
            # Run the single-case demo script
            subprocess.run([str(python_exe), str(demo_script), case_id], check=True)
            
            # Extract and store the key metrics for the summary
            report_path = ROOT / "outputs" / "real_inference" / case_id / "inference_report.json"
            if report_path.exists():
                with open(report_path, "r") as f:
                    report = json.load(f)
                    results[case_id] = {
                        "status": report.get("status"),
                        "dice": report.get("metrics", {}).get("dice"),
                        "predicted_vol": report.get("metrics", {}).get("predicted_volume_cm3"),
                        "gt_vol": report.get("metrics", {}).get("ground_truth_volume_cm3"),
                        "peak_vram_mb": report.get("telemetry", {}).get("peak_vram_mb"),
                        "duration_s": report.get("telemetry", {}).get("duration_seconds")
                    }
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] Failed processing {case_id}. Check logs above.")
            results[case_id] = {"status": "FAILED"}
            
    print("\n\n=== BATCH SUMMARY ===")
    print(json.dumps(results, indent=4))

if __name__ == "__main__":
    main()
