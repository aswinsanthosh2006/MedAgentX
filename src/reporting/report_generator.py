"""
Report Generator for Markdown technical reports.
"""

import json
from pathlib import Path
import datetime


class ReportGenerator:
    """Generates structured Markdown and JSON reports for a case."""

    @staticmethod
    def generate(case_id: str, 
                 metrics: dict, 
                 telemetry: dict, 
                 qa_report: dict,
                 output_dir: str | Path) -> None:
        """
        Creates the technical report.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        md_path = output_dir / f"{case_id}_report.md"
        json_path = output_dir / f"{case_id}_report.json"
        
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        md_content = f"""# MedAgent-X Technical Inference Report

**Case ID:** {case_id}
**Timestamp:** {timestamp}
**Target Device:** NVIDIA RTX 3050 (6GB VRAM) 

## 1. Quality Assessment (QA)
- **Status:** {qa_report.get('status', 'N/A')}
- **Shape:** {qa_report.get('shape', 'N/A')}
- **Spacing:** {qa_report.get('spacing', 'N/A')}

## 2. Hardware Telemetry
- **Duration (sec):** {telemetry.get('duration_seconds', 'N/A')}
- **Peak VRAM (MB):** {telemetry.get('peak_vram_mb', 'N/A')}
- **CPU %:** {telemetry.get('cpu_percent', 'N/A')}
- **RAM %:** {telemetry.get('ram_percent', 'N/A')}

## 3. Evaluation Metrics
"""
        if metrics:
            md_content += f"""- **Dice:** {metrics.get('dice', 'N/A'):.4f}
- **IoU:** {metrics.get('iou', 'N/A'):.4f}
- **Precision:** {metrics.get('precision', 'N/A'):.4f}
- **Recall:** {metrics.get('recall', 'N/A'):.4f}
- **Predicted Volume ($cm^3$):** {metrics.get('predicted_volume_cm3', 'N/A'):.2f}
- **Ground Truth Volume ($cm^3$):** {metrics.get('ground_truth_volume_cm3', 'N/A'):.2f}
"""
        else:
            md_content += "\nNo ground truth mask provided. Metrics calculation skipped.\n"
            
        md_content += "\n---\n*Generated automatically by MedAgent-X.*\n"
        
        md_path.write_text(md_content, encoding="utf-8")
        
        # Save JSON
        full_report = {
            "case_id": case_id,
            "timestamp": timestamp,
            "qa": qa_report,
            "telemetry": telemetry,
            "metrics": metrics
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(full_report, f, indent=4, default=lambda obj: obj.item() if hasattr(obj, "item") else str(obj))
            
        print(f"[Report] Generated technical report at: {md_path}")
