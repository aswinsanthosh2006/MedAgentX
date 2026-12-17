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
                 output_dir: str | Path,
                 uncertainty_summary: dict = None,
                 requires_human_review: bool = False,
                 review_reasons: list = None) -> None:
        """
        Creates the technical report.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        md_path = output_dir / f"{case_id}_report.md"
        json_path = output_dir / f"{case_id}_report.json"
        
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        review_reasons = review_reasons or []
        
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

        md_content += "\n## 4. Uncertainty & Human-Review Routing\n"
        if uncertainty_summary:
            md_content += f"""- **Source:** {uncertainty_summary.get('source', 'N/A')}
- **Mean Entropy:** {uncertainty_summary.get('mean_entropy', 'N/A')}
- **Mean Entropy in Tumor:** {uncertainty_summary.get('mean_entropy_in_tumor', 'N/A')}
- **High Entropy Fraction:** {uncertainty_summary.get('high_entropy_fraction', 'N/A')}
"""
        else:
            md_content += "- **Uncertainty:** Not computed.\n"
        md_content += f"- **Requires Human Review:** {requires_human_review}\n"
        if review_reasons:
            md_content += "- **Review Reasons:** " + "; ".join(review_reasons) + "\n"
            
        md_content += "\n---\n*Generated automatically by MedAgent-X.*\n"
        
        md_path.write_text(md_content, encoding="utf-8")
        
        # Save JSON
        full_report = {
            "case_id": case_id,
            "timestamp": timestamp,
            "qa": qa_report,
            "telemetry": telemetry,
            "metrics": metrics,
            "uncertainty_summary": uncertainty_summary,
            "requires_human_review": requires_human_review,
            "review_reasons": review_reasons,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(full_report, f, indent=4, default=lambda obj: obj.item() if hasattr(obj, "item") else str(obj))
            
        print(f"[Report] Generated technical report at: {md_path}")
