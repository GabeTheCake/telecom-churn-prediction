from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.platypus import Image
from src.config import OUTPUT_PATH
from pathlib import Path

def generate_report(model_name, roc_score, best_threshold, best_f1, simulation):
    file_path = OUTPUT_PATH / "relatorio_churn.pdf"
    doc = SimpleDocTemplate(str(file_path))

    elements = []
    styles = getSampleStyleSheet()

    elements.append(Paragraph("<b>Customer Churn Prediction Report</b>", styles["Title"]))
    elements.append(Spacer(1, 0.5 * inch))

    elements.append(Paragraph(f"Best Model: {model_name}", styles["Normal"]))
    elements.append(Paragraph(f"ROC-AUC: {roc_score:.4f}", styles["Normal"]))
    elements.append(Spacer(1, 0.5 * inch))

    elements.append(Paragraph("Confusion Matrix:", styles["Heading2"]))
    elements.append(Image(str(OUTPUT_PATH / "confusion_matrix.png"), width=400, height=300))

    elements.append(Spacer(1, 0.5 * inch))

    elements.append(Paragraph("ROC Curve:", styles["Heading2"]))
    elements.append(Image(str(OUTPUT_PATH / "roc_curve.png"), width=400, height=300))

    elements.append(Paragraph(f"Optimal Threshold: {best_threshold:.3f}", styles["Normal"]))
    elements.append(Paragraph(f"Best F1-Score: {best_f1:.4f}", styles["Normal"]))
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(Paragraph("Business Impact:", styles["Heading2"]))
    elements.append(Paragraph(
        f"Customers at risk: {simulation['customers_at_risk']}",
        styles["Normal"]
    ))
    elements.append(Paragraph(
        f"Annual Revenue at Risk: ${simulation['annual_revenue_at_risk']:,.2f}",
        styles["Normal"]
    ))
    elements.append(Paragraph(
        f"Estimated Campaign Cost: ${simulation['campaign_cost']:,.2f}",
        styles["Normal"]
    ))

    shap_global_path = OUTPUT_PATH / "shap_global.png"
    shap_local_path = OUTPUT_PATH / "shap_local.png"

    if shap_global_path.exists():
        elements.append(Spacer(1, 0.5 * inch))
        elements.append(Paragraph("SHAP Global Feature Importance", styles["Heading2"]))
        elements.append(Image(str(shap_global_path), width=450, height=350))

    if shap_local_path.exists():
        elements.append(Spacer(1, 0.5 * inch))
        elements.append(Paragraph("SHAP Local Explanation (Single Customer)", styles["Heading2"]))
        elements.append(Image(str(shap_local_path), width=450, height=350))

        elements.append(Spacer(1, 0.5 * inch))
        elements.append(Paragraph("Business Impact Analysis", styles["Heading2"]))
        elements.append(Paragraph(
        "The model enables identification of high-risk customers, "
        "supporting proactive retention strategies and revenue protection.",
        styles["Normal"]))

    doc.build(elements)