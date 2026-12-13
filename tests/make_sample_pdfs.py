"""Generate two small synthetic healthcare PDFs for testing (no real patient data)."""
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "sample_docs"

DOCS = {
    "diabetes_guide.pdf": (
        "Type 2 Diabetes Management Guide (Sample)",
        [
            "Overview: Type 2 diabetes is a chronic condition in which the body does not use insulin "
            "properly. Common symptoms include increased thirst, frequent urination, fatigue and blurred vision. "
            "Risk factors include obesity, physical inactivity, family history and age over 45.",
            "Monitoring: Most adults should aim for an HbA1c below 7%. Target fasting blood glucose is "
            "80-130 mg/dL, and below 180 mg/dL two hours after meals. HbA1c is usually tested every 3 to 6 months.",
            "Treatment: Metformin is the usual first-line medication. Lifestyle changes include at least "
            "150 minutes of moderate exercise per week, weight loss of 5-10% and a balanced diet low in refined sugar. "
            "Other options include SGLT2 inhibitors, GLP-1 receptor agonists and insulin. "
            "Hypoglycemia is blood glucose below 70 mg/dL; treat with the rule of 15: take 15 g of "
            "fast-acting carbohydrate and recheck after 15 minutes.",
        ],
    ),
    "hypertension_guidelines.pdf": (
        "Hypertension Guidelines Summary (Sample)",
        [
            "Classification: Normal blood pressure is below 120/80 mmHg. Elevated is 120-129 systolic and below 80 diastolic. "
            "Stage 1 hypertension is 130-139 / 80-89 mmHg. Stage 2 hypertension is 140/90 mmHg or higher.",
            "Lifestyle: The DASH diet is recommended. Limit sodium to under 2,300 mg per day, ideally 1,500 mg. "
            "Limit alcohol, maintain a healthy weight, exercise regularly and quit smoking.",
            "Emergencies: A reading above 180/120 mmHg with chest pain, shortness of breath, vision changes or "
            "confusion is a hypertensive crisis and requires immediate emergency care. "
            "Common first-line drugs include ACE inhibitors, ARBs, calcium channel blockers and thiazide diuretics.",
        ],
    ),
}


def main():
    OUT.mkdir(exist_ok=True)
    styles = getSampleStyleSheet()
    for fname, (title, pages) in DOCS.items():
        story = []
        for i, text in enumerate(pages):
            story += [Paragraph(title, styles["Title"]), Spacer(1, 12), Paragraph(text, styles["BodyText"])]
            if i < len(pages) - 1:
                story.append(PageBreak())
        SimpleDocTemplate(str(OUT / fname), pagesize=letter).build(story)
        print("Created", OUT / fname)


if __name__ == "__main__":
    main()
