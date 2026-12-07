# create_sample_data.py
from pathlib import Path
DATA_DIR = Path('data/docs')
DATA_DIR.mkdir(parents=True, exist_ok=True)
samples = {
    'company_policy.txt': "Our company stores user data for 3 years from the date of last activity. Sensitive financial records are kept for 7 years.",
    'product_specs.txt': "The Model X200 has a 6.5 inch display, 128GB storage, and supports fast charging. Warranty 24 months.",
    'onboarding.txt': "New hires must complete security training within 30 days. Badge access after HR verification."
}
for fname, text in samples.items():
    p = DATA_DIR / fname
    p.write_text(text, encoding='utf-8')
print('Created sample files in data/docs')
