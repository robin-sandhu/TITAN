from core.medical_code_loader import loader

print(f">>> Testing Dictionary Segmentation (Total Keys: {len(loader.code_map)})")

test_cases = [
    "patientsufferedstroke",  # Merged text (Should find 'stroke')
    "hadheartattack",  # Merged text (Should find 'heart' or 'heart attack' if in dict)
    "diagnosedwithdiabetes",  # Merged text (Should find 'diabetes')
    "noclinicalissues",  # Merged (Should find 'clinical'?)
    "v1_hypertension_f",  # Dirty column name (Should find 'hypertension')
    "myocardialinfarction",  # Merged (Should find 'myocardial', 'infarction')
]

for t in test_cases:
    res = loader.identify(t)
    print(
        f"'{t}': {res.get('match_type')} -> {res.get('info')} \n   Segments: {res.get('original_segments')}"
    )
