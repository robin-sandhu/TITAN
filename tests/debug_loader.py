from core.medical_code_loader import loader

print(">>> Debugging Loader state")
print(f"Total Code Map: {len(loader.code_map)}")
print(f"Total Text Index: {len(loader.text_index)}")

test_terms = ["stroke", "diabetes", "heart", "attack", "infarction"]

for term in test_terms:
    print(f"Checking '{term}': ")
    in_idx = term in loader.text_index
    print(f"  In text_index? {in_idx}")
    if in_idx:
        code = loader.text_index[term]
        print(f"  Mapped Code: {code}")
        print(f"  Code Info: {loader.code_map.get(code)}")

# Check Segmentation directly
print("\n>>> Testing Segment Text directly")
seg = loader.segment_text("patientsufferedstroke")
print(f"Seg ('patientsufferedstroke'): {seg}")

seg2 = loader.segment_text("stroke")
print(f"Seg ('stroke'): {seg2}")
