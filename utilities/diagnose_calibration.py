try:
    from core.multiclass_module import TitanCalibratedClassifier

    print(f"TitanCalibratedClassifier: {TitanCalibratedClassifier}")
except ImportError as e:
    print(f"ImportError: {e}")
except Exception as e:
    print(f"Error: {e}")
