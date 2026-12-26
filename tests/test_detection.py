
from src.preprocessing import load_dataset
from src.detection import detect_threats


def main():

    print("Loading test dataset...")

    X_test, y_test = load_dataset("KDDTest+.TXT")

    # Test first 20 network traffic records
    sample = X_test.head(20)

    print("\nRunning AI threat detection...")

    results = detect_threats(sample)

    print("\nDETECTION RESULTS")
    print(results.to_string(index=False))

    print("\nPrediction summary:")
    print(results["prediction"].value_counts())

    print("\nSeverity summary:")
    print(results["severity"].value_counts())

    print("\nThreat detection test completed!")


if __name__ == "__main__":
    main()
