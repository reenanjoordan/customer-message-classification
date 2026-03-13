import logging
import os
import joblib

from src.data_processing import load_data
from src.train_model import train_model
from src.predict import predict_categories


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def main():

    logging.info("Starting Customer Message Classification Pipeline")

    sample_df, raw_df = load_data("data/raw/CASE_TECNICO.xlsx")

    model, vectorizer = train_model(
        sample_df["Message"],
        sample_df["Category"]
    )

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, "models/message_classifier.pkl")
    joblib.dump(vectorizer, "models/vectorizer.pkl")

    logging.info("Model saved")

    predictions = predict_categories(
        model,
        vectorizer,
        raw_df["Message"]
    )

    raw_df["Predicted_Category"] = predictions

    os.makedirs("output", exist_ok=True)

    output_file = "output/classified_messages.xlsx"

    raw_df.to_excel(output_file, index=False)

    logging.info("Pipeline completed successfully")
    logging.info(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()