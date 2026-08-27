import pandas as pd


def build_passages(results_df):
    """
    Merge consecutive plagiarized sentences into passages.

    Input columns:
        sentence_id
        prediction
        start_char
        end_char

    Returns:
        passages_df
    """

    passages = []

    current_passage = None
    passage_id = 0

    for _, row in results_df.iterrows():

        sentence_id = row["sentence_id"]
        prediction = row["prediction"]
        start_char = row["start_char"]
        end_char = row["end_char"]

        # --------------------------------------------------
        # Start new passage
        # --------------------------------------------------
        if prediction == 1 and current_passage is None:

            current_passage = {
                "passage_id": passage_id,
                "start_sentence": sentence_id,
                "end_sentence": sentence_id,
                "start_char": start_char,
                "end_char": end_char
            }

        # --------------------------------------------------
        # Continue current passage
        # --------------------------------------------------
        elif prediction == 1 and current_passage is not None:

            current_passage["end_sentence"] = sentence_id
            current_passage["end_char"] = end_char

        # --------------------------------------------------
        # Close passage
        # --------------------------------------------------
        elif prediction == 0 and current_passage is not None:

            passages.append(current_passage)

            passage_id += 1
            current_passage = None

    # ------------------------------------------------------
    # Handle last open passage
    # ------------------------------------------------------
    if current_passage is not None:

        passages.append(current_passage)

    passages_df = pd.DataFrame(passages)

    return passages_df

results_df = pd.DataFrame({
    "sentence_id": [0,1,2,3,4,5],
    "prediction": [1,1,1,0,1,1],
    "start_char": [0,121,241,361,431,521],
    "end_char": [120,240,360,430,520,620]
})

passages_df = build_passages(results_df)

print(passages_df)