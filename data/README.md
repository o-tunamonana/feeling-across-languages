# Data

## `chinese_labels.csv`

My emotion labels for the 267 Chinese stand-up lines used as the zero-shot test set. **Line text is not included.**

| Column | Meaning |
| --- | --- |
| `set_id` | `S1` (a televised Chinese stand-up set, transcribed by me, 186 lines) or `S2` (my own stand-up script, 81 lines) |
| `line_no` | Position of the line within its set, starting at 1 |
| `label` | One or two of: anger, disgust, fear, joy, sadness, surprise, neutral (comma-separated) |

Label counts across all 267 lines: neutral 147, joy 69, surprise 38, anger 32, sadness 13, disgust 8, fear 6. 46 lines carry two labels.

## Why the text is not here

- **S1** is a transcription of another comedian's televised performance. It was used for analysis only and is not redistributed.
- **S2** is my own script and is not published here.

## Training data

GoEmotions is downloaded in the notebook from Hugging Face (`google-research-datasets/go_emotions`, "simplified" configuration). See the dataset card for its license and terms.
