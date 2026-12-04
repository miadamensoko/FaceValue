# FaceValue
Exploring how facial recognition systems produce and legitimise racialised forms of computational recognition, through an audit of ArcFace verification on Racial Faces in the Wild.
This repository contains the code and results from the practical research I did for Face Value, a project completed through the Cambridge Aspiring Researchers programme in 2026.

I wanted to look at how facial-recognition systems make decisions about who they recognise, and whether those decisions produce different errors across racial groups. Rather than just relying on existing evaluations, I wanted to look at the process myself. Especially how a face is turned into numerical data, how two faces are compared and how a similarity score becomes a decision about whether they belong to the same person.

The main thing I found was that changing the threshold doesn't get rid of errors, but instead changes which errors happen and who is more likely to be affected by them.

##A note

This was my first substantial project working with Python, and getting to this point took several weeks of refreshing my knowledge, learning new things and working through a lot (!) of trial and error. The code isn't perfect, and this repository isn't intended to be a finished software product. It's a record of how I developed the technical side of my research, and an opportunity to show some of the work that went into it :)

The original research also involved UMAP visualisations and other exploratory work, which aren't included here. I've kept this repository focused on the computational pipeline: working with facial embeddings, calculating cosine similarity, evaluating verification errors and testing how different thresholds affect the results.

I wanted to document the process rather than present a polished end product. Part of the point was to develop my Python skills through a research question I was genuinely interested in, and to become more confident using computational methods as part of my wider work on AI, facial recognition and algorithmic bias.


## Use of AI tools


I designed the research pipeline and wrote substantial parts of the Python implementation. This included many hours of structuring the code, organising the different stages of the analysis, and developing the commands and logic used to prepare the data, extract embeddings, evaluate verification pairs and compare results across thresholds. The research question, dataset selection, methodological decisions, and interpretation were also my own.

Though, I used Claude as a development and review tool during the process, and it helped me work through implementation issues, review and simplify parts of the code, and develop the unit tests. I also used it to check the implementation against my saved research outputs.

The code went through several rounds of development and review, but the research design and the decisions about what the analysis should actually do were mine :)



## **What I did**

Choosing the dataset took longer than building the pipeline, and the method actually became part of my argument.

I began with FairFace, which produced a persuasive map of face embeddings. But FairFace is designed for demographic classification rather than identity verification, and it has no protocol of verified same-person and different-person pairs. A persuasive cluster is not evidence of unequal verification performance, so i had to start again.

I then tried Balanced Faces in the Wild, but a manual review of its threshold-passing different-identity pairs showed that many were photographs of the same person stored under different identities. Counting those as biometric errors would have overstated the model's failures.

So in the end, RFW was more defensible. It was designed to evaluate racial variation in face verification, and it supplies an official protocol. Where, for each of its four categories (African, Asian, Caucasian and Indian), 3,000 genuine pairs (two photographs of the same person) and 3,000 impostor pairs (two different people), in ten folds of 600. I used those official pairs rather than generating my own, so that the results rest on a defined protocol.

Though I should mention that RFW has its own limitations, and its categories are labels applied to the images, not how the people pictured would describe themselves. It was drawn from MS-Celeb-1M, which has concerns in itself, and its photographs are of real, identifiable people.

Because of this, I wanted to avoid processing children's faces. RFW contains no ages, so I joined it to the automated age annotations published by Sarridis et al., which give each image an estimated age range (for example 23–31) and an age category from 0 to 5. I excluded category 0, the youngest. An image was retained only if it passed this filter and existed in the dataset, and a pair was evaluated only if both of its photographs were retained. In my run this kept 38,241 images of 11,223 identities and 21,640 of RFW's 24,000 official pairs.

The filter cannot actually establish anyone's actual age though, and the annotations are automated estimates, not verified ages, and the retained images are not simply "21 and over". Every retained estimate range begins at 18 or above and is centred at 21 or above. But 3,776 retained images have ranges beginning at 18, 19 or 20, such as 18–24, while the excluded category 0 covers ranges beginning at 16 or below. The filter also changes the RFW protocol, and the categories end up with different numbers of pairs (from 2,100 to 2,950 impostor pairs), so these results are not directly comparable with published results on the full benchmark.

## How faces are compared

I used InsightFace's `buffalo_l` model, an ArcFace ResNet-50 trained on WebFace600K, which is openly available . RFW images are already aligned 112 × 112 face crops, so I passed them straight to the recognition model rather than adding a face-detection step that could fail or shift the crop.

Each facethen became a 512-dimensional embedding. I normalised every embedding to unit length, so that the dot product of two embeddings equals their cosine similarity. That similarity is a measure of how closely the model represents two faces, ranging in principle from −1 to 1 (and my pair scores ran from about −0.11 to 0.89).

A pair is treated as a match when its similarity is at or above a threshold. That produces two different kinds of error:

- a **false match** is an impostor pair, two different people, accepted as the same person;
- a **false non-match** is a genuine pair, the same person, rejected.

I report the false match rate (FMR) and false non-match rate (FNMR) separately for each RFW category, rather than a single accuracy figure. This follows the logic of Buolamwini and Gebru's *Gender Shades*: aggregate accuracy can conceal sharply unequal errors, and it cannot show which kind of error falls on whom.

I began with a threshold of 0.60, the setting used for NEC NeoFace in the National Physical Laboratory's 2023 evaluation of police facial recognition. ArcFace's cosine scores are not on the same scale as NEC's or any operational system's, however, so the same number does not carry the same meaning. Rather than select a single threshold, I compared 0.30, 0.40, 0.50 and 0.60.

Finally, the pipeline lists the 100 lowest-scoring genuine pairs and the 100 highest-scoring impostor pairs. After Balanced Faces in the Wild, I checked the most extreme pairs by eye before treating them as model errors. Those lists identify individuals, so they are not published!!

## What the results show

| Threshold | False matches (African / Asian / Caucasian / Indian) | Overall false non-match rate |
| --- | --- | --- |
| 0.30 | 137 / 99 / 22 / 91 | 17.0% |
| 0.40 | 5 / 7 / 0 / 5 | 44.6% |
| 0.50 | 0 / 0 / 0 / 0 | 74.7% |
| 0.60 | 0 / 0 / 0 / 0 | 93.2% |

The numbers of impostor pairs per category were: African 2,950, Asian 2,100, Caucasian 2,822 and Indian 2,843. The full rates are in `results/threshold_sweep.csv`.

At 0.30, 4.6% of African and 4.7% of Asian impostor pairs were wrongly accepted, against 0.8% of Caucasian pairs. At 0.40 the picture becomes more complicated. Genuine African, Asian and Indian pairs were rejected less often than Caucasian pairs (42–45% against 49%), yet all 17 false matches involved those same three categories. Greater recognisability, in other words, coexisted with greater exposure to mistaken recognition. From 0.50 upwards there are no false matches, but only because the model rejects most genuine pairs.

## What this audit can't determine/establish

This is one-to-one verification, in which two given photographs are compared. Operational live facial recognition performs one-to-many identification, searching each face against a police watchlist, where errors accumulate and behave differently. So these results don't describe a police deployment.

The differences between categories are descriptive, and I've not tested whether they are statistically significant, and at 0.40 they rest on 17 false matches in total.

The results describe one model at four thresholds on one benchmark. They do not describe FRT in general. I could not verify that no RFW identity appears in WebFace600K, the model's training data, which could make some pairs easier for the model than truly unseen faces.

## Running the pipeline

The pipeline needs Python 3.11, RFW (available on request from its authors), Sarridis et al.'s age annotations (`rfw_gender_age_labels.csv`) and InsightFace's `buffalo_l` model.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The versions in `requirements.txt` are the ones used for my original run. I have confirmed that they install together on Python 3.11. InsightFace, NumPy, OpenCV and ONNX Runtime are used in the embedding step. InsightFace also installs other dependencies, including scikit-learn and SciPy, which are not pinned separately.

The script does not download the model. It expects the recognition model file `w600k_r50.onnx` at `~/.insightface/models/buffalo_l/`, and stops if the file is not there. To download the `buffalo_l` pack (about 280 MB) to that location, run once:

```bash
python -c "from insightface.app import FaceAnalysis; FaceAnalysis(name='buffalo_l', providers=['CPUExecutionProvider'])"
```

The script expects RFW's test set in its usual layout:

```
RFW/test/data/African/<identity>/<identity>_0001.jpg   (one folder per identity)
RFW/test/txts/African/African_pairs.txt            (and the same for Asian, Caucasian and Indian)
```

and  then runs in three steps:

```bash
python rfw_arcface.py prepare  --data-root RFW/test/data --pairs-root RFW/test/txts --age-csv rfw_gender_age_labels.csv --output run
python rfw_arcface.py evaluate --data run --threshold 0.40
python rfw_arcface.py sweep    --data run
```

- **`prepare`** applies the age filter and reports how many images were retained, how many were missing from the dataset, and how many official pairs remain in each category. It then (if all goes well) extracts an embedding for every retained image. This is slow, so the embeddings are saved and reused on a later run, but only if they cover exactly the same images and were made with the same model file, which is checked by its SHA-256 checksum. If the model is stored elsewhere, `--model` gives its location.
- **`evaluate`** scores every official pair whose photographs were both retained. It reports how many pairs were excluded, and stops if that number differs from what `prepare` counted. It then reports error rates at one threshold.
- **`sweep`** compares the four thresholds and writes the two review lists.

The tests use small invented inputs and need only NumPy:

```bash
python -m unittest discover tests
```

One test class replaces the model with fixed vectors and runs all three steps on a miniature dataset. Another checks that embeddings made with a different model are not reused.

## Repository has:

  - rfw_arcface.py: the pipeline
  - tests/test_pipeline.py: the tests
  - requirements.txt and .python-version: the environment used
  - results/threshold_sweep.csv: aggregate error rates from my run
## Data and privacy

The repository contains no RFW images or pair files, no age annotations, no face embeddings, no per-pair scores and no model weights.

The identifiers RFW uses for people (of the form `m.` followed by a short code) are not anonymous codes. They come from Freebase via MS-Celeb-1M and can be traced to named individuals. So any file listing image paths or identities is identity-linked even without photographs, and none is published.

RFW and InsightFace's pretrained models are licensed for non-commercial research use only. The code in this repository is released under the MIT License, which covers the code alone.

