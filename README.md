# Open-Vocabulary Hazard Detection

Most object detectors only find the classes they were trained on. This project tests whether a detector that takes text prompts can find rare road objects that a standard detector misses, and whether a vision-language model can remove its false alarms.

It compares **YOLOv8** with **Grounding DINO** on 150 difficult driving images from BDD100K, then uses **Qwen2-VL** to check each detection. No model was trained.

**Main result:** Grounding DINO raised recall on rare classes from **0.17 to 0.59**.

## Results

| Detector | Precision | Recall | F1 | Rare precision | Rare recall | Rare F1 |
|---|---|---|---|---|---|---|
| YOLOv8 | **0.749** | 0.340 | 0.468 | **0.730** | 0.172 | 0.278 |
| Grounding DINO | 0.556 | **0.517** | **0.536** | 0.269 | **0.592** | 0.370 |
| Grounding DINO + Qwen2-VL | 0.685 | 0.386 | 0.494 | 0.598 | 0.369 | **0.457** |

Scores use an IoU threshold of 0.5. The rare classes are rider, motorcycle, bicycle and train.

![Recall for each class](results/figures/recall_by_class.png)

- YOLOv8 found no riders because its COCO training classes do not include one. Grounding DINO reached 0.62 recall on riders.
- The Qwen2-VL check helped on rare classes but lowered overall F1. It rejected many small objects, and traffic light recall fell from 0.53 to 0.17.
- Prompts for clear objects, such as "traffic cone", survived the check far more often than descriptions such as "open car door".

## How it works

1. Choose 75 images with a rare class and 75 night, rainy, snowy or foggy images.
2. Run YOLOv8 and Grounding DINO on the same images.
3. Match Grounding DINO's text output back to the prompt terms.
4. Crop each detection and ask Qwen2-VL whether the object is there.
5. Score every setup against the BDD100K labels.

## Files

| Path | Contents |
|---|---|
| `notebooks/hazard_detection.ipynb` | Full pipeline for Google Colab |
| `src/hazard_eval.py` | Image selection, label matching and scoring |
| `tests/` | Tests for the code in `src` |
| `results/` | Reported scores and charts |

## Run it

1. Open the notebook in [Google Colab](https://colab.research.google.com/github/royhrik66/open-vocab-hazard-detection/blob/main/notebooks/hazard_detection.ipynb) and choose a T4 GPU.
2. Download the BDD100K Detection 2020 labels from the [official site](https://bdd-data.berkeley.edu) and upload `det_val.json` when asked.
3. Run the cells in order.

Run the tests with `pip install pytest`, then `pytest`.

**Note on reproducing the results:** the scores above come from the project report. The notebook has been reorganised since then and has not yet been rerun from start to finish, so a new run may select different images and give slightly different scores.

## Limitations

The test set is small: 45 riders, 39 motorcycles, 72 bicycles and one train. Most of the difficult-condition images are night scenes, so the results say little about rain, snow or fog.

## Team

Course project for CSE463 (Computer Vision), BRAC University: Hrik Roy, M. A. Zubaer and Khalid Mahbub Saifullah.
