# Pet breed recognition and segmentation (CSE480 Machine Vision)

Ain Shams University, Faculty of Engineering, Fall 2026. Dataset: Oxford-IIIT Pet (37 breeds).

- **Milestone 1:** preprocessing, colour, LBP (Local Binary Pattern), GLCM (Grey-Level Co-occurrence Matrix)
  and HOG (Histogram of Oriented Gradients) features, a frozen pretrained network, a bag of visual words,
  mRMR (minimum Redundancy Maximum Relevance) feature selection and K-Nearest Neighbours.
- **Milestone 2:** ResNet-50, Swin-Tiny and ConvNeXt-Tiny breed classifiers with a random search,
  U-Net semantic segmentation and Mask R-CNN instance segmentation.

**[Open the interactive page](https://pasily2004-png.github.io/cse480-pet-vision/):** the code as a flowchart, with one photo's input and output at each file.
Reports: [Milestone 1](report/CSE480_Milestone1_2100914.pdf), [Milestone 2](report/CSE480_Milestone2_2100914.pdf).

## Update the page with another photo
1. Replace `my_pet.jpg` in this repository.
2. Run [notebooks/photo_journey.ipynb](https://colab.research.google.com/github/pasily2004-png/cse480-pet-vision/blob/main/notebooks/photo_journey.ipynb) on Colab.

## Results (seed 42; 2944 train, 736 validation, 3669 test images)

| Model | Validation | Test |
|---|---|---|
| K-Nearest Neighbours on pretrained features (K=5, cosine), accuracy | 91.6% | 90.0% |
| ResNet-50, accuracy | 96.6% | 91.8% |
| Swin-Tiny, accuracy | 96.1% | 92.9% |
| ConvNeXt-Tiny, accuracy | 96.7% | 93.7% |
| ConvNeXt-Tiny after 30-trial search, accuracy | 97.4% | 92.8% |
| U-Net, mean Intersection over Union | | 81.0% |
| Mask R-CNN, mask Average Precision (0.5 to 0.95) | | 75.4% |

The model picked by the search scored higher on validation but lower on test than the best comparison trial.

## Run
    pip install -r requirements.txt
    pytest -q tests
    python scripts/run_m1.py          # Milestone 1
    python scripts/run_m2.py          # Milestone 2 (needs a graphics processor)
    python scripts/make_report.py     # builds the reports
    python scripts/trace_image.py my_pet.jpg   # follow one photo through every file

On Google Colab use `notebooks/colab_run.ipynb`. Setting `PET_SMOKE=1` runs the pipeline on a tiny
synthetic set to check that the code works; its numbers mean nothing.

## Layout
    src/petvision/            data, preprocessing, K-Nearest Neighbours, metrics, selection, plots, Milestone 1 driver
    src/petvision/features/   colour, LBP, GLCM, HOG, pretrained features, visual words
    src/petvision/deep/       classifiers, U-Net, Mask R-CNN
    scripts/  tests/  notebooks/  report/
    results/                  result tables from the full run
    docs/flowchart.html       zoomable map of the code (download and open in a browser)

The dataset, saved features and trained models are not stored here because of their size.
