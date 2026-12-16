# Classical Image Processing for Noisy TV-Video Frames (CEN 444 DIP Lab, Fall 2026)

Bahria University Islamabad (H-11) | BSCS 7-A | Instructor: Mr. Ihtisham Ullah
Author: Syedah Wardah Batool (01-134232-239)

Hand-written NumPy image-processing functions (convolution, Gaussian and median filters, variance-of-Laplacian sharpness,
histogram equalization, YCrCb skin segmentation, morphology), checked against OpenCV and applied to 8,000 frames
(1,000 clips) of the MELD dataset (TV series Friends). Measurements are stored in a four-site simulated distributed MySQL database.

## Pipeline
1. Key-frame selection (sharpest of 8 frames against the middle frame)
2. Enhancement: my histogram equalization against CLAHE and gamma (contrast, entropy, noise proxy, face-found rate)
3. Denoising: my Gaussian and median filters against OpenCV (PSNR, SSIM, detail ratio, run time)
4. Face-region extraction: MTCNN / Haar reference boxes; skin-colour segmentation with morphology (precision, recall, IoU)
5. Feature extraction and classification: HOG and LBP with logistic regression
6. Evaluation and database storage

## Repository
- `notebook/DIP_LAB-PROJECT.ipynb`  full pipeline with outputs
- `src/dip_lib.py`  all hand-written functions (run the notebook or `python -c "import dip_lib"` from `src/`)
- `results/`  result tables (CSV)   |   `figures/`  stage-by-stage images and graphs
- `database/`  docker-compose.yml, schema SQL, exported tables, session transcripts
- `report/`  final report (PDF)

## Data (not included)
MELD is not redistributed. Download it from https://github.com/declare-lab/MELD, extract 8 evenly spaced frames per clip at
224x224 as `frames8/{split}_dia{D}_utt{U}_{i}.jpg` (optional face crops as `faces/{split}_dia{D}_utt{U}.jpg`), and set the paths
at the top of the notebook. The sample is 1,000 clips (600 train, 100 dev, 300 test) drawn with a fixed random seed.

## Run
1. `pip install -r requirements.txt` (or use Google Colab; a GPU is needed only for the MTCNN step)
2. Open `notebook/DIP_LAB-PROJECT.ipynb`, set the paths, run all cells.
3. Database (Docker Desktop): `cd database`, then `docker compose up -d`; create tables with the SQL files and load the CSVs in `database/data/`.

## Main results (300 test clips)
- CLAHE: face found on the darkest quarter of frames 85.5% -> 91.2%; my global equalization: 81.0% (noise +84%)
- Denoising: Gaussian best for Gaussian noise; median best for salt-and-pepper (17.4 dB -> 32.7 dB)
- Skin-colour segmentation against detector boxes: mean IoU 0.099 (baseline 0.039)
- HOG/LBP classification: weighted F1 0.29 to 0.35, not better than always predicting neutral (0.337)

## Limitations
Reference boxes come from a detector (not human labels); noise is synthetic; the classifier is trained on 600 clips; the
database is simulated on one machine (four containers), not a real cluster.
