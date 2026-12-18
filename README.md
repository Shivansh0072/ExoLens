# 🔭 Exolens

**Can a planet detector trained on Kepler still work on TESS, and can it show why it made each call?**

Exolens classifies dips in star brightness as real planet candidates or false
positives (such as eclipsing binaries), and explains its decision by highlighting
the parts of the light curve that mattered most.

[![Demo](https://img.shields.io/badge/demo-Hugging%20Face-yellow)](#)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

## Highlights

- Dual-view 1D CNN (global + local transit views)
- Cross-mission study: train on Kepler, test on TESS
- Explainability with Grad-CAM / saliency overlays
- Imbalance-aware training (weighted/focal loss)
- Interactive demo: enter a star ID, get a prediction and explanation

## Results

| Model           | Train       | Test   | PR-AUC | Recall @ 90% precision |
| --------------- | ----------- | ------ | ------ | ---------------------- |
| CNN baseline    | Kepler      | Kepler | TBD    | TBD                    |
| CNN baseline    | Kepler      | TESS   | TBD    | TBD                    |
| CNN + fine-tune | Kepler→TESS | TESS   | TBD    | TBD                    |

## Quickstart

    git clone https://github.com/<your-username>/exolens.git
    cd exolens
    pip install -r requirements.txt
    python app/app.py

## Data

- NASA Exoplanet Archive (KOI and TOI tables)
- MAST light curves via `lightkurve`

## Roadmap

- [x] Project setup
- [ ] Data pipeline
- [ ] CNN baseline
- [ ] Kepler→TESS transfer
- [ ] Explainability
- [ ] Deployed demo

## License

MIT
