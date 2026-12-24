# Modeling Dyslexic Reading Errors with a Neural Network

This project examines the effects of different disruptions on orthographic processing during reading by simulating different common reading disruptions (swapping letters, deleting letters, or simulating letters) that commonly affect people with dyslexia. These errors tend to occur together, which makes their separate effects hard to measure, so this project simulates each error type as adjustable noise on the input to a small neural network and compares the results.

**Main finding:** dropped letters were far more disruptive than swapped or visually confused letters, both to the network's accuracy and to its internal representation of the word.

By Alexandra Wingo. Final project for COGS 45 at Dartmouth, June 2026. [Read the paper (PDF)](paper/wingo_cogs45_final.pdf).

## Results

Each noise type was varied from 0.0 to 0.8 while the other two stayed at their defaults, with 50 noisy versions of the word "house" at each level.

| Noise type | Accuracy at 0.0 | Accuracy at 0.8 | Lowest accuracy | Latent drift, 0.0 to 0.8 |
|---|---|---|---|---|
| Omission (dropped letters) | 1.00 | 0.26 | 0.26 | 0.05 to 0.35 |
| Transposition (swapped letters) | 1.00 | 1.00 | 0.98 | 0.07 to 0.13 |
| Visual confusion (such as b/d) | 1.00 | 0.98 | 0.98 | 0.06 to 0.13 |

*Latent drift* is the mean absolute difference between the hidden-layer activations for the clean word and for its noisy version.

![Accuracy and latent drift for each noise type](figures/parameter_sweep_house.png)

With all three noise types at their default levels, the network still recognized "house" in 90% of 20 trials:

![Dual-pathway analysis of the word "house"](figures/dual_pathway_house.png)

## How it works

- **Encoding:** each word becomes a normalized 676-value (26 × 26) vector of letter-pair counts, with single-letter counts added to the first 26 values.
- **Network:** 676 inputs, 64 tanh hidden units and 58 softmax outputs, one per vocabulary word. Backpropagation is written directly in NumPy, with no deep learning framework.
- **Training:** 400 epochs of stochastic gradient descent on clean words plus two lightly corrupted versions of each.
- **Noise:** three independent functions, applied in this order:
  - **Transposition** swaps neighboring letters. Swaps at the start or end of a word are 10 times less likely, based on Schoonbaert and Grainger (2004).
  - **Omission** deletes letters.
  - **Confusion** replaces letters with visually similar ones, such as b/d, p/q, m/n and u/v.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook dyslexia_orthographic_noise_nn.ipynb
```

Run the cells in order. Training is seeded, so running every cell from the top reproduces the figures above. Cell 9 has sliders for trying other words and noise levels; using them before the sweep in cell 10 changes the sweep's random draws.

## Limitations

- The vocabulary is 58 words, and the reported analyses use one word, "house".
- Only one letter in "house" (u) can be visually confused, so the confusion result may not hold for other words.
- Letter-pair encoding captures order only partially, and every word is given the same noise settings regardless of length or familiarity.

## Use of AI

The model code was written with Claude (Anthropic), as disclosed in the paper.
