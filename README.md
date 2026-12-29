# Radio frequency fingerprinting of LoRa devices

Small hardware differences leave a trace in every radio signal. This project uses that trace to
identify which of six LoRa transmitters sent a signal, from its raw IQ samples.

The goal is a self-supervised model based on the Joint Embedding Predictive Architecture (JEPA), which
could learn from unlabelled signals. **So far the repository contains the supervised baselines** that
such a model has to beat.

## Method

1. Cut each recording into segments of 2048 samples, with 50% overlap.
2. Turn every segment into a log-magnitude spectrogram (STFT, window 256, hop 128, 512 frequency
   bins) and normalize it.
3. Train a classifier on the six transmitters, with a random 80/20 split.

## Results so far

Accuracy after the last recorded epoch. Guessing would give about 17% with equal class sizes.

| Model | Epochs | Training | Test |
|---|---|---|---|
| Small CNN, 3 convolutional layers | 29 | 68.4% | 61.0% |
| ResNet-18, pretrained on ImageNet | 50 | 98.1% | 62.9% |

ResNet-18 nearly memorizes the training data but is hardly better on the test data, so a larger
supervised network alone does not solve the problem.

**Limitation:** neighbouring segments overlap and are split at random, so parts of a test segment can
also appear in the training data. The test accuracy may therefore be too high. Splitting by recording
or by time would be a stricter test.

## Next steps

- split the data by time or recording
- pretrain a JEPA encoder on unlabelled spectrograms
- compare it with the baselines when few labels are available

## Run

Everything is in [`main.ipynb`](main.ipynb).

```bash
pip install torch torchvision scipy numpy matplotlib tqdm jupyter
jupyter notebook main.ipynb
```

The recordings are not included. The notebook expects `IQDataLoRaTx1.mat` to `IQDataLoRaTx6.mat`, one
file per transmitter, in a folder named `data`.
