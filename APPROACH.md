# Project Approach — Ideas, Iterations, and What We Learned

This document describes the thinking behind the project — not just what the code does, but why we made each major decision and what surprised us along the way.

---

## Where we started: the physical problem

A 100-element Uniform Linear Array at half-wavelength spacing gives about 1.1° of angular resolution. That sounds tight, but two ships 800 metres apart at 5 km distance are separated by less than a degree — well inside a single beam. The real nuisance isn't the main lobe failing to resolve them; it's the sidelobes. With DAS beamforming, the first sidelobe sits at −13 dB relative to the main lobe. A vessel that is 30 dB louder than the quiet one still leaks −13 + 30 = +17 dB of interference into the focus window. The quiet vessel, which you are trying to detect, might be only 10–15 dB above the noise floor. The sidelobe masking it is stronger than the target itself.

This is why classical model-based algorithms run into trouble. MUSIC, AIC, and MDL all assume the interference is white noise. Coloured interference that looks spectrally similar to a real source causes them to miscount. We wanted to know whether a neural network, trained on the actual statistical structure of these scenes, could do better.

## The simulation

We simulate each scene in the far-field, plane-wave regime: one or two uncorrelated narrowband point sources at independently drawn angles, each generating a sinusoidal signal at a drawn frequency, mixed into Gaussian noise at the receiver. Source strengths are drawn so that the Signal-to-Noise Ratio at the element level is in the range −5 to +15 dB, and the Signal-to-Interference Ratio between the loud and the quiet vessel is in the range 15 to 35 dB. The label is binary: 1 if there are two vessels, 0 if there is one.

We do not compute anything from the raw time-domain waveforms at the elements. Everything the network sees goes through DAS beamforming first — it is forced to work with the same blurred, sidelobe-contaminated representation that a real sonar operator would have.

## Why two input representations?

We chose to feed the network two complementary views of each scene.

The first is a **1D Welch power spectral density estimate at the focus angle** — 180 frequency bins after smoothing. This tells the network: "assuming one source is here, what does the spectrum look like?" If there is a quiet second source nearby, it leaves a spectral imprint on this estimate that is different from pure noise.

The second is a **2D angle-by-frequency matrix**, 181 angles × 180 frequencies, constructed by running the Welch estimator at every 1° step from −90° to +90°. This gives a spatial picture — the energy map of the entire volume in front of the array. The sidelobe pattern of the loud vessel appears here as a structured ridge, and a quiet second vessel, if present, adds a faint additional peak at a slightly different angle.

Neither view alone is sufficient. The 1D view has high frequency resolution but no spatial context. The 2D view has spatial context but its per-angle spectra are noisier. A network that processes both and fuses them should outperform one that uses either alone.

Computing the 2D matrix naively — running Welch 181 separate times — is extremely slow. We rewrote it to compute a single STFT of the beamformed output for each angle and read off the power at each frequency bin. This was roughly 10× faster and produced numerically identical results.

## Dataset v1 and v2: what went wrong

Our first dataset used SNR +5 to +20 dB and drew scene parameters uniformly. The model trained fine on it, but we noticed something uncomfortable: on scenes where the two vessels were more than 5° apart, separation was easy regardless of SIR. The model was mostly learning to detect the easy cases and being dragged across the decision boundary by signal strength rather than geometry.

The second dataset ("hard") increased the proportion of scenes where the angular separation was 1.5° or less. The results improved on tight separations, but a new problem surfaced during a normalisation audit.

We had been normalising the PSD arrays with per-sample Z-score normalisation — subtracting the sample's own mean and dividing by its own standard deviation. This is a common default, but it destroys exactly the information we need. A scene with a loud sidelobe and a scene with no interference can have identical Z-score-normalised spectra if the shapes match. The absolute amplitude difference — which is the signal that distinguishes the two — was being zeroed out before it ever reached the network.

The fix was to switch to a global range normalisation: map every value from [−100 dB, −10 dB] to [0, 1]. These bounds were derived from the observed dataset distribution and held fixed across all samples and all evaluation runs. After this change, training was stable and the validation curves became meaningful for the first time.

## Dataset v3: getting the physics right

The v3 dataset was built with three deliberate changes:

1. SNR range extended downward to −5 dB (harder). SIR range set to 15–35 dB so that the full range of masking regimes is represented.
2. 80% of positive scenes have angular separation ≤ 1.5° (the hardest geometry).
3. 58% of positive scenes fall in the T1 regime (SIR ≥ 23 dB, meaning the sidelobe is 10 dB above the quiet vessel). This ensures the network is genuinely trained on the condition it needs to handle, not just evaluated on it.

We also fixed the normalisation (above) in this dataset. The combination of broader difficulty coverage and correct normalisation is why v3 generalises correctly while v1 and v2 did not.

## The network architecture

DualBranchNet has two branches that process the two representations in parallel.

The **1D branch** is a three-layer CNN: 32, 64, and 128 channels with kernel sizes 7, 5, and 3 respectively, each followed by batch normalisation, ReLU, and max pooling. Global average pooling then produces a 128-dimensional descriptor, which is projected up to 1024 dimensions through a linear layer.

The **2D branch** is a VGG-style stack: four convolutional blocks (32→64→128→256 channels, 3×3 kernels) with batch normalisation and 2×2 max pooling after each block, followed by global average pooling to produce a 256-dimensional descriptor.

The two descriptors are concatenated (1280 dimensions total) and passed through two fully connected layers (256 and 64 units, ReLU, 0.3 dropout) to a single sigmoid output. The whole network has about 1.55 million parameters.

Batch normalisation throughout the 2D branch was not in the original design; we added it after observing that the 2D branch's gradients were an order of magnitude larger than the 1D branch's, which caused the 1D branch to contribute almost nothing to the gradient signal in the first few epochs. With batch normalisation, both branches converge at comparable rates from the start.

## Training

We trained with AdamW (learning rate 1×10⁻³, weight decay 1×10⁻⁴) and BCEWithLogitsLoss. A ReduceLROnPlateau scheduler halved the learning rate when validation loss plateaued for three consecutive epochs. Gradients were clipped to norm 1.0 to prevent occasional spikes.

Stratified 80/20 splitting ensured the validation set has the same class balance and hard-case proportion as the training set. The best checkpoint (by validation accuracy) was saved across all epochs; this turned out to be epoch 5, with validation accuracy 95.0%.

Training ran on CPU. 30 epochs over 800 training samples took approximately 20 minutes.

## Results and what they mean

The headline validation numbers are strong: 95% accuracy, 96.8% precision, 92.9% recall, ROC AUC 0.988. But the more informative results come from the breakdown.

The accuracy heatmap shows that nearly all failures are concentrated in the low-SNR, high-SIR corner — scenes where the element-level noise is high AND the interference is very strong. This is precisely the physically hardest regime; the model is failing where we would expect any algorithm to fail.

The T1 recall (SIR ≥ 23 dB) is 88.5%. This is lower than the overall 92.9% recall, which is correct — T1 is a harder subset. The recall-by-SIR bar chart shows a clear monotonic decrease as SIR increases, which is the right behaviour: harder masking, harder detection.

The cross-dataset test is the most reassuring result. Running the v3 checkpoint on the v1 dataset (easier, broader angular separations) gives 87.1% accuracy — lower than v3, which makes sense because v1 has a very different class balance and geometry distribution. Running it on v2 gives 96.9%, essentially matching v3 performance. The model is not overfit to v3-specific noise.

## What would come next

The next step we did not have time for is T2: distinguishing "one vessel" from "two vessels" when the intensity difference is only 3–5 dB (SIR ≈ 20 dB at the elements, 7 dB at the beamformer output). At this range the sidelobe-suppression argument no longer applies — we would need genuine spectral separation or angular resolution improvement.

A physically well-motivated extension would be to replace the fixed DAS beamformer with a learned spatial filter (e.g., a MVDR-style layer) whose weights are jointly trained with the CNN classifier. This could capture the angular structure that DAS discards.

Finally, testing on real recorded sonar data (even lightly labelled) is the only way to know whether the synthetic simulation is physically faithful enough to transfer. The dataset simulator is designed to be modular enough that swapping in a real impulse-response model would not require changing the network code.
