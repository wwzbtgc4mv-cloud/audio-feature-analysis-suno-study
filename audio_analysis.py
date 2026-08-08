"""
================================================================================
AUDIO FEATURE ANALYSIS: INPUT VS. OUTPUT RECORDINGS
================================================================================

SCOPE AND REPRODUCIBILITY NOTE
--------------------------------------------------------------------------
This script is provided as a general-purpose, reusable analysis pipeline
and is not limited to this study's specific dataset. It can be pointed at
any folder of "Input"/"Output" WAV file pairs -- including a reader's own
recordings -- without any changes to the code itself, allowing the
methodology of this study to be independently reproduced or applied to new
material.

Running this script also automatically generates its own summary report
(a Word document, see Section 10) containing several exploratory
visualisations (grouped bar charts, a scatter/homogenisation plot, a radar
chart) in addition to the results table and the waveform/spectrogram
overview grid. These additional charts were used for internal exploration
during the analysis process; they are more numerous and more colourful
than, and not identical in style to, Figures 1-3 shown in the main text of
this paper. The figures actually used in the paper were restyled
separately for print (colour scheme, framing, typography) to match the
paper's visual design and are not reproduced by this script as-is.
The numerical results (duration, tempo, key, spectral centroid, dynamic
range, and the coefficient-of-variation statistics reported in Section
4.3.3) are identical to those reported in the paper and are fully
reproducible by simply running this script against the accompanying audio
files.
--------------------------------------------------------------------------

This script is designed as a general-purpose, reusable analysis pipeline and
is not tied to any specific dataset. It works with an arbitrary number of
WAV file pairs to examine whether -- and to what extent -- the sonic
characteristics of an "Output" group converge (homogenize) more strongly
among themselves than the characteristics of the corresponding "Input"
group. It can therefore be applied to other recordings/tracks without any
changes to the code itself.

USAGE / FOLDER STRUCTURE:
    1. Place all WAV files to be analyzed in one folder (default: "Audios",
       adjustable via the AUDIO_DIR constant below).
    2. Every filename must contain either "input" or "output"
       (case-insensitive), e.g.:
           Input_Track1.wav, Output_Track1.wav,
           Input_Track2.wav, Output_Track2.wav, ...
    3. Each filename must also contain a running number so that matching
       Input-Output pairs can be linked to each other (e.g. the "1" in
       "Input_Track1.wav").
    4. Run the script (python audio_analysis.py). The number of pairs is
       arbitrary; there is no requirement for a fixed number of pairs or
       specific track titles.

Features computed per file:
    - Duration (seconds)
    - Tempo / BPM (beats per minute)
    - Key (e.g. "C major" or "a minor")
    - Spectral centroid (kHz) -- a proxy for perceived brightness/timbre
    - Dynamic range (dB) -- difference between the loudest and quietest
      passages

Additional analysis:
    - Coefficient of variation (CV) of the spectral centroid across the
      Input and the Output group, to quantify homogenization tendencies
    - Comparative spectrogram for the most informative example pair
      (largest difference in spectral centroid)
    - A set of colourful, presentation-ready charts (grouped bar charts,
      scatter/homogenization plot, radar chart) and an automatically
      generated Word report (.docx) summarizing all findings

The script is deterministic: running it repeatedly on the same input files
always produces exactly the same numeric results, since every computation
step (frame/hop sizes, search ranges, rounding) is fixed and does not depend
on any random process.

--------------------------------------------------------------------------
REQUIREMENTS
--------------------------------------------------------------------------
This script depends on the following Python packages. Install them with:

    pip install librosa==0.11.0 numpy==2.4.4 pandas==3.0.2 \
                matplotlib==3.10.8 soundfile==0.14.0 python-docx==1.2.0

Or, if a requirements.txt is kept alongside this script:

    pip install -r requirements.txt

Package roles:
    - librosa      : audio loading/resampling and spectral centroid
    - numpy        : all numerical computations (FFT, autocorrelation, etc.)
    - pandas       : tabular result handling and CSV export
    - matplotlib   : all chart/spectrogram rendering
    - soundfile    : WAV backend used internally by librosa
    - python-docx  : automatic generation of the Word (.docx) report
--------------------------------------------------------------------------

Author: Marcel Buba
================================================================================
"""

# ------------------------------------------------------------------------
# 0. IMPORTS AND GLOBAL SETTINGS
# ------------------------------------------------------------------------
# librosa is used for loading/resampling audio files and for the spectral
# centroid. Tempo and key estimation are implemented as standalone, pure
# NumPy routines so that every computation step is transparent and exactly
# reproducible. matplotlib handles all visualisations, and glob/os are used
# for automated file discovery.

import os
import glob
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd

# Consistent colour scheme used throughout the script: Input recordings are
# shown in blue, Output recordings in crimson red. This mirrors the colour
# coding used in the reference report and is applied to every chart,
# including the two-tone colourful spectrogram comparison.
COLOR_INPUT = "#4C89C0"
COLOR_OUTPUT = "#C82525"
COLOR_INPUT_DARK = "#1F5C8B"
COLOR_OUTPUT_DARK = "#8B1A1A"
COLOR_BACKGROUND = "#F5F6F7"

# Colourful colormaps used for the spectrogram comparison: a cool, blue-
# toned colormap for the Input recording and a warm, red/orange-toned
# colormap for the Output recording, so the two panels are immediately
# distinguishable at a glance -- one colour family per group.
CMAP_INPUT = "viridis"
CMAP_OUTPUT = "inferno"

mpl.rcParams["font.family"] = "DejaVu Sans"
mpl.rcParams["axes.edgecolor"] = "#444444"
mpl.rcParams["axes.linewidth"] = 1.0

# Directory containing the WAV files to be analysed. Adjust this path if
# the script is run with a different folder structure.
AUDIO_DIR = "Audios"

# Sample rate to which every file is resampled on load. 44.1 kHz matches
# CD-quality audio and ensures all frame/hop sizes below are defined
# consistently and reproducibly in samples.
SAMPLE_RATE = 44100


# ------------------------------------------------------------------------
# 1. LOADING FILES
# ------------------------------------------------------------------------
# All WAV files in the target folder are read in and assigned to the
# "Input" or "Output" group based on their filename. The number embedded in
# the filename (1, 2, 3, ...) is extracted so matching Input-Output pairs
# can later be linked to each other.

def classify_file(file_path: str):
    """
    Assigns a file to the 'Input' or 'Output' group based on its filename
    and extracts the running pair number. Returns a tuple (group, number).
    """
    name = os.path.basename(file_path).lower()
    group = "Input" if "input" in name else "Output"
    digits = [c for c in name if c.isdigit()]
    number = int(digits[0]) if digits else -1
    return group, number


all_paths = glob.glob(os.path.join(AUDIO_DIR, "*.wav"))

if not all_paths:
    raise FileNotFoundError(
        f"No WAV files found in folder '{AUDIO_DIR}'. Please place your "
        f"own recordings there; every filename must contain 'input' or "
        f"'output' plus a pair number (e.g. Input_1.wav / Output_1.wav)."
    )

file_list = sorted(
    all_paths,
    key=lambda p: (classify_file(p)[0], classify_file(p)[1])
)

print(f"{len(file_list)} WAV files found in folder '{AUDIO_DIR}':\n")
for p in file_list:
    print(f"  - {os.path.basename(p)}")

n_input = sum(1 for p in file_list if classify_file(p)[0] == "Input")
n_output = sum(1 for p in file_list if classify_file(p)[0] == "Output")
if n_input != n_output:
    print(f"\nNote: {n_input} Input and {n_output} Output files were found. "
          f"For the paired analysis (sections 7-8) these counts should "
          f"match.")


# ------------------------------------------------------------------------
# 2. KEY DETECTION
# ------------------------------------------------------------------------
# Key detection is based on a chromatic pitch-class profile (chroma vector)
# computed directly from the FFT. The signal is split into overlapping
# windows of length n_fft = 32768 samples (at 44.1 kHz this corresponds to
# roughly 0.74 s per window, giving the fine frequency resolution needed
# for a stable estimate of low-frequency fundamentals). For every window,
# the energy of each FFT bin is assigned to one of the twelve pitch classes
# (C, C#, D, ... B) by converting frequency to a MIDI pitch and taking it
# modulo 12. The energy is summed per pitch class and averaged across all
# windows, producing a single 12-dimensional chroma vector for the whole
# track. This vector is then compared to the empirically derived
# Krumhansl-Kessler (1982) reference profiles for major and minor scales
# via Pearson correlation across all 24 possible keys. The key with the
# highest correlation to the measured chroma profile is returned as the
# most likely key.

KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                      2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                      2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F",
               "F#", "G", "G#", "A", "A#", "B"]

CHROMA_N_FFT = 32768
CHROMA_HOP = CHROMA_N_FFT // 2


def compute_chroma_vector(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Computes a 12-dimensional chroma vector averaged over the whole track,
    based on individual FFT windows (n_fft = 32768, Hann window,
    hop = n_fft / 2). Every FFT bin is mapped to one of the twelve pitch
    classes via the MIDI pitch formula; the squared spectral magnitudes
    (energy) are summed per pitch class and averaged across all windows.
    """
    n_frames = max(1, 1 + max(0, (len(y) - CHROMA_N_FFT)) // CHROMA_HOP)
    freqs = np.fft.rfftfreq(CHROMA_N_FFT, 1 / sr)

    # Convert every FFT frequency into a MIDI pitch and from there into
    # one of the twelve pitch classes (0 = C, 1 = C#, ..., 11 = B).
    with np.errstate(divide="ignore", invalid="ignore"):
        midi = 69 + 12 * np.log2(np.where(freqs > 0, freqs, 1) / 440.0)
    pitch_class = np.mod(np.round(midi), 12).astype(int)
    freq_mask = freqs > 20  # exclude frequencies below 20 Hz

    window = np.hanning(CHROMA_N_FFT)
    chroma_sum = np.zeros(12)
    used_frames = 0

    for i in range(n_frames):
        segment = y[i * CHROMA_HOP: i * CHROMA_HOP + CHROMA_N_FFT]
        if len(segment) < CHROMA_N_FFT // 2:
            continue
        if len(segment) < CHROMA_N_FFT:
            segment = np.pad(segment, (0, CHROMA_N_FFT - len(segment)))
        spectral_energy = np.abs(np.fft.rfft(segment * window)) ** 2
        for pc in range(12):
            mask = (pitch_class == pc) & freq_mask
            chroma_sum[pc] += spectral_energy[mask].sum()
        used_frames += 1

    return chroma_sum / max(used_frames, 1)


def detect_key(y: np.ndarray, sr: int):
    """
    Determines the most likely key of an audio signal by correlating the
    measured chroma vector against all 24 (12 tonics x major/minor) rotated
    Krumhansl-Kessler reference profiles using Pearson correlation. The
    tonic/mode combination with the highest correlation is returned as the
    final key estimate.
    """
    chroma_vector = compute_chroma_vector(y, sr)

    best_correlation = -np.inf
    best_key = None

    for i in range(12):
        major_rotated = np.roll(KK_MAJOR, i)
        minor_rotated = np.roll(KK_MINOR, i)

        corr_major = np.corrcoef(chroma_vector, major_rotated)[0, 1]
        corr_minor = np.corrcoef(chroma_vector, minor_rotated)[0, 1]

        if corr_major > best_correlation:
            best_correlation = corr_major
            best_key = f"{PITCH_NAMES[i]} major"
        if corr_minor > best_correlation:
            best_correlation = corr_minor
            best_key = f"{PITCH_NAMES[i]} minor"

    return best_key, best_correlation


# ------------------------------------------------------------------------
# 3. TEMPO ESTIMATION (BPM)
# ------------------------------------------------------------------------
# Tempo is estimated using energy-based onset detection followed by
# autocorrelation (cf. Dixon, 2001; Bello et al., 2005). The signal is
# split into frames of 2048 samples with a hop size of 512 samples; for
# every frame, the energy (sum of squared amplitudes) is computed. The
# onset curve is derived from the positive part of the derivative
# (difference) of this energy curve -- a rise in energy marks a possible
# onset (e.g. a note attack or beat). An autocorrelation is then computed
# on this onset curve: the lag (time offset) with the highest
# autocorrelation within a plausible tempo range (50-200 BPM) corresponds
# to the most likely beat period. The tempo in BPM is derived from this lag.

ONSET_FRAME = 2048
ONSET_HOP = 512
BPM_MIN = 50
BPM_MAX = 200


def estimate_tempo(y: np.ndarray, sr: int) -> float:
    """
    Estimates the tempo (BPM) of an audio signal via an energy-based onset
    curve followed by autocorrelation analysis.
    """
    n_frames = 1 + (len(y) - ONSET_FRAME) // ONSET_HOP
    energy = np.array([
        np.sum(y[i * ONSET_HOP: i * ONSET_HOP + ONSET_FRAME] ** 2)
        for i in range(n_frames)
    ])

    # Onset curve: only positive energy increases are kept, since an onset
    # is by definition a rise in energy.
    onset_curve = np.diff(energy)
    onset_curve[onset_curve < 0] = 0
    onset_curve = np.concatenate([[0], onset_curve])

    # Autocorrelation of the onset curve to identify periodic patterns
    # (beats).
    autocorrelation = np.correlate(onset_curve, onset_curve, mode="full")
    autocorrelation = autocorrelation[len(autocorrelation) // 2:]

    # Convert the plausible tempo range (50-200 BPM) into a lag range (in
    # frames) within which the autocorrelation maximum is searched for.
    frame_rate = sr / ONSET_HOP
    min_lag = int(frame_rate * 60 / BPM_MAX)
    max_lag = int(frame_rate * 60 / BPM_MIN)

    window_ac = autocorrelation[min_lag:max_lag]
    best_lag = int(np.argmax(window_ac)) + min_lag
    tempo_bpm = 60 * frame_rate / best_lag

    return tempo_bpm


# ------------------------------------------------------------------------
# 4. SPECTRAL CENTROID
# ------------------------------------------------------------------------
# The spectral centroid describes the "center of mass" of a sound's
# frequency spectrum and correlates strongly with the perceived brightness
# or sharpness of a sound. It is computed with librosa for every short
# time frame of the signal (n_fft = 4096, hop size = 1024); the median
# across all frames of a track is used as a robust summary value, since it
# is less sensitive to short, extreme outliers (e.g. individual transients)
# than the arithmetic mean. A high spectral centroid indicates a bright,
# overtone-rich sound, while a low value indicates a dark, bass-heavy sound.

CENTROID_N_FFT = 4096
CENTROID_HOP = 1024


def compute_spectral_centroid_khz(y: np.ndarray, sr: int) -> float:
    """
    Computes the median spectral centroid across the whole track and
    returns it in kilohertz (kHz).
    """
    centroid = librosa.feature.spectral_centroid(
        y=y, sr=sr, n_fft=CENTROID_N_FFT, hop_length=CENTROID_HOP
    )
    centroid_median_hz = np.median(centroid)
    return centroid_median_hz / 1000.0  # convert Hz -> kHz


# ------------------------------------------------------------------------
# 5. DYNAMIC RANGE
# ------------------------------------------------------------------------
# The dynamic range describes the difference between the loudest and
# quietest passages of a track in decibels (dB). The signal is split into
# non-overlapping 50-millisecond windows, and the root-mean-square (RMS)
# amplitude is computed for each window. Frames with an RMS energy of
# exactly 0 (pure digital silence) are excluded from the computation, as
# they do not permit a meaningful dB value (log(0) is undefined) and would
# artificially inflate the measured dynamic range. The dynamic range is
# then derived from the ratio of the loudest to the quietest window,
# converted to decibels: DR = 20 * log10(RMS_max / RMS_min).

RMS_WINDOW_S = 0.05  # 50 milliseconds per analysis window


def compute_dynamic_range_db(y: np.ndarray, sr: int) -> float:
    """
    Computes the dynamic range of an audio signal in dB, based on the
    ratio of the loudest to the quietest RMS window (50 ms).
    """
    frame_length = int(RMS_WINDOW_S * sr)
    n_frames = len(y) // frame_length

    rms_values = []
    for i in range(n_frames):
        segment = y[i * frame_length: (i + 1) * frame_length]
        rms = np.sqrt(np.mean(segment ** 2))
        if rms > 0:  # exclude pure-silence frames
            rms_values.append(rms)

    rms_values = np.array(rms_values)
    dynamic_range_db = 20 * np.log10(rms_values.max() / rms_values.min())
    return dynamic_range_db


# ------------------------------------------------------------------------
# 6. MAIN LOOP: COMPUTE ALL FEATURES FOR ALL FILES
# ------------------------------------------------------------------------
# In this loop, every analysis function defined above is applied to each
# of the WAV files, and the results are collected in a list of
# dictionaries, which is then converted into a clear, tabular pandas
# DataFrame.

results = []

for path in file_list:
    filename = os.path.basename(path)
    group, number = classify_file(path)

    print(f"\nAnalyzing: {filename} ...")

    # Load the audio file with a consistent sample rate, as a mono signal
    # (mono=True averages stereo channels, a common and sufficient
    # simplification for the features computed here).
    y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)

    duration_s = librosa.get_duration(y=y, sr=sr)
    tempo_bpm = estimate_tempo(y, sr)
    key, corr = detect_key(y, sr)
    centroid_khz = compute_spectral_centroid_khz(y, sr)
    dynamic_db = compute_dynamic_range_db(y, sr)

    results.append({
        "Filename": filename,
        "Group": group,
        "Pair No.": number,
        "Duration (s)": round(duration_s, 2),
        "Tempo (BPM)": round(tempo_bpm, 1),
        "Key": key,
        "Key confidence": round(corr, 3),
        "Spectral centroid (kHz)": round(centroid_khz, 3),
        "Dynamic range (dB)": round(dynamic_db, 1),
    })

df = pd.DataFrame(results)
print("\n\n===== RESULTS TABLE =====")
print(df.to_string(index=False))

df.to_csv("audio_analysis_results.csv", index=False, encoding="utf-8-sig")
print("\nResults table saved as 'audio_analysis_results.csv'")


# ------------------------------------------------------------------------
# 7. COEFFICIENT OF VARIATION (CV) OF THE SPECTRAL CENTROID
# ------------------------------------------------------------------------
# The coefficient of variation (CV) is a normalized measure of dispersion
# that expresses the standard deviation relative to the mean
# (CV = standard deviation / mean). It allows a fair comparison of the
# spread between two groups regardless of their absolute level. A lower CV
# in the Output group compared to the Input group indicates sonic
# homogenization, since the spectral centroid values of the Output tracks
# then resemble each other more closely than those of the Input tracks.

def compute_cv(values: pd.Series) -> float:
    """
    Computes the coefficient of variation (CV) in percent for a series of
    measurements. Using the sample standard deviation (ddof=1) is common
    practice for small samples (here n=5).
    """
    mean = values.mean()
    std = values.std(ddof=1)
    return (std / mean) * 100


cv_input = compute_cv(df.loc[df["Group"] == "Input", "Spectral centroid (kHz)"])
cv_output = compute_cv(df.loc[df["Group"] == "Output", "Spectral centroid (kHz)"])

print("\n\n===== COEFFICIENT OF VARIATION (CV) OF THE SPECTRAL CENTROID =====")
print(f"CV Input group:  {cv_input:.2f} %")
print(f"CV Output group: {cv_output:.2f} %")

if cv_output < cv_input:
    difference = cv_input - cv_output
    print(f"\n-> The Output group shows a CV that is {difference:.2f} "
          f"percentage points lower than the Input group.")
    print("   This indicates sonic homogenization among the Output tracks.")
else:
    print("\n-> The Output group does not show a lower CV than the Input "
          "group (no evidence of homogenization based on this feature).")

cv_table = pd.DataFrame({
    "Group": ["Input", "Output"],
    "Mean spectral centroid (kHz)": [
        df.loc[df["Group"] == "Input", "Spectral centroid (kHz)"].mean(),
        df.loc[df["Group"] == "Output", "Spectral centroid (kHz)"].mean(),
    ],
    "Standard deviation (kHz)": [
        df.loc[df["Group"] == "Input", "Spectral centroid (kHz)"].std(ddof=1),
        df.loc[df["Group"] == "Output", "Spectral centroid (kHz)"].std(ddof=1),
    ],
    "CV (%)": [cv_input, cv_output],
})
cv_table.to_csv("cv_spectral_centroid.csv", index=False, encoding="utf-8-sig")
print("\nCV table saved as 'cv_spectral_centroid.csv'")


# ------------------------------------------------------------------------
# 8. COLOURFUL SPECTROGRAM COMPARISON: MOST INFORMATIVE EXAMPLE PAIR
# ------------------------------------------------------------------------
# To visualise the sonic differences between an Input recording and its
# corresponding Output track, a comparative Mel spectrogram is created for
# the pair with the largest difference in spectral centroid (i.e. the pair
# where Input and Output differ most audibly, making the effect most
# clearly visible). The Mel spectrogram shows the energy distribution over
# time and frequency, with the frequency axis warped to match human pitch
# perception (the Mel scale). Each panel uses its own colourful colormap
# tied to the group colour scheme -- a cool, blue-toned map ("viridis")
# for the Input recording and a warm, red/orange-toned map ("inferno") for
# the Output recording -- so the two groups remain visually distinguishable
# at a glance while still looking vivid and presentation-ready.
#
# Note: this Mel-scaled, dual-colourmap rendering is kept here for
# exploratory purposes. The spectrogram actually shown as a figure in the
# paper (Figure 3) uses a linear frequency axis and a sober, single-colour-
# family styling to match the paper's print design; see the paper's
# supplementary figure-generation script for that specific rendering.

pivot = df.pivot(index="Pair No.", columns="Group",
                  values="Spectral centroid (kHz)")
pivot["Difference"] = (pivot["Output"] - pivot["Input"]).abs()
best_pair_no = pivot["Difference"].idxmax()

print(f"\n\nMost informative example pair (largest difference in spectral "
      f"centroid): Pair {best_pair_no}")

input_file = df[(df["Group"] == "Input") &
                 (df["Pair No."] == best_pair_no)]["Filename"].iloc[0]
output_file = df[(df["Group"] == "Output") &
                  (df["Pair No."] == best_pair_no)]["Filename"].iloc[0]

y_input, sr_input = librosa.load(os.path.join(AUDIO_DIR, input_file),
                                  sr=SAMPLE_RATE, mono=True)
y_output, sr_output = librosa.load(os.path.join(AUDIO_DIR, output_file),
                                    sr=SAMPLE_RATE, mono=True)

# Compute the Mel spectrograms (on a dB scale for readability, since human
# hearing perceives loudness logarithmically as well).
mel_input = librosa.feature.melspectrogram(y=y_input, sr=sr_input, n_mels=128)
mel_input_db = librosa.power_to_db(mel_input, ref=np.max)

mel_output = librosa.feature.melspectrogram(y=y_output, sr=sr_output, n_mels=128)
mel_output_db = librosa.power_to_db(mel_output, ref=np.max)

# Build the comparison figure: two spectrograms side by side, each in its
# own colourful colormap (see comment above).
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
fig.patch.set_facecolor("white")

img1 = librosa.display.specshow(
    mel_input_db, sr=sr_input, x_axis="time", y_axis="mel",
    ax=axes[0], cmap=CMAP_INPUT
)
axes[0].set_title(f"Input\n{input_file}", fontsize=11, color=COLOR_INPUT_DARK,
                   fontweight="bold")
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Frequency (Mel scale)")

img2 = librosa.display.specshow(
    mel_output_db, sr=sr_output, x_axis="time", y_axis="mel",
    ax=axes[1], cmap=CMAP_OUTPUT
)
axes[1].set_title(f"Output\n{output_file}", fontsize=11,
                   color=COLOR_OUTPUT_DARK, fontweight="bold")
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("")

cbar1 = fig.colorbar(img1, ax=axes[0], format="%+2.0f dB",
                      fraction=0.046, pad=0.04)
cbar2 = fig.colorbar(img2, ax=axes[1], format="%+2.0f dB",
                      fraction=0.046, pad=0.04)

fig.suptitle(
    f"Mel spectrogram comparison: Input vs. Output (Pair {best_pair_no})",
    fontsize=13, fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig("spectrogram_comparison.png", dpi=300, bbox_inches="tight",
            facecolor="white")
print("\nSpectrogram comparison saved as 'spectrogram_comparison.png'")

plt.close(fig)

print("\nAdditional charts are being created ...")


# ------------------------------------------------------------------------
# 8b. WAVEFORM & SPECTROGRAM OVERVIEW GRID (ALL PAIRS)
# ------------------------------------------------------------------------
# This section builds a single large overview figure that stacks every
# Input-Output pair into its own row, with four panels per row: the Input
# waveform, the Input spectrogram, the Output waveform, and the Output
# spectrogram. Each panel is annotated with the pair's key figures (tempo,
# key, duration, dynamic range). This mirrors a typical "at a glance"
# comparison figure used in audio-analysis reports, where every pair can be
# inspected side by side without paging through separate figures. The
# panel titles are colour-coded to match the group colour scheme (blue for
# Input, crimson for Output), and both waveform and spectrogram panels use
# a single, group-specific hue (Blues for Input, Reds for Output) so the
# two groups remain instantly distinguishable across the whole grid.

CMAP_INPUT_MONO = "Blues"
CMAP_OUTPUT_MONO = "Reds"

pair_numbers_sorted = sorted(df["Pair No."].unique())
n_pairs = len(pair_numbers_sorted)

fig_grid, axes_grid = plt.subplots(
    n_pairs, 4, figsize=(16, 3.2 * n_pairs)
)
fig_grid.patch.set_facecolor("white")
if n_pairs == 1:
    axes_grid = axes_grid.reshape(1, 4)

for row_idx, pair_no in enumerate(pair_numbers_sorted):
    row_input = df[(df["Group"] == "Input") & (df["Pair No."] == pair_no)].iloc[0]
    row_output = df[(df["Group"] == "Output") & (df["Pair No."] == pair_no)].iloc[0]

    y_in, sr_in = librosa.load(os.path.join(AUDIO_DIR, row_input["Filename"]),
                                sr=SAMPLE_RATE, mono=True)
    y_out, sr_out = librosa.load(os.path.join(AUDIO_DIR, row_output["Filename"]),
                                  sr=SAMPLE_RATE, mono=True)

    mel_in = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y_in, sr=sr_in, n_mels=128), ref=np.max
    )
    mel_out = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y_out, sr=sr_out, n_mels=128), ref=np.max
    )

    ax_wave_in, ax_spec_in, ax_wave_out, ax_spec_out = axes_grid[row_idx]

    # --- Input waveform ---
    librosa.display.waveshow(y_in, sr=sr_in, ax=ax_wave_in,
                              color=COLOR_INPUT, alpha=0.7)
    ax_wave_in.set_ylim(-1, 1)
    ax_wave_in.set_title(
        f"Input (Original)\nBPM: {row_input['Tempo (BPM)']:.1f}  |  "
        f"Key: {row_input['Key']}\nDuration: {row_input['Duration (s)']:.1f}s  |  "
        f"DR: {row_input['Dynamic range (dB)']:.1f} dB",
        fontsize=8, color=COLOR_INPUT_DARK, fontweight="bold"
    )
    ax_wave_in.set_xlabel("Time (s)", fontsize=8)
    ax_wave_in.set_ylabel("Amplitude", fontsize=8)

    # --- Input spectrogram ---
    librosa.display.specshow(mel_in, sr=sr_in, x_axis="time", y_axis="mel",
                              ax=ax_spec_in, cmap=CMAP_INPUT_MONO)
    ax_spec_in.set_title("Spectrogram", fontsize=8, color=COLOR_INPUT_DARK)
    ax_spec_in.set_xlabel("Time (s)", fontsize=8)
    ax_spec_in.set_ylabel("kHz", fontsize=8)

    # --- Output waveform ---
    librosa.display.waveshow(y_out, sr=sr_out, ax=ax_wave_out,
                              color=COLOR_OUTPUT, alpha=0.7)
    ax_wave_out.set_ylim(-1, 1)
    ax_wave_out.set_title(
        f"Output\nBPM: {row_output['Tempo (BPM)']:.1f}  |  "
        f"Key: {row_output['Key']}\nDuration: {row_output['Duration (s)']:.1f}s  |  "
        f"DR: {row_output['Dynamic range (dB)']:.1f} dB",
        fontsize=8, color=COLOR_OUTPUT_DARK, fontweight="bold"
    )
    ax_wave_out.set_xlabel("Time (s)", fontsize=8)
    ax_wave_out.set_ylabel("Amplitude", fontsize=8)

    # --- Output spectrogram ---
    librosa.display.specshow(mel_out, sr=sr_out, x_axis="time", y_axis="mel",
                              ax=ax_spec_out, cmap=CMAP_OUTPUT_MONO)
    ax_spec_out.set_title("Spectrogram", fontsize=8, color=COLOR_OUTPUT_DARK)
    ax_spec_out.set_xlabel("Time (s)", fontsize=8)
    ax_spec_out.set_ylabel("kHz", fontsize=8)

    # Row label on the far left, naming the pair generically (the script
    # has no knowledge of instrument/performer descriptions beyond the
    # filename, so a neutral "Pair N" label is used to keep it reusable).
    ax_wave_in.annotate(
        f"Pair {pair_no}", xy=(-0.45, 0.5), xycoords="axes fraction",
        fontsize=10, fontweight="bold", color="#333333",
        ha="center", va="center", rotation=90
    )

fig_grid.suptitle(
    "Figure 1: Waveform & Spectrogram -- Input vs. Output\n"
    "Comparison of all analyzed recording pairs",
    fontsize=14, fontweight="bold", color="#1F3864"
)
plt.tight_layout(rect=[0.02, 0, 1, 0.96])
plt.savefig("figure_waveform_spectrogram_grid.png", dpi=200,
            bbox_inches="tight", facecolor="white")
plt.close(fig_grid)
print("  - 'figure_waveform_spectrogram_grid.png' saved")


# ------------------------------------------------------------------------
# 9. COLOURFUL COMPARISON CHARTS (EXPLORATORY, SEE SCOPE NOTE ABOVE)
# ------------------------------------------------------------------------
# In addition to the spectrogram comparison (section 8), four further,
# presentation-ready colourful charts are created here, suitable for use
# in the automatically generated Word report (section 10). The same
# consistent colour scheme is used throughout: Input group in blue, Output
# group in crimson red. These charts are exploratory visualisations of the
# same underlying numbers reported in Sections 6-7 above; they are not
# the specific figures used in the paper's main text (see scope note at
# the top of this file).

plt.rcParams["axes.grid"] = True
plt.rcParams["grid.color"] = "white"
plt.rcParams["grid.linewidth"] = 1.2
plt.rcParams["axes.axisbelow"] = True
plt.rcParams["axes.facecolor"] = COLOR_BACKGROUND

pair_labels = [f"Pair {p}" for p in sorted(df["Pair No."].unique())]
x_positions = np.arange(len(pair_labels))
bar_width = 0.35

# --- Chart A: grouped bar comparison of BPM per pair -------------------
fig_a, ax_a = plt.subplots(figsize=(9, 5))
bpm_input = df.loc[df["Group"] == "Input"].sort_values("Pair No.")["Tempo (BPM)"].values
bpm_output = df.loc[df["Group"] == "Output"].sort_values("Pair No.")["Tempo (BPM)"].values

ax_a.bar(x_positions - bar_width / 2, bpm_input, bar_width,
         label="Input", color=COLOR_INPUT, edgecolor=COLOR_INPUT_DARK,
         linewidth=1.2)
ax_a.bar(x_positions + bar_width / 2, bpm_output, bar_width,
         label="Output", color=COLOR_OUTPUT, edgecolor=COLOR_OUTPUT_DARK,
         linewidth=1.2)
ax_a.set_xticks(x_positions)
ax_a.set_xticklabels(pair_labels)
ax_a.set_ylabel("Tempo (BPM)")
ax_a.set_title("Tempo comparison: Input vs. Output per pair",
                fontsize=13, fontweight="bold")
ax_a.legend(frameon=False)
for i, (vi, vo) in enumerate(zip(bpm_input, bpm_output)):
    ax_a.text(i - bar_width / 2, vi + 1, f"{vi:.0f}", ha="center", fontsize=9)
    ax_a.text(i + bar_width / 2, vo + 1, f"{vo:.0f}", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig("chart_bpm_comparison.png", dpi=300, facecolor="white")
plt.close(fig_a)
print("  - 'chart_bpm_comparison.png' saved")

# --- Chart B: scatter plot of spectral centroid (homogenization) -------
fig_b, ax_b = plt.subplots(figsize=(9, 5))
input_values = df.loc[df["Group"] == "Input"].sort_values("Pair No.")
output_values = df.loc[df["Group"] == "Output"].sort_values("Pair No.")

ax_b.scatter(input_values["Pair No."], input_values["Spectral centroid (kHz)"],
             s=140, color=COLOR_INPUT, edgecolor=COLOR_INPUT_DARK,
             linewidth=1.5, label="Input", zorder=3)
ax_b.scatter(output_values["Pair No."], output_values["Spectral centroid (kHz)"],
             s=140, color=COLOR_OUTPUT, edgecolor=COLOR_OUTPUT_DARK,
             linewidth=1.5, label="Output", zorder=3)

# Reference lines at the respective group means, to visually highlight the
# difference in spread (homogenization).
ax_b.axhline(input_values["Spectral centroid (kHz)"].mean(), color=COLOR_INPUT,
             linestyle=":", linewidth=1.5, alpha=0.7)
ax_b.axhline(output_values["Spectral centroid (kHz)"].mean(), color=COLOR_OUTPUT,
             linestyle=":", linewidth=1.5, alpha=0.7)

ax_b.set_xlabel("Pair number")
ax_b.set_ylabel("Spectral centroid (kHz)")
ax_b.set_title("Spread of the spectral centroid: Output group homogenization",
                fontsize=13, fontweight="bold")
ax_b.set_xticks(sorted(df["Pair No."].unique()))
ax_b.legend(frameon=False)
ax_b.text(0.98, 0.97,
          f"CV Input:  {cv_input:.1f} %\nCV Output: {cv_output:.1f} %",
          transform=ax_b.transAxes, ha="right", va="top", fontsize=10,
          bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray"))
plt.tight_layout()
plt.savefig("chart_homogenization.png", dpi=300, facecolor="white")
plt.close(fig_b)
print("  - 'chart_homogenization.png' saved")

# --- Chart C: dynamic range per pair (grouped bars) ---------------------
fig_c, ax_c = plt.subplots(figsize=(9, 5))
dyn_input = df.loc[df["Group"] == "Input"].sort_values("Pair No.")["Dynamic range (dB)"].values
dyn_output = df.loc[df["Group"] == "Output"].sort_values("Pair No.")["Dynamic range (dB)"].values

ax_c.bar(x_positions - bar_width / 2, dyn_input, bar_width,
         label="Input", color=COLOR_INPUT, edgecolor=COLOR_INPUT_DARK,
         linewidth=1.2)
ax_c.bar(x_positions + bar_width / 2, dyn_output, bar_width,
         label="Output", color=COLOR_OUTPUT, edgecolor=COLOR_OUTPUT_DARK,
         linewidth=1.2)
ax_c.set_xticks(x_positions)
ax_c.set_xticklabels(pair_labels)
ax_c.set_ylabel("Dynamic range (dB)")
ax_c.set_title("Dynamic range comparison: Input vs. Output per pair",
                fontsize=13, fontweight="bold")
ax_c.legend(frameon=False)
plt.tight_layout()
plt.savefig("chart_dynamic_range.png", dpi=300, facecolor="white")
plt.close(fig_c)
print("  - 'chart_dynamic_range.png' saved")

# --- Chart D: radar chart of normalized features (Output group) ---------
# A radar chart is well suited to show how closely feature values cluster
# together within the Output group (homogeneity across several features at
# once). All features are first min-max normalized (0-1) so that different
# units (BPM, kHz, dB, seconds) can be shown comparably on the same axis.
radar_features = ["Tempo (BPM)", "Spectral centroid (kHz)",
                   "Dynamic range (dB)", "Duration (s)"]
radar_normalized = df.copy()
for feature in radar_features:
    minimum, maximum = df[feature].min(), df[feature].max()
    span = maximum - minimum if maximum > minimum else 1.0
    radar_normalized[feature] = (df[feature] - minimum) / span

angles = np.linspace(0, 2 * np.pi, len(radar_features), endpoint=False).tolist()
angles += angles[:1]

fig_d, ax_d = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
fig_d.patch.set_facecolor("white")
output_palette = plt.cm.autumn(np.linspace(0.15, 0.75, len(output_values)))

for (idx, row), color in zip(
        radar_normalized.loc[radar_normalized["Group"] == "Output"]
        .sort_values("Pair No.").iterrows(), output_palette):
    values = row[radar_features].tolist()
    values += values[:1]
    ax_d.plot(angles, values, linewidth=2, color=color,
              label=f"Output Pair {int(row['Pair No.'])}")
    ax_d.fill(angles, values, color=color, alpha=0.08)

ax_d.set_xticks(angles[:-1])
ax_d.set_xticklabels(radar_features, fontsize=9)
ax_d.set_yticklabels([])
ax_d.set_title("Output group homogeneity (normalized features)",
                fontsize=13, fontweight="bold", pad=20)
ax_d.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), frameon=False,
            fontsize=9)
plt.tight_layout()
plt.savefig("chart_radar_output.png", dpi=300, facecolor="white",
            bbox_inches="tight")
plt.close(fig_d)
print("  - 'chart_radar_output.png' saved")

plt.rcParams["axes.grid"] = False
plt.rcParams["axes.facecolor"] = "white"


# ------------------------------------------------------------------------
# 10. AUTOMATIC WORD REPORT
# ------------------------------------------------------------------------
# This section automatically compiles all result tables and charts into a
# Word document (.docx) that can be used directly as an appendix or a
# stand-alone analysis report. It is created using the python-docx
# library; charts are embedded as images, and key figures are shown as
# tables.

from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

ACCENT_COLOR = RGBColor(0x1F, 0x5C, 0x8B)


def format_table_header(cell, text):
    """Formats a table header cell: bold white text on a dark blue
    background, for a clean, professional appearance."""
    cell.text = text
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.runs[0]
    run.font.bold = True
    run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    run.font.size = Pt(10)
    shading = cell._tc.get_or_add_tcPr()
    fill = shading.makeelement(qn("w:shd"), {qn("w:fill"): "1F5C8B"})
    shading.append(fill)


def add_table(document, dataframe, column_widths_cm=None):
    """Inserts a pandas DataFrame into the document as a formatted table."""
    table = document.add_table(rows=1, cols=len(dataframe.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for i, column_name in enumerate(dataframe.columns):
        format_table_header(table.rows[0].cells[i], str(column_name))

    for _, row in dataframe.iterrows():
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            cells[i].paragraphs[0].runs[0].font.size = Pt(9)
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    if column_widths_cm:
        for row in table.rows:
            for i, width in enumerate(column_widths_cm):
                row.cells[i].width = Cm(width)
    return table


document = Document()

# --- Title page ----------------------------------------------------------
title = document.add_heading("Comparative Audio Feature Analysis", level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
subtitle = document.add_paragraph("Input vs. Output Recordings -- Automatically Generated Analysis Report")
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
subtitle.runs[0].font.size = Pt(13)
subtitle.runs[0].font.color.rgb = ACCENT_COLOR
document.add_page_break()

# --- 1. Methodology --------------------------------------------------------
document.add_heading("1. Methodology", level=1)
document.add_paragraph(
    "The analysis extracts five features for every audio file: duration, "
    "tempo (BPM), key, spectral centroid, and dynamic range. Tempo and key "
    "estimation are based on a standalone, energy- and chroma-based "
    "implementation; the spectral centroid is computed with the librosa "
    "library. All methods are deterministic and fully documented in the "
    "accompanying source code."
)

# --- 2. Results table --------------------------------------------------------
document.add_heading("2. Results: Audio Feature Extraction", level=1)
document.add_paragraph(
    f"Table 1 shows the extracted features for all {len(df)} analyzed "
    f"files ({n_input} Input and {n_output} Output recordings)."
)
table_display = df.drop(columns=["Key confidence"]).copy()
add_table(document, table_display)
document.add_paragraph()

# --- 3. Waveform & spectrogram overview -------------------------------------
document.add_heading("3. Waveform & Spectrogram Overview", level=1)
document.add_paragraph(
    "Figure 1 stacks every analyzed Input-Output pair into its own row, "
    "showing the waveform and Mel spectrogram of both the Input recording "
    "and the corresponding Output track side by side, together with the "
    "key figures (tempo, key, duration, dynamic range) for each track."
)
document.add_picture("figure_waveform_spectrogram_grid.png", width=Cm(17))
document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
document.add_page_break()

# --- 4. Tempo comparison -----------------------------------------------------
document.add_heading("4. Tempo Comparison (BPM)", level=1)
document.add_paragraph(
    "Figure 2 shows the estimated tempo of all Input and Output recordings "
    "compared pairwise."
)
document.add_picture("chart_bpm_comparison.png", width=Cm(15))
document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

# --- 5. Homogenization analysis ------------------------------------------------
document.add_heading("5. Homogenization Analysis (Spectral Centroid)", level=1)
document.add_paragraph(
    f"The coefficient of variation (CV) of the spectral centroid is "
    f"{cv_input:.1f} % in the Input group and {cv_output:.1f} % in the "
    f"Output group. "
    + ("The substantially lower spread in the Output group points to "
       "sonic homogenization: the Output tracks resemble each other more "
       "closely in timbre than the Input recordings."
       if cv_output < cv_input else
       "Based on this feature, there is no evidence of stronger "
       "homogenization in the Output group.")
)
document.add_picture("chart_homogenization.png", width=Cm(15))
document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

add_table(document, cv_table.round(2))
document.add_paragraph()

# --- 6. Dynamic range -----------------------------------------------------------
document.add_heading("6. Dynamic Range", level=1)
document.add_picture("chart_dynamic_range.png", width=Cm(15))
document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

# --- 7. Radar chart ----------------------------------------------------------------
document.add_heading("7. Output Group Homogeneity Across Features", level=1)
document.add_paragraph(
    "The radar chart shows all four numeric features (min-max normalized) "
    "for every Output track. The closer the lines lie together, the more "
    "similar the Output tracks are to each other across all features."
)
document.add_picture("chart_radar_output.png", width=Cm(12))
document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

# --- 8. Spectrogram comparison ----------------------------------------------------
document.add_heading(
    f"8. Spectrogram Comparison: Most Informative Example Pair (Pair {best_pair_no})",
    level=1
)
document.add_paragraph(
    "The following Mel spectrogram compares the Input and Output of the "
    "pair with the largest difference in spectral centroid, illustrating "
    "the sonic difference in detail."
)
document.add_picture("spectrogram_comparison.png", width=Cm(15))
document.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER

# --- 9. Methodological limitations --------------------------------------------------
document.add_heading("9. Methodological Limitations", level=1)
limitations = [
    "Tempo estimation: the autocorrelation-based tempo estimate searches "
    "for the tempo within a range of 50-200 BPM; freely performed "
    "recordings without a steady meter may still exhibit halftime/"
    "doubletime ambiguity.",
    "Sample size: with a small number of pairs, no statistically "
    "inferential analysis is possible; the analysis is descriptive and "
    "exploratory in nature.",
    "Key estimation: for recordings with little clear pitch content or "
    "tonally ambiguous material, the chroma-based key estimate is "
    "methodologically less reliable.",
]
for point in limitations:
    document.add_paragraph(point, style="List Bullet")

document.save("Audio_Analysis_Report.docx")
print("\nWord report saved as 'Audio_Analysis_Report.docx'")

print("\n\n===== ANALYSIS COMPLETE =====")


# ------------------------------------------------------------------------
# 11. METHODOLOGICAL LIMITATIONS
# ------------------------------------------------------------------------
# - Tempo estimation: the autocorrelation-based tempo estimate specifically
#   searches for the tempo within the range of 50-200 BPM. Freely performed
#   recordings without a steady meter may still exhibit halftime/doubletime
#   ambiguity, where a multiple of the actual tempo is detected.
# - Sample size: a small number of pairs does not allow statistically
#   inferential analysis. The analysis is descriptive and exploratory.
# - Key estimation: for strongly percussive or pitch-poor input material,
#   as well as for tracks with ambiguous tonality (e.g. modal or
#   chromatically enriched passages), the chroma-based key estimate is
#   methodologically less reliable, since the correlation to neighbouring
#   or relative keys (e.g. relative major/minor pairs) can be very
#   similarly high. Such estimates should be interpreted cautiously,
#   together with the reported confidence (correlation coefficient).
