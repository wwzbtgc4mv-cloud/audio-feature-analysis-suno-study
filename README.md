# Audio Feature Analysis — Digital Appendix

This folder contains the complete, reproducible analysis pipeline used to
compute the audio feature results reported in Section 4.3.3 of the paper
("AI Music Generation & the Transformation of Artistic Creativity"),
including the coefficient-of-variation figures (113% → 11%) that quantify
sonic homogenisation across the Suno outputs.

## Contents

| File | Description |
|---|---|
| `audio_analysis.py` | Complete, commented analysis script (see below) |
| `requirements.txt` | Exact package versions used |
| `audio_analysis_results.csv` | Full results table for all 10 recordings analysed in this paper |
| `cv_spectral_centroid.csv` | Coefficient-of-variation summary (input vs. output) |

*(Place the 10 original WAV files in a folder named `Audios/` alongside
`audio_analysis.py` to re-run the analysis from scratch — see Usage
below. The audio recordings themselves are not included here for privacy
reasons, as they contain participants' voices and original musical
performances.)*

## What this script does

For every WAV file in the `Audios/` folder, the script computes:

- **Duration** (seconds)
- **Tempo / BPM** — via energy-based onset detection + autocorrelation
- **Key** — via a 12-dimensional chroma profile compared against the
  Krumhansl–Kessler (1982) major/minor reference profiles
- **Spectral centroid** (kHz) — computed with `librosa`, used as the basis
  for the homogenisation analysis reported in the paper
- **Dynamic range** (dB) — ratio of the loudest to quietest 50 ms window

It then computes the **coefficient of variation (CV)** of the spectral
centroid across the Input group and the Output group separately, which is
the statistic underlying the paper's central homogenisation claim.

## Scope note

This script is written as a **general-purpose, reusable pipeline** — it is
not hard-coded to this study's specific recordings and can be pointed at
any folder of similarly named "Input"/"Output" WAV pairs, including a
reader's own material, without modification. Running it also generates its
own automatic Word summary report (`Audio_Analysis_Report.docx`) with
several exploratory charts (grouped bar charts, a homogenisation scatter
plot, a radar chart). These exploratory charts are more numerous and more
colourful than, and not styled identically to, Figures 1–3 in the paper's
main text — those figures were restyled separately to match the paper's
print design.

The **spectral centroid values and the resulting coefficient-of-variation
statistics** (the basis of the homogenisation finding reported in Section
4.3.3, CV dropping from ≈113% to ≈11%) are reproduced closely by this
script and are robust across independent runs and library versions.

**Tempo (BPM) and key estimates** are more sensitive to the specific
algorithm and library version used. Because the input recordings are
short and freely timed, different implementations (e.g. this script's
onset-based estimator vs. `librosa`'s beat tracker) can produce
noticeably different BPM and key values for the same file, including
octave/tempo-doubling effects and enharmonic key ambiguity. This is a
known limitation of tempo and key estimation on this type of material and
is discussed in Section 5.7 of the paper. Values obtained from this
script may therefore differ from the specific per-participant BPM/key
figures reported in the paper's results tables, even though the
underlying recordings and the overall homogenisation finding are the
same.

## Usage

```bash
pip install -r requirements.txt
python audio_analysis.py
```

Requires a folder named `Audios/` in the same directory, containing WAV
files whose filenames each include either "input" or "output" plus a
running pair number (e.g. `Input_1.wav`, `Output_1.wav`).

## Methodological limitations

See Section 11 of `audio_analysis.py` and Section 5.7 of the paper for a
full discussion of tempo/key estimation reliability with short, freely
performed recordings.
