# Evaluation audio

| Folder | Contents |
| --- | --- |
| [sam-prepared-70](sam-prepared-70/) | The 70 prepared WAV clips Sam supplied for the first Mac run. |
| [generated-602](generated-602/) | The 602 exact waveforms scored in the larger Mac run, exported from the evaluator's cache as mono 16 kHz WAVs. |
| [lab-sources](lab-sources/) | The 14 original lab recordings and the noise-reference WAV used to generate the larger set. |

Both evaluations used intact speech with bubble noise at −28 dB SNR and 40 bubbles per second. The larger set contains 43 mixes of each original recording.

To score either set, follow the [Mac pilot instructions](../README.md#mac-pilot) and use `audio/sam-prepared-70` or `audio/generated-602` for `--trials-dir`. Set `--snr-db -28 --bps 40`. Each filename starts with the true phoneme label.
