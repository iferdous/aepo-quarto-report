# Evaluation audio

| Folder | Contents |
| --- | --- |
| [sam-prepared-70](sam-prepared-70/) | The 70 prepared WAV clips Sam supplied for the first Mac run. |
| [lab-sources](lab-sources/) | The 14 original lab recordings and the noise-reference WAV used to generate the larger set. |

Both evaluations used intact speech with bubble noise at −28 dB SNR and 40 bubbles per second. The larger set contains 43 mixes of each original recording.

To score Sam's clips, follow the [Mac pilot instructions](../README.md#mac-pilot) and use `audio/sam-prepared-70` for `--trials-dir`. Set `--snr-db -28 --bps 40`. Each filename starts with the true phoneme label.
