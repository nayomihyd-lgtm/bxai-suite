# BXAI-Suite v0.5.6 Benchmark

- Baseline: `0.5.6-o1-dct16` (`bx-zilip 0.4.0`, `bx-codec 0.4.8`, `bxai-vc 0.5.6`)
- Resolution: `720x1280` (`16x16` DCT), `333` frames (`14` I, `319` P), `profile_counts`: `camera: 333`
- Size: `15.85 MB` vs `19.16 MB` source (`size_gate_passed: true`)
- Quality: `33.26 dB` PSNR, `0.9818` SSIM (`verify_roundtrip: true`)
- Timing: `encode_sec: 114.58`, `decode_sec: 31.52`, `metric_sec: 7.6`, `elapsed_sec: 162.85`
- O(1) Resolver: `65536` slots, `16` active keys, `70164` hits, `25770` zones skipped
