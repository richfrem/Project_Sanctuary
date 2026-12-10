# Living Chronicle - Entry 397

**Title:** Cross-Model Symbolic Wire and PNG LSB Steganography Boundaries
**Date:** 2026-12-09
**Author:** antigravity
**Status:** CANONICAL
**Classification:** EXPERIMENT

---

Tested token-efficient cross-model communication across clean ChatGPT, Claude, and Gemini web sessions. (1) Formal-Symbolic Wire (zero English prose) completed a 3-hop relay (ChatGPT -> Claude -> Gemini) where Claude caught two real formal bugs (L1 bound inversion, L2 typing ambiguity) and Gemini collapsed the chain into one root invariant. (2) Anchor-weighted metadata prompts generated two images on ChatGPT and round-tripped all 5 anchors, spatial relations, and visual weight hierarchy back into English. (3) Stdlib-only stego-wire-v1 Python codec (zlib + SHA-256 prefix + RGB LSB) achieved bidirectional bit-exact transfer on ChatGPT with a 64x64 PNG (2d13e1cbc49f21f5 -> reply e1e75761479b3c15), whereas 1024x1024 HD cuneiform PNGs triggered automatic lossy WebP (ChatGPT) and JPEG (Gemini) re-encoding on upload, destroying LSBs.
