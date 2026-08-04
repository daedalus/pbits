# BigInt pass + auto-tune + freeze on p-bit factorizer

**Date:** 2026-08-04
**Context:** pbit_factorization.html — single-file p-bit semiprime factorizer demo

## Problem
The p-bit factorizer was capped at N < 2^53 (Number type), needed BigInt throughout for arbitrary-precision N, and needed an auto-tune option that searches over thermal/coupling/feedback sliders to minimize error automatically. Additionally, the freeze UI elements existed but the actual freeze logic was missing.

## Approach
1. **BigInt pass**: Converted all integer state to BigInt — DEFAULT_N/X/Y as BigInt literals, TARGET_N/TARGET_X/TARGET_Y as BigInt, decode uses `1n << BigInt(i)`, err as manual BigInt abs (`TARGET_N > prod ? TARGET_N - prod : prod - TARGET_N`), errorHistory stores `Number(err)` for graph scaling, EC clamp uses `Number((TARGET_X >> BigInt(i)) & 1n)`, bias weight uses `Math.pow(2, i - BITS)` instead of shift, `bitsForN(n)` uses float estimate + exact BigInt correction loop, renderBitStrip uses `Number((val >> BigInt(i)) & 1n)`.
2. **Auto-tune**: Grid search over T/J/alpha/EC-mode/connectivity around current slider values, K=30 sync steps per candidate, mean |err| metric, apply best and resume. Auto-triggers every 1000 steps. Pauses setInterval during search.
3. **Freeze feature**: Added `prevErr` tracking, freeze detection when error decreases (improves), freezing ALL currently-set bits. `frozenX`/`frozenY` boolean arrays, freeze guards in all three bit update paths. Frozen bit count displayed in UI.
4. **BITS multiplier slider**: Slider sets a multiplier for the auto-calculated BITS from bitsForN(N). Final BITS = multiplier × bitsForN(TARGET_N). Range 1-16. Resizes arrays and rebuilds connectivity on change.
5. **Auto-tune disabled**: Automatic trigger (step % 1000) commented out. Manual "Auto-Tune Parameters" button still works.
6. **Gradient descent step**: After stochastic decode, tries flipping each bit of X and Y (skipping frozen bits), keeps the flip that reduces error the most. Recomputes `currentProd` and `err` after the step so feedback direction is correct.
7. **Dynamic graph scaling**: `maxErr = Math.max(...errorHistory, 1)` in renderGraph, so Y-axis adapts when BITS changes. `errorHistory.push` moved after gradient descent to track actual post-optimization error.
8. **Phase-field visualization mode**: New `vizMode` variable ('ising'|'phasefield'), select dropdown in Freeze Controls panel. Phase-field mode renders p-bit probabilities as sin(ar+br²) chirped radial wave with noise, mapping sin value to color (+1→orange, -1→blue, 0→dark).
10. **Binary decode feature**: Added "Decode Now" button and "Binary Decode" vizMode that extracts the actual 0/1 bit values from the current p-bit probabilities. The decode display shows decoded X/Y bit matrices, decoded integer values, decoded product, and decoded error. The decode vizMode renders the decoded binary matrix as a grid of bright (1) and dark (0) circles on the main canvas, making the connection between the latticeSum visualization and the decoded factors explicit. Auto-decodes every 10 steps when in decode vizMode.

## Key insight
The freeze feature's UI elements (slider, checkbox, reset button) already existed in the HTML but the actual logic — detecting when error drops, marking bits as frozen, and skipping frozen bits in the update loop — was completely missing. The `frozenX`/`frozenY` arrays were initialized but never written to during evolution.

## Verification
- `node --check` on extracted inline script: EXIT 0
- DOM-stub harness at `/tmp/pbit_fac_test.mjs`: all tests pass (default N convergence, custom N=143 → 13×11, EC modes, connectivity modes, BigInt boundary cases 2^53+1 → bits-x=27, 40-digit N → bits-x=54, even/invalid inputs)
- Headless chromium boot: exit code 0, no console errors

## Generalizes to
When converting numeric computation from Number to BigInt, all arithmetic must be BigInt-consistent — no mixing BigInt and Number in bitwise ops (`& 1` vs `& 1n`), no `Math.abs` on BigInt (use manual abs), no `Math.log10` on BigInt (use `Number()` conversion). DOM-stub harnesses for HTML simulators in Node ESM mode need `globalThis.document` set before `eval(script)`, `addEventListener` stubs on elements, and `createElement` on the document object.
