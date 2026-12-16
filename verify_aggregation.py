"""Hand-check pooled Dice versus sectionwise mean on artificial masks."""
import numpy as np
from metrics import counts_for, finalize


def example():
    # Section 1: TP=4, FP=0, FN=0 => Dice=1.0.
    # Section 2: TP=1, FP=0, FN=3 => Dice=0.4.
    # Both regions have at least one reference-positive pixel.
    shape = (8, 8)
    refs, preds, backgrounds = [], [], []
    for detected in (4, 1):
        ref = {"vp": np.full(shape, 1800.), "ai": np.full(shape, 3.),
               "sh": np.zeros(shape), "sg": np.zeros(shape)}
        ref["sh"][0, :4] = 0.02
        pred = {key: value.copy() for key, value in ref.items()}
        pred["sh"][0, detected:4] = 0.0
        refs.append(ref)
        preds.append(pred)
        backgrounds.append({"vp": ref["vp"], "ai": ref["ai"]})
    return [counts_for(r, p, b) for r, p, b in zip(refs, preds, backgrounds)]


counts = example()
pooled = {key: sum(c[key] for c in counts) for key in counts[0]}
pooled_dice = finalize(pooled)["sh_dice"]
sectionwise_dice = [finalize(c)["sh_dice"] for c in counts]
section_mean = sum(sectionwise_dice) / len(sectionwise_dice)
assert np.isclose(pooled_dice, 10 / 13)
assert np.isclose(section_mean, 0.7)
print(f"Pooled Dice = {pooled_dice:.6f}; sectionwise mean Dice = {section_mean:.6f}")
print("Artificial example only; the two statistics answer different questions.")
