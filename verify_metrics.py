"""Verify metric definitions on a known artificial example, not the test set."""
import numpy as np
from metrics import counts_for, finalize
shape=(8,8)
ref={"vp":np.full(shape,1800.),"ai":np.full(shape,3.),"sh":np.zeros(shape),"sg":np.zeros(shape)}
ref["sh"][0,:4]=.02
pred={k:v.copy() for k,v in ref.items()}
pred["vp"]+=10
pred["sh"][0,3]=0
pred["sh"][1,0]=.02
result=finalize(counts_for(ref,pred,{"vp":ref["vp"],"ai":ref["ai"]}))
assert abs(result["vp_global_mae"]-10)<1e-10
assert abs(result["sh_dice"]-.75)<1e-10
assert abs(result["sh_mae_pos"]-.005)<1e-10
print("Known example: Vp MAE = 10 m/s; hydrate Dice = 0.75; hydrate MAEpos = 0.005")
print("This artificial example verifies metric arithmetic, not manuscript performance.")
