# Bounded qualification

Execution: `fa7f4da5bb70c4f6a7b5f732f0d447214255bfee`. All103focusedCPUtests passed on the A800 host. The three prescribed disposable native cases passed on their first attempt.

| Arm | Temporary updates / presentations | Exact parent restoration | Different gradients / BF16 weights from TAIL | Native case wall s |
|---|---:|---|---|---:|
| TAIL | 1 / 2 | True | Reference | 151.089 |
| CONST | 1 / 2 | True | True / True | 133.341 |
| ADAPT | 1 / 2 | True | True / True | 133.417 |

Each case starts from the same complete CONTROL2 state and uses source entries256/257 with identical natural anchors. Native C preservation coefficients remain unchanged at that state; coefficient oracle, conservation and bounds checks pass. Post-update parameters and Adam state are finite. Each case returns to256updates/512presentations after the temporary257/514endpoint. No temporary state becomes a serving checkpoint.

Disposable compiler startup adds two forwards and two backwards per case, zero Adam steps; these six forwards/backwards are separate from the six qualification presentations. Startup takes109.542seconds across the three cases and is nested inside their wall times. Main-arm startup is separately counted again. The whole qualification process, including import and closure, takes435.215seconds.

CPU checks establish exact rho=0/TAIL loss and logit-gradient compatibility and independently check formula and state boundaries. The native three-case test measures the actual new scorers; it is not an extra old-source baseline retraining. Activity is not evidence of learning or serving benefit. Full raw receipts remain in the private run; this sanitized receipt contains no prompts or token sequences.
