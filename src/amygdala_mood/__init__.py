"""Amygdala-style negative-valence units in a vision-language model.

A multimodal functional localizer (faces, scenes, words; arousal-controlled)
finds decoder-MLP units that respond more to negative than to neutral stimuli,
validates them on held-out stimuli against size- and layer-matched random units
and a positive-valence mirror population, and then perturbs them (scale, patch,
shift) while a depression test battery is administered to the model.
"""

__version__ = "1.0.0"
