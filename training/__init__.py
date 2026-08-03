"""Training pipeline for the competition bot.

Everything an agent computes at play time — memory, feature planes, legal
masks — is defined at the WIRE level (competition/protocol.py's three integer
grids plus scalars), never on privileged engine state. That keeps the JAX
training pipeline and the deployed C++ agent consuming bit-identical inputs;
tests/test_memory_automaton.py holds the parity goldens.
"""
