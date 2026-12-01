"""Run names and labels of the donor models, shared by the analysis and figure scripts.

Main model (CYMK-HBV): one choice of donors for the whole parameter set, with the dot-product score s_ij = c e(x_i).e(x_j) / sqrt(d).
Variants (Table S7): the fully neural GATv2 pair score s_ij = a . LeakyReLU(W1 x_i + W2 x_j) (`--kw '{"score": "gat"}'`),
and the version in which the four process groups of HBV choose their own donors (`--kw '{"groups": true}'`).
Keys: node split (0 = main split, 1 = second split).
"""
MAIN_LABEL = "CYMK-HBV"
MAIN_RUNS = {0: "donor_s{}", 1: "donor_sp1_s{}"}
NEURAL_LABEL = "CYMK-HBV (neural score)"
NEURAL_RUNS = {0: "donor_scoregat_s{}", 1: "donor_scoregat_sp1_s{}"}
GROUPS_LABEL = "CYMK-HBV (groups)"
GROUPS_RUNS = {0: "donor_groupsTrue_s{}", 1: "donor_groupsTrue_sp1_s{}"}
