"""Published values the reproduction is checked against.

Constants only, copied from the paper and the hackathon card. bench.py stores
them in every results JSON, so the report never reads them from here.
"""

# Table 6 (Appendix A.2) and the hackathon card. Eager milliseconds are not
# stated; only the 6.3–6.9x band is. Do not back-calculate them into this file.
PAPER = {
    "arxiv": "2610.33647v3",
    "title": (
        "Speeding up Log-Sum-Exp: Kernel Fusion at the Memory Wall, "
        "Integer Arithmetic at the Compute Wall"
    ),
    "source": "Table 6 (Appendix A.2), page 15; hackathon card data/p/2610.33647.json",
    "shape": {"B": 512, "N": 128256, "dtype": "float32"},
    "latency_ms": {
        "V100": {"fuselse": 0.310, "torch_compile": 0.605, "xla": 0.651},
        "H100": {"fuselse": 0.0894, "torch_compile": 0.163, "xla": 0.184},
        "H200": {"fuselse": 0.0674, "torch_compile": 0.120, "xla": 0.134},
    },
    "speedup_vs_torch_compile": [1.8, 2.1],
    "speedup_vs_eager_torch_logsumexp": [6.3, 6.9],
    "eager_ms": None,
    "note": (
        "Eager absolute milliseconds are not reported in Table 6. "
        "B300 is omitted; the card says the toolchain does not support it."
    ),
}

# IntLSE on CPU: Table 4 (p95 absolute error against float64; FuseLSE on V100, IntLSE
# on CPU; 3 seeds) and Table 5 (one thread for both methods, Xeon Gold 6148), both at
# B = 128, N = 128,256 (Appendix A.2). Order matches the tables.
INTLSE = {
    "source": "Tables 4 and 5 (Appendix A.2)",
    "cpu": "Intel Xeon Gold 6148, one thread for both methods",
    "shape": {"B": 128, "N": 128256, "dtype": "float32"},
    "inputs": [
        "U(-1,0)", "U(-100,0)", "U(-500,0)", "N(0,1)", "N(0,20^2)", "U(-1000,1000)",
        "near ties N(0,1e-8)", "one +1000 entry", "50% -inf mask (robust)",
    ],
    "underflow_pct": [0.0, 12.7, 82.5, 0.0, 50.2, 95.6, 0.0, 100.0, None],
    "p95_abs_error": {
        "torch_fp32": [7.0e-7, 2.6e-7, 2.5e-7, 6.9e-7, 3.7e-6, 2.9e-5, 7.9e-7, 0.0, 7.0e-7],
        "intlse": [1.4e-4, 1.4e-3, 1.7e-3, 6.5e-4, 4.2e-3, 2.1e-3, 4.8e-4, 6.1e-5, 3.0e-4],
    },
    "torch_ms": [33.0, 294.4, 389.1, 34.2, 606.9, 358.6, 36.3, 304.5, 188.8],
    "intlse_ms": [27.6, 27.6, 27.6, 27.6, 27.6, 27.6, 27.6, 27.6, 29.9],
    "speedup": [1.2, 10.7, 14.1, 1.2, 22.0, 13.0, 1.3, 11.0, 6.3],
}
