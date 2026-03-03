include("wavenode.jl")

# ─────────────────────────────────────────────────────────────────────────────
# Pointwise cross-check against Mathematica (verify_wavenode.wl)
#
# Test point: x=0.7, y=-0.4, T=1.2
# Superposition: |2,1⟩ + |1,0⟩  (raw coefficients, intentionally unnormalised —
# Mathematica's Ψ definition also uses raw coefficients of 1.0, so the
# comparison is valid as-is)
# ─────────────────────────────────────────────────────────────────────────────

T = 1.2
x = 0.7
y = -0.4

ctest = [(2,1,1.0+0im), (1,0,1.0+0im)]

result = psi_point_from_formula(x, y, T, ctest)
println("Julia:       ", result)
println("Mathematica: -0.499444 - 0.330235 I")
println("Match:       ", isapprox(real(result), -0.4994443942890342; atol=1e-5) &&
                         isapprox(imag(result), -0.33023493403368004; atol=1e-5))

# Expected output:
#   Julia:       -0.4994443942890342 - 0.33023493403368004im
#   Mathematica: -0.499444 - 0.330235 I
#   Match:       true