"""
WaveNode — 2D Isotropic Quantum Harmonic Oscillator Visualiser
==============================================================

Angular (polar) basis from arXiv:1705.06757 (Underwood 2018).

We use the polar eigenbasis for the 2D isotropic oscillator in dimensionless
units (ℏ = m = ω = 1):

  χ_{nd,ng}(η,φ) = exp[i(nd−ng)φ] · f_{nd,ng}(η) · χ₀₀(η)

where η = √(x² + y²), φ = atan2(y,x), χ₀₀(η) = (1/√π) exp(−η²/2),
and f_{nd,ng}(η) contains associated Laguerre polynomials.

Time evolution is exact (energy eigenstates pick up Schrödinger phases):

  ψ(T) = Σ C_{nd,ng} exp[−i(nd+ng+1)T] χ_{nd,ng}

PERIODICITY NOTE:
E_{nd,ng} = nd + ng + 1 ∈ ℤ, hence ψ is exactly periodic with period 2π.
This is fundamental physics (not a numerical artifact).

Nodes are detected by discrete phase winding on plaquettes:
  q = round( (1/2π) ∮ ∇arg(ψ)·dl )
Nonzero integer q indicates a quantised vortex / phase singularity.

Important engineering note:
This file is safe to `include("wavenode.jl")` in the REPL for testing,
because the UI only launches when the file is run as a script:
    julia --project=. wavenode.jl
"""

using GLMakie, LinearAlgebra, Printf, Random, StatsBase, VideoIO
using Colors: RGB, N0f8

# ─────────────────────────────────────────────────────────────────────────────
# Angular basis (radial + angular factor for 2D isotropic oscillator)
# ─────────────────────────────────────────────────────────────────────────────

# Associated Laguerre polynomial L_k^α(x) via stable recurrence.
# For our application k, α are small (≤ ~8), so recurrence is reliable.
function assoc_laguerre(k::Int, alpha::Int, x::Float64)
    k == 0 && return 1.0
    lp, lc = 1.0, 1.0 + alpha - x
    for j in 2:k
        ln = ((2j-1+alpha-x)*lc - (j-1+alpha)*lp) / j
        lp, lc = lc, ln
    end
    return lc
end

# Radial factor f_{nd,ng}(η) in polar basis:
#   f(η) = (-1)^k * sqrt(k!/(k+m)!) * η^m * L_k^m(η^2)
# where k = min(nd,ng), m = |nd-ng|.
#
# Physics meaning:
#   - m controls angular momentum: exp(i (nd-ng) φ)
#   - k controls radial nodes through L_k^m
function f_ndng(nd::Int, ng::Int, η::Float64)
    k = min(nd,ng);  m = abs(nd-ng)
    norm = sqrt(Float64(factorial(big(k))) / Float64(factorial(big(k+m))))
    L    = assoc_laguerre(k, m, η^2)
    return (isodd(k) ? -1.0 : 1.0) * norm * η^m * L
end

# Precompute basis contributions on a spatial grid.
#
# We precompute real and imaginary parts of:
#   χ_{nd,ng}(x,y) = f_{nd,ng}(η) * χ00(η) * exp(i (nd-ng) φ)
#
# so later time evolution can be done by just summing:
#   ψ(T) = Σ C_{nd,ng} e^{-i E T} χ_{nd,ng}(x,y)
#
# This is an exact eigenbasis evolution — no PDE time-stepping.
function precompute_angular_basis(xs::Vector{Float64}, n_max::Int)
    N = length(xs);  M = n_max+1
    re = zeros(Float64, M, M, N, N)
    im_ = zeros(Float64, M, M, N, N)

    # Ground-state radial factor χ00(η) = (1/√π) exp(-η^2/2)
    c0 = 1.0/sqrt(π)

    @inbounds for j in 1:N, i in 1:N
        x = xs[i]; y = xs[j]
        η = sqrt(x^2+y^2)
        φ = atan(y,x)  # Julia atan(y,x) = atan2(y,x) = Arg(x + i y)
        g = c0 * exp(-η^2/2)

        for ng in 0:n_max, nd in 0:n_max
            nd+ng > n_max && continue

            v  = f_ndng(nd,ng,η) * g
            ph = (nd-ng)*φ

            re[nd+1,ng+1,i,j]  = v*cos(ph)
            im_[nd+1,ng+1,i,j] = v*sin(ph)
        end
    end
    re, im_
end

# Build ψ(T) on the grid and output Born density |ψ|^2.
#
# Time evolution:
#   Each term gets phase exp(-i E T) where E = nd+ng+1.
#   Since E is integer, the full state is exactly periodic with period 2π.
function born_density!(out, psi, re, im_, coeffs, T)
    N = size(out,1)
    fill!(psi, zero(ComplexF64))

    for (nd,ng,C) in coeffs
        # Schrödinger phase: exp(-i E T), with E = nd + ng + 1
        CF = C * exp(-im*Float64(nd+ng+1)*T)
        @inbounds for j in 1:N, i in 1:N
            psi[i,j] += CF * complex(re[nd+1,ng+1,i,j], im_[nd+1,ng+1,i,j])
        end
    end

    @. out = abs2(psi)
    out
end

# Node / vortex detection via discrete phase winding.
#
# For each grid plaquette, compute wrapped phase differences around the loop:
#   w = Δθ00→10 + Δθ10→11 + Δθ11→01 + Δθ01→00
# Then:
#   charge q = round(w / 2π)
#
# Nonzero q indicates a quantised phase singularity (a “vortex” in ψ).
function find_nodes(psi, xs; max_nodes=80)
    N = size(psi,1)
    nx=Float64[]; ny=Float64[]; nc=Int[]

    m2 = maximum(abs2,psi)
    m2 < 1e-20 && return nx,ny,nc

    # Threshold: ignore plaquettes where ψ is tiny everywhere (noise-suppression).
    thr = 0.001*m2

    # Wrapped phase difference in (-π, π]
    dph(a,b) = begin
        d = angle(b)-angle(a)
        d>π  && (d -= 2π)
        d<-π && (d += 2π)
        d
    end

    @inbounds for j in 1:N-1, i in 1:N-1
        p00=psi[i,j];   p10=psi[i+1,j]
        p11=psi[i+1,j+1]; p01=psi[i,j+1]

        max(abs2(p00),abs2(p10),abs2(p11),abs2(p01)) < thr && continue

        w  = dph(p00,p10) + dph(p10,p11) + dph(p11,p01) + dph(p01,p00)
        ch = round(Int, w/(2π))
        ch==0 && continue

        # Marker at plaquette centre (discrete detector ⇒ grid-cell resolution)
        push!(nx,(xs[i]+xs[i+1])/2)
        push!(ny,(xs[j]+xs[j+1])/2)
        push!(nc,ch)

        length(nx)>=max_nodes && return nx,ny,nc
    end

    nx,ny,nc
end

# Random superposition:
# - choose random (nd,ng) pairs (nd+ng ≤ nmax)
# - assign random amplitude in [0,1) and random phase in [0,2π)
# - normalize coefficients so Σ |C|^2 = 1
function random_superposition(nmax, rng; n_terms=6)
    pairs = [(nd,ng) for nd in 0:nmax for ng in 0:nmax if nd+ng<=nmax]
    chosen = sample(rng, pairs, min(n_terms,length(pairs)); replace=false)

    cs = [(nd,ng,ComplexF64(rand(rng)*exp(im*2π*rand(rng)))) for (nd,ng) in chosen]
    tot = sqrt(sum(abs2(c) for (_,_,c) in cs))
    [(nd,ng,c/tot) for (nd,ng,c) in cs]
end

# Conservative default spatial extent as n grows.
# The 2D oscillator spreads roughly like √(2(N+1)) in dimensionless units;
# we pad to avoid truncating visible structure.
safe_xmax(n) = ceil(sqrt(2.0*(n+1))*2+3)/2.0

# ─────────────────────────────────────────────────────────────────────────────
# Pointwise ψ evaluator (for Mathematica cross-checks)
# ─────────────────────────────────────────────────────────────────────────────
#
# This computes ψ(x,y;T) directly from the analytic basis formula (no grid),
# so you can compare against Mathematica's N[Ψ[...]] at the same (x,y,T).
#
# Conventions:
#   Mathematica uses φ = ArcTan[x,y]  == atan2(y,x)
#   Julia uses       φ = atan(y,x)    == atan2(y,x)
#
function psi_point_from_formula(x::Float64, y::Float64, T::Float64,
                                coeffs::Vector{Tuple{Int,Int,ComplexF64}})
    η = hypot(x,y)
    φ = atan(y,x)

    g = (1/sqrt(π)) * exp(-η^2/2)  # χ00(η)

    s = 0.0 + 0.0im
    for (nd,ng,C) in coeffs
        v  = f_ndng(nd,ng,η) * g
        χ  = v * exp(im*(nd-ng)*φ)
        s += C * exp(-im*(nd+ng+1)*T) * χ
    end
    s
end

# ─────────────────────────────────────────────────────────────────────────────
# Application
# ─────────────────────────────────────────────────────────────────────────────
function run_wavenode(; N_grid=300, n_max=4) 
    XM = safe_xmax(8)
    xs = collect(range(-XM, XM, length=N_grid))

    re_ref = Ref(Array{Float64,4}(undef,0,0,0,0))
    im_ref = Ref(Array{Float64,4}(undef,0,0,0,0))
    function rebuild!(nm)
        re_ref[], im_ref[] = precompute_angular_basis(xs, nm)
    end
    rebuild!(n_max)

    coeffs   = Ref(random_superposition(n_max, MersenneTwister(42); n_terms=6))
    t_ref    = Ref(0.0)
    running  = Observable(true)
    speed    = Observable(0.01)   # very slow default: ~1000 frames per period

    density   = zeros(Float64,    N_grid, N_grid)
    psi_field = zeros(ComplexF64, N_grid, N_grid)
    born_density!(density, psi_field, re_ref[], im_ref[], coeffs[], 0.0)

    dens_obs   = Observable(copy(density))
    cont_obs   = Observable(copy(density))
    peak_sm    = Ref(max(maximum(density),1e-9))

    # Stable colorbar scale:
    # We maintain a "reference maximum" that:
    #   - rises quickly to capture peaks (fast EMA up)
    #   - decays very slowly (slow EMA down)
    # and we anchor the displayed colorbar scale to the maximum seen so far
    # within the current state. This makes frames comparable scientifically.
    ref_max    = Ref(max(maximum(density),1e-9))
    cr_obs     = Observable((0f0, Float32(ref_max[])))

    npos_plus  = Observable(Point2f[])
    npos_minus = Observable(Point2f[])
    t_lbl      = Observable("T = 0.000   (0.000 × 2π)")
    prog_obs   = Observable(0.0)   # phase progress 0..1 within current period

    # ── Layout  ─────────────────
    fig = Figure(size=(1700, 960), backgroundcolor=RGBf(0.05,0.05,0.08)) # 1700, 960

    Label(fig[1,1:4],
          "WaveNode — 2D Isotropic Quantum Harmonic Oscillator";
          fontsize=18, color=:white, font=:bold, tellwidth=false)

    ax = Axis(fig[2,1]; aspect=DataAspect(), backgroundcolor=:black,
              xlabel="Qx", ylabel="Qy",
              xlabelcolor=:white, ylabelcolor=:white,
              xticklabelcolor=:white, yticklabelcolor=:white,
              xlabelsize=16, ylabelsize=16, xticklabelsize=14, yticklabelsize=14,
              bottomspinecolor=:gray40, leftspinecolor=:gray40,
              topspinecolor=:gray40,   rightspinecolor=:gray40,
              xgridvisible=false, ygridvisible=false)

    hm = heatmap!(ax, xs, xs, dens_obs; colormap=:inferno,
                  interpolate=true, colorrange=cr_obs)
    Colorbar(fig[2,2], hm; width=12, ticklabelcolor=:white,
             label="|ψ|²", labelcolor=:white, colorrange=cr_obs,
             labelsize=14, ticklabelsize=13)

    contour!(ax, xs, xs, cont_obs; levels=12, color=RGBAf(1,1,1,0.3), linewidth=0.8)

    scatter!(ax, npos_plus;  color=:red,             markersize=13,
             strokecolor=:white, strokewidth=1.5, overdraw=true)
    scatter!(ax, npos_minus; color=RGBf(0.3,0.6,1.0), markersize=13,
             strokecolor=:white, strokewidth=1.5, overdraw=true)

    # Period progress bar (phase progress within exact 2π periodicity)
    ax_prog = Axis(fig[3,1]; height=14, backgroundcolor=RGBf(0.1,0.1,0.12),
                   xgridvisible=false, ygridvisible=false,
                   leftspinevisible=false, rightspinevisible=false,
                   topspinevisible=false,  bottomspinevisible=false,
                   yticksvisible=false, xticksvisible=false,
                   yticklabelsvisible=false, xticklabelsvisible=false,
                   limits=(0,1,0,1))
    rowsize!(fig.layout, 3, Fixed(20))
    poly!(ax_prog, [Point2f(0,0),Point2f(1,0),Point2f(1,1),Point2f(0,1)];
          color=RGBf(0.2,0.2,0.25), strokewidth=0)

    prog_bar_pts = @lift begin
        p = $prog_obs
        [Point2f(0,0), Point2f(p,0), Point2f(p,1), Point2f(0,1)]
    end
    poly!(ax_prog, prog_bar_pts; color=RGBf(0.3,0.6,1.0), strokewidth=0)

    Label(fig[3,2:4], @lift(@sprintf("period progress: %.1f%%", $prog_obs*100));
          fontsize=13, color=RGBf(0.5,0.7,1.0), halign=:left, tellwidth=false)

    # ── Left controls ─────────────────────────────────────────────────────────
    CW = 270
    lc = fig[2,3] = GridLayout()
    colsize!(fig.layout, 3, Fixed(CW+10))
    lr = Ref(1); lnr!() = (r=lr[]; lr[]+=1; r)

    Label(lc[lnr!(),1], t_lbl; color=RGBf(0.8,0.9,1.0), fontsize=13,
          halign=:left, tellwidth=false)

    btn_run_lbl = Observable("|| Pause")
    btn_run   = Button(lc[lnr!(),1], label=btn_run_lbl, width=CW)
    btn_rst   = Button(lc[lnr!(),1], label="Reset time → 0", width=CW)

    Label(lc[lnr!(),1], "Speed  (period = 2π ≈ 6.28 T)";
          color=RGBf(0.5,0.5,0.5), fontsize=11, halign=:left)
    sl_speed = Slider(lc[lnr!(),1], range=0.002:0.002:0.08, startvalue=0.008)

    Label(lc[lnr!(),1], "── Random State ──";
          color=RGBf(0.5,0.7,1.0), fontsize=13, halign=:left)

    n_max_obs = Observable(n_max)
    nmax_lbl  = Observable(@sprintf("Max energy (nd+ng ≤): %d", n_max))
    Label(lc[lnr!(),1], nmax_lbl; color=:white, fontsize=12, halign=:left, tellwidth=false)
    sl_nmax = Slider(lc[lnr!(),1], range=1:1:8, startvalue=n_max)

    nterms_lbl = Observable("Terms: 6")
    Label(lc[lnr!(),1], nterms_lbl; color=:white, fontsize=12, halign=:left, tellwidth=false)
    sl_nterms = Slider(lc[lnr!(),1], range=1:1:20, startvalue=6)

    Label(lc[lnr!(),1], "Seed"; color=:white, fontsize=12, halign=:left, tellwidth=false)
    sl_seed = Slider(lc[lnr!(),1], range=1:1:999, startvalue=42)
    tb_seed = Textbox(lc[lnr!(),1]; placeholder="42",
                      stored_string=Observable("42"), width=CW,
                      bordercolor=RGBf(0.4,0.4,0.6),
                      bordercolor_focused=RGBf(0.6,0.6,1.0),
                      textcolor=:white, boxcolor=RGBf(0.1,0.1,0.15))

    btn_rand  = Button(lc[lnr!(),1], label="↺ Reset State",
                       width=CW, buttoncolor=RGBf(0.1,0.3,0.5))
    btn_full  = Button(lc[lnr!(),1], label="Randomise everything",
                       width=CW, buttoncolor=RGBf(0.25,0.1,0.4))
                       
    btn_gif = Button(lc[lnr!(),1], label="[REC] Record GIF (1 period)",
                  width=CW, buttoncolor=RGBf(0.1,0.25,0.1))
    gif_lbl = Observable("idle")
    Label(lc[lnr!(),1], gif_lbl; color=RGBf(0.5,0.9,0.5), fontsize=11,
        halign=:left, tellwidth=false)
    

    Label(lc[lnr!(),1], "Active terms:";
          color=:white, fontsize=13, halign=:left, font=:bold)
    terms_disp = Observable("(none)")
    Label(lc[lnr!(),1], terms_disp; color=RGBf(1.0,0.95,0.6), fontsize=12,
          halign=:left, tellwidth=false, justification=:left, word_wrap=true)

    # ── Right controls ────────────────────────────────────────────────────────
    rc = fig[2,4] = GridLayout()
    colsize!(fig.layout, 4, Fixed(CW+10))
    rr = Ref(1); rnr!() = (r=rr[]; rr[]+=1; r)

    Label(rc[rnr!(),1], "── Manual Term ──";
          color=RGBf(1.0,0.7,0.4), fontsize=13, halign=:left)
    Label(rc[rnr!(),1], "|nd, ng⟩  with  nd+ng ≤ nmax";
          color=RGBf(0.6,0.6,0.6), fontsize=11, halign=:left)

    nd_g = rc[rnr!(),1] = GridLayout()
    Label(nd_g[1,1], "nd:"; color=:white, fontsize=12, width=28, halign=:left)
    tb_nd = Textbox(nd_g[1,2]; placeholder="0", stored_string=Observable("0"),
                    width=CW-38, bordercolor=RGBf(0.4,0.4,0.6),
                    bordercolor_focused=RGBf(0.6,0.6,1.0),
                    textcolor=:white, boxcolor=RGBf(0.1,0.1,0.15))

    ng_g = rc[rnr!(),1] = GridLayout()
    Label(ng_g[1,1], "ng:"; color=:white, fontsize=12, width=28, halign=:left)
    tb_ng = Textbox(ng_g[1,2]; placeholder="0", stored_string=Observable("0"),
                    width=CW-38, bordercolor=RGBf(0.4,0.4,0.6),
                    bordercolor_focused=RGBf(0.6,0.6,1.0),
                    textcolor=:white, boxcolor=RGBf(0.1,0.1,0.15))

    Label(rc[rnr!(),1], "Amplitude:"; color=RGBf(0.6,0.6,0.6), fontsize=12, halign=:left)
    tb_amp = Textbox(rc[rnr!(),1]; placeholder="1.0", validator=Float64,
                     stored_string=Observable("1.0"), width=CW,
                     bordercolor=RGBf(0.4,0.4,0.6), bordercolor_focused=RGBf(0.6,0.6,1.0),
                     textcolor=:white, boxcolor=RGBf(0.1,0.1,0.15))

    Label(rc[rnr!(),1], "Phase (degrees):"; color=RGBf(0.6,0.6,0.6), fontsize=12, halign=:left)
    tb_phase = Textbox(rc[rnr!(),1]; placeholder="0.0", validator=Float64,
                       stored_string=Observable("0.0"), width=CW,
                       bordercolor=RGBf(0.4,0.4,0.6), bordercolor_focused=RGBf(0.6,0.6,1.0),
                       textcolor=:white, boxcolor=RGBf(0.1,0.1,0.15))

    btn_rph  = Button(rc[rnr!(),1], label="? Random phase",    width=CW, buttoncolor=RGBf(0.25,0.25,0.1))
    btn_addr = Button(rc[rnr!(),1], label="+ Add random term", width=CW, buttoncolor=RGBf(0.15,0.35,0.25))
    btn_add  = Button(rc[rnr!(),1], label="+ Add |nd,ng⟩",    width=CW, buttoncolor=RGBf(0.2,0.4,0.1))
    btn_clr  = Button(rc[rnr!(),1], label="✕ Clear all",       width=CW, buttoncolor=RGBf(0.4,0.1,0.1))

    Label(rc[rnr!(),1], "── Save / Load ──";
          color=RGBf(0.5,1.0,0.7), fontsize=13, halign=:left)

    Label(rc[rnr!(),1], "Name:"; color=RGBf(0.6,0.6,0.6), fontsize=12, halign=:left)
    tb_name = Textbox(rc[rnr!(),1]; placeholder="e.g. vortex-pair",
                      stored_string=Observable(""), width=CW,
                      bordercolor=RGBf(0.3,0.5,0.3), bordercolor_focused=RGBf(0.4,0.9,0.4),
                      textcolor=:white, boxcolor=RGBf(0.05,0.12,0.05))
    btn_save = Button(rc[rnr!(),1], label="Save current state",
                      width=CW, buttoncolor=RGBf(0.1,0.4,0.2))

    Label(rc[rnr!(),1], "Saved states:"; color=RGBf(0.6,0.6,0.6), fontsize=12, halign=:left)
    menu_opts = Observable(["(no saved states)"])
    sv_menu   = Menu(rc[rnr!(),1]; options=menu_opts, tellwidth=false)
    btn_load  = Button(rc[rnr!(),1], label="Load selected",
                       width=CW, buttoncolor=RGBf(0.15,0.2,0.5))
    btn_del   = Button(rc[rnr!(),1], label="Delete selected",
                       width=CW, buttoncolor=RGBf(0.4,0.1,0.1))

    # ═══════════════════════════════════════════════════════════════════════════
    # Helpers (state bookkeeping, normalization, save/load)
    # ═══════════════════════════════════════════════════════════════════════════
    max_pairs(nm) = (nm+1)*(nm+2)÷2

    function upd_terms!()
        c = coeffs[]
        if isempty(c); terms_disp[] = "(none)"; return; end
        mp = max_pairs(n_max_obs[])
        lines = [@sprintf("|%d,%d⟩  a=%.3f  φ=%.0f°", nd,ng,abs(cv),angle(cv)*180/π)
                 for (nd,ng,cv) in c]
        header = @sprintf("%d / %d terms\n", length(c), mp)
        terms_disp[] = header * (length(lines)<=10 ? join(lines,"\n") :
            join(lines[1:10],"\n") * @sprintf("\n+%d more",length(lines)-10))
    end

    # Enforce quantum-state normalization: Σ |C|^2 = 1.
    # This ensures ψ is normalized if the basis states are normalized.
    function set_c!(nc)
        isempty(nc) && (coeffs[]=nc; upd_terms!(); return)
        tot = sqrt(sum(abs2(c) for (_,_,c) in nc))
        coeffs[] = tot<1e-12 ? nc : [(nd,ng,c/tot) for (nd,ng,c) in nc]
        # Reset time and scaling when a new state is loaded.
        t_ref[]  = 0.0
        peak_sm[] = 1e-9
        ref_max[] = 1e-9
        upd_terms!()
    end

    SFILE = joinpath(@__DIR__, "wavenode_states.txt")

    function parse_blocks()
        isfile(SFILE) || return Vector{Vector{String}}()
        blks=Vector{Vector{String}}(); cur=String[]
        for ln in readlines(SFILE)
            if startswith(ln,"STATE:")
                isempty(cur)||push!(blks,cur); cur=[ln]
            elseif !isempty(cur); push!(cur,ln); end
        end
        isempty(cur)||push!(blks,cur); blks
    end

    function refresh_menu!()
        isfile(SFILE)||( menu_opts[]=["(no saved states)"]; return )
        nms=filter(l->startswith(l,"STATE:"),readlines(SFILE)).|>l->l[7:end]
        menu_opts[] = isempty(nms) ? ["(no saved states)"] : ["$i. $n" for (i,n) in enumerate(nms)]
    end

    function save_state!(name)
        isempty(strip(name)) && (name="unnamed")
        open(SFILE,"a") do f
            println(f,"STATE:$name"); println(f,"NMAX:$(n_max_obs[])")
            for (nd,ng,cv) in coeffs[]
                println(f,"TERM:$nd,$ng,$(abs(cv)),$(angle(cv)*180/π)")
            end
            println(f,"END")
        end
        refresh_menu!()
    end

    function load_state!(idx)
        blks=parse_blocks(); (idx<1||idx>length(blks))&&return
        nm=2; nc=Tuple{Int,Int,ComplexF64}[]
        for ln in blks[idx]
            if startswith(ln,"NMAX:"); nm=parse(Int,ln[6:end])
            elseif startswith(ln,"TERM:")
                p=split(ln[6:end],","); length(p)==4||continue
                nd=parse(Int,p[1]); ng=parse(Int,p[2])
                push!(nc,(nd,ng,ComplexF64(parse(Float64,p[3])*exp(im*parse(Float64,p[4])*π/180))))
            end
        end
        isempty(nc)&&return
        nm2=max(nm,maximum(nd for (nd,_,_) in nc),maximum(ng for (_,ng,_) in nc))
        if nm2!=n_max_obs[]
            rebuild!(nm2)
            n_max_obs[]=nm2
            nmax_lbl[]=@sprintf("Max energy (nd+ng ≤): %d",nm2)
        end
        set_c!(nc)
    end

    function delete_state!(idx)
        blks=parse_blocks(); (idx<1||idx>length(blks))&&return
        deleteat!(blks,idx)
        open(SFILE,"w") do f
            for b in blks, l in b
                println(f,l)
            end
        end
        refresh_menu!()
    end

    refresh_menu!()

    # ═══════════════════════════════════════════════════════════════════════════
    # Callbacks
    # ═══════════════════════════════════════════════════════════════════════════
    on(sl_speed.value) do v; speed[]=Float64(v); end

    on(btn_run.clicks) do _
        running[] = !running[]
        btn_run_lbl[] = running[] ? "|| Pause" : "▶ Play"
    end

    on(btn_rst.clicks) do _; t_ref[]=0.0; end

    on(sl_nmax.value) do v
        nm=Int(v); n_max_obs[]=nm
        nmax_lbl[]=@sprintf("Max energy (nd+ng ≤): %d",nm)
        rebuild!(nm)
        set_c!(random_superposition(nm,MersenneTwister(Int(sl_seed.value[]));
                                    n_terms=Int(sl_nterms.value[])))
    end

    on(sl_nterms.value) do v
        nt=Int(v); nterms_lbl[]="Terms: $nt"
        set_c!(random_superposition(n_max_obs[],MersenneTwister(Int(sl_seed.value[]));n_terms=nt))
    end

    on(sl_seed.value) do v
        tb_seed.stored_string[]=string(Int(v))
        set_c!(random_superposition(n_max_obs[],MersenneTwister(Int(v));
                                    n_terms=Int(sl_nterms.value[])))
    end

    on(tb_seed.stored_string) do s
        v=tryparse(Int,s); isnothing(v)&&return
        set_close_to!(sl_seed,clamp(v,1,999))
    end

    on(btn_rand.clicks) do _
        set_c!(random_superposition(n_max_obs[],MersenneTwister(Int(sl_seed.value[]));
                                    n_terms=Int(sl_nterms.value[])))
    end

    on(btn_full.clicks) do _
        new_nm=rand(2:6)
        new_nt=rand(4:min(15,(new_nm+1)*(new_nm+2)÷2))
        new_s=rand(1:999)
        set_close_to!(sl_nmax,new_nm)
        set_close_to!(sl_nterms,new_nt)
        set_close_to!(sl_seed,new_s)
    end

    on(btn_rph.clicks) do _
        v = string(rand(-180:1:180))
        tb_phase.stored_string[]  = v
        tb_phase.displayed_string[] = v
    end

    on(btn_addr.clicks) do _
        nm=n_max_obs[]
        length(coeffs[]) >= max_pairs(nm) && return
        existing = Set((nd,ng) for (nd,ng,_) in coeffs[])
        available = [(nd,ng) for nd in 0:nm for ng in 0:nm if (nd+ng<=nm) && !((nd,ng) in existing)]
        isempty(available) && return
        nd_,ng_=available[rand(1:length(available))]
        amp=0.5+rand()*4.5
        ph=(rand()*720-360)*π/180
        set_c!(vcat(coeffs[],[(nd_,ng_,ComplexF64(amp*exp(im*ph)))]))
    end

    on(btn_add.clicks) do _
        nd_s=tb_nd.displayed_string[]; isempty(nd_s)&&(nd_s=tb_nd.stored_string[])
        ng_s=tb_ng.displayed_string[]; isempty(ng_s)&&(ng_s=tb_ng.stored_string[])
        a_s =tb_amp.displayed_string[]; isempty(a_s) &&(a_s =tb_amp.stored_string[])
        p_s =tb_phase.displayed_string[];isempty(p_s) &&(p_s =tb_phase.stored_string[])
        nd_=clamp(something(tryparse(Int,nd_s),0),0,8)
        ng_=clamp(something(tryparse(Int,ng_s),0),0,8)
        amp=max(something(tryparse(Float64,a_s),1.0),0.001)
        ph =something(tryparse(Float64,p_s),0.0)*π/180
        nm2=max(nd_,ng_,n_max_obs[])
        if nm2>n_max_obs[]
            n_max_obs[]=nm2
            nmax_lbl[]=@sprintf("Max energy (nd+ng ≤): %d",nm2)
            rebuild!(nm2)
        end
        length(coeffs[]) >= max_pairs(n_max_obs[]) && return
        set_c!(vcat(coeffs[],[(nd_,ng_,ComplexF64(amp*exp(im*ph)))]))
    end


    on(btn_gif.clicks) do _
        running[] = false
        btn_run_lbl[] = "Play"
        gif_lbl[] = "recording..."

        gif_dir = joinpath(dirname(@__FILE__), "assets", "gifs")
        mkpath(gif_dir)
        gif_path = joinpath(gif_dir, "wavenode_$(round(Int, time())).mp4")

        # Separate 4K figure for recording — no UI, just the plot
        fig_rec = Figure(size=(3840, 2160), backgroundcolor=RGBf(0.05,0.05,0.08))
        ax_rec  = Axis(fig_rec[1,1];
                    backgroundcolor=:black,
                    aspect=DataAspect(),
                    xgridvisible=false, ygridvisible=false)
        hidedecorations!(ax_rec)
        hidespines!(ax_rec)

        dens_rec = Observable(copy(density))
        cont_rec = Observable(copy(density))
        npos_plus_rec  = Observable(Point2f[])
        npos_minus_rec = Observable(Point2f[])

        heatmap!(ax_rec, xs, xs, dens_rec; colormap=:inferno,
                colorrange=@lift((0f0, Float32(max($(cr_obs)[2], 1e-6)))))
        contour!(ax_rec, xs, xs, cont_rec;
                levels=16, color=RGBAf(1,1,1,0.25), linewidth=1.5)
        scatter!(ax_rec, npos_plus_rec;  color=:red,
                markersize=28, strokecolor=:white, strokewidth=3)
        scatter!(ax_rec, npos_minus_rec; color=RGBf(0.3,0.6,1.0),
                markersize=28, strokecolor=:white, strokewidth=3)

        n_frames = 60
        t_start  = t_ref[]

        record(fig_rec, gif_path, 1:n_frames; framerate=24) do i
            t_ref[] = t_start + (i-1) * (2π / n_frames)
            c = coeffs[]
            isempty(c) && return
            born_density!(density, psi_field, re_ref[], im_ref[], c, t_ref[])
            clamp!(density, 0.0, Inf)
            dens_rec[] = copy(density)
            cont_rec[] = copy(density)
            nx, ny, nch = find_nodes(psi_field, xs)
            npos_plus_rec[]  = [Point2f(nx[k],ny[k]) for k in eachindex(nx) if nch[k]>0]
            npos_minus_rec[] = [Point2f(nx[k],ny[k]) for k in eachindex(nx) if nch[k]<0]
        end

        gif_lbl[] = "saved: $(basename(gif_path))"
        running[] = true
        btn_run_lbl[] = "|| Pause"
    end


    on(btn_clr.clicks) do _
        coeffs[]=Tuple{Int,Int,ComplexF64}[]
        terms_disp[]="(none)"
    end

    on(btn_save.clicks) do _
        nm=tb_name.displayed_string[]; isempty(strip(nm))&&(nm=tb_name.stored_string[])
        isempty(strip(nm))&&(nm="my-state")
        save_state!(nm)
    end

    on(btn_load.clicks) do _
        sel=sv_menu.selection[]; isnothing(sel)&&return
        s=string(sel); s=="(no saved states)"&&return
        idx=tryparse(Int,split(s,".")[1]); isnothing(idx)||load_state!(idx)
    end

    on(btn_del.clicks) do _
        sel=sv_menu.selection[]; isnothing(sel)&&return
        s=string(sel); s=="(no saved states)"&&return
        idx=tryparse(Int,split(s,".")[1]); isnothing(idx)||delete_state!(idx)
    end

    # ═══════════════════════════════════════════════════════════════════════════
    # Render loop
    # ═══════════════════════════════════════════════════════════════════════════
    upd_terms!()

    on(events(fig).tick) do _
        !running[] && return
        c=coeffs[]; isempty(c)&&return

        t_ref[] += speed[]
        T = t_ref[]

        born_density!(density, psi_field, re_ref[], im_ref[], c, T)
        clamp!(density, 0.0, Inf)
        dens_obs[] = copy(density)
        any(>(1e-15),density) && (cont_obs[]=copy(density))

        pk=maximum(density)
        if pk > peak_sm[]
            peak_sm[] = 0.7*peak_sm[] + 0.3*pk
        else
            peak_sm[] = 0.9995*peak_sm[] + 0.0005*pk
        end
        ref_max[] = max(ref_max[], peak_sm[])
        cr_obs[] = (0f0, Float32(max(ref_max[],1e-6)))

        nx,ny,nch = find_nodes(psi_field,xs)
        npos_plus[]  = [Point2f(nx[k],ny[k]) for k in eachindex(nx) if nch[k]>0]
        npos_minus[] = [Point2f(nx[k],ny[k]) for k in eachindex(nx) if nch[k]<0]

        frac = mod(T, 2π) / (2π)
        prog_obs[] = frac
        t_lbl[] = @sprintf("T = %.3f  (%.3f × 2π  |  %.1f%% of period)",
                           T, T/(2π), frac*100)
    end

    fig
end

# ─────────────────────────────────────────────────────────────────────────────
# Script entry point (ONLY runs when executing: julia wavenode.jl)
# This prevents accidental multi-window launches when you do include(...).
# ─────────────────────────────────────────────────────────────────────────────
if abspath(PROGRAM_FILE) == @__FILE__
    fig    = run_wavenode(; N_grid=300, n_max=4)
    screen = display(GLMakie.Screen(), fig)
    wait(screen)
end
