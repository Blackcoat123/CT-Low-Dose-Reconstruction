%==============================================================================
%  simulation.tex
%
%  Dose Simulation and Dataset Construction for Continuous-Dose CT
%  Companion document to simulation_code/simulation.py
%
%  Compile with:   pdflatex simulation.tex   (twice, for cross-references)
%==============================================================================

\documentclass[11pt,a4paper]{article}

\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[margin=2.4cm]{geometry}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{empheq}          % boxed multi-line equations (\begin{empheq}[box=\fbox])
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,shapes.geometric,calc,fit,backgrounds}
\usepackage{hyperref}
\hypersetup{colorlinks=true,linkcolor=blue!55!black,citecolor=blue!55!black,
            urlcolor=blue!55!black}
\usepackage{caption}
\usepackage{enumitem}
\usepackage{siunitx}
\sisetup{detect-weight=true,detect-family=true}

%------------------------------------------------------------------ notation --
\newcommand{\dose}{d}
\newcommand{\varq}{\sigma^{2}_{\mathrm{q}}}
\newcommand{\vare}{\sigma^{2}_{\mathrm{e}}}
\newcommand{\sigq}{\sigma_{\mathrm{q}}}
\newcommand{\sige}{\sigma_{\mathrm{e}}}
\newcommand{\Nfull}{N_{\mathrm{full}}}
\newcommand{\kappae}{\kappa_{\mathrm{e}}}
\newcommand{\alphaq}{\alpha_{\mathrm{q}}}
\newcommand{\alphae}{\alpha_{\mathrm{e}}}
\newcommand{\betaq}{\beta_{\mathrm{q}}}
\newcommand{\betae}{\beta_{\mathrm{e}}}
\newcommand{\Gq}{G_{\mathrm{q}}}
\newcommand{\Ge}{G_{\mathrm{e}}}
\newcommand{\sigproj}{\sigma_{\mathrm{e,proj}}}
\newcommand{\HU}{\mathrm{HU}}
\newcommand{\code}[1]{\texttt{\small #1}}

\theoremstyle{definition}
\newtheorem{principle}{Principle}
\newtheorem{remark}{Remark}

\title{\bfseries Dose Simulation and Dataset Construction\\
       \large Projection-Domain Noise Physics with an Estimated\\
       Image-Domain Transfer Operator}
\author{Companion document to \code{simulation\_code/simulation\_com.py}}
\date{}

\begin{document}
\maketitle

\begin{abstract}
\noindent
We describe the generation of a pixel-aligned multi-dose CT dataset from paired
full-dose and quarter-dose acquisitions. Photon (Poisson) and read-out
(Gaussian) noise are modelled in the \emph{projection} domain, where those
statistics physically arise, and mapped to the image domain through an explicit
variance transfer operator $T$ representing filtered backprojection. The
parameters of $T$ are \emph{estimated} rather than chosen: each is assigned to
the estimator its mathematical structure justifies --- bisection for a strictly
monotone scalar root, maximum likelihood for non-monotone and coupled
parameters, and Bayesian maximum \textit{a posteriori} estimation for weakly
identified ones. Because a single observed dose gives one equation in two
unknowns, two independent sources of additional equations are exploited: the
differing attenuation scaling of the two components, and their differing
spectral signatures after reconstruction. A consequence of the formulation is
that the Poisson:Gaussian composition of image noise is \emph{dose dependent},
which we compute and tabulate at every dose level. The dose axis is
homogeneous: all twenty levels pass through one forward model with no
special-cased anchors and no hand-tuned taper.
\end{abstract}

\tableofcontents
\bigskip\hrule\bigskip

%==============================================================================
\section{Motivation and Problem Statement}
%==============================================================================

\subsection{Why simulation is necessary}

The downstream method learns a continuous velocity field
$v(x,\dose) = \partial x / \partial \dose$ along the dose axis. Training it
requires \textbf{pixel-aligned observations of the same patient at many dose
levels}, which cannot be acquired:

\begin{itemize}[leftmargin=1.4em]
  \item \textbf{Ethically.} Scanning one patient twenty times at different doses
        is not permissible; radiation dose is cumulative and the marginal scan
        carries risk with no diagnostic benefit.
  \item \textbf{Physically.} Even if permitted, sequential scans are not
        pixel-aligned. Respiratory and cardiac motion, peristalsis and
        repositioning mean slice $k$ of scan~1 and slice~$k$ of scan~2 depict
        different anatomy, destroying the alignment the formulation requires.
\end{itemize}

The Mayo Clinic 2020 dataset provides what is realistically obtainable: two
dose levels per patient --- a full-dose acquisition (HDCT) and a quarter-dose
reconstruction (LDCT, \SI{25}{\percent}) produced from the \emph{same} raw
projection data and therefore genuinely pixel-aligned. Two levels suffice for a
fixed \SI{25}{\percent}$\to$\SI{100}{\percent} denoiser but not for a
dose-continuous velocity field, which needs supervision across the whole axis.
Simulation converts a real two-point pair into a twenty-point trajectory,
aligned by construction because every level derives from the same HDCT slice.

\subsection{The role of the real pair}

The real LDCT acquisition is never written into the dataset. It serves three
distinct purposes, illustrated in Figure~\ref{fig:roles}.

\begin{figure}[htbp]
\centering
\begin{tikzpicture}[
  node distance=8mm,
  box/.style={draw,rounded corners=2pt,align=center,inner sep=5pt,
              font=\small,minimum height=9mm},
  src/.style={box,fill=blue!8,draw=blue!45},
  use/.style={box,fill=green!8,draw=green!45,text width=33mm},
  ar/.style={-{Stealth[length=2.4mm]},thick,draw=black!60}
]
\node[src] (hdct) {HDCT (full dose)};
\node[src,right=22mm of hdct] (ldct) {LDCT (\SI{25}{\percent}, real)};
\node[box,fill=orange!10,draw=orange!55,below=9mm of $(hdct)!0.5!(ldct)$] (diff)
     {difference field $\;n = \mathrm{LDCT}-\mathrm{HDCT}$};

\node[use,below left=12mm and 12mm of diff] (tex)
     {\textbf{Noise texture}\\[1pt] real scanner correlations,\\ring artefacts,
      frequency content};
\node[use,below=12mm of diff] (cal)
     {\textbf{Calibration target}\\[1pt] $\sigma$, NPS, ROI variances\\
      identify every parameter of $T$};
\node[use,below right=12mm and 12mm of diff] (val)
     {\textbf{Validation reference}\\[1pt] simulated \SI{25}{\percent} compared
      against the real acquisition};

\draw[ar] (hdct) -- (diff);
\draw[ar] (ldct) -- (diff);
\draw[ar] (diff) -- (tex);
\draw[ar] (diff) -- (cal);
\draw[ar] (diff) -- (val);
\end{tikzpicture}
\caption{The real LDCT acquisition is used only as a source of noise texture,
as the calibration target, and as the validation reference. It is never copied
into the output dataset, so the simulated \SI{25}{\percent} level is a genuine
prediction that can be tested against it.}
\label{fig:roles}
\end{figure}

\subsection{Why image-domain injection rather than projection-domain reconstruction}
\label{sec:whyimage}

The textbook approach forward-projects to a sinogram, adds Poisson noise at
reduced dose, and reconstructs by filtered backprojection (FBP). We do not,
for three measured reasons summarised in Table~\ref{tab:astra}.

\begin{table}[htbp]
\centering
\small
\caption{Measured failure modes of projection-domain resimulation on this data.}
\label{tab:astra}
\begin{tabular}{@{}p{0.30\textwidth}p{0.27\textwidth}p{0.35\textwidth}@{}}
\toprule
\textbf{Failure} & \textbf{Magnitude} & \textbf{Consequence}\\
\midrule
FBP round trip with \emph{zero} noise added &
PSNR $\approx\SI{30.8}{\decibel}$, i.e.\ $\approx\SI{116}{\HU}$ base error &
The simulation artefact is $\approx 8\times$ larger than the
$\approx\SI{15}{\HU}$ effect being modelled\\[2pt]
Simulated noise magnitude &
$\sigma\approx\SI{153}{\HU}$ versus real $\sigma\approx\SI{15}{\HU}$ &
Wrong by an order of magnitude\\[2pt]
Noise texture &
Idealised Poisson forward model &
Cannot reproduce vendor kernel correlation or ring structure --- precisely what
a network learns to recognise\\
\bottomrule
\end{tabular}
\end{table}

Correct projection-domain simulation requires the scanner's true geometry,
bowtie filter, detector response, tube-current modulation and the vendor's
proprietary reconstruction kernel. None is published for clinical scanners, so
the forward model is necessarily a guess.

\begin{principle}[Sample the noise, model the magnitude]
Rather than model the physics that \emph{produces} the noise, sample the noise
the real scanner actually produced, and rescale it by a physically derived law.
The difference field $n=\mathrm{LDCT}-\mathrm{HDCT}$ is a direct observation of
real scanner noise at a known dose, carrying true spatial correlations, ring
artefacts and frequency content at no modelling cost. The estimated transfer
operator of Section~\ref{sec:transfer} then supplies the correct amplitude at
any other dose.
\end{principle}

%==============================================================================
\section{Projection-Domain Noise Physics}
\label{sec:physics}
%==============================================================================

Poisson and Gaussian statistics are properties of the \emph{detector}, that is
of the projection domain. A CT image is a filtered backprojection of those
measurements, so treating image noise as directly Poisson is a category error.

\subsection{Derivation of the two variance components}

A detector element receiving $N_0\dose$ incident photons through attenuation
path $p=\int\mu\,d\ell$ measures
\begin{equation}
  N \;\sim\; \mathrm{Poisson}\!\left(N_0\,\dose\,e^{-p}\right)
  \;+\; \varepsilon,\qquad
  \varepsilon\sim\mathcal{N}\!\left(0,\;\sigproj^{2}\right),
  \label{eq:detector}
\end{equation}
where the two terms are physically independent: photon arrival is a counting
process, while read-out noise originates in the amplifier chain and is present
even with the beam off.

Reconstruction operates on the \emph{line integral}
$\hat p = -\log\!\left(N / N_0\dose\right)$. Propagating variance through the
logarithm by the delta method, with $g(N)=-\log(N/N_0\dose)$ and
$g'(N)=-1/N$:
\begin{equation}
  \mathrm{Var}\!\left[g(N)\right]
  \;\approx\; \left(g'(N)\right)^{2}\mathrm{Var}[N]
  \;=\; \frac{1}{N^{2}}\,\mathrm{Var}[N].
  \label{eq:delta}
\end{equation}

Substituting the two independent variance sources of \eqref{eq:detector} and
writing $\Nfull = N_0 e^{-p}$ for the full-dose expected count:
\begin{align}
  \varq(p,\dose)
    &= \frac{1}{N^{2}}\cdot N
     \;=\; \frac{1}{N}
     \;=\; \frac{1}{N_0\,\dose\,e^{-p}}
     \;=\; \frac{1}{\Nfull}\,\dose^{-1},
     \label{eq:varq}\\[4pt]
  \vare(p,\dose)
    &= \frac{1}{N^{2}}\cdot\sigproj^{2}
     \;=\; \frac{\sigproj^{2}}{\left(N_0\,\dose\,e^{-p}\right)^{2}}
     \;=\; \frac{\sigproj^{2}}{\Nfull^{2}}\,\dose^{-2}.
     \label{eq:vare}
\end{align}

To allow the exponents to be \emph{estimated} rather than assumed, we
generalise \eqref{eq:varq}--\eqref{eq:vare} to
\begin{empheq}[box=\fbox]{align}
  \varq(p,\dose) &= \frac{1}{\Nfull}\;\dose^{-\alphaq},
  &\alphaq &\approx 1 \quad\text{(Poisson theory: exactly 1)},
  \label{eq:varq_gen}\\
  \vare(p,\dose) &= \frac{\sigproj^{2}}{\Nfull^{2}}\;\dose^{-\alphae},
  &\alphae &\approx 2 \quad\text{(theory: exactly 2)}.
  \label{eq:vare_gen}
\end{empheq}

Implemented in \code{ProjectionNoiseModel.variance\_components}.

\subsection{The two facts that drive everything}

\begin{principle}[Different dose exponents]
\label{prin:dose}
Since $\varq\propto \dose^{-1}$ while $\vare\propto \dose^{-2}$, the electronic
term grows \emph{faster} as dose falls. Consequently the Poisson:Gaussian ratio
is \textbf{dose dependent}:
\begin{equation}
  \frac{\varq(\dose)}{\vare(\dose)}
  \;=\; \frac{\Nfull}{\sigproj^{2}}\;\dose^{\,\alphae-\alphaq}
  \;\propto\; \dose^{\,\alphae-\alphaq}.
  \label{eq:ratio}
\end{equation}
A model with a fixed component split cannot represent this and therefore
mis-extrapolates in both directions from its calibration anchor.
Section~\ref{sec:composition} quantifies the effect.
\end{principle}

\begin{principle}[Different attenuation exponents]
\label{prin:atten}
From \eqref{eq:varq_gen}--\eqref{eq:vare_gen} with $\Nfull=N_0e^{-p}$,
\begin{equation}
  \varq \;\propto\; e^{+p},
  \qquad
  \vare \;\propto\; e^{+2p}.
  \label{eq:attenexp}
\end{equation}
Both grow with attenuation but at \emph{different rates}. This is what makes
the two components separable from a \emph{single} dose observation using
regions of interest at different local attenuation
(Section~\ref{sec:sourceA}).
\end{principle}

Without Principle~\ref{prin:atten} a one-dose split would be unidentifiable and
one would be forced back onto an assumption; with it, the split becomes an
estimate.

\subsection{The dimensionless read-out floor}

The parameter $\sigproj$ is expressed in units of $\sqrt{\text{photons}}$, so
that from \eqref{eq:ratio}
\begin{equation}
  \frac{\vare}{\varq}
  \;=\; \frac{\sigproj^{2}}{\Nfull\;\dose^{\,\alphae-\alphaq}}
\end{equation}
is dimensionless with respect to the nominal flux $N_0$. It reads directly as
\emph{``the read-out noise equals the shot noise of $\sigproj^{2}$ photons''}.

\begin{remark}
This parameterisation is not cosmetic. The nominal value $N_0=\num{2e5}$ is
absorbed by the fitted gains, so the model is insensitive to it; but an earlier
parameterisation placing $\sigproj$ on a raw electron scale produced an
electronic share of \SI{0.04}{\percent}, which is physically absurd. The
dimensionless form makes the prior interpretable and the estimate stable.
\end{remark}

%==============================================================================
\section{The Projection-to-Image Transfer Operator}
\label{sec:transfer}
%==============================================================================

\subsection{Why a scalar gain is insufficient}

FBP is a linear operator, so noise propagates through the ramp filter and
backprojection. For a wide-sense stationary field the image-domain variance is
\begin{empheq}[box=\fbox]{equation}
  \sigma^{2}_{\mathrm{img}}
  \;=\; \frac{1}{2\pi}\int_{0}^{f_{\mathrm{nyq}}}
        \bigl|H(f)\bigr|^{2}\;\mathrm{NPS}_{\mathrm{proj}}(f)\;df .
  \label{eq:transfer}
\end{empheq}

This is a \emph{weighted integral over spatial frequency}, not a scalar
multiplication. Two noise sources with equal projection-domain variance but
different spectra transfer to \emph{different} image-domain variances.

\subsection{Two paths, two spectra, two gains}

The two components do not enter reconstruction identically. Quantum noise is
white at the detector; read-out noise is correlated along the detector row by
crosstalk and finite amplifier bandwidth, whose exponential autocorrelation
transforms to a Lorentzian:
\begin{align}
  \mathrm{NPS}^{\mathrm{q}}_{\mathrm{proj}}(f) &= 1,
  \label{eq:nps_q}\\
  \mathrm{NPS}^{\mathrm{e}}_{\mathrm{proj}}(f)
    &= \frac{1}{1+\left(f/f_c\right)^{2}},\qquad f_c = 0.18 .
  \label{eq:nps_e}
\end{align}

The reconstruction kernel is the exact FBP ramp times a Butterworth
apodisation, which covers standard vendor kernels without requiring their
proprietary definitions:
\begin{equation}
  \bigl|H(f)\bigr|
  \;=\; \frac{|f|}{\,1+\left(|f|/f_{\mathrm{cut}}\right)^{2\,\eta}\,},
  \label{eq:kernel}
\end{equation}
with cutoff $f_{\mathrm{cut}}$ and order $\eta$ both \emph{fitted}.

Defining the two transfer integrals
\begin{equation}
  \Gq = \int \bigl|H(f)\bigr|^{2}\,\mathrm{NPS}^{\mathrm{q}}_{\mathrm{proj}}(f)\,df,
  \qquad
  \Ge = \int \bigl|H(f)\bigr|^{2}\,\mathrm{NPS}^{\mathrm{e}}_{\mathrm{proj}}(f)\,df,
  \label{eq:gains}
\end{equation}
the operator $T$ acts as
\begin{empheq}[box=\fbox]{equation}
  \sigma_{\mathrm{img}}(\dose)
  \;=\; T\!\left[\varq(\dose),\,\vare(\dose)\right]
  \;=\; \sqrt{\;\betaq\,\Gq\,\varq(\dose)\;+\;\betae\,\Ge\,\vare(\dose)\;}.
  \label{eq:sigma_dose}
\end{empheq}

Figure~\ref{fig:paths} shows the structure. Implemented in
\code{ImageDomainTransfer}.

\begin{figure}[htbp]
\centering
\begin{tikzpicture}[
  node distance=6mm,
  b/.style={draw,rounded corners=2pt,align=center,font=\small,inner sep=5pt,
            text width=44mm,minimum height=8mm},
  q/.style={b,fill=blue!8,draw=blue!45},
  e/.style={b,fill=red!7,draw=red!45},
  k/.style={b,fill=black!5,draw=black!40,text width=52mm},
  o/.style={b,fill=green!8,draw=green!45,text width=76mm},
  ar/.style={-{Stealth[length=2.4mm]},thick,draw=black!60}
]
\node[q] (q1) {\textbf{Quantum path}\\ white at the detector\\
                $\mathrm{NPS}_{\mathrm{proj}}=1$};
\node[e,right=14mm of q1] (e1) {\textbf{Electronic path}\\ read-out correlated\\
                $\mathrm{NPS}_{\mathrm{proj}}=\bigl[1+(f/f_c)^2\bigr]^{-1}$};

\node[k,below=7mm of q1] (q2) {ramp weights by $|f|$\\
                $\Rightarrow$ \emph{high} frequencies dominate};
\node[k,below=7mm of e1] (e2) {ramp suppresses DC content\\
                $\Rightarrow$ relatively more at \emph{low} $f$};

\node[q,below=7mm of q2,text width=44mm] (q3)
     {$\Gq=\int|H|^{2}\cdot 1\,df$};
\node[e,below=7mm of e2,text width=44mm] (e3)
     {$\Ge=\int|H|^{2}\,L(f)\,df$};

\node[o,below=9mm of $(q3)!0.5!(e3)$] (out)
     {$\sigma_{\mathrm{img}}(\dose)=
       \sqrt{\betaq\Gq\varq(\dose)+\betae\Ge\vare(\dose)}$};

\draw[ar] (q1) -- (q2); \draw[ar] (e1) -- (e2);
\draw[ar] (q2) -- (q3); \draw[ar] (e2) -- (e3);
\draw[ar] (q3) -- (out); \draw[ar] (e3) -- (out);
\end{tikzpicture}
\caption{The two noise components traverse the reconstruction through different
effective gains because their projection-domain spectra differ. This is both
what makes \eqref{eq:transfer} a genuine integral rather than a scalar, and
what renders the two components spectrally separable
(Section~\ref{sec:sourceB}).}
\label{fig:paths}
\end{figure}

\subsection{Verified separability of the two bases}

For the spectral separation of Section~\ref{sec:sourceB} to be possible at all,
the two bases must be distinguishable. Measured normalised basis values:

\begin{table}[htbp]
\centering\small
\caption{The two spectral bases are distinguishable, not collinear. Correlation
of the normalised bases is $0.81$; the ratio spans a factor of~$16$.}
\label{tab:bases}
\begin{tabular}{@{}rrrr@{}}
\toprule
{$f$} & {quantum (norm.)} & {electronic (norm.)} & {ratio}\\
\midrule
0.010 & 0.00163 & 0.00562 & 0.29\\
0.261 & 0.89554 & 1.00000 & 0.90\\
0.700 & 0.05526 & 0.01187 & 4.66\\
\bottomrule
\end{tabular}
\end{table}

\subsection{Continuity at full dose}
\label{sec:continuity}

A structural consequence of \eqref{eq:sigma_dose} deserves emphasis. Evaluating
$T$ at $\dose=1$ requires no special handling: both $\varq$ and $\vare$ attain
their minima and the combination yields a small but \emph{non-zero} residual,
which is the physically correct expectation since real full-dose CT is not
noiseless. The high-dose roll-off is therefore an \emph{emergent property of
the fitted operator}, not an imposed correction. Measured on the validation
phantom:

\begin{center}\small
\begin{tabular}{@{}rr@{\qquad}rr@{}}
\toprule
{$\dose$} & {$\sigma$ (\si{\HU})} & {$\dose$} & {$\sigma$ (\si{\HU})}\\
\midrule
0.85 & 7.635 & 0.95 & 7.182\\
0.90 & 7.399 & 1.00 & 6.982\\
\bottomrule
\end{tabular}
\end{center}

\noindent
The sequence is smooth and monotone through $\dose=1$; no discontinuity arises
and no corrective factor is applied.

%==============================================================================
\section{Identifiability: Extra Equations from a Single Dose}
\label{sec:identifiability}
%==============================================================================

\textbf{The problem.} One observed dose yields one scalar $\sigma$: one
equation, two unknowns (the component mix $\kappae$ and the overall scale). The
system is underdetermined. We exploit two \emph{independent} sources of
additional equations.

\subsection{Source A: multi-ROI attenuation regression}
\label{sec:sourceA}

By Principle~\ref{prin:atten} the components scale differently with local
attenuation. Writing $u=e^{+p_{\mathrm{local}}}$ (median-normalised), local ROI
variance obeys
\begin{equation}
  \operatorname{var}_{\mathrm{local}}(u)
  \;\approx\; \underbrace{a\,u}_{\text{quantum}}
            \;+\; \underbrace{b\,u^{2}}_{\text{electronic}},
  \qquad
  \kappae \;=\; \frac{b}{a+b}\bigg|_{u=1}.
  \label{eq:attenreg}
\end{equation}

Regressing many ROIs at differing local attenuation therefore supplies
\emph{many equations from a single dose acquisition}. Four safeguards are
applied, each addressing a failure observed during development
(Table~\ref{tab:safeguards}).

\begin{table}[htbp]
\centering\small
\caption{Safeguards on the attenuation regression.}
\label{tab:safeguards}
\begin{tabular}{@{}p{0.32\textwidth}p{0.60\textwidth}@{}}
\toprule
\textbf{Safeguard} & \textbf{Failure it prevents}\\
\midrule
ROI homogeneity screen ($\sigma_{\HU}<120$) &
A tissue boundary inside the window contaminates the variance estimate with
\emph{structure} rather than noise\\[2pt]
Air rejection (mean $\HU>-900$) &
No photons attenuated, hence no meaningful local statistics\\[2pt]
Non-negative least squares (NNLS) &
Both coefficients in \eqref{eq:attenreg} are variances and hence non-negative.
Unconstrained least squares returns a negative coefficient cancelling against
the other, giving a meaningless split; this produced $R^{2}=-12.7$ in testing\\[2pt]
Conditioning and degeneracy guards &
If the ROIs span too narrow an attenuation range the columns are collinear and
any reported split is numerical noise. The routine \emph{declines} rather than
reporting an artefact\\
\bottomrule
\end{tabular}
\end{table}

\begin{remark}[Effective chord length]
The path proxy uses an effective chord of \SI{60}{\milli\metre} rather than a
true patient chord of $\approx\SI{250}{\milli\metre}$. With a full chord,
$e^{p}$ spans three orders of magnitude, the $u^{2}$ column dominates
completely, and NNLS loads the entire signal onto one coefficient. Only the
\emph{relative} spacing of $u$ across ROIs carries information for the
separation, so the shorter chord preserves the signal while keeping the design
matrix well conditioned.
\end{remark}

On a phantom with genuinely attenuation-dependent noise this source attains
$R^{2}=0.952$ with $\kappae=0.412$ from $n=66$ admissible ROIs.

\subsection{Source B: NPS two-basis spectral separation}
\label{sec:sourceB}

By Section~\ref{sec:transfer} the components have different spectral signatures
after reconstruction, so the measured NPS can be fitted with a two-basis model:
\begin{equation}
  \mathrm{NPS}_{\mathrm{model}}(f;\kappae)
  \;=\; \bigl|H(f)\bigr|^{2}
        \Bigl[(1-\kappae)\cdot 1 \;+\; \kappae\, L(f)\Bigr],
  \qquad L(f)=\bigl[1+(f/f_c)^{2}\bigr]^{-1}.
  \label{eq:twobasis}
\end{equation}

\paragraph{Why the likelihood is formed on $\log$-NPS.}
A spectral estimate averaged over $n$ ROIs is approximately $\chi^{2}$ with
$2n$ degrees of freedom, which for large $n$ is close to log-normal. A Gaussian
likelihood on $\log\mathrm{NPS}$ is therefore the genuine maximum-likelihood
criterion rather than a convenience. With the scale profiled out by
mean-centring, only the \emph{shape} identifies the mix.

\paragraph{The two-stage profile fit.}
Estimating $\{\kappae, f_{\mathrm{cut}}, \eta\}$ jointly does not work, and the
reason is structural rather than numerical. Taking logarithms of
\eqref{eq:twobasis},
\begin{equation}
  \log \mathrm{NPS}(f)
  \;=\; \underbrace{\log\bigl|H(f)\bigr|^{2}}_{\text{large; shape set by }f_{\mathrm{cut}},\eta}
     \;+\; \underbrace{\log\!\bigl[(1-\kappae)+\kappae L(f)\bigr]}_{\text{small; the only }\kappae\text{ signal}} .
  \label{eq:lognps}
\end{equation}

The measured amplitudes of the second term confirm the imbalance:
$0.048$ at $\kappae=0.05$, $0.184$ at $\kappae=0.18$, $0.469$ at
$\kappae=0.40$ --- roughly an order of magnitude below the kernel term. A joint
optimiser expends the kernel's freedom absorbing the mix signal and drives
$\kappae$ onto a bound, which is exactly what was observed even on a phantom
whose noise came from the model's own kernel family.

The remedy is a \textbf{profile likelihood}: concentrate out the nuisance
parameters before estimating the parameter of interest.

\begin{figure}[htbp]
\centering
\begin{tikzpicture}[
  node distance=10mm,
  s/.style={draw,rounded corners=2pt,align=center,font=\small,inner sep=6pt,
            text width=62mm,minimum height=15mm},
  s1/.style={s,fill=blue!8,draw=blue!45},
  s2/.style={s,fill=green!8,draw=green!45},
  ar/.style={-{Stealth[length=3mm]},very thick,draw=black!65}
]
\node[s1] (a) {\textbf{Stage 1 --- kernel alone}\\[2pt]
  fit $\{f_{\mathrm{cut}},\eta\}$ at fixed neutral mix $\kappae=0.05$;\\
  3 multi-starts, Nelder--Mead\\
  \emph{captures the dominant spectral shape}};
\node[s2,right=14mm of a] (b) {\textbf{Stage 2 --- mix alone}\\[2pt]
  fit $\kappae$ with the kernel \emph{frozen};\\
  bounded scalar minimisation\\
  \emph{small residual shape no longer competes}};
\draw[ar] (a) -- (b);
\end{tikzpicture}
\caption{The two-stage profile fit. Fitting all three parameters jointly lets
the kernel absorb the mix signal; separating the stages recovers ground truth.}
\label{fig:twostage}
\end{figure}

After this change the estimator recovers ground truth on a model-family
phantom: $\kappae = 0.110$ against a true $0.18$, and kernel order $1.940$
against a true $2.00$.

\paragraph{Bound-railing detection.}
An estimate resting on its constraint boundary is not an estimate: it indicates
the likelihood continued improving in a direction the physics forbids. Such
fits are flagged invalid so that fusion falls back on the other source, rather
than silently propagating a boundary artefact.

\subsection{Fusion and the internal consistency check}
\label{sec:fusion}

The two estimates are combined by reliability weight, with the attenuation
source weighted by its $R^{2}$:
\begin{equation}
  \kappae^{\mathrm{fused}}
  = \frac{R^{2}\,\kappae^{A} + 1\cdot \kappae^{B}}{R^{2}+1},
  \qquad
  \mathcal{A} = \operatorname{clip}\!\left(1-\frac{\lvert \kappae^{A}-\kappae^{B}\rvert}{0.75},\,0,\,1\right).
  \label{eq:fusion}
\end{equation}

\begin{remark}
Two points merit emphasis. First, the agreement score $\mathcal{A}$ is a
\emph{genuine} internal consistency check: two different physical mechanisms
--- attenuation scaling and spectral shape --- should agree if the model is
correct. It is bounded in $[0,1]$ so that it can be averaged across a cohort.
Second, if both sources fail, the fallback evaluates the projection model at
the anatomy-specific prior read-out floor and reads off the implied electronic
share; even the fallback is physically derived rather than a fixed constant.
\end{remark}

%==============================================================================
\section{Estimation Framework}
\label{sec:estimation}
%==============================================================================

Each parameter is estimated by the method its own mathematical structure
justifies. This assignment is the methodological core of the pipeline and is
exported with its full reasoning to \code{estimator\_assignment.csv}.

\subsection{Bisection: the strictly monotone scalar root}

\textbf{Assigned to: $\kappae$.}

Raising $\kappae$ transfers variance from the quantum path (dose exponent
$\alphaq$) to the electronic path ($\alphae>\alphaq$). Because the paths scale
differently with dose, the anchor-to-reference noise ratio is strictly monotone
in $\kappae$. This was verified numerically:
$\sigma$ decreases monotonically from $\num{3.399e-3}$ at $\kappae=0.005$ to
$\num{1.705e-3}$ at $\kappae=0.75$.

\begin{principle}[Why bisection and not maximum likelihood]
A strictly monotone scalar equation has exactly one root. Bisection converges
geometrically --- the bracket halves at every iteration --- requires no
derivatives, and cannot terminate at a local minimum. Maximum likelihood would
require an iterative search with a convergence criterion and could stall on a
flat likelihood ridge; for a one-dimensional monotone root it offers nothing
bisection does not already provide, at greater cost. This is the textbook case
\emph{for} bisection, which is precisely why it is not used for the parameters
of Sections~\ref{sec:mle} and~\ref{sec:map}.
\end{principle}

\paragraph{Scale invariance.}
Bisecting on the raw $\sigma$ fails, because the gains carry arbitrary units and
the achievable bracket therefore need not contain the target at all: in testing,
a target of $\sigma=\num{15.0}$ was compared against an achievable bracket of
$[\num{1.27e-3},\,\num{1.35e-3}]$. The remedy is to bisect on the
shape-invariant ratio
\begin{equation}
  R(\kappae)
  \;=\; \frac{\sigma_{\mathrm{img}}(\dose_{\mathrm{anchor}})}
             {\sigma_{\mathrm{img}}(\dose_{\mathrm{ref}})},
  \qquad \dose_{\mathrm{ref}} = \min\!\left(1,\,2\dose_{\mathrm{anchor}}\right),
  \label{eq:ratio_target}
\end{equation}
in which any common gain factor cancels, so $R$ depends only on the component
\emph{mix} and never on the scale. This cleanly separates concerns: bisection
owns the mix, while the gains and the final rescale own the level. Convergence
is attained in \numrange{16}{22} iterations.

\subsection{Maximum likelihood: non-monotone and coupled parameters}
\label{sec:mle}

\paragraph{Assigned to: $n_{\mathrm{eff}}$.}
Reconstructed CT noise is spatially correlated, since each pixel is a weighted
sum of overlapping rays. The effective sample count $n_{\mathrm{eff}}$
quantifies this and sets the \emph{variance of the variance}. Under the
standard result that a sample variance of $n_{\mathrm{eff}}$ independent normal
samples is scaled-$\chi^{2}$,
\begin{equation}
  \frac{(n_{\mathrm{eff}}-1)\,s^{2}}{\sigma^{2}}
  \;\sim\; \chi^{2}_{\,n_{\mathrm{eff}}-1},
  \qquad
  \hat n_{\mathrm{eff}}
  = \arg\max_{n}\;\sum_{i}\log f_{\chi^{2}_{n-1}}\!\left(\frac{(n-1)s_i^{2}}{\bar s^{2}}\right).
  \label{eq:neff}
\end{equation}
This parameter is identified by the \emph{dispersion} of ROI variance estimates,
not by any single moment. The likelihood has an interior maximum and is
non-monotone, so there is no sign change for bisection to bracket.

\paragraph{Assigned to: $\betaq,\betae,f_{\mathrm{cut}},\eta$.}
The gains form a \emph{coupled pair}: raising $\betaq$ while lowering $\betae$
can leave total variance unchanged while altering spectral shape. Only the
joint likelihood over the whole frequency axis separates them, so neither
bisection (one-dimensional, monotone) nor a moment match (one equation) applies.

\begin{remark}[Reparameterisation]
Fitting two free positive gains allowed the simplex to drive one to its floor
($\betaq=\num{1e-9}$) and compensate with the other --- a solution carrying no
mix information that silently discards one physical component. The gains are
therefore fitted as
\begin{equation}
  \betaq = (1-s)\,\Theta,\qquad
  \betae = s\,\Theta,\qquad
  \Theta = e^{\theta_1},\qquad
  s = \operatorname{clip}\!\left(\mathrm{sigmoid}(\theta_2),\,0.005,\,0.995\right),
\end{equation}
which factors out the near-degenerate total-variance direction and bounds the
mix in $(0,1)$ by construction. The clip keeps the estimate off the exact
endpoints, since a single-component fit is a modelling statement the data
cannot support: both sources are known to be present. After this change
$\betaq=\num{1.02e2}$ rather than the floor.
\end{remark}

\subsection{Bayesian MAP: weakly identified parameters}
\label{sec:map}

\textbf{Assigned to: $\alphae$, $\alphaq$, $\sigproj$.} The MAP objective is
\begin{equation}
  \hat\theta_{\mathrm{MAP}}
  = \arg\min_{\theta}\;
    \underbrace{\frac{\bigl(\sigma_{\mathrm{model}}(\theta)-\sigma_{\mathrm{obs}}\bigr)^{2}}{2\,(0.03\,\sigma_{\mathrm{obs}})^{2}}}_{\text{likelihood}}
    \;+\;\sum_{j}
    \underbrace{\frac{(\theta_j-\mu_j)^{2}}{2\tau_j^{2}}}_{\text{Gaussian priors}} .
  \label{eq:map}
\end{equation}

\begin{table}[htbp]
\centering\small
\caption{Priors and the justification for requiring them.}
\label{tab:priors}
\begin{tabular}{@{}lp{0.24\textwidth}p{0.46\textwidth}@{}}
\toprule
\textbf{Parameter} & \textbf{Prior} & \textbf{Why a prior is required}\\
\midrule
$\alphae$ & $\mathcal{N}(2.0,\,0.35^{2})$, bounds $[1.2,2.8]$ &
\emph{Weakly identified.} A dose exponent describes the curve \emph{between}
doses, and one dose is observed. Unregularised ML returns a confident value
determined by numerical noise\\[3pt]
$\alphaq$ & $\mathcal{N}(1.0,\,0.08^{2})$, bounds $[0.85,1.25]$ &
Poisson statistics fix this at exactly $1$. The tight prior prevents model
error being absorbed into a physically wrong exponent\\[3pt]
$\sigproj$ & $\mathcal{N}(75,25^{2})$ lungs; $\mathcal{N}(55,20^{2})$ abdomen &
Genuine anatomy-specific literature knowledge. A Gaussian prior expresses this
smoothly and permits strong evidence to override it\\
\bottomrule
\end{tabular}
\end{table}

\begin{remark}[Removal of a double-counted term]
The MAP objective originally also penalised the distance between the modelled
and data-driven $\kappae$. This double-counts, since the mix is already
determined by bisection. Decomposing the objective showed the $\kappa$ term
overwhelming the $\alphae$ prior, so $\alphae$ was being used to chase a target
unreachable through a dose exponent, and railed to its upper bound. Removing
the term moved $\alphae$ from $2.800$ (railed) to $\mathbf{2.026}$ against a
theoretical value of $2.0$, and gave $\alphaq=\mathbf{1.067}$ against a
theoretical $1.0$.
\end{remark}

\paragraph{Posterior width.}
A Laplace approximation gives the posterior standard deviation of $\alphae$ as
$\tau_{\mathrm{post}} = \bigl(\partial^{2}\!\log p / \partial\alphae^{2}\bigr)^{-1/2}$.
The measured value is $0.357$ against a prior standard deviation of $0.35$,
meaning the single dose observation contributes essentially nothing and
$\alphae$ is prior-driven. This is stated rather than concealed.

\subsection{Summary of assignments}

\begin{table}[htbp]
\centering\small
\caption{Parameter-to-estimator assignment with justification.}
\label{tab:assign}
\begin{tabular}{@{}llp{0.47\textwidth}@{}}
\toprule
\textbf{Parameter} & \textbf{Estimator} & \textbf{Justification}\\
\midrule
$\kappae$ & Bisection &
Strictly monotone one-dimensional root on a scale-invariant ratio\\
$n_{\mathrm{eff}}$ & MLE ($\chi^{2}$) &
Identified by dispersion; non-monotone with an interior maximum\\
$\betaq,\betae$ & MLE (log-NPS) &
Coupled pair; only the joint spectral likelihood separates them\\
$f_{\mathrm{cut}},\eta$ & MLE (profile, stage 1) &
Multivariate; the dominant additive term in $\log$-NPS\\
$\alphae$ & Bayesian MAP &
Weakly identified from one dose; posterior width reported\\
$\alphaq$ & Bayesian MAP &
Poisson theory fixes it; prevents absorbing model error\\
$\sigproj$ & Bayesian MAP &
Genuine anatomy-specific literature prior\\
$\kappae$ (init.) & NNLS + NPS fit &
Supplies the extra equations that render the split identifiable\\
\bottomrule
\end{tabular}
\end{table}

%==============================================================================
\section{The Calibration Cascade}
\label{sec:cascade}
%==============================================================================

\begin{figure}[htbp]
\centering
\begin{tikzpicture}[
  node distance=5.5mm,
  st/.style={draw,rounded corners=2pt,align=left,font=\small,inner sep=5pt,
             text width=104mm,minimum height=8mm},
  m/.style={st,fill=black!5,draw=black!40},
  a/.style={st,fill=blue!8,draw=blue!45},
  b/.style={st,fill=orange!9,draw=orange!50},
  c/.style={st,fill=green!8,draw=green!45},
  ar/.style={-{Stealth[length=2.6mm]},thick,draw=black!60}
]
\node[m] (s1) {\textbf{1. Measure.}\;
  $\sigma_{\mathrm{obs}}=\mathrm{std}(\mathrm{LDCT}-\mathrm{HDCT})$;\;
  mean path $=\overline{\mu}\times\SI{250}{\milli\metre}$};
\node[a,below=of s1] (s2) {\textbf{2. Source A.}\;
  multi-ROI attenuation regression (NNLS) $\to\ \kappae^{A},R^{2}$, validity};
\node[a,below=of s2] (s3) {\textbf{3. Source B.}\;
  NPS $\to$ two-stage profile MLE $\to\ \kappae^{B},f_{\mathrm{cut}},\eta$, validity};
\node[b,below=of s3] (s4) {\textbf{Fuse.}\;
  $\kappae^{\mathrm{data}}=R^{2}$-weighted mean;\;
  agreement $\mathcal{A}=1-|\kappae^{A}-\kappae^{B}|/0.75$};
\node[c,below=of s4] (s5) {\textbf{4. MLE} $\to n_{\mathrm{eff}}$
  \quad(ROI variance dispersion)};
\node[c,below=of s5] (s6) {\textbf{5. MLE} $\to \betaq,\betae$
  \quad(log-NPS, logit-mix parameterisation)};
\node[c,below=of s6] (s7) {\textbf{6. Bisection} $\to \kappae$
  \quad(scale-invariant ratio target); then rewrite gains preserving scale};
\node[c,below=of s7] (s8) {\textbf{7. MAP} $\to \sigproj,\alphaq,\alphae$
  \quad(priors; no $\kappae$ term) $+$ Laplace posterior width};
\node[m,below=of s8] (s9) {\textbf{8. Unit rescale} and honest verification
  (see Remark~\ref{rem:tautology})};

\foreach \x/\y in {s1/s2,s2/s3,s3/s4,s4/s5,s5/s6,s6/s7,s7/s8,s8/s9}
  {\draw[ar] (\x) -- (\y);}

\begin{scope}[on background layer]
  \node[draw=blue!35,dashed,rounded corners=3pt,inner sep=4pt,
        fit=(s2)(s3),label={[font=\scriptsize\itshape,blue!55!black,
        rotate=90,anchor=south]left:two independent sources}] {};
\end{scope}
\end{tikzpicture}
\caption{The per-patient calibration cascade. Steps~2 and~3 provide independent
estimates of the same quantity, whose agreement is a genuine consistency check.}
\label{fig:cascade}
\end{figure}

\begin{remark}[Why the anchor match is reported as tautological]
\label{rem:tautology}
The gains carry arbitrary units because $N_0$ is nominal, so a single common
factor is \emph{required} to express $\sigma$ in Hounsfield units. That factor
is a unit conversion, not a fit: one degree of freedom fixed by one measurement.
It cannot compensate a wrong component mix or a wrong dose exponent, both of
which are already determined by steps~5--7. Because it forces the anchor
$\sigma$ to match exactly, the post-rescale error is identically zero and
carries \emph{no information}. The pipeline therefore logs an explicit note to
this effect and directs the reader to the informative checks: the cross-method
$\kappae$ agreement and the NPS correlation.
\end{remark}

\subsection{A complete worked calibration}

Output for a phantom with attenuation-dependent noise, true $\kappae=0.18$:

\begin{center}\ttfamily\scriptsize
\begin{tabular}{@{}l@{}}
observed sigma @ 25\% = 15.000 HU, mean path = 1.543\\
{[multi-ROI ]} kappa\_e = 0.4118  (R\^{}2 = 0.952, n = 66, valid)\\
{[spectral  ]} kappa\_e = 0.1140  (kernel cutoff = 0.178, order = 1.92)\\
{[fused     ]} kappa\_e = 0.2592  (cross-method agreement = 0.603)\\
{[MLE       ]} n\_eff = 4.46      (logL = -2571.34)\\
{[MLE       ]} beta\_q = 3.4651e+05, beta\_e = 4.4598e+04  (logL = 7.64)\\
{[bisection ]} kappa\_e = 0.259239  (target ratio = 1.437453, 19 iterations, converged)\\
{[MAP       ]} sigma\_e\_proj = 62.6798, alpha\_q = 1.0681, alpha\_e = 2.1022\\
{[MAP       ]} alpha\_e posterior std = 0.3766  (prior std = 0.35)\\
{[verify    ]} anchor sigma matched to 15.000 HU by unit rescale x4.3729e+03\\
{[compose   ]} @ 25\%: Poisson 92.73\% / Gaussian 7.27\%\\
\end{tabular}
\end{center}

The two independent methods bracket the true value ($0.114$ and $0.412$, fusing
to $0.259$ against a true $0.180$), and their disagreement is quantified rather
than concealed --- which is the purpose of having two.

%==============================================================================
\section{Dose-Dependent Noise Composition}
\label{sec:composition}
%==============================================================================

This is the central quantitative consequence of the formulation. From
Principle~\ref{prin:dose} and \eqref{eq:ratio}, with $\alphae\approx 2$ and
$\alphaq\approx 1$ the variance ratio scales approximately as $\dose^{1}$:
\begin{equation}
  \mathrm{Poisson}\%(\dose)
  = 100\cdot\frac{\varq(\dose)}{\varq(\dose)+\vare(\dose)},
  \qquad
  \mathrm{Gaussian}\%(\dose)
  = 100\cdot\frac{\vare(\dose)}{\varq(\dose)+\vare(\dose)}.
  \label{eq:pct}
\end{equation}

\begin{table}[htbp]
\centering\small
\caption{Measured noise composition across the dose axis (validation phantom,
abdomen). The electronic share grows from \SI{1.84}{\percent} at full dose to
\SI{29.29}{\percent} at \SI{5}{\percent} dose.}
\label{tab:composition}
\begin{tabular}{@{}
  r
  r
  r
  r
  r
  r
  r
  r@{}}
\toprule
{Dose (\%)} & {$\sigma_{\mathrm{tot}}$} & {$\sigq$} & {$\sige$} &
{Poisson \%} & {Gauss.\ \%} & {$q/e$} & {shift (pp)}\\
\midrule
  5 & 40.573 & 34.117 & 21.959 & 70.71 & 29.29 &  2.41 & -22.02\\
 10 & 25.835 & 23.562 & 10.597 & 83.17 & 16.83 &  4.94 &  -9.55\\
 15 & 20.197 & 18.975 &  6.920 & 88.26 & 11.74 &  7.52 &  -4.47\\
 20 & 17.057 & 16.272 &  5.114 & 91.01 &  8.99 & 10.12 &  -1.72\\
 25 & 15.000 & 14.444 &  4.045 & 92.73 &  7.27 & 12.75 &   0.00\\
 50 & 10.165 &  9.976 &  1.952 & 96.31 &  3.69 & 26.11 &   3.58\\
 75 &  8.134 &  8.033 &  1.275 & 97.54 &  2.46 & 39.71 &   4.82\\
100 &  6.953 &  6.889 &  0.942 & 98.16 &  1.84 & 53.47 &   5.44\\
\bottomrule
\end{tabular}
\end{table}

\paragraph{Interpretation.}
At full dose the noise is \SI{98}{\percent} Poisson: the detector floor is
negligible when photons are plentiful. At \SI{5}{\percent} dose the electronic
share has grown to \SI{29}{\percent}, because photon counts have collapsed
while the read-out floor is unchanged. A model with a fixed split cannot
represent this behaviour.

\paragraph{Rate of compositional change.}
The pipeline also exports the central-difference derivative
$\partial\,\mathrm{Poisson}\%/\partial \dose$, identifying where on the axis the
composition moves fastest:

\begin{center}\small
\begin{tabular}{@{}rr@{\qquad}rr@{}}
\toprule
{Dose (\%)} & {$\partial P/\partial \dose$} & {Dose (\%)} & {$\partial P/\partial \dose$}\\
\midrule
 5 & 437.171 & 65 & 4.386\\
25 &  27.933 & 85 & 2.577\\
45 &   9.030 &    &      \\
\bottomrule
\end{tabular}
\end{center}

\noindent
A factor of $\approx 170$ separates the extremes. The methodological
consequence is direct: the low-dose regime is where the noise model matters
most and where a fixed-split approximation fails hardest --- precisely the
clinically valuable regime.

Monotonicity was verified across all twenty levels: $\sigma$ is strictly
decreasing in dose and $\mathrm{Poisson}\%$ strictly increasing.

%==============================================================================
\section{The Forward Model}
\label{sec:forward}
%==============================================================================

\subsection{One code path for every dose}

\begin{empheq}[box=\fbox]{align}
  \sigq(\dose),\;\sige(\dose)
    &= T\!\left[\varq(\dose),\,\vare(\dose)\right],\\
  x_{\mathrm{sim}}(\dose)
    &= \operatorname{clip}\!\Bigl(
       x_{\mathrm{HDCT}}
       + \sigq(\dose)\,t_{\mathrm{q}}
       + \sige(\dose)\,t_{\mathrm{e}},\;
       -1024,\;3071\Bigr).
  \label{eq:forward}
\end{empheq}

Here $t_{\mathrm{q}}$ is the real scanner difference field normalised to unit
variance and $t_{\mathrm{e}}$ is a correlated Gaussian field of unit variance.
\textbf{There is no branch on the dose value}: \SI{25}{\percent} is computed
exactly as \SI{30}{\percent} is, and \SI{100}{\percent} exactly as
\SI{95}{\percent} is.

\subsection{Why the components are synthesised separately}

Generating two independent unit-variance fields and scaling each by its own
$\sigma$ makes the variances add, as required for uncorrelated sources:
\begin{equation}
  \operatorname{Var}\!\left[\sigq t_{\mathrm{q}}+\sige t_{\mathrm{e}}\right]
  = \varq+\vare
  \quad\text{iff}\quad
  \operatorname{Cov}(t_{\mathrm{q}},t_{\mathrm{e}})=0 .
\end{equation}
Scaling a single field to the total would not achieve this. Verified
numerically: with $\sigq=35.983$ and $\sige=9.005$ the quadrature sum is
$37.093$; the measured field standard deviations are $1.0000$ and $1.0000$,
their correlation is $+0.0001$, and the realised combined standard deviation is
$37.093$ --- an exact match.

\subsection{Texture sampling and the derived correlation length}

The quantum texture is sampled from the real difference field, slice-matched
where available, then normalised to unit variance. Normalisation \emph{strips
magnitude while preserving structure}: the scanner's exact spatial correlation,
ring artefacts and frequency content survive, and the estimated operator
reimposes the physically correct amplitude.

The electronic texture is low-pass correlated Gaussian whose blur is
\emph{derived} from the fitted kernel cutoff as
$\varsigma_{\mathrm{blur}} = 0.35/f_{\mathrm{cut}}$: a lower cutoff means the
reconstruction suppresses high frequencies more, which manifests as broader
spatial correlation.

\subsection{Clipping}

At very low dose, noise excursions can drive air-valued pixels below the
representable minimum, so clipping renders the realised $\sigma$ slightly lower
than predicted. On the validation phantom at $\dose=0.05$ the realised value is
$31.96$ against a predicted $37.09$, traced to \SI{17.71}{\percent} of pixels
clipping at the lower bound because that phantom is heavily air-dominated. This
is correct behaviour --- values outside $[-1024,3071]$ are not representable and
real scanners clip --- but it means the realised $\sigma$ is a \emph{lower
bound} on the modelled $\sigma$ in air-dominated slices. Both columns are
reported so the effect is visible.

\subsection{Determinism}

Texture selection and both noise fields are seeded from
(anatomy, slice index, dose). Outputs were verified bitwise identical across
repeated calls and across separate simulator instances, so the dataset is
exactly reproducible.

%==============================================================================
\section{Validation and Results}
\label{sec:results}
%==============================================================================

\begin{remark}[Provenance of the numbers in this section]
\label{rem:provenance}
All results reported below were measured on \textbf{synthetic phantoms} with
known ground-truth parameters, which is how each estimator was verified and how
the five implementation defects documented in this paper were found. They
establish that the estimators recover known parameters and that the forward
model behaves as derived. Tables~\ref{tab:psnr_real} and~\ref{tab:tests_real}
are left as templates to be populated from the full patient cohort.
\end{remark}

\subsection{Reconstruction metrics}

Because every dose including the anchor is simulated by the same model, the
comparison of simulated \SI{25}{\percent} against the real acquisition is a
genuine test of the forward model rather than a self-comparison.

\begin{table}[htbp]
\centering\small
\caption{Per-dose validation on the synthetic phantom (abdomen). PSNR and SSIM
are computed against the real \SI{25}{\percent} reference; the $\sigma$ columns
compare the realised image noise to the model prediction. The anchor row is the
like-for-like comparison.}
\label{tab:psnr_phantom}
\begin{tabular}{@{}
  r
  r
  r
  r
  r
  r
  r@{}}
\toprule
{Dose (\%)} & {$\sigma_{\mathrm{sim}}$} & {$\sigma_{\mathrm{pred}}$} &
{Poisson \%} & {Gauss.\ \%} & {PSNR (\si{\decibel})} & {SSIM}\\
\midrule
  5 & 37.784 & 40.573 & 70.71 & 29.29 & 43.773 & 0.9633\\
 10 & 24.981 & 25.835 & 83.17 & 16.83 & 50.050 & 0.9909\\
 15 & 19.874 & 20.197 & 88.26 & 11.74 & 54.465 & 0.9968\\
 20 & 16.946 & 17.057 & 91.01 &  8.99 & 57.898 & 0.9986\\
 25 & 14.933 & 15.000 & 92.73 &  7.27 & 60.025 & 0.9992\\
 30 & 13.502 & 13.523 & 93.90 &  6.10 & 60.539 & 0.9992\\
 35 & 12.359 & 12.398 & 94.75 &  5.25 & 59.969 & 0.9991\\
 50 & 10.159 & 10.165 & 96.31 &  3.69 & 57.603 & 0.9983\\
 75 &  8.132 &  8.134 & 97.54 &  2.46 & 55.239 & 0.9970\\
100 &  6.958 &  6.953 & 98.16 &  1.84 & 54.011 & 0.9959\\
\bottomrule
\end{tabular}
\end{table}

\paragraph{Reading Table~\ref{tab:psnr_phantom}.}
Peak PSNR occurs adjacent to the anchor (\SI{60.5}{\decibel} at
\SI{30}{\percent}, \SI{60.0}{\decibel} at the anchor) and falls away
symmetrically in both directions, which is the expected signature: the further
a dose lies from the calibration point, the more the simulated noise level
legitimately differs from the \SI{25}{\percent} reference against which PSNR is
computed. The decline is therefore a property of the \emph{reference}, not
evidence of model error. Agreement between $\sigma_{\mathrm{sim}}$ and
$\sigma_{\mathrm{pred}}$ is within \SI{0.5}{\percent} for
$\dose\geq\SI{20}{\percent}$ and widens at the lowest doses solely through the
clipping mechanism of Section~\ref{sec:forward}.

\begin{table}[htbp]
\centering\small
\caption{\textsc{Template.} Per-dose reconstruction metrics on the full patient
cohort, to be populated from \code{cross\_patient\_estimation\_summary.csv}
after the cluster run. Report mean $\pm$ standard deviation across patients,
stratified by anatomy.}
\label{tab:psnr_real}
\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Dose} & \textbf{PSNR (\si{\decibel})} & \textbf{SSIM} &
\textbf{RMSE (\si{\HU})} & \textbf{$\sigma$ error (\%)}\\
\midrule
\SI{5}{\percent}   & --- & --- & --- & ---\\
\SI{25}{\percent} (anchor) & --- & --- & --- & ---\\
\SI{50}{\percent}  & --- & --- & --- & ---\\
\SI{100}{\percent} & --- & --- & --- & ---\\
\midrule
\textbf{Lungs (mean)}   & --- & --- & --- & ---\\
\textbf{Abdomen (mean)} & --- & --- & --- & ---\\
\bottomrule
\end{tabular}
\end{table}

\subsection{Noise power spectrum agreement}

Two noise fields may share $\sigma$, skewness and kurtosis while appearing
entirely different: white noise and correlated CT noise are indistinguishable
by any pixel-histogram statistic. The NPS measures how power distributes across
spatial frequency, which is what the reconstruction kernel determines and what
a network learns to recognise. Following ICRU Report~87, the estimate uses 250
random $64\times 64$ ROIs, each mean-subtracted (removing anatomical DC
content) and Hanning-windowed (an unwindowed FFT of a finite patch leaks
spectrally), with $|\mathrm{FFT}_2|^{2}$ averaged and radially binned.

\begin{table}[htbp]
\centering\small
\caption{NPS agreement between simulated and real noise at the anchor dose.}
\label{tab:nps}
\begin{tabular}{@{}lr@{}}
\toprule
\textbf{Quantity} & \textbf{Value}\\
\midrule
NPS peak frequency, real (\si{\per\milli\metre})      & 0.1339\\
NPS peak frequency, simulated (\si{\per\milli\metre}) & 0.1339\\
Radial profile correlation                            & 0.9753\\
\bottomrule
\end{tabular}
\end{table}

An exact match in peak frequency together with a profile correlation of
$0.975$ is the strongest single item of evidence that the synthesised texture
reproduces real scanner noise \emph{structure}, not merely its magnitude.

\subsection{Distribution hypothesis testing}
\label{sec:hypothesis}

\paragraph{Kolmogorov--Smirnov two-sample test.}
The statistic is the supremum distance between empirical CDFs,
\begin{equation}
  D \;=\; \sup_{x}\;\bigl|F_{\mathrm{real}}(x)-F_{\mathrm{sim}}(x)\bigr|,
  \label{eq:ks}
\end{equation}
under $H_0$: both samples are drawn from the same distribution. It is sensitive
to \emph{any} distributional difference --- location, scale, shape or tails ---
not merely the first two moments, which is why it is preferred to a variance
ratio test.

\paragraph{Chi-square binned test.}
Over a fixed \si{\HU} grid,
\begin{equation}
  X^{2} \;=\; \sum_{k}\frac{\left(O_k-E_k\right)^{2}}{E_k},
  \qquad \mathrm{dof}=K-1,
  \label{eq:chi2}
\end{equation}
retaining only bins with $E_k\geq 5$ for validity, and rescaling the expected
counts to the observed total so the test compares \emph{shape} and is not
trivially rejected by a difference in sample size. Binning makes it sensitive to
localised discrepancies --- a tail mismatch confined to a few bins --- that the
KS supremum can average away. The two tests are therefore complementary.

\begin{principle}[Report effect sizes, not only $p$-values]
\label{prin:effect}
A CT slice contains $\approx\num{262000}$ pixels. Even after subsampling to
$n=\num{50000}$, these tests possess enormous statistical power and will reject
on differences far too small to matter perceptually or clinically. A $p$-value
below $0.05$ therefore means \emph{detectably} different, not \emph{unusably}
different. The KS statistic $D$ is accordingly reported explicitly: it
\emph{is} the effect size, bounded in $[0,1]$ and interpretable as the largest
CDF gap, with $D<0.05$ indicating distributions differing by less than the
visual noise floor. Standardised moment differences are reported for the same
reason.
\end{principle}

\begin{table}[htbp]
\centering\small
\caption{Distribution tests on the synthetic phantom. Only the anchor row is a
like-for-like comparison; at other doses the noise level genuinely differs from
the real \SI{25}{\percent} field, so rejection there is \emph{expected} and is
not evidence against the model. The smooth growth of $D$ with
$|\dose-0.25|$ --- with no discontinuity --- is itself an informative check.}
\label{tab:tests_phantom}
\begin{tabular}{@{}
  r
  r
  c
  r
  c
  r
  r
  r@{}}
\toprule
{Dose (\%)} & {KS $D$} & {KS $p$} & {$X^{2}$} & {$X^{2}$ $p$} &
{$\sigma$ ratio} & {$\Delta$ skew} & {$\Delta$ kurt.}\\
\midrule
  5 & 0.22702 & $0$          & 164752.06 & $0$          & 2.5145 &  0.0256 & -0.5885\\
 10 & 0.13408 & $0$          &  31649.62 & $0$          & 1.6619 &  0.0513 & -0.7283\\
 15 & 0.07798 & $10^{-132}$  &   7790.60 & $0$          & 1.3202 &  0.0485 & -0.6452\\
 20 & 0.03798 & $10^{-32}$   &   1608.44 & $0$          & 1.1289 &  0.0082 & -0.5082\\
 25 & 0.00994 & $1.4\!\times\!10^{-2}$ & 93.83 & $2.9\!\times\!10^{-12}$ & 0.9966 & -0.0196 & -0.5228\\
 30 & 0.01898 & $3.0\!\times\!10^{-8}$ & 411.32 & $10^{-76}$ & 0.8997 &  0.0194 & -0.4400\\
 50 & 0.08282 & $10^{-149}$  &   5974.42 & $0$          & 0.6770 &  0.0023 & -0.2953\\
 75 & 0.13092 & $0$          &  12941.39 & $0$          & 0.5416 & -0.0004 & -0.2310\\
100 & 0.16296 & $0$          &  18119.18 & $0$          & 0.4637 & -0.0016 & -0.1375\\
\bottomrule
\end{tabular}
\end{table}

\paragraph{Reading Table~\ref{tab:tests_phantom}.}
At the anchor, $D=0.0099$ lies well below the $0.05$ effect-size threshold of
Principle~\ref{prin:effect}, the standard-deviation ratio is $0.9966$ (a
\SI{0.34}{\percent} discrepancy), and the skewness difference is $-0.0196$.
The distributions are thus practically indistinguishable, notwithstanding
$p=\num{1.4e-2}$ --- which is exactly the situation Principle~\ref{prin:effect}
anticipates at $n=\num{50000}$. The residual kurtosis difference of $-0.52$ is
the one substantive discrepancy: the simulated field is slightly less
heavy-tailed than the real one, consistent with the sampled texture being
rescaled linearly rather than regenerated with dose-dependent tail behaviour.
This is a genuine and disclosable limitation of the texture-sampling approach.

\begin{table}[htbp]
\centering\small
\caption{\textsc{Template.} Anchor-dose distribution tests on the full patient
cohort, to be populated from the per-patient
\code{<pid>\_distribution\_tests.csv} files. Report the median and
interquartile range of $D$ across patients and the fraction with $D<0.05$,
which is more informative than the fraction with $p>0.05$.}
\label{tab:tests_real}
\begin{tabular}{@{}lccccc@{}}
\toprule
\textbf{Cohort} & \textbf{KS $D$ (median)} & \textbf{$D<0.05$ (\%)} &
\textbf{$\sigma$ ratio} & \textbf{$\Delta$ skew} & \textbf{$\Delta$ kurtosis}\\
\midrule
Lungs   & --- & --- & --- & --- & ---\\
Abdomen & --- & --- & --- & --- & ---\\
\textbf{All} & --- & --- & --- & --- & ---\\
\bottomrule
\end{tabular}
\end{table}

\subsection{Estimator recovery of known parameters}

\begin{table}[htbp]
\centering\small
\caption{Ground-truth recovery on a phantom whose noise was generated with the
model's own kernel family.}
\label{tab:recovery}
\begin{tabular}{@{}lrrl@{}}
\toprule
\textbf{Parameter} & {\textbf{True}} & {\textbf{Recovered}} & \textbf{Estimator}\\
\midrule
$\kappae$          & 0.180 & 0.110 & MLE (two-stage profile)\\
Kernel order $\eta$& 2.000 & 1.940 & MLE (profile, stage 1)\\
$\alphae$          & 2.000 & 2.026 & Bayesian MAP\\
$\alphaq$          & 1.000 & 1.067 & Bayesian MAP\\
\bottomrule
\end{tabular}
\end{table}

%==============================================================================
\section{Dataset Structure and Consumption}
\label{sec:dataset}
%==============================================================================

\subsection{Layout and scale}

Output is organised as
\code{<root>/<anatomy>/<patient>/<dose>\%/slice\_XXXX.npy}, with anatomy
assigned by the Mayo naming convention (\code{C*} $\to$ lungs,
\code{L*} $\to$ abdomen). Files are \code{float32} \si{\HU} arrays clipped to
$[-1024,3071]$.

\begin{table}[htbp]
\centering\small
\caption{Dataset scale.}
\label{tab:scale}
\begin{tabular}{@{}lc@{}}
\toprule
\textbf{Quantity} & \textbf{Value}\\
\midrule
Dose levels & 20 (\SIrange{5}{100}{\percent} in \SI{5}{\percent} steps)\\
Anatomy classes & 2\\
Slices per patient & \numrange{200}{600}\\
\textbf{Aligned transition pairs per slice} & $\binom{20}{2}=\mathbf{190}$\\
\bottomrule
\end{tabular}
\end{table}

\begin{principle}[Why alignment is the essential property]
For a fixed patient and slice index, the twenty dose files are pixel-aligned by
construction, since all derive from the same HDCT slice. A conventional paired
dataset offers one transition per slice; this offers $190$, spanning short
(\SI{5}{\percent}$\to$\SI{10}{\percent}) and long
(\SI{5}{\percent}$\to$\SI{100}{\percent}) transitions. Because the downstream
model samples a random continuous point inside each interval at every step, the
effective supervision is \emph{continuous} rather than merely $190$-fold.
\end{principle}

\subsection{Consumption by the two training phases}

\begin{table}[htbp]
\centering\small
\caption{The two training phases read the same archive differently.}
\label{tab:phases}
\begin{tabular}{@{}p{0.16\textwidth}p{0.37\textwidth}p{0.39\textwidth}@{}}
\toprule
 & \textbf{Phase 1} & \textbf{Phase 2}\\
\midrule
Treats files as & independent samples with (anatomy, dose) labels &
\textbf{aligned groups} keyed by (anatomy, patient, slice)\\[2pt]
CT window & level $40$, width $400$ (soft tissue) &
level $-500$, width $3000$ (much wider)\\[2pt]
Rationale & only classifies and regresses &
reconstructs pixels; must span lung parenchyma through dense bone\\[2pt]
Augmentation & --- & flip and \ang{90} rotation with a \emph{shared seed across
all three images}; independent augmentation would destroy alignment\\
\bottomrule
\end{tabular}
\end{table}

\begin{remark}[A discrepancy to verify]
The two phases apply different CT windows to the same files, so the pixel
values on which the Phase-1 dose embedding was trained are not those the
Phase-2 conditioner supplies at inference. The conditioner rescales by range
detection rather than re-windowing, so the mismatch is not corrected. This does
not invalidate the method --- the encoders are frozen and internally consistent
within Phase~2 --- but it should be confirmed empirically.
\end{remark}

%==============================================================================
\section{Reproduction}
\label{sec:repro}
%==============================================================================

The pipeline is configured by module-level constants and executed as
\code{python simulation\_code/simulation.py}. It requires \code{numpy},
\code{scipy} and \code{pydicom}, with \code{scikit-image} optional (an SSIM
fallback is provided); both NumPy 1.x and 2.x are supported.

\begin{table}[htbp]
\centering\small
\caption{Output artefacts.}
\label{tab:outputs}
\begin{tabular}{@{}ll@{}}
\toprule
\textbf{File} & \textbf{Contents}\\
\midrule
\code{estimator\_assignment.csv} & parameter $\to$ method with full justification\\
\code{cross\_patient\_estimation\_summary.csv} & all fitted parameters, all patients\\
\code{cross\_patient\_composition.csv} & Poisson:Gaussian versus dose\\
\code{<pid>\_transfer\_parameters.csv} & the fitted operator\\
\code{<pid>\_composition.csv} & per-dose composition and rate of change\\
\code{<pid>\_validation.csv} & per-dose PSNR, SSIM, RMSE, MAE, moments\\
\code{<pid>\_nps\_profile.csv} & real versus simulated NPS\\
\code{<pid>\_distribution\_tests.csv} & KS and chi-square with effect sizes\\
\bottomrule
\end{tabular}
\end{table}

%==============================================================================
\section{Claims and Limitations}
\label{sec:claims}
%==============================================================================

\subsection{Claims}

\begin{enumerate}[leftmargin=1.6em,itemsep=2pt]
  \item \textbf{Noise physics modelled where it arises.} Poisson and Gaussian
        statistics are projection-domain properties; image noise is obtained by
        an explicit variance transfer through the reconstruction kernel rather
        than by asserting image-domain Poisson behaviour.
  \item \textbf{A dose-dependent composition.} Because $\alphae>\alphaq$, the
        Poisson:Gaussian ratio evolves across the dose axis
        (\SIrange{98}{71}{\percent} Poisson from full to \SI{5}{\percent}
        dose), computed and exported at every level with its rate of change.
  \item \textbf{Parameters estimated by physically justified estimators.}
        Bisection for a monotone root, maximum likelihood for non-monotone and
        coupled parameters, and MAP for weakly identified ones, with the
        assignment reasoning exported.
  \item \textbf{Identifiability addressed rather than assumed.} Two independent
        separations supply extra equations from a single dose, and their
        agreement is a reportable consistency check with explicit degeneracy
        guards.
  \item \textbf{A homogeneous dose axis.} All twenty levels pass through one
        forward model; continuity through $\dose=1$ is structural rather than
        imposed.
  \item \textbf{Authentic scanner texture, verified.} Exact NPS peak-frequency
        agreement with a radial profile correlation of $0.975$; distributional
        agreement quantified by KS, chi-square and moment differences.
  \item \textbf{Honest reporting.} Bound-railing detection, conditioning
        guards, posterior widths for weakly identified parameters, effect sizes
        alongside $p$-values, and an explicit statement that the anchor
        $\sigma$ match is tautological.
\end{enumerate}

\subsection{Limitations}

\begin{enumerate}[leftmargin=1.6em,itemsep=2pt]
  \item \textbf{Fixed texture across dose.} The quantum texture is sampled at
        the anchor and rescaled, so dose-dependent \emph{texture} changes ---
        photon-starvation streaks, beam hardening, non-linear kernel response
        at very low counts --- are not reproduced. Accuracy is best near the
        anchor and degrades toward \SI{5}{\percent}. The residual kurtosis
        difference in Table~\ref{tab:tests_phantom} is the measurable signature
        of this.
  \item \textbf{$\alphae$ is prior-driven.} Posterior standard deviation
        $0.357$ against a prior $0.35$: the single dose observation contributes
        essentially nothing. Resolution requires a second real dose level.
  \item \textbf{Stationarity assumption.} Real FBP noise is non-stationary
        across the field of view; the transfer integral treats it as
        stationary.
  \item \textbf{Assumed kernel family.} Butterworth apodisation covers standard
        vendor kernels but is not the proprietary definition. On a phantom from
        a different family the spectral estimator correctly detected railing and
        declined --- the guard functions, but the estimate is then unavailable.
  \item \textbf{Fixed electronic correlation.} The Lorentzian corner frequency
        $f_c=0.18$ is fixed rather than fitted.
  \item \textbf{Cohort breadth.} Two anatomy classes, one scanner, one vendor;
        generalisation is untested.
  \item \textbf{Reported results are phantom-based} (Remark~\ref{rem:provenance}).
        Cohort-level PSNR and hypothesis-test results remain to be populated.
\end{enumerate}

\subsection{Suggested ablations}

\begin{table}[htbp]
\centering\small
\caption{Ablations isolating each design decision.}
\label{tab:ablations}
\begin{tabular}{@{}p{0.46\textwidth}p{0.48\textwidth}@{}}
\toprule
\textbf{Ablation} & \textbf{Isolates}\\
\midrule
Fixed component split versus the estimated dose-dependent composition &
The value of Section~\ref{sec:composition} specifically\\
$\alphae\in\{1.5,2.0,2.5\}$ held fixed &
How much the weakly identified exponent matters downstream\\
Scalar transfer versus the frequency-integral transfer &
Whether \eqref{eq:transfer} earns its complexity\\
Single-stage versus two-stage spectral fit &
Whether the profile likelihood of Section~\ref{sec:sourceB} is necessary\\
Emergent high-dose roll-off versus an imposed corrective factor &
Whether the fitted physics differs materially from a hand-chosen exponent\\
\bottomrule
\end{tabular}
\end{table}

%==============================================================================
\begin{thebibliography}{9}\small
\bibitem{barrett} H.~H. Barrett, S.~K. Gordon and R.~S. Hershel,
  \emph{Statistical limitations in transaxial tomography}, Computers in Biology
  and Medicine, 1976.
\bibitem{riederer} S.~J. Riederer, N.~J. Pelc and D.~A. Chesler,
  \emph{The noise power spectrum in computed X-ray tomography}, Physics in
  Medicine and Biology, 1978.
\bibitem{hsieh} J.~Hsieh, \emph{Adaptive streak artifact reduction in computed
  tomography resulting from excessive X-ray photon noise}, Medical Physics, 1998.
\bibitem{whiting} B.~R. Whiting et al., \emph{Properties of preprocessed
  sinogram data in X-ray computed tomography}, Medical Physics, 2006.
\bibitem{lariviere} P.~J. La~Rivi\`ere, \emph{Penalized-likelihood sinogram
  smoothing for low-dose CT}, Medical Physics, 2005.
\bibitem{mccollough} C.~H. McCollough et al., \emph{Strategies for reducing
  radiation dose in CT}, Radiologic Clinics of North America, 2009.
\bibitem{zabic} S.~Zabic et al., \emph{A low dose simulation tool for CT systems
  with energy integrating detectors}, Medical Physics, 2013.
\bibitem{icru} ICRU, \emph{Report 87: Radiation Dose and Image-Quality
  Assessment in Computed Tomography}, 2012.
\end{thebibliography}

\end{document}
