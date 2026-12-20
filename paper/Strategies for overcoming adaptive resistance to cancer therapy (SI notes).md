**Note S1 \- Dimensional analysis and optimal control of the negative feedback loop model**

The model has eight parameters ($\alpha ,\ {\beta }_{1},\ {\beta }_{2},\ \mu ,\ {c}_{1},\ {c}_{2},\ {u}_{min},\ {u}_{max}$) plus the horizon $T$. Rescaling states and time collapses these to a few dimensionless groups. We map out the different regimes of this model and infer the corresponding optimal policies.

Recall the model is:  
$\dot{A}=\alpha (\mu -B)$  
$\dot{B}={\beta }_{1}uA-{\beta }_{2}B$  
$\dot{C}=C\ \cdot ({c}_{1}-{c}_{2}h(\mu -B))$  
where $h(x)={x}^{+},x,\ or\ {x}^{2}$.  
$u$ is dimensionless, ${u}_{max}=1$ defines the off-treatment, and ${u}_{min}$ is the inhibition of ${\beta }_{1}$.  
**Rescaling the states**  
Scale B and A by their steady-state values (at u \= 1):  
$\tilde{B}:=\frac{B}{\mu }$, $\tilde{A}:=\frac{A{\beta }_{1}}{{\beta }_{2}\mu }$  
Then  
$\frac{d}{dt}\tilde{A}=\frac{{\beta }_{1}}{{\beta }_{2}\mu }\cdot \alpha (\mu -\mu \tilde{B})=\frac{\alpha {\beta }_{1}}{{\beta }_{2}}(1-\tilde{B})$  
$\frac{d}{dt}\tilde{B}=\frac{1}{\mu }({\beta }_{1}u\tilde{A}\cdot \frac{{\beta }_{2}\mu }{{\beta }_{1}}-{\beta }_{2}\mu \tilde{B})={\beta }_{2}(u\tilde{A}-\tilde{B})$  
**Rescaling time**  
To get a single parameter, we rescale time:  
$\tau :={\beta }_{2}t$  
Then  
$t=\frac{\tau }{{\beta }_{2}}$,  
$\frac{d}{d\tau }\tilde{A}=\frac{1}{{\beta }_{2}}\cdot \frac{d}{dt}\tilde{A}$  
Writing $'$ for $\frac{d}{d\tau }$:  
$\tilde{A}'=q(1-\tilde{B})$  
$\tilde{B}'=u\tilde{A}-\tilde{B}$  
$\tilde{A}(0)=1$, $\tilde{B}(0)=1$  
with a single dimensionless parameter  
$q=\frac{\alpha {\beta }_{1}}{{{\beta }_{2}}^{2}}$  
So, the A, B system has one parameter $q$. It is directly related to the damping of the system. You can see this by computing eigenvalues of the linearized system (or by “projecting” the system onto a one-dimensional equation for B, which maps to a mass-on-a-spring system, Note S2).  
Linearize the system around $\tilde{A}=1$, $\tilde{B}=1$ (assume $u={u}_{max}=1$):  
$J=\left[{{}_{u}^{0}{}_{-1}^{-1}\ \ }\right]$ \= $\left[{{}_{1}^{0}{}_{-1}^{-1}\ \ }\right]$  
The characteristic polynomial is:  
$P(\lambda )=-\lambda (-1-\lambda )-(-q)={\lambda }^{2}+\lambda +q$  
The eigenvalues are:  
${\lambda }_{1,2}=\frac{-1\pm \sqrt{1-4q}}{2}$  
When $q>\frac{1}{4}$, the eigenvalues are complex: the system oscillates, and there is an overshoot as the system adapts to therapy. When $q<\frac{1}{4}$, both eigenvalues are real and negative: the system is overdamped and relaxes without overshoot ($q=\frac{1}{4}$ is the critically damped boundary).  
The relaxation time is determined by the slowest eigenvalue, i.e. $\frac{1}{\min\limits_{}|Re(\lambda )|}$. For the underdamped case ($q>\frac{1}{4}$), both eigenvalues have $|Re(\lambda )|=\frac{1}{2}$, so the relaxation time is $2$. For the real case ($q<\frac{1}{4}$), the smaller eigenvalue satisfies:  
$\min\limits_{}|Re(\lambda (q))|=|\frac{-1+\sqrt{1-4q}}{2}|=\frac{1-\sqrt{1-4q}}{2}$  
We want to compare systems with different damping that relax on a similar timescale. So we rescale time again according to the relaxation time of the A, B system. Namely, we rescale by  
${\tau }_{r}(q)=\frac{1}{\min\limits_{}|Re(\lambda (q))|}$  
So:  
$\hat{t}=\frac{\tau }{{\tau }_{r}(q)}$  
We get:  
$\frac{d}{d\hat{t}}\tilde{A}={\tau }_{r}(q)\cdot q(1-\tilde{B})$  
$\frac{d}{d\hat{t}}\tilde{B}={\tau }_{r}(q)\cdot (u\tilde{A}-\tilde{B})$

**Rescaling the growth function**  
All three forms share the structure g(B) \= c1 − c2 h(μ − B), with h(x) \= x\+, x, or x2.  
Plugging in B̃ gives h(μ − μB̃) \= μk h(1 − B̃), where k is the exponent of h. We move μk into c2:  
c̃2 := c2μk  
That is, c̃2 \= c2μ for g1, g2 and c̃2 \= c2μ2 for g3.  
g(B) \= c1 − c̃2 h(1 − B̃)  
Rescale the tumor growth function the same way to get t̂ time units:  
dC/dt̂ \= (τr(q)/β2)·dC/dt \= (τr(q)/β2)·C·(c1 − c̃2 h(1 − B̃)) \= C·(τr(q)c1/β2 − (τr(q)c̃2/β2) h(1 − B̃))  
Define two dimensionless parameters  
ρ := τr(q)c1/β2  
ρκ := τr(q)c̃2/β2  
So:  
κ \= (β2/(τr(q)c1))·(τr(q)c̃2/β2) \= c̃2/c1  
dC/dt̂ \= C·(ρ − ρκ h(1 − B̃))  
ρ is the tumor growth rate when B is at steady state. κ sets the strength of the drug. For example, if κ \= 2 then when B̃ \= 0 we get a net tumor shrink rate of ρ − 2ρ \= −ρ.  
Overall, we work with the new rescaled system (dropping tildes and hats to simplify notation):  
Ȧ \= τr(q)·q(1 − B)  
Ḃ \= τr(q)·(uA − B)  
Ċ \= C·(ρ − κρ h(1 − B))  
A(0) \= 1,    B(0) \= 1  
The rescaled model therefore depends only on q, ρ, κ and umin (with umax \= 1), together with the rescaled horizon T̂ \= β2T/τr(q). In these time units the slowest linear mode of the A, B system decays at rate 1 for every q, so q changes the damping without changing the relaxation timescale.  
**The optimal control problem**  
Because dC/dt \= C·g(B), the log fold-change of the tumor over the horizon is the time integral of its growth rate:  
ln(C(T)/C(0)) \= ∫0T g(B) dt \= ρT − ρκ∫0T h(1 − B) dt.  
With ρ, κ \> 0, minimizing the tumor size at time T is therefore equivalent to maximizing ∫0T h(1 − B) dt, which depends only on the A, B system. The optimal control does not depend on ρ or κ, which only set the resulting fold-change, and the tumor shrinks over the horizon if and only if κ \> T/∫0T h(1 − B) dt. This removes C from the state, and we solve  
minimize  J\[u\] \= −∫0T h(1 − B) dt  
subject to  Ȧ \= τr(q)·q(1 − B),  Ḃ \= τr(q)·(uA − B),  A(0) \= B(0) \= 1,  u(t) ∈ \[umin, umax\].  
**Pontryagin's maximum principle**  
The Hamiltonian is the running cost plus each state equation multiplied by its costate:  
H(A, B, u, λ) \= −h(1 − B) \+ λ1τr(q)q(1 − B) \+ λ2τr(q)(uA − B).  
Along an optimal trajectory, the control minimizes H at every time. Only the term λ2τr(q)uA contains u, and A \> 0, so H is linear in u and the minimizing control is bang-bang, determined by the sign of the switching function σ \= λ2A:  
u\* \= umax if σ \< 0,    u\* \= umin if σ \> 0\.  
When σ stays at zero over an interval, this rule does not determine u, and the optimal control can take an intermediate value that holds A at a constant level. For low q, the numerical solutions approximate this by switching rapidly between umin and umax; the time-averaged control is the chattering strategy derived in Note S4. Figure S2 shows the optimal controls for each q and form of h.  
The costates satisfy  
λ̇1 \= −∂H/∂A \= −τr(q)uλ2,  
λ̇2 \= −∂H/∂B \= d/dB\[h(1 − B)\] \+ τr(q)(qλ1 \+ λ2),  
with λ1(T) \= λ2(T) \= 0, because the objective has no terminal cost. The derivative in the second equation depends on the form of h: for the one-sided form, h(x) \= x\+, it is −1 for B \< 1 and 0 for B \> 1; for the linear form, h(x) \= x, it is −1; and for the quadratic form, h(x) \= x2, it is −2(1 − B).  
The state equations run forward from t \= 0 and the costate equations backward from t \= T, so the necessary conditions form a two-point boundary-value problem. Methods (Optimal control analysis) describes how we solved it numerically.  
**Numerical details**  
The control is stored on a uniform time grid, and the states and costates were integrated with a fixed-step fourth-order Runge–Kutta scheme (compiled with Numba), with the control at each half-step taken as the average of its values at the two neighboring grid points. For the integral feedback model the grid had max(20·\|λ\|max·T \+ 1, 1000\) points, where \|λ\|max is the largest eigenvalue magnitude of the rescaled system under umin or umax (1,000 to 19,699 points across the values of q); for the IFFL (Note S7) it had max(20·max(r, 1/r)·T \+ 1, 1000\) points. The objective and the tumor fold-change were computed by trapezoidal integration along the grid. Initial controls were drawn independently at every grid point from a uniform distribution on \[umin, umax\], with random seeds 0 to 19\. Control updates were damped (Methods) until the bang-bang control was unchanged for three consecutive iterations; the control was then set to it directly, and the run was considered converged if the bang-bang condition disagreed with the control only at grid points adjacent to switching times. Otherwise, the damped updates resumed. Constant treatment, shown for comparison in Figures S2 and S3, was integrated with SciPy's solve\_ivp, using the Radau method when the ratio of the real parts of the eigenvalues exceeded 10 (q ≤ 0.1, or r \= 0.01 and 100\) and RK45 otherwise, with relative and absolute tolerances of 10−7 and 10−9.  
For the integral feedback model, the run from seed 0 fell short of the best of the 20 runs by up to 10% for the one-sided and quadratic forms of h. For the linear form, all initial controls reached the same objective (to within 1% at q \= 100). At q \= 0.01, the best controls hold A at 1.42 (one-sided h) and 1.49 (quadratic h), close to the analytic values of √2 and 1.5 (Note S4). All 300 runs converged.

**Note S2: Integral feedback model can be mapped to a mass-on-a-spring**  
We start with the integral feedback model:  
$\dot{A}=\alpha (\mu -B)$  
$\dot{B}={\beta }_{1}A-{\beta }_{2}B$  
Taking the second derivative of $B$:  
$\ddot{B}={\beta }_{1}\dot{A}-{\beta }_{2}\dot{B}={\beta }_{1}\alpha (\mu -B)-{\beta }_{2}\dot{B}$  
Rewriting:  
$\ddot{B}={-\beta }_{1}\alpha (B-\mu )-{\beta }_{2}\dot{B}$  
We get:

* ${\beta }_{1}\alpha$ is the spring constant (stiffness)  
* ${\beta }_{2}$ is the damping coefficient

With treatment u scaling β₁, the stiffness is αβ₁u, so treatment changes the stiffness but not the equilibrium, B \= μ. The damping ratio is ζ \= β₂/(2√(αβ₁u)) \= 1/(2√(qu)), with q \= αβ₁/β₂². After a step change in u, B therefore oscillates around μ when qu \> 1/4 and returns to μ without overshoot when qu \< 1/4.

**Proportional-integral feedback: the calcium model**  
The calcium regulation model of Figure S6 combines proportional and integral feedback:  
P \= k₀(R₀ − Ca)    (1)  
dCa/dt \= k₁P \+ k₂D − V\_cl    (2)  
dD/dt \= k₃P    (3)  
Substituting P from Eq. 1 into Eqs. 2 and 3 gives  
dCa/dt \= k₀k₁(R₀ − Ca) \+ k₂D − V\_cl,    dD/dt \= k₀k₃(R₀ − Ca).  
Because the rate constants, R₀ and V\_cl are constant, differentiating the first equation with respect to t gives  
d²Ca/dt² \= −k₀k₁·dCa/dt \+ k₂·dD/dt,  
and substituting dD/dt from above gives  
d²Ca/dt² \+ k₀k₁·dCa/dt \+ k₀k₂k₃·Ca \= k₀k₂k₃·R₀.

The calcium dynamics therefore behave as a damped spring with spring constant k \= k₀k₂k₃ and damping coefficient c \= k₀k₁, oscillating around Ca \= R₀. The integral feedback through vitamin D sets the spring constant, and the proportional feedback through PTH sets the damping.

**Note S3 \- Necessary and sufficient condition for resonant Therapy in a minimal integral feedback model**

Figure 2 displays an adaptive control strategy that blows up a minimal integral feedback model by precisely switching between a hard and soft spring. Here we formally specify when it’s possible to do so. The integral feedback model was:  
$$\dot{A}=α(μ-B)$$  
$$\dot{B}={\beta }_{1}A-{\beta }_{2}B$$  
The model is equivalent to a mass-on-a-spring system. Take the time derivative of $B$ equation and substitute the $A$ equation:  
$$\ddot{B}+{\beta }_{2}\dot{B}+{\beta }_{1}α(B-μ)=0$$  
Now substitute $y=B-μ$  
$$\ddot{y}+{\beta }_{2}\dot{y}+{\beta }_{1}αy=0$$  
The term ${\beta }_{2}$ corresponds with the spring damping, and ${\beta }_{1}\alpha$ with the spring constant. Define the following constants:  
$${\beta }_{2}=2γ$$  
$${\beta }_{1}α={{\omega }_{0}}^{2}$$  
$$\ddot{y}+2γ\dot{y}+{{\omega }_{0}}^{2}y=0$$  
The eigenvalues of the system are given by the solutions of the characteristic equation:  
$${\lambda }^{2}+2γλ+{{\omega }_{0}}^{2}=0$$  
$${\lambda }_{1,2}=-γ±i\sqrt{{{\omega }_{0}}^{2}-{\gamma }^{2}}$$  
When the model is not damped ($\gamma =0$), we get a constant amplitude oscillation with frequency ${\omega }_{0}$. In the damped setting we get an exponential decay rate $\gamma$ and oscillation frequency ${\omega }_{d}=\sqrt{{{\omega }_{0}}^{2}-{\gamma }^{2}}$. This system has a solution of the form:  
$$y(t)=a⋅{e}^{-γt}\cos ({\omega }_{d}t+ϕ)$$  
Its velocity is given by:  
$$\dot{y}(t)=-γa{e}^{-γt}\cos ({\omega }_{d}t+ϕ)-{\omega }_{d}a{e}^{-γt}\sin ({\omega }_{d}t+ϕ)$$  
$$=-a{e}^{-γt}[γ\cos ({\omega }_{d}t+ϕ)+{\omega }_{d}\sin ({\omega }_{d}t+ϕ)]$$  
During one half-cycle the mass starts with zero velocity at a peak amplitude ${A}_{n}$, it’s then pulled towards the equilibrium by the hard spring, when it reaches the equilibrium point we switch to a soft spring until the mass stops at ${A}_{n+1}$. We show when there’s a constant $c$ such that $\frac{{A}_{n+1}}{{A}_{n}}>c>1$, ensuring an exponential blowup of the amplitude.

Denote by ${\omega }_{d,h},{\omega }_{d,s}$ the damped frequencies of the hard and soft springs respectively. Let ${a}_{0},{\phi }_{0}$ be the constants for the first segment under the hard spring. At $t=0$ we have, $y(0)={A}_{n}$, so ${A}_{n}={a}_{0}\cos ({\phi }_{0})$, and $\dot{y}(0)=0$, so $\gamma \cos ({\phi }_{0})+{\omega }_{d,h}\sin ({\phi }_{0})=0$ and ${\phi }_{0}={\tan }^{-1}(-\gamma /{\omega }_{d,h})$. 

Denote the time the mass passes through the equilibrium as ${t}_{1}$. At ${t}_{1}$ we have ${a}_{0}{e}^{-\gamma {t}_{1}}\cos ({\omega }_{d,h}{t}_{1}+{\phi }_{0})=0$. So ${t}_{1}=\frac{\pi }{2{\omega }_{d,h}}-\frac{{\phi }_{0}}{{\omega }_{d,h}}$. For weak damping (${\omega }_{0,h}>>\gamma$) the term ${\phi }_{0}$ approaches zero and ${t}_{1}$ approaches a quarter period of the undamped oscillator, ${t}_{1}\approx \frac{{T}_{h}}{4}=\frac{\pi }{2{\omega }_{0,h}}$.

At ${t}_{1}$ we switch to the soft spring. Let ${a}_{1},{\phi }_{1}$ be the parameters for this segment. We now have $y({t}_{1})=0$, so $\cos ({\omega }_{d,s}{t}_{1}+{\phi }_{1})=0$ so ${\phi }_{1}=\frac{\pi }{2}-{\omega }_{d,s}{t}_{1}$. The velocity at ${t}_{1}$ is given by the equation for the hard spring. We use it to compute ${a}_{1}$:$-{a}_{0}{e}^{-\gamma {t}_{1}}[\gamma \cos ({\omega }_{d,h}{t}_{1}+{\phi }_{0})+{\omega }_{d,h}\sin ({\omega }_{d,h}{t}_{1}+{\phi }_{0})]=-{a}_{1}{e}^{-\gamma {t}_{1}}[\gamma \cos ({\omega }_{d,s}{t}_{1}+{\phi }_{1})+{\omega }_{d,s}\sin ({\omega }_{d,s}{t}_{1}+{\phi }_{1})]$   
We know that at ${t}_{1}$, we have ${\omega }_{i}{t}_{1}+{\phi }_{i}=\pi /2$ for both models so we get ${a}_{0}{\omega }_{d,h}={a}_{1}{\omega }_{d,s}$ and ${a}_{1}={a}_{0}\frac{{\omega }_{d,h}}{{\omega }_{d,s}}$.   
The mass proceeds under the dynamics of the soft spring, until it stops at a new amplitude:   
${A}_{n+1}={a}_{1}{e}^{-\gamma {t}_{2}}\cos ({\omega }_{d,s}{t}_{2}+{\phi }_{1})$.   
Where ${t}_{2}=\tau +{t}_{1}$. To compute $\tau$ we use the conditions for zero velocity:  
$$\gamma \cos ({\omega }_{d,s}τ+{\omega }_{d,s}{t}_{1}+{\phi }_{1})+{\omega }_{d,s}\sin ({\omega }_{d,s}τ+{\omega }_{d,s}{t}_{1}+{\phi }_{1})=0$$  
So   
$$\frac{\sin ({\omega }_{d,s}τ+\frac{\pi }{2})}{\cos ({\omega }_{d,s}τ+\frac{\pi }{2})}=\tan ({\omega }_{d,s}τ-\frac{\pi }{2})=\frac{-γ}{{\omega }_{d,s}}$$  
Where we shift tan by $\pi$ to fix the ${\tan }^{-1}$ returning negative time.  
$$τ=\frac{\pi }{2{\omega }_{d,s}}+\frac{{\tan }^{-1}(-γ/{\omega }_{d,s})}{{\omega }_{d,s}}$$  
Again, we get a term that approaches a quarter period of the undamped oscillator for weak damping $\gamma <<{\omega }_{0}$. 

Overall:  
$$\frac{{A}_{n+1}}{{A}_{n}}=\frac{{a}_{1}{e}^{-γ{t}_{2}}\cos ({\omega }_{s}τ+\frac{\pi }{2})}{{a}_{0}\cos ({\phi }_{0})}$$  
Now we apply:  
$$\cos ({\phi }_{0})=\cos ({\tan }^{-1}(\frac{-γ}{{\omega }_{h}}))=\frac{1}{\sqrt{1+\frac{{\gamma }^{2}}{{{\omega }_{h}}^{2}}}}=\frac{{\omega }_{h}}{\sqrt{{{\omega }_{h}}^{2}+{\gamma }^{2}}}=\frac{{\omega }_{h}}{{\omega }_{0,h}}$$  
$$\cos ({\omega }_{s}τ+\frac{\pi }{2})=-\sin ({\omega }_{s}τ)=-\sin (\frac{\pi }{2}+{\tan }^{-1}(-γ/{\omega }_{s}))=-\cos ({\tan }^{-1}(-γ/{\omega }_{s}))=-\frac{{\omega }_{s}}{\sqrt{{{\omega }_{s}}^{2}+{\gamma }^{2}}}=\frac{{\omega }_{s}}{{\omega }_{0,s}}$$  
Substituting:  
$$|\frac{{A}_{n+1}}{{A}_{n}}|=\frac{{\omega }_{d,h}}{{\omega }_{d,s}}{e}^{-γ{t}_{2}}\frac{\frac{{\omega }_{d,s}}{{\omega }_{0,s}}}{\frac{{\omega }_{d,h}}{{\omega }_{0,h}}}=\frac{{\omega }_{0,h}}{{\omega }_{0,s}}{e}^{-γ{t}_{2}}>1$$  
So a necessary and sufficient condition is:  
$$\frac{{\omega }_{0,h}}{{\omega }_{0,s}}>{e}^{\gamma {t}_{2}}$$  
In the weak damping limit, ${t}_{2}\rightarrow \frac{{T}_{h}}{4}+\frac{{T}_{s}}{4}$ (two quarter periods of the undamped system) we get the following condition:  
$$\frac{{\omega }_{0,h}}{{\omega }_{0,s}}{>e}^{\frac{\pi }{2}(\frac{\gamma }{{\omega }_{0,s}}+\frac{\gamma }{{\omega }_{0,h}})}$$  
Define $\frac{{\omega }_{0,s}}{2\gamma }={Q}_{s}$ and $\frac{{\omega }_{0,h}}{2\gamma }={Q}_{h}$ the quality factors for the two springs. The quality factor is a single dimensionless parameter defining how underdamped the system is. We get the final necessary and sufficient condition for blow-up:  
$$\ln (\frac{{\omega }_{0,h}}{{\omega }_{0,s}})>\frac{\pi }{4}(\frac{1}{{Q}_{s}}+\frac{1}{{Q}_{h}})$$  
Recall ${Q}_{h}>{Q}_{s}$ because $\gamma$ is determined by ${\beta }_{2}$, which is shared across models. Also denote by ${k}^{*}$, the ratio of spring stiffnesses (how much we change ${\beta }_{1}\alpha$ in the original parameters). Then $\frac{{\omega }_{0,h}}{{\omega }_{0,s}}=\sqrt{{k}^{*}}$ and $\ln (\frac{{\omega }_{0,h}}{{\omega }_{0,s}})=\frac{1}{2}\ln ({k}^{*})$. We get a simple sufficient condition for blow-up  
$$\ln ({k}^{*})>\frac{π}{{Q}_{s}}$$  
This condition is structurally analogous to the classical parametric resonance threshold for sinusoidal stiffness modulation, $\ddot{y}+2\gamma \dot{y}+{\omega }^{2}(t)y=0$, with ${\omega }^{2}\omega \text{^}(t)={{\omega }_{0}}^{2}​(1+h\cdot \cos (θt))$, for which Landau & Lifshitz (section 27\) derive the threshold $h>\frac{2}{Q}$ (for $Q=\frac{{\omega }_{0}}{2\gamma }$). Our setup differs in three ways: 1\) the modulation is bang-bang rather than sinusoidal, 2\) we allow arbitrarily large ${k}^{*}$ whereas standard derivations assume a small perturbation, and 3\) switching times are state-triggered rather than externally periodic (taking the problem outside the Mathieu/Floquet framework). For small modulation, the switching alternates the stiffness between ${{\omega }_{0}}^{2}(1\pm h)$, so ${k}^{*}\approx 1+2h$, and the sufficient condition becomes $h>\frac{\pi }{2{Q}_{s}}$. This is exactly Landau’s threshold applied to the fundamental harmonic of the square wave, whose amplitude is $\frac{4h}{\pi }$: $\frac{4h}{\pi }>\frac{2}{Q}$.  
For small modulation ${k}^{*}≈1+k$ get $\ln ({k}^{*})≈k$ and $k>\frac{2\pi }{{Q}_{s}}$, i.e the continuous threshold up to a factor $\frac{\pi }{2}$.

**Note S4 \- Derivation of the optimal chattering therapy strategy**

We have the following set of ODEs:  
$\dot{A}={\tau }_{r}(q)q(1-B)$  
$\dot{B}={\tau }_{r}(q)(uA-B)$  
in the highly-overdamped regime where $q<<1$. As $q\rightarrow 0$, we notice that the convergence time of $B$ stays the same, while $A$ takes longer to converge. At the limit, $B$ reaches steady-state instantly compared to $A$, therefore we assume that $B$ is in a quasi-steady-state:  
$\dot{B}=0\Rightarrow B=uA$  
We plug this into $A$’s equation to get a one-variable system:  
$\dot{A}=q(1-B)=q(1-uA)$  
We get this objective:  
$\max\limits_{u}\int\limits_{0}^{T}h(1-uA)dt$  
s.t.: $\dot{A}=q(1-uA)$  
Assume that $u\in [\frac{1}{2},1]$ and consider the edges of $A$:

* At $A=1$: $\dot{A}=q(1-u)\geq 0$, with equality for $u=1$  
* At $A=2$: $\dot{A}=q(1-2u)\leq 0$, with equality for $u=\frac{1}{2}$

Therefore, $A(t)\in [1,2]$ at all times. Under any constant control, $A$ converges to that control’s equilibrium ($A=1$ off treatment, $A=2$ on treatment), where $uA=1$ and the shrinkage rate is $h(1-uA)=h(0)=0$ for all our choices of $h$. So no constant control gives lasting shrinkage. We therefore consider strategies that switch treatment on and off, described by a duty cycle $\delta (t)\in [0,1]$: the fraction of time on treatment within a switching cycle around time $t$ ($\delta =1$ means continuous treatment). When the switching period is much shorter than $A$’s timescale, $A$ barely changes during one cycle. We can therefore average both $\dot{A}$ and the shrinkage rate over the on and off phases of one cycle:  
$<\dot{A}>=\delta q(1-{u}_{min}A)+(1-\delta )q(1-{u}_{max}A)=q(1-A+\frac{1}{2}\delta A)$  
$\Rightarrow \delta =2\frac{\dot{A}/q+A-1}{A}$

$<shrinkage>=\delta h(1-{u}_{min}A)+(1-\delta )h(1-{u}_{max}A)$  
we denote ${h}_{on}=h(1-{u}_{min}A)=h(1-\frac{1}{2}A)$ and ${h}_{off}=h(1-{u}_{max}A)=h(1-A)$:  
$=2\frac{\dot{A}/q+A-1}{A}{f}_{on}+\frac{2-A-\frac{2\dot{A}}{q}}{A}{f}_{off}$  
\=$\frac{2}{q}\dot{A}\frac{{h}_{on}-{h}_{off}}{A}+2\frac{A-1}{A}{h}_{on}+\frac{2-A}{A}{h}_{off}$  
We integrate to find the total shrinkage, and separate into terms that depend on $\dot{A}$:  
$\int\limits_{}^{}<shrinkage>=\frac{2}{q}\int\limits_{0}^{T}\dot{A}\frac{{h}_{on}(A)-{h}_{off}(A)}{A}dt+\int\limits_{0}^{T}2\frac{A-1}{A}{h}_{on}+\frac{2-A}{A}{h}_{off}\ dt$  
We focus on the first term that depends on $\dot{A}$:  
$\frac{2}{q}\int\limits_{0}^{T}\dot{A}\frac{{h}_{on}(A)-{h}_{off}(A)}{A}dt$  
which has the form $\dot{A}\ G'(A)$, where $G$ is defined by  
$G'(A):=\frac{{h}_{on}-{h}_{off}}{A}$  
By the chain rule, $\dot{A}\ G'(A)=\frac{d}{dt}G(A(t))$, so its integral depends on the endpoints:  
$\frac{2}{q}\int\limits_{0}^{T}\dot{A}\frac{{h}_{on}(A)-{h}_{off}(A)}{A}dt=\frac{2}{q}\int\limits_{0}^{T}\dot{A}\ G'(A)=\frac{2}{q}[G(A(T))-G(A(0))]$  
We define $\phi (A)=2\frac{A-1}{A}{h}_{on}+\frac{2-A}{A}{h}_{off}$, so overall:  
$\int\limits_{0}^{T}<shrinkage>=\frac{2}{q}[G(A(T))-G(A(0))]+\int\limits_{0}^{T}\phi (A)\ dt$  
The first case is when $g$ is linear, e.g. $g(z)=z$. In this case:  
$\phi (A)=2\frac{A-1}{A}(1-\frac{1}{2}A)+\frac{2-A}{A}(1-A)=\frac{2(A-\frac{1}{2}{A}^{2}-1+\frac{1}{2}A)+2-2A-A+{A}^{2}}{A}=\frac{3A-{A}^{2}-2+2-2A-A+{A}^{2}}{A}=\frac{0}{A}=0$  
Hence, $\int\limits_{0}^{T}<shrinkage>=\frac{2}{q}[G(A(T))-G(A(0))]$, reducing to an optimal strategy that maximizes $G(A(T))$. We expand: $G'(A)=\frac{{f}_{on}-{f}_{off}}{A}=\frac{1-\frac{1}{2}A-(1-A)}{A}=\frac{\frac{1}{2}A}{A}=\frac{1}{2}$. Assuming that $G(1)=0$, we get: $G(A)=\frac{A-1}{2}$. Therefore, to maximize $G(A(T))$, we must maximize $A(T)$, yielding an optimal strategy of a constantly active treatment.

When $g$ is nonlinear, we can see that $\phi (A)>0\ \ \forall A\in [1,2]$. We notice that for the forms of $g$ that we study, $\phi$ is concave and therefore has a single maximum. Therefore, $\int\limits_{0}^{T}\phi (A)dt$ grows like $T\ h({A}^{*})$. Thus, for long horizons the total shrinkage is dominated by this term, as the endpoint term is bounded and can be neglected. Our control objective therefore reduces to:  
$\max\limits_{\delta (t)}\int\limits_{0}^{T}\phi (A(t))dt$  
s.t.: $\dot{A}=q(1-A+\frac{1}{2}\delta A)$  
As we mentioned, for our choices of nonlinear $g$, $\phi (A)$ is strictly concave in the range $A\in (1,2)$, with a unique maximizer ${A}^{*}$, therefore:  
$\int\limits_{0}^{T}\phi (A(t))dt\leq \int\limits_{0}^{T}h({A}^{*})dt=T\ h({A}^{*})$  
We verify that it is feasible to hold $A$ at ${A}^{*}$ for some $\delta$:  
$\delta (t)=2\frac{\dot{A}/q+{A}^{*}-1}{{A}^{*}}=2\frac{{A}^{*}-1}{{A}^{*}}=2-\frac{2}{{A}^{*}}\in (0,1)$  
where we used $\dot{A}=0$ in the second equality.  
While $A$ can be held at ${A}^{*}$, initially $A(0)=1\ne {A}^{*}$. This results in a two-phase strategy, where in the first phase treatment is constantly active, raising $A$ toward ${A}^{*}$, and a second phase that maintains $A={A}^{*}$.  
We next find the optimal value ${A}^{*}$ for the two forms of $g$. We start with the saturating form: $g(B)={c}_{1}-{c}_{2}(\mu -B{)}^{+}$. Remind that $\phi (A)$ is the time-weighted average shrinkage rate:  
$\phi (A)=\delta \ (1-\frac{1}{2}A{)}^{+}+(1-\delta )(1-A{)}^{+}$  
The second term in $\phi (A)$ is zero, and $1-\frac{1}{2}A$ is non-negative, so  
$\phi (A)=(2-\frac{2}{A})(1-\frac{1}{2}A)=3-A-\frac{2}{A}$  
To find the optimum, we differentiate with respect to $A$ and set the derivative to zero:  
$\phi '(A)=-1+\frac{2}{{A}^{2}}=0$  
$\Rightarrow {A}^{2}=1$  
$\Rightarrow {A}^{*}=\sqrt{2}$

The second case considers $g(B)={c}_{1}-{c}_{2}(\mu -B{)}^{2}$:  
$\phi (A)=\delta {\left({1-\frac{A}{2}}\right)}^{2}+\left({1-\delta }\right){\left({1-A}\right)}^{2}$  
$=\left({2-\frac{2}{A}}\right)\left({1-A+\frac{{A}^{2}}{4}}\right)+\left({\frac{2}{A}-1}\right)\left({1-2A+{A}^{2}}\right)$  
$=\left({2-2A+\frac{{A}^{2}}{2}-\frac{2}{A}+2-\frac{A}{2}}\right)+\left({\frac{2}{A}-4+2A-1+2A-{A}^{2}}\right)$  
$=-1+\frac{3}{2}A-\frac{1}{2}{A}^{2}$  
We differentiate with respect to $A$ and set the derivative to zero:  
$\phi '(A)=\frac{3}{2}-A=0$  
$\Rightarrow {A}^{*}=\frac{3}{2}$  
**from the previous main text (removed):**  
Every treatment schedule can be described by a duty cycle $\delta (t)\in [0,1]$, with $\delta \in \{0,1\}$ for an on/off treatment, and fractional values correspond to rapid switching. Under these duty-cycle dynamics, we express the total tumor shrinkage as a sum of two terms (Note S4). The first is $\int\limits_{0}^{T}\phi (A(t))dt$, where $\phi$ is a state-dependent function. The second depends only on the initial and final value of $A$, $A(0)$ and $A(T)$.

For a nonlinear $g$, $\phi$ is strictly concave and positive on $(1,2)$. Over long treatment horizons, the first term dominates because it grows linearly with $T$, while the endpoint term stays bounded. Neglecting the second term leaves a purely state-dependent objective. Apart from an initial transient to reach $A$ and boundary effect near $T$, the objective is maximized by holding $A$ at the unique maximizer of $\phi$, denoted ${A}^{*}$ (Figure 4C).

Under constant treatment, $A$ approaches its steady-state: ${A}_{st}=\frac{1}{u}$: when treatment is active ${A}_{st,on}=2$ and when inactive ${A}_{st,off}=1$. By switching treatment on and off rapidly relative to $A$’s timescale, we can hold $A$ at any value between these steady-states. For some duty cycle $\delta \in [0,1]$, $A=\frac{2}{2-\delta }$, so a larger duty cycle holds $A$ closer to its on-treatment steady-state (Figure 4D). We name this strategy *chattering therapy*, as it requires rapid treatment switches.

We find ${A}^{*}$ analytically for both nonlinear forms of $g$ (quadratic and saturating) and deduce the optimal duty cycle ${\delta }^{*}$ for each. For the saturating $g$, ${A}^{*}=\sqrt{2}$ and ${\delta }^{*}\approx 0.59$. For the quadratic $g$, ${A}^{*}=1.5$ and ${\delta }^{*}=\frac{2}{3}$ (Note S4). We then apply chattering therapy with these duty cycles, after an initial period of continuous treatment that drives $A$ from $A(0)$ to ${A}^{*}$ (Figure 4E).  
**Note S5 \- IFFL’s output variable $y$ is bounded for any time-varying bounded input** 

Consider this set of ODEs:  
$\dot{x}=\alpha \cdot u(t)-\delta x$  
$\dot{y}=\beta \cdot u(t)-\gamma xy$

Assume:

* Parameters $\alpha ,\beta ,\gamma ,\delta >0$ are constant.  
* Input is bounded and positive: $0\ <{u}_{min}\leq u(t)\leq {u}_{max}<\infty$  
* Initial conditions are: $x(0)>0,\ y(0)\geq 0$

proof outline:

1. Prove that $x(t),y(t)\geq 0,\ \forall t\geq 0$  
2. $x(t)\geq {x}_{min}>0$  
3. $0\leq y(t)\leq {y}_{min}$

1: $x(t),y(t)\geq 0,\ \forall t\geq 0$  
Consider the boundaries:

* if $x=0\ \Rightarrow \ \dot{x}=\alpha \cdot u(t)\geq \alpha \cdot {u}_{min}>0$  
* if $y=0\ \Rightarrow \ \dot{y}=\beta \cdot u(t)\geq \beta \cdot {u}_{min}>0$

Thus, for every point on the boundary, $\dot{x},\dot{y}>0$. Therefore, $x(t),y(t)\geq 0,\ \forall t\geq 0$.

For parts 2&3 of the proof, we will use this lemma:  
given a Lipschitz function $g$, and:

* $\dot{z}\geq g(z)$  
* $\dot{w}=g(w)$  
* $z(0)\geq w(0)$

Then: $z(t)\geq w(t),\ \forall t\geq 0$

2: $x(t)\geq {x}_{min}>0$  
Define $\dot{w}=\alpha {u}_{min}-\delta w$.  
We have: $\dot{x}=\alpha u(t)-\delta x\geq \alpha {u}_{min}-\delta x$  
If we assume $w(0)=x(0)$, from the lemma we get: $x(t)\geq w(t)$  
Solve for $w(t)$ with $w(0)=x(0)$:  
$w(t)=\frac{\alpha {u}_{min}}{\delta }+(x(0)-\frac{\alpha {u}_{min}}{\delta }){e}^{-\delta t}$  
We notice that $\dot{w}(t)=\ -\delta A{e}^{-\delta t}$, where $A=x(0)-\frac{\alpha {u}_{min}}{\delta }$.  
This means that the sign of $\dot{w}(t)$ is the same (opposite of the sign of $A$) for all times, which means that $w(t)$ moves monotonically from $x(0)$ to $\frac{\alpha {u}_{min}}{\delta }$. Therefore:  
$x(t)\geq {x}_{min}:=min\{\ x(0),\ \frac{\alpha {u}_{min}}{\delta }\}>0,\ \ \ \forall t\geq 0$

3: $0\leq y(t)\leq {y}_{min}$  
We use a similar approach here (with the opposite inequality).  
Define $\dot{z}=\beta {u}_{max}-\gamma {x}_{min}y$  
We have: $\dot{y}=\beta u(t)-\gamma xy\leq \beta {u}_{max}-\gamma {x}_{min}y$  
Assume $z(0)=y(0)$, thus $z(t)\geq y(t)$, and we solve for $z$:  
$z(t)=\frac{\beta {u}_{max}}{\gamma {x}_{min}}+(y(0)-\frac{\beta {u}_{max}}{\gamma {x}_{min}}){e}^{-\gamma {x}_{min}t}$  
We use the same idea here and claim that $y$ moves monotonically from $y(0)$ to $\frac{\beta {u}_{max}}{\gamma {x}_{min}}$  
Then: $0\leq y(t)\leq max\{y(0),\frac{\beta {u}_{max}}{\gamma {x}_{min}}\},\ \forall t\geq 0$  
This concludes the proof and shows that $y(t)$ is bounded at all times.

**Note S6 \- For an IFFL with a linear growth-rate function, the final tumor size depends only on the initial and final inputs**

We consider the fold-change-detecting incoherent feedforward loop (IFFL):

$\frac{dA}{dt}={\beta }_{1}u(t)-{\alpha }_{1}A$

$\frac{dB}{dt}=\frac{{\beta }_{2}u(t)}{A}-{\alpha }_{2}B$  
where ${\alpha }_{1},{\alpha }_{2},{\beta }_{1},{\beta }_{2}>0$ are fixed parameters and $u(t)>0$ is the time-varying treatment input. For any constant input $u$, the unique steady state is

${A}_{st}(u)=\frac{{\beta }_{1}}{{\alpha }_{1}}u,{B}_{st}=\mu =\frac{{\beta }_{2}{\alpha }_{1}}{{\beta }_{1}{\alpha }_{2}},$  
so $B$ exhibits robust perfect adaptation with respect to $u$.

Tumor size $C(t)$ obeys $\frac{dC}{dt}=g(B)C$ with the linear growth-rate function (Figure 5E, Case 2):

$g(B)={c}_{1}-{c}_{2}(B-\mu ).$  
Dividing by $C$ and integrating from $0$ to $T$ gives the log fold-change in tumor size:

$\ln \left({\frac{C(T)}{C(0)}}\right)={c}_{1}T-{c}_{2}\int\limits_{0}^{T}(B(t)-\mu )dt.$  
Minimizing $C(T)$ is therefore equivalent to maximizing the cumulative deviation $\int\limits_{0}^{T}(B(t)-\mu )dt$.

**Exact integral identity**

Because $A(0)>0$ and $u(t)>0$, we have $A(t)>0$ for all $t\geq 0$. Dividing the $A$\-equation by ${\beta }_{1}A$ isolates the ratio $u/A$:

$\frac{u(t)}{A(t)}=\frac{{\alpha }_{1}}{{\beta }_{1}}+\frac{1}{{\beta }_{1}}\frac{1}{A}\frac{dA}{dt}=\frac{{\alpha }_{1}}{{\beta }_{1}}+\frac{1}{{\beta }_{1}}\frac{d}{dt}\ln (A(t)).$  
Substituting this into the $B$\-equation yields

$\frac{dB}{dt}=\frac{{\beta }_{2}{\alpha }_{1}}{{\beta }_{1}}+\frac{{\beta }_{2}}{{\beta }_{1}}\frac{d}{dt}\ln (A(t))-{\alpha }_{2}B.$  
Using $\mu =\frac{{\beta }_{2}{\alpha }_{1}}{{\beta }_{1}{\alpha }_{2}}$ (so $\frac{{\beta }_{2}{\alpha }_{1}}{{\beta }_{1}}={\alpha }_{2}\mu$ and $\frac{{\beta }_{2}}{{\beta }_{1}{\alpha }_{2}}=\frac{\mu }{{\alpha }_{1}}$), we rearrange to isolate $B-\mu$:

$B(t)-\mu =\frac{\mu }{{\alpha }_{1}}\frac{d}{dt}\ln (A(t))-\frac{1}{{\alpha }_{2}}\frac{dB}{dt}.$  
Both terms on the right-hand side are exact time derivatives. Integrating from $0$ to $T$ gives an exact identity valid for any positive input schedule $u(t)$:

$\int\limits_{0}^{T}(B(t)-\mu )dt=\frac{\mu }{{\alpha }_{1}}\ln \left({\frac{A(T)}{A(0)}}\right)-\frac{1}{{\alpha }_{2}}(B(T)-B(0)).$  
**Steady-state-to-steady-state limit**

Suppose the system starts at steady state for an initial input ${u}_{initial}$,

$A(0)=\frac{{\beta }_{1}}{{\alpha }_{1}}{u}_{initial},B(0)=\mu ,$  
and after an arbitrary time-varying schedule $u(t)$ settles to a constant final input ${u}_{final}$, so that as $T\rightarrow \infty$,

$A(T)\rightarrow \frac{{\beta }_{1}}{{\alpha }_{1}}{u}_{final},B(T)\rightarrow \mu .$  
The boundary term $B(T)-B(0)$ vanishes, and the integral reduces to

$\int\limits_{0}^{\infty }(B(t)-\mu )dt=\frac{\mu }{{\alpha }_{1}}\ln \left({\frac{{u}_{final}}{{u}_{initial}}}\right)=\frac{{\beta }_{2}}{{\beta }_{1}{\alpha }_{2}}\ln \left({\frac{{u}_{final}}{{u}_{initial}}}\right).$  
Consequently, once the system has adapted to ${u}_{final}$ (for large $T$),

$\ln \left({\frac{C(T)}{C(0)}}\right)\approx {c}_{1}T-\frac{{c}_{2}\mu }{{\alpha }_{1}}\ln \left({\frac{{u}_{final}}{{u}_{initial}}}\right).$  
Thus, the cumulative tumor reduction depends strictly on the overall fold-change $\frac{{u}_{final}}{{u}_{initial}}$ and is independent of the intermediate trajectory of $u(t)$. In Figure 5E (Case 2), the standard step ($2\rightarrow 4$), abrupt slingshot ($2\rightarrow 1\rightarrow 4$), and gradual slingshot all share $\frac{{u}_{final}}{{u}_{initial}}=2$, so the extra tumor shrinkage gained from the amplified surge in $B$ is cancelled exactly by the extra growth during the preparatory dip, and all three schedules converge to the same final tumor size.

**Note S7 \- Dimensional analysis and optimal control of the incoherent feedforward loop model**  
We consider the incoherent feedforward loop (IFFL) in the form of a fold-change detector (Figure 5A):  
Ȧ \= β1u − α1A,    Ḃ \= β2u/A − α2B,    Ċ \= C·(c1 − c2h(B − Bst)),  
where h(x) \= x\+, x or x2. For a constant input, Ast \= β1u/α1, so Bst \= β2α1/(β1α2) for any u: the IFFL shows robust perfect adaptation.  
**Where the drug acts**  
In the integral feedback model, Bst \= μ does not depend on α, β1 or β2, so the drug can act on a parameter (β1). The steady state of the IFFL, in contrast, depends on all four parameters and is independent only of the input. A drug that scales a single parameter would shift Bst permanently, leaving no adaptation to overcome. We therefore model treatment as acting on the input: u is the input relative to its untreated level, so that u \= umin \= 1 off treatment and u \= umax \> 1 under the maximal tolerable dose. As in the main text, the tumor shrinks when B rises above Bst, so h is applied to B − Bst. Because the IFFL is a fold-change detector, scaling u → λu scales A → λA and leaves u/A, and therefore the dynamics of B, unchanged, so only the fold-change umax matters.  
**Rescaling the states**  
We scale A and B by their untreated steady-state values, evaluating Ast at the fixed reference u \= 1:  
Ã := α1A/β1,    B̃ := B/Bst.  
Using β2/Bst \= β1α2/α1, this gives  
dÃ/dt \= α1(u − Ã),    dB̃/dt \= α2(u/Ã − B̃).  
**Rescaling time**  
Rescaling time by the turnover rate of B, τ := α2t, and writing ′ for d/dτ,  
Ã′ \= r(u − Ã),    B̃′ \= u/Ã − B̃,    Ã(0) \= B̃(0) \= 1,  
with a single dimensionless parameter, r \= α1/α2, the turnover rate of A relative to that of B. Unlike q in the integral feedback model, r does not set the damping. The Jacobian of the rescaled system,  
J \= \[ −r   0 ;  −u/Ã2   −1 \],  
is lower triangular at every state, with eigenvalues −r and −1. They are real for every r, every state and every input, so the IFFL never oscillates. Instead, r sets the shape of the response to a rise in input. For r ≪ 1, B is fast: it jumps to about u/Ã and then adapts slowly as A catches up. For r ≫ 1, A is fast and cancels the change in input before B can respond, so B barely moves.  
As for the integral feedback model (Note S1), we rescale time by the relaxation time, set by the slowest eigenvalue, τr(r) \= 1/min(r, 1), and define t̂ \= τ/τr(r). Dropping tildes and hats,  
Ȧ \= τr(r)·r(u − A),    Ḃ \= τr(r)·(u/A − B),    A(0) \= B(0) \= 1\.  
For r \< 1, A relaxes at rate 1 and B at rate 1/r; for r ≥ 1, τr \= 1 and the equations are unchanged. In both cases, the slowest mode decays at rate 1\.  
**Rescaling the growth function**  
Substituting B \= BstB̃ gives h(B − Bst) \= Bstkh(B̃ − 1), with k \= 2 for the quadratic form and k \= 1 otherwise. Moving Bstk into c2 and converting to t̂ time units,  
dC/dt̂ \= C·(ρ − ρκh(B − 1)),    ρ := τr(r)c1/α2,    κ := c2Bstk/c1.  
As in Note S1, ρ is the tumor growth rate when B is at steady state, and κ sets the strength of the effect of B on the tumor. The rescaled model depends only on r, ρ, κ, umax and the rescaled horizon, mirroring q, ρ, κ, umin and the horizon of the integral feedback model; in both, the last group is the input under the maximal tolerable dose.  
**The optimal control problem**  
As in Note S1, ln(C(T)/C(0)) \= ρT − ρκ∫0T h(B − 1\) dt, so the optimal control does not depend on ρ or κ, and we solve  
minimize  J\[u\] \= −∫0T h(B − 1\) dt,  subject to the rescaled IFFL and u(t) ∈ \[1, umax\].  
**Pontryagin's maximum principle**  
The Hamiltonian is  
H \= −h(B − 1\) \+ λ1τr(r)r(u − A) \+ λ2τr(r)(u/A − B).  
Keeping only the terms that contain u, H depends on u through τr(r)u(rλ1 \+ λ2/A). Since τr(r) \> 0, the minimizing control is bang-bang, with switching function σ \= rλ1 \+ λ2/A:  
u\* \= umax if σ \< 0,    u\* \= umin if σ \> 0\.  
In the integral feedback model, u enters only the equation for B, and the switching function reduces to the sign of λ2. Here, u enters both state equations, so σ combines both costates. The costates satisfy  
λ̇1 \= −∂H/∂A \= τr(r)(rλ1 \+ uλ2/A2),  
λ̇2 \= −∂H/∂B \= d/dB\[h(B − 1)\] \+ τr(r)λ2,  
with λ1(T) \= λ2(T) \= 0\. The derivative in the second equation is 1 for B \> 1 and 0 for B \< 1 for the one-sided form, 1 for the linear form, and 2(B − 1\) for the quadratic form. Figure S3 shows the optimal controls for each r and form of h.  
**Linear growth function**  
For the linear form, the objective depends only on the final state. In τ units, (ln A)′ \= r(u/A − 1), so u/A \= 1 \+ (ln A)′/r, and the equation for B becomes B − 1 \= (ln A)′/r − B′. Integrating,  
∫0T (B − 1\) dτ \= (1/r)·ln A(T) − (B(T) − 1),  
the identity of Note S6 in rescaled form. All schedules that reach the same final state give the same objective, so the optimal control is not unique. Any schedule that ends on treatment, with the system adapted to u \= umax, gives ∫0T (B − 1\) dτ \= ln(umax)/r. For this reason the optimal controls for the linear form in Figure S3 switch irregularly at r \= 10 and 100\.  
**Numerical details**  
The numerical scheme is that of Note S1. For the one-sided and quadratic forms of h, the run from seed 0 fell short of the best of the 20 runs by up to 7%. For example, for quadratic h and r \= 1, 5 of the 20 runs converged to a single long treatment period (∫0T h dt \= 0.235), and the rest to schedules with two or three switches (0.295 to 0.306). Of the 300 runs, 239 converged; the exceptions were all runs at r \= 100 and one run at r \= 10 with one-sided h, and all runs at r \= 10 and 100 with linear h. Their objectives were nonetheless stable, with only minor changes in the control between consecutive iterations, even when the limit was raised from 3,000 to 20,000 iterations. For linear h the objective depends only on the final state (above), so many schedules are equally good and the switching function stays near zero; the irregular switching of these controls in Figure S3 reflects this, not a distinct strategy. For one-sided h at r \= 100, A cancels a change in input so quickly that B barely moves, and the switch times jitter by a grid point between iterations.  
**Maximizing the response of B**  
To find the schedule that maximizes the response of B (slingshot therapy), we let the control also lower the input below its resting value, u(t) ∈ \[umin, umax\] with umin ≤ 1 ≤ umax, and maximize the highest peak, maxt∈\[0,T\] B(t). Because u \= 1 keeps the system at its steady state, any peak reached at t\* \< T can be preceded by T − t\* of rest at u \= 1, so that the same value is reached at t \= T. Hence  
maxu maxt∈\[0,T\] B(t) \= maxu B(T),  
and we minimize the terminal cost −B(T), with no running cost. This reduction is exact, unlike an integral proxy such as ∫0T Bp dt, which rewards time spent at high B rather than the height of the peak. The Hamiltonian,  
H \= λ1τr(r)r(u − A) \+ λ2τr(r)(u/A − B),  
gives the same switching function, σ \= rλ1 \+ λ2/A, and the costates satisfy  
λ̇1 \= τr(r)(rλ1 \+ uλ2/A2),  λ1(T) \= 0,  
λ̇2 \= τr(r)λ2,  λ2(T) \= −1,  
so that λ2(t) \= −exp(−τr(r)(T − t)). Numerically, the optimal control holds u \= umin and switches once to u \= umax shortly before T, which is slingshot therapy (Methods; Figure S11).  
The forward-backward sweep was that of Note S1, with T \= 6, a relaxation weight of 0.05, five unchanged iterations before the control was set to the bang-bang one, at most 1,500 iterations, a grid of max(20·max(r, 1/r)·T \+ 1, 2000\) points and 20 random initial controls (seeds 0 to 19). Across r, the switch times ranged from t \= 5.3 to 5.97. The runs converged for r \= 0.01 to 10\. For r \= 100, the switching function is nearly flat near the switch and no run converged, but all 20 runs gave the same switch time (t \= 5.958).