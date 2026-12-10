# 02 — Mathematical Specification

This document defines the MVP equations. Implementations may be changed only through a documented decision record and matching tests.

## 1. Notation and data

For environment `e`, at time `t`:
- `o_t`: RGB observation, `uint8 [H,W,3]`;
- `a_t`: native action (discrete ID or continuous vector);
- `r_t`: scalar reward returned by the environment;
- `term_t`: true MDP termination flag;
- `trunc_t`: external truncation/time-limit flag;
- `g`: optional externally specified task goal;
- `e`: environment/domain identifier.

A context window is `O_t = (o_(t-K+1), ..., o_t)` with aligned action history if required. The agent must not receive privileged simulator state, future observations, hidden object IDs or `info` labels.

## 2. Representation functions

Let the online frame encoder produce spatial tokens:

`v_t = E_phi(o_t) ∈ R^(N×D)`

Let the temporal context module aggregate the last K frames and relevant previous actions:

`c_t = C_psi(v_(t-K+1:t), a_(t-K+1:t-1), e)`

Project the temporal context into the target-token space with a learned projection head:

`z_t = P_rho(c_t) ∈ R^(N×D)`

The target encoder produces:

`z_target_t = sg(E_xi(o_t))`

where `sg` means stop-gradient. The representation can contain spatial tokens `[N,D]` plus an optional pooled/global token. Keep spatial tokens in the prediction objective; a pooled vector alone may discard positional changes.

For the initial custom-CNN track, `E_phi` and `E_xi` share architecture but not trainable parameters. Initialize `xi <- phi`, then update `xi` by EMA after each optimizer step:

`xi <- tau * xi + (1 - tau) * phi`

where `tau` is close to 1 and configured. Log the actual value and schedule. Do not update the target encoder using gradient descent.

## 3. Action-conditioned latent transition

The action encoder maps native actions into common latent dimension:

`u_t = A_eta(a_t, e)`

The transition model predicts:

`z_hat_(t+1) = F_theta(z_hat_t, u_t, e)`

For a horizon H, initialize `z_hat_t = z_t`, then free-run:

`z_hat_(t+k+1) = F_theta(z_hat_(t+k), A_eta(a_(t+k),e), e)`

The target at horizon k is `z_target_(t+k)`. The action sequence, not just the first action, must be provided to the rollout. If an action-repeat wrapper applies one action for multiple simulation frames, store the repeat/duration in the transition and define the prediction time unit consistently.

## 4. Prediction loss

Use a smooth-L1/Huber latent regression objective as the initial implementation. Normalize predictor and target features consistently (e.g. LayerNorm or an explicitly configured feature normalization), and compute loss over valid spatial tokens and batch items:

`L_pred = sum_(k=1..H) w_k * mean[Huber(z_hat_(t+k), sg(z_target_(t+k)))]`

Start with shorter horizons receiving higher weights, e.g. `w_k ∝ 1/k`, then normalize weights to sum to 1. Treat horizon weights as a config, not a hidden constant.

Also include a one-step teacher-forced term during early training if needed for stability:

`L_1step = Huber(F_theta(z_t, A_eta(a_t,e),e), sg(z_target_(t+1)))`

The free-running rollout loss is still mandatory; teacher forcing alone does not test planner rollouts.

### Collapse diagnostics and regularization

A cosine loss alone is not an adequate full specification. Monitor:
- per-dimension standard deviation of online pooled latents;
- covariance/off-diagonal correlation;
- effective rank or singular-value spectrum;
- predictor and target feature norms;
- feature variance across time and across different observations.

For the trainable online representation, an optional VICReg-style regularizer is:

`g_online = mean_n(z_t[n]) ∈ R^D` is the pooled online representation for each item in the batch. Then:

`L_var = mean_j max(0, gamma - std_B(g_online[:,j]))^2`

`L_cov = (1/D) * sum_(i != j) Cov_B(g_online)_(i,j)^2`

`L_repr_reg = lambda_var * L_var + lambda_cov * L_cov`

Apply the variance/covariance terms to online representations with gradients. Do not compute a regularizer only on a stop-gradient target and expect it to prevent collapse. Tune coefficients on validation data and retain the no-regularizer ablation. EMA/stop-gradient is not, by itself, a mathematical guarantee against collapse.

Total MVP world-model loss:

`L_world = L_pred + L_1step_weight * L_1step + L_repr_reg`

Do not add pixel reconstruction loss unless a separate experiment justifies it; JEPA-style training does not require reconstructing every pixel.

## 5. Reward and termination heads

Predict reward from the current latent and action:

`r_hat_t = R_omega(z_t, u_t)`

Use Huber loss initially:

`L_reward = Huber(r_hat_t, r_t)`

Predict true MDP termination:

`p_term_t = sigmoid(T_chi(z_t,u_t))`

`L_term = BCE(p_term_t, term_t)`

Do not label `trunc_t=True` as true termination. A time limit is not necessarily an absorbing MDP terminal state. End replay sequences at either boundary, but preserve the distinction for bootstrapping and evaluation.

## 6. Value head and targets

For goal-conditioned tasks:

`V_hat_t = V_omega(z_t, g, e)`

For a fixed task without varying goals, `g` may be omitted.

Train the value head against n-step or lambda-return targets built from actual rewards. For a fixed n-step segment, define `s_0=1` and `s_(j+1)=s_j * (1-term_(t+j))`. Then:

`G_t^(n) = sum_(j=0..n-1) gamma^j * s_j * r_(t+j) + gamma^n * s_n * V_target(z_(t+n), g, e)`

If a true terminal occurs before n steps, the survival mask becomes zero and later rewards/bootstrap are excluded. If a time-limit truncation occurs first, stop the sampled segment at the truncation and bootstrap from the final pre-reset observation when the task semantics permit it, using the actual number of collected steps rather than pretending n steps occurred. Never bootstrap using the first observation of the next episode.

Use a slowly updated target value network (or an explicitly justified stop-gradient target) as appropriate. The target network must accept the same latent space used by the planner. Log value calibration and compare to a reward-mean baseline.

## 7. Planner objective

For a candidate action sequence `A=(a_t,...,a_(t+H-1))`, score predicted trajectories:

`q_(t+k) = 1 - p_term_(t+k)` is the predicted continuation probability. Define the survival weight `m_0=1` and `m_k = product_(j=0..k-1) q_(t+j)`. Then score a candidate sequence as:

`J(A) = sum_(k=0..H-1) gamma^k * m_k * (r_hat_(t+k) - lambda_u * U_(t+k)) + gamma^H * m_H * V_hat_(t+H)`

where `U` is an optional epistemic uncertainty estimate from an ensemble or disagreement model. Set `lambda_u=0` until uncertainty is implemented and calibrated. Do not call raw prediction error “epistemic uncertainty” without distinguishing aleatoric noise and model error. The continuation weight prevents predicted rewards/value beyond a likely true terminal state from being counted as though the episode continued.

If an exploration bonus is used, report it separately and use it only in exploration experiments:

`J_explore(A) = J(A) + eta * sum gamma^k b_novelty(z_hat_(t+k))`

Do not mix an intrinsic reward into benchmark task reward when reporting official task score.

### Discrete planner

Start with random shooting. Later implement categorical CEM:
1. Maintain categorical distributions `p_k(a)` for each future step.
2. Sample candidate sequences.
3. Roll each sequence through the latent model.
4. Score by `J(A)`.
5. Select elite sequences and update categorical probabilities with smoothing.
6. Execute only the first action, observe the real environment and replan.

### Continuous planner

For drone control, use a separate normalized continuous action adapter and a Gaussian sampling/CEM planner or another explicitly tested continuous MPC method. Do not reuse the discrete categorical planner.

## 8. Uncertainty and model exploitation

A single deterministic model cannot provide reliable epistemic uncertainty by itself. If uncertainty penalties are needed, train an ensemble of independently initialized transition heads/models and measure disagreement in a common latent scale. Calibrate disagreement against actual prediction error on held-out states. Use short planning horizons initially; long open-loop rollouts can exploit model inaccuracies.

## 9. Mechanic discovery (later milestone)

A discovered mechanic is a testable hypothesis, not a free-form text assertion. Represent an event as:

`(subject slot, action, object slot, context, predicted effect, confidence, evidence IDs)`

Estimate candidate action-effect relations from repeated controlled interventions. Evaluate on unseen state/context combinations. Do not equate correlation with causation. Where possible, use simulator reset/clone support to compare matched states under different actions; simulator state may assist experiment construction and evaluation but must not enter the deployed observation path.

## 10. Required numerical tests

- Shape/dtype tests for every tensor path.
- Finite loss and finite gradients for each objective.
- EMA update moves target parameters toward online parameters and does not create gradients on target parameters.
- Gradient reaches online encoder, context encoder and predictor.
- No gradient reaches target encoder through prediction targets.
- Action shuffling changes predictions/loss on a dataset where actions matter.
- Multi-step rollout uses the action at each corresponding step.
- Terminal/truncation masks are tested separately.
- A synthetic deterministic environment must be learnable by the predictor.
