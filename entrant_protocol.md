# Entrant protocol

This guide is for researchers submitting a model or policy to EHRDyn. It explains how the evaluator runs submissions, what it sends them, and what they must return.

## How the evaluator runs a submission

The code calls a submitted model or policy an **entrant**. The `kdd215.entrant.v1` compatibility schema defines how to describe a submission and specifies the `kdd215.runtime.v1` format for exchanging messages. The evaluator keeps the submission running in a separate process and exchanges one JSON message per line. The evaluator does not import the submitted code.

On Linux, the evaluator requires Bubblewrap. It blocks network access, mounts the submission read-only, and gives it a private working directory. It limits CPU use, address space, file size, the number of open file descriptors, output size, and response time.

The submission must use standard output only for protocol messages. The evaluator keeps a limited amount of standard error output to help diagnose failures.

## What the evaluator sends

Every request contains `operation`, a deterministic `seed`, and `payload`.

For `predict_policy` and `predict_component`, the evaluator sends only the following information about the observable history and available actions:

- Values emitted by the environment, masks, and recency
- Previous action and current step
- Public task metadata
- Number of actions and indices of supported actions

## What a submission returns

`predict_policy` must return a complete `probabilities` matrix. Each row must contain only finite, nonnegative values, sum to 1 within `1e-8`, and assign zero probability to unsupported actions.

For `predict_component`, a transition model must return `mean`. A probabilistic transition model must also return a strictly positive `scale`.

The evaluator accepts a `complete_prt` declaration for planning only if the transition, reward, and termination responses all meet their respective requirements. A submission that predicts only transitions cannot be used for H1/H4/H8 planning. The evaluator never supplies missing reward, termination, or uncertainty outputs.

## What submissions cannot access

Seeds serve only as inputs. They do not grant access to anything.

The evaluator never gives a submission hidden state (latent state), hidden subtype (latent subtype), generator parameters, true values, final returns, another submission, or privileged references. It never provides final environment seeds as training inputs.
