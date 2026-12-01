# Full recursive model and policy submission demonstration

This example shows ML researchers how a submitted model and policy can use EHRDyn’s public interface. The code calls a submitted model or policy an **entrant**.

## What the example does

A small recurrent model makes independent-Gaussian predictions. The policy chooses actions using a fixed planning procedure that considers only supported actions. It uses the `H4` setup of the categorical cross-entropy method (CEM), with three iterations, 64 candidates, and eight elite candidates.

The planner scores candidates using a simple proxy for action cost. This score must not be treated as an EHR reward model or a clinical objective.

## How it connects to EHRDyn

The submitter owns this package. It communicates with EHRDyn only through the public `kdd235a.runtime.v1` JSONL protocol. It imports no EHRDyn transition classes, checkpoints, private configurations, or historical expected results.

The example shows how to use the interface and is excluded from the scientific leaderboard.
