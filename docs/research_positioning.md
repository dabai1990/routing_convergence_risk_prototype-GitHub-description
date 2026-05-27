# Research Positioning

## Relationship to the person's research or professional field

The person's visible publication background is aligned with data-center networking, routing convergence, large-scale failure scenarios, and AI-assisted systems. This prototype fits that background by focusing on a narrow, technically meaningful problem in network-fabric reliability: predicting slow routing convergence after simulated failures.

The project also connects to applied machine-learning workflow design. It translates a research question into a reproducible implementation with synthetic data generation, baseline comparison, an improved model, evaluation metrics, and documented limitations.

## Practical relevance of the problem

Large-scale data-center fabrics need predictable recovery behavior after link or switch failures. Even when the network eventually converges, slow convergence can create transient instability, inefficient traffic paths, or service disruption. A scenario-level risk model can help researchers reason about which failure patterns are worth deeper simulation or lab validation.

The prototype is deliberately modest. It does not claim to manage a real network. Its practical value is in showing how routing-convergence questions can be framed as reproducible data-driven experiments.

## Demonstration of technical implementation ability

The repository demonstrates the ability to define a focused research problem, create synthetic but interpretable experimental data, implement a transparent baseline, implement a lightweight improved machine-learning method, evaluate models using standard metrics, generate reusable visual outputs, document methodology, and maintain a clean Python project structure.

This makes the project suitable as a compact research prototype rather than a broad industry product.
